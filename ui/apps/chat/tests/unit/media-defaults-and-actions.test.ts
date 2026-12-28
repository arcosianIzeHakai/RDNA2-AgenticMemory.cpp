import { beforeEach, describe, expect, it, vi } from 'vitest';

const postOpMock = vi.fn();

vi.mock('#lib/services/index.ts', () => ({
	RuntimeService: {
		postOp: (...args: unknown[]) => postOpMock(...args)
	}
}));

import { mediaChatJobsStore } from '#lib/stores/media-chat-jobs.svelte.ts';
import { mediaDefaultsStore } from '#lib/stores/media-defaults.svelte.ts';

function makeLocalStorage() {
	const map = new Map<string, string>();

	return {
		clear: () => map.clear(),
		getItem: (k: string) => map.get(k) ?? null,
		removeItem: (k: string) => {
			map.delete(k);
		},
		setItem: (k: string, v: string) => {
			map.set(k, String(v));
		}
	};
}

describe('mediaDefaultsStore (server-owned defaults)', () => {
	beforeEach(() => {
		postOpMock.mockReset();
		const ls = makeLocalStorage();

		Object.defineProperty(globalThis, 'window', {
			configurable: true,
			value: { localStorage: ls },
			writable: true
		});
		mediaDefaultsStore.profiles = [];
		mediaDefaultsStore.actions = [];
		mediaDefaultsStore.defaults = {};
		mediaDefaultsStore.error = '';
		mediaDefaultsStore.loaded = false;
	});

	it('clears legacy localStorage defaults and trusts server media.models', async () => {
		window.localStorage.setItem(
			'rdna2.media.defaultProfiles',
			JSON.stringify({ image: 'stale-browser-id' })
		);
		postOpMock.mockResolvedValueOnce({
			actions: [
				{
					available: true,
					capability: 'image',
					default_profile: 'flux2',
					icon: 'image',
					id: 'create_image',
					label: 'Create image',
					op: 'media.generate_image',
					optional_fields: ['seed'],
					output_mime: ['image/png'],
					required_fields: ['prompt']
				},
				{
					available: true,
					capability: 'video_audio_conditioned',
					default_profile: 'wan-s2v',
					icon: 'clapperboard-audio',
					id: 'create_video_from_audio',
					label: 'Create video from audio',
					op: 'media.generate_video',
					optional_fields: ['fps'],
					output_mime: ['video/x-msvideo'],
					required_fields: ['prompt', 'reference_image', 'ref_audio']
				}
			],
			defaults: {
				image: 'flux2',
				video: 'wan-s2v',
				video_audio_conditioned: 'wan-s2v'
			},
			ok: true,
			profiles: [
				{ capabilities: ['image'], id: 'flux2', kind: 'image', valid: true },
				{
					capabilities: ['video', 'video_audio_conditioned'],
					id: 'wan-s2v',
					kind: 'video',
					valid: true
				}
			]
		});

		await mediaDefaultsStore.refresh();

		expect(postOpMock).toHaveBeenCalledWith('media.models');
		expect(window.localStorage.getItem('rdna2.media.defaultProfiles')).toBeNull();
		expect(mediaDefaultsStore.get('image')).toBe('flux2');
		expect(mediaDefaultsStore.get('video_audio_conditioned')).toBe('wan-s2v');
		expect(mediaDefaultsStore.actions).toHaveLength(2);
	});

	it('updates defaults via media.set_default and rolls back on server refusal', async () => {
		mediaDefaultsStore.defaults = { image: 'flux2' };
		mediaDefaultsStore.actions = [
			{
				available: true,
				capability: 'image',
				default_profile: 'flux2',
				icon: 'image',
				id: 'create_image',
				label: 'Create image',
				op: 'media.generate_image',
				optional_fields: [],
				output_mime: ['image/png'],
				required_fields: ['prompt']
			}
		];

		postOpMock.mockResolvedValueOnce({
			actions: [{ ...mediaDefaultsStore.actions[0], default_profile: 'qwen-image' }],
			defaults: { image: 'qwen-image' },
			ok: true
		});
		await mediaDefaultsStore.setDefault('image', 'qwen-image');
		expect(postOpMock).toHaveBeenCalledWith('media.set_default', {
			capability: 'image',
			profile_id: 'qwen-image'
		});
		expect(mediaDefaultsStore.get('image')).toBe('qwen-image');

		postOpMock.mockResolvedValueOnce({
			error: 'invalid media profile',
			ok: false
		});
		await expect(mediaDefaultsStore.setDefault('image', 'broken')).rejects.toThrow(
			/invalid media profile/i
		);
		expect(mediaDefaultsStore.get('image')).toBe('qwen-image');
		expect(mediaDefaultsStore.actions[0].default_profile).toBe('qwen-image');
	});
});

describe('mediaChatJobsStore', () => {
	beforeEach(() => {
		postOpMock.mockReset();
		mediaChatJobsStore.jobs = [];
		mediaChatJobsStore.dismissed = new Set();
		mediaChatJobsStore.draftId = 'draft-test1';
	});

	it('scopes direct media jobs per conversation and dismisses cleanly', () => {
		mediaChatJobsStore.add({
			actionId: 'create_image',
			actionLabel: 'Create image',
			capability: 'image',
			convKey: 'conv-a',
			jobId: 'j1',
			op: 'media.generate_image',
			profileId: 'flux2',
			prompt: 'teapot'
		});
		mediaChatJobsStore.add({
			actionId: 'generate_speech',
			actionLabel: 'Generate speech',
			capability: 'speech',
			convKey: 'conv-b',
			jobId: 'j2',
			op: 'media.generate_speech',
			profileId: 'tts',
			prompt: 'hello world'
		});
		expect(mediaChatJobsStore.forConversation('conv-a').map((j) => j.jobId)).toEqual(['j1']);
		expect(mediaChatJobsStore.forConversation('conv-b').map((j) => j.jobId)).toEqual(['j2']);
		mediaChatJobsStore.remove('j1');
		expect(mediaChatJobsStore.forConversation('conv-a')).toEqual([]);
	});

	it('syncs durable server jobs and migrates draft jobs on first conversation id', async () => {
		postOpMock.mockResolvedValueOnce({
			jobs: {
				j9: {
					action: 'create_image',
					capability: 'image',
					conversation_id: 'draft-test1',
					id: 'j9',
					kind: 'image',
					profile_id: 'flux2',
					prompt: 'server job',
					started_at: 100,
					state: 'completed'
				}
			},
			ok: true
		});
		await mediaChatJobsStore.sync(undefined, true);
		expect(mediaChatJobsStore.forConversation(undefined).map((j) => j.jobId)).toEqual(['j9']);

		postOpMock.mockResolvedValueOnce({
			attached_job_ids: ['j9'],
			conversation_id: 'conv-real',
			ok: true
		});
		await mediaChatJobsStore.attachDraftToConversation('conv-real');
		expect(postOpMock).toHaveBeenLastCalledWith('media.attach_conversation', {
			conversation_id: 'conv-real',
			from_conversation_id: 'draft-test1'
		});
		expect(mediaChatJobsStore.forConversation('conv-real').map((j) => j.jobId)).toEqual(['j9']);
	});
});

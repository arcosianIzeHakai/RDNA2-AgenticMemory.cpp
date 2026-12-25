import { beforeEach, describe, expect, it, vi } from 'vitest';

const postOpMock = vi.fn();

vi.mock('#lib/services/index.ts', () => ({
	RuntimeService: {
		postOp: (...args: unknown[]) => postOpMock(...args)
	}
}));

import { mediaDefaultsStore } from '#lib/stores/media-defaults.svelte.ts';
import { mediaChatJobsStore } from '#lib/stores/media-chat-jobs.svelte.ts';

function makeLocalStorage() {
	const map = new Map<string, string>();
	return {
		getItem: (k: string) => map.get(k) ?? null,
		setItem: (k: string, v: string) => {
			map.set(k, String(v));
		},
		removeItem: (k: string) => {
			map.delete(k);
		},
		clear: () => map.clear()
	};
}

describe('mediaDefaultsStore (server-owned defaults)', () => {
	beforeEach(() => {
		postOpMock.mockReset();
		const ls = makeLocalStorage();
		Object.defineProperty(globalThis, 'window', {
			value: { localStorage: ls },
			configurable: true,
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
			ok: true,
			profiles: [
				{ id: 'flux2', kind: 'image', valid: true, capabilities: ['image'] },
				{
					id: 'wan-s2v',
					kind: 'video',
					valid: true,
					capabilities: ['video', 'video_audio_conditioned']
				}
			],
			actions: [
				{
					id: 'create_image',
					label: 'Create image',
					capability: 'image',
					op: 'media.generate_image',
					icon: 'image',
					output_mime: ['image/png'],
					required_fields: ['prompt'],
					optional_fields: ['seed'],
					default_profile: 'flux2',
					available: true
				},
				{
					id: 'create_video_from_audio',
					label: 'Create video from audio',
					capability: 'video_audio_conditioned',
					op: 'media.generate_video',
					icon: 'clapperboard-audio',
					output_mime: ['video/x-msvideo'],
					required_fields: ['prompt', 'reference_image', 'ref_audio'],
					optional_fields: ['fps'],
					default_profile: 'wan-s2v',
					available: true
				}
			],
			defaults: {
				image: 'flux2',
				video: 'wan-s2v',
				video_audio_conditioned: 'wan-s2v'
			}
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
				id: 'create_image',
				label: 'Create image',
				capability: 'image',
				op: 'media.generate_image',
				icon: 'image',
				output_mime: ['image/png'],
				required_fields: ['prompt'],
				optional_fields: [],
				default_profile: 'flux2',
				available: true
			}
		];

		postOpMock.mockResolvedValueOnce({
			ok: true,
			defaults: { image: 'qwen-image' },
			actions: [{ ...mediaDefaultsStore.actions[0], default_profile: 'qwen-image' }]
		});
		await mediaDefaultsStore.setDefault('image', 'qwen-image');
		expect(postOpMock).toHaveBeenCalledWith('media.set_default', {
			capability: 'image',
			profile_id: 'qwen-image'
		});
		expect(mediaDefaultsStore.get('image')).toBe('qwen-image');

		postOpMock.mockResolvedValueOnce({
			ok: false,
			error: 'invalid media profile'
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
			jobId: 'j1',
			convKey: 'conv-a',
			actionId: 'create_image',
			actionLabel: 'Create image',
			capability: 'image',
			op: 'media.generate_image',
			profileId: 'flux2',
			prompt: 'teapot'
		});
		mediaChatJobsStore.add({
			jobId: 'j2',
			convKey: 'conv-b',
			actionId: 'generate_speech',
			actionLabel: 'Generate speech',
			capability: 'speech',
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
			ok: true,
			jobs: {
				j9: {
					id: 'j9',
					state: 'completed',
					kind: 'image',
					capability: 'image',
					action: 'create_image',
					profile_id: 'flux2',
					prompt: 'server job',
					conversation_id: 'draft-test1',
					started_at: 100
				}
			}
		});
		await mediaChatJobsStore.sync(undefined, true);
		expect(mediaChatJobsStore.forConversation(undefined).map((j) => j.jobId)).toEqual(['j9']);

		postOpMock.mockResolvedValueOnce({
			ok: true,
			conversation_id: 'conv-real',
			attached_job_ids: ['j9']
		});
		await mediaChatJobsStore.attachDraftToConversation('conv-real');
		expect(postOpMock).toHaveBeenLastCalledWith('media.attach_conversation', {
			conversation_id: 'conv-real',
			from_conversation_id: 'draft-test1'
		});
		expect(mediaChatJobsStore.forConversation('conv-real').map((j) => j.jobId)).toEqual(['j9']);
	});
});

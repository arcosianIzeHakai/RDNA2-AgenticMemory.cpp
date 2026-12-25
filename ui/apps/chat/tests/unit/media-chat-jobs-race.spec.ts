import { beforeEach, describe, expect, it, vi } from 'vitest';

const postOp = vi.fn();
vi.mock('#lib/services/index.ts', () => ({
	RuntimeService: { postOp }
}));

describe('mediaChatJobsStore draft-to-conversation race regression', () => {
	beforeEach(() => {
		postOp.mockReset();
	});

	it('ignores stale in-flight draft sync response after attach and keeps migrated job visible', async () => {
		const { mediaChatJobsStore } = await import(
			'../../src/lib/stores/media-chat-jobs.svelte'
		);
		const draftId = mediaChatJobsStore.draftId;
		mediaChatJobsStore.add({
			jobId: 'job-race-1',
			convKey: draftId,
			actionId: 'create_image',
			actionLabel: 'Create image',
			capability: 'image',
			op: 'media.generate_image',
			profileId: 'flux-2-klein-9b-Q8_0',
			prompt: 'race test teapot'
		});

		let resolveDraftSync!: (v: unknown) => void;
		postOp.mockImplementation((op: string, params: Record<string, unknown>) => {
			if (op === 'media.status' && params.conversation_id === draftId) {
				return new Promise((res) => {
					resolveDraftSync = res;
				});
			}
			if (op === 'media.attach_conversation') {
				return Promise.resolve({ ok: true, attached_job_ids: ['job-race-1'] });
			}
			if (op === 'media.status' && params.conversation_id === 'conv-real-1') {
				return Promise.resolve({
					ok: true,
					jobs: {
						'job-race-1': {
							id: 'job-race-1',
							state: 'completed',
							kind: 'image',
							capability: 'image',
							action: 'create_image',
							profile_id: 'flux-2-klein-9b-Q8_0',
							prompt: 'race test teapot',
							conversation_id: 'conv-real-1',
							started_at: 1000
						}
					}
				});
			}
			return Promise.resolve({ ok: true });
		});

		// 1. Start a draft sync that stalls in flight.
		const staleDraftPromise = mediaChatJobsStore.sync(undefined, true);
		// 2. User sends first chat message -> attachDraftToConversation + forced sync on real conv.
		await mediaChatJobsStore.attachDraftToConversation('conv-real-1');
		await mediaChatJobsStore.sync('conv-real-1', true);
		// 3. The OLD stale draft response finally arrives with empty jobs!
		resolveDraftSync({ ok: true, jobs: {} });
		await staleDraftPromise;

		const jobs = mediaChatJobsStore.forConversation('conv-real-1');
		expect(jobs).toHaveLength(1);
		expect(jobs[0].jobId).toBe('job-race-1');
		expect(jobs[0].convKey).toBe('conv-real-1');
	});
});

import { RuntimeService } from '#lib/services/index.ts';
import { mediaRecord } from '#lib/utils/media-generation.mjs';

export interface DirectMediaChatJob {
	jobId: string;
	convKey: string;
	actionId: string;
	actionLabel: string;
	capability: string;
	op: string;
	profileId: string;
	prompt: string;
	values?: Record<string, string | number>;
	seed?: number;
	createdAt: number;
}

const LEGACY_STORAGE_KEY = 'rdna2.media.chatJobs.v1';
const DRAFT_KEY = 'rdna2.media.draftId.v1';const ACTION_LABELS: Record<string, string> = {
	create_audio: 'Create audio / music',
	create_image: 'Create image',
	create_video: 'Create video',
	create_video_from_audio: 'Create video from audio',
	create_video_with_audio: 'Create video + audio',
	generate_speech: 'Generate speech'
};

function capToOp(cap: string, kind: string): string {
	if (cap === 'video_audio_conditioned' || cap === 'video_audio_joint' || kind === 'video') {
		return 'media.generate_video';
	}

	if (cap === 'audio' || kind === 'audio') return 'media.generate_audio';

	if (cap === 'speech' || kind === 'speech') return 'media.generate_speech';

	return 'media.generate_image';
}

function getOrCreateDraftId(): string {
	if (typeof window === 'undefined') return 'draft-ssr';

	try {
		const existing = window.sessionStorage.getItem(DRAFT_KEY);

		if (existing && existing.startsWith('draft-')) return existing;

		const id = 'draft-' + crypto.randomUUID().slice(0, 12);

		window.sessionStorage.setItem(DRAFT_KEY, id);

		return id;
	} catch {
		return 'draft-ephemeral';
	}
}

function resetDraftId(): string {
	if (typeof window === 'undefined') return 'draft-ssr';

	try {
		const id = 'draft-' + crypto.randomUUID().slice(0, 12);

		window.sessionStorage.setItem(DRAFT_KEY, id);

		return id;
	} catch {
		return 'draft-ephemeral';
	}
}

function clearLegacyLocalStorage(): void {
	if (typeof window === 'undefined') return;

	try {
		window.localStorage.removeItem(LEGACY_STORAGE_KEY);
	} catch {
		// Ignore storage restrictions.
	}
}

function mapServerJob(id: string, raw: unknown): DirectMediaChatJob | null {
	const r = mediaRecord(raw);

	if (!r || typeof r.state !== 'string') return null;

	const convId = typeof r.conversation_id === 'string' && r.conversation_id ? r.conversation_id : '';

	if (!convId) return null;

	const kind = typeof r.kind === 'string' ? r.kind : 'image';
	const capability = typeof r.capability === 'string' ? r.capability : kind;
	const actionId = typeof r.action === 'string' && r.action ? r.action : capability;
	const profileId = typeof r.profile_id === 'string' ? r.profile_id : '';
	const prompt = typeof r.prompt === 'string' ? r.prompt : '';
	const createdAt = typeof r.started_at === 'number' ? r.started_at : Date.now();

	return {
		actionId,
		actionLabel: ACTION_LABELS[actionId] ?? ACTION_LABELS[capability] ?? capability,
		capability,
		convKey: convId,
		createdAt,
		jobId: id,
		op: capToOp(capability, kind),
		profileId,
		prompt
	};
}

/** Server-owned direct media jobs associated with conversations via /v1/runtime. */
class MediaChatJobsStore {
	dismissed = $state<Set<string>>(new Set());
	draftId = $state<string>(getOrCreateDraftId());
	error = $state('');
	jobs = $state<DirectMediaChatJob[]>([]);
	loading = $state(false);

	private lastLoadedKey = '';
	private lastSyncedMs = 0;
	private syncSeq = 0;

	activeKey(convId: string | undefined): string {
		return convId || this.draftId;
	}

	/** Optimistically record a submitted server job; the server remains the source of truth. */
	add(entry: Omit<DirectMediaChatJob, 'createdAt'>): DirectMediaChatJob {
		const record: DirectMediaChatJob = { ...entry, createdAt: Date.now() };

		this.jobs = [...this.jobs.filter((j) => j.jobId !== record.jobId), record];

		return record;
	}

	/** Migrate new-chat draft jobs to the real conversation ID so nothing vanishes on first message. */
	async attachDraftToConversation(convId: string): Promise<void> {
		if (!convId || !this.draftId) return;

		const draftJobs = this.jobs.filter((j) => j.convKey === this.draftId);

		if (draftJobs.length === 0) return;

		try {
			const answer = await RuntimeService.postOp('media.attach_conversation', {
				conversation_id: convId,
				from_conversation_id: this.draftId
			});
			const root = mediaRecord(answer);

			if (root.ok === true) {
				this.jobs = this.jobs.map((j) =>
					j.convKey === this.draftId ? { ...j, convKey: convId } : j
				);
				this.draftId = resetDraftId();
				this.lastLoadedKey = '';
			}
		} catch {
			// Will retry on next sync.
		}
	}

	forConversation(convId: string | undefined): DirectMediaChatJob[] {
		const key = this.activeKey(convId);

		return this.jobs
			.filter((j) => j.convKey === key && !this.dismissed.has(j.jobId))
			.sort((a, b) => a.createdAt - b.createdAt);
	}

	remove(jobId: string): void {
		const next = new Set(this.dismissed);

		next.add(jobId);
		this.dismissed = next;
	}

	async sync(convId: string | undefined, force = false): Promise<void> {
		clearLegacyLocalStorage();
		const key = this.activeKey(convId);
		const now = Date.now();

		if (!force && this.lastLoadedKey === key && now - this.lastSyncedMs < 1500) return;

		// A draft sync can still be in flight when the first chat message moves the
		// page to /chat/<id>. Track request order and ignore stale responses so an
		// older draft-keyed response cannot erase the migrated conversation job.
		const seq = ++this.syncSeq;

		this.lastLoadedKey = key;
		this.lastSyncedMs = now;
		this.loading = true;
		try {
			const params: Record<string, unknown> = convId
				? { conversation_id: convId, draft_id: this.draftId }
				: { conversation_id: this.draftId };
			const answer = await RuntimeService.postOp('media.status', params);

			if (seq !== this.syncSeq) return;

			const root = mediaRecord(answer);

			if (root.ok !== true) return;

			const rawJobs = mediaRecord(root.jobs);
			const next: DirectMediaChatJob[] = [];

			for (const [id, item] of Object.entries(rawJobs)) {
				const mapped = mapServerJob(id, item);

				if (mapped) next.push(mapped);
			}
			// Preserve any newly-submitted optimistic record not yet returned by the query.
			const seen = new Set(next.map((j) => j.jobId));

			for (const prev of this.jobs) {
				if (prev.convKey === key && !seen.has(prev.jobId)) {
					next.push(prev);
				}
			}
			this.jobs = [
				...this.jobs.filter((j) => j.convKey !== key && j.convKey !== this.draftId),
				...next
			];
			this.error = '';
		} catch (e) {
			if (seq !== this.syncSeq) return;

			this.error = e instanceof Error ? e.message : String(e);
		} finally {
			if (seq === this.syncSeq) this.loading = false;
		}
	}
}

export const mediaChatJobsStore = new MediaChatJobsStore();

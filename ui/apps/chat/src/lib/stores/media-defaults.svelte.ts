import { RuntimeService } from '#lib/services/index.ts';
import {
	type MediaAction,
	mediaActions,
	mediaDefaults,
	type MediaFamilySchema,
	type MediaPolicy,
	type MediaProfile,
	mediaProfiles,
	mediaProfilesForCapability,
	mediaRecord,
	type MediaReference,
	type MediaWorkerInfo
} from '#lib/utils/media-generation.mjs';

export type MediaDefaultKind =
	| 'image'
	| 'video'
	| 'video_audio_conditioned'
	| 'video_audio_joint'
	| 'audio'
	| 'speech';

const LEGACY_STORAGE_KEY = 'rdna2.media.defaultProfiles';

/** Clears obsolete browser-owned defaults so the server is always the source of truth. */
function clearLegacyLocalStorage(): void {
	if (typeof window === 'undefined') return;

	try {
		window.localStorage.removeItem(LEGACY_STORAGE_KEY);
	} catch {
		// Ignore privacy/storage restrictions.
	}
}

function readSchemas(value: unknown): MediaFamilySchema[] {
	const root = mediaRecord(value);

	if (!Array.isArray(root.schemas)) return [];

	return root.schemas
		.map(mediaRecord)
		.filter((s) => typeof s.family === 'string' && typeof s.kind === 'string')
		.map((s) => ({
			capabilities: Array.isArray(s.capabilities) ? s.capabilities.map(String) : [],
			defaults: s.defaults && typeof s.defaults === 'object' ? (s.defaults as Record<string, string | number>) : undefined,
			family: String(s.family),
			kind: String(s.kind) as MediaFamilySchema['kind'],
			label: String(s.label ?? s.family),
			optional_fields: Array.isArray(s.optional_fields) ? s.optional_fields.map(String) : [],
			placement:
				s.placement && typeof s.placement === 'object'
					? (s.placement as Record<string, string | number | boolean>)
					: undefined,
			required_fields: Array.isArray(s.required_fields) ? s.required_fields.map(String) : [],
			task: typeof s.task === 'string' ? s.task : undefined
		}));
}

function readPolicy(value: unknown): MediaPolicy | null {
	const root = mediaRecord(value);
	const policy = mediaRecord(root.policy);
	const queue = mediaRecord(policy.queue);
	const retention = mediaRecord(policy.retention);
	const limits = mediaRecord(policy.limits);

	if (typeof queue.max_jobs !== 'number' || typeof retention.max_jobs !== 'number') return null;

	return {
		limits: {
			max_output_bytes_per_job: Number(limits.max_output_bytes_per_job ?? 0),
			min_free_disk_bytes: Number(limits.min_free_disk_bytes ?? 0)
		},
		queue: {
			max_concurrent: Number(queue.max_concurrent ?? 1),
			max_jobs: Number(queue.max_jobs)
		},
		retention: {
			max_age_hours: Number(retention.max_age_hours ?? 0),
			max_jobs: Number(retention.max_jobs),
			max_total_bytes: Number(retention.max_total_bytes ?? 0)
		}
	};
}

function readWorkerInfo(value: unknown): MediaWorkerInfo | null {
	const root = mediaRecord(value);
	const wi = mediaRecord(root.worker_info);

	if (typeof wi.config_path !== 'string') return null;

	return {
		audio_worker_exists: wi.audio_worker_exists === true,
		audio_worker_path: String(wi.audio_worker_path ?? ''),
		config_path: String(wi.config_path ?? ''),
		model_catalog_path: typeof wi.model_catalog_path === 'string' ? wi.model_catalog_path : '',
		output_root: String(wi.output_root ?? ''),
		worker_exists: wi.worker_exists === true,
		worker_path: String(wi.worker_path ?? '')
	};
}

class MediaDefaultsStore {
	actions = $state<MediaAction[]>([]);
	defaults = $state<Record<string, string>>({});
	error = $state('');
	loaded = $state(false);
	loading = $state(false);
	modelRoots = $state<string[]>([]);
	policy = $state<MediaPolicy | null>(null);
	profiles = $state<MediaProfile[]>([]);
	references = $state<MediaReference[]>([]);
	schemas = $state<MediaFamilySchema[]>([]);
	workerInfo = $state<MediaWorkerInfo | null>(null);

	private inflight: Promise<void> | null = null;

	actionById(id: string): MediaAction | undefined {
		return this.actions.find((a) => a.id === id);
	}

	actionForCapability(capability: string): MediaAction | undefined {
		return this.actions.find((a) => a.capability === capability);
	}

	async addProfile(profile: Record<string, unknown>): Promise<MediaProfile> {
		const answer = await RuntimeService.postOp('media.add_profile', { profile });
		const rec = mediaRecord(answer);

		if (rec.ok !== true) {
			throw new Error(String(rec.error || 'Failed to add media profile.'));
		}

		this.applyCatalog(answer);

		return rec.profile as MediaProfile;
	}

	get(capability: string): string {
		return this.defaults[capability] ?? '';
	}

	profilesFor(capability: string, onlyValid = false): MediaProfile[] {
		return mediaProfilesForCapability(this.profiles, capability, onlyValid);
	}

	/** Refresh profiles, actions, schemas, worker info, and server-owned defaults from /v1/runtime. */
	async refresh(): Promise<void> {
		if (this.inflight) return this.inflight;

		clearLegacyLocalStorage();
		this.loading = true;
		this.inflight = (async () => {
			try {
				const answer = await RuntimeService.postOp('media.models');
				const rec = mediaRecord(answer);

				if (rec.ok !== true) {
					throw new Error(String(rec.error || 'Media service unavailable.'));
				}

				this.applyCatalog(answer);
				this.loaded = true;
				this.error = '';
			} catch (e) {
				this.error = e instanceof Error ? e.message : String(e);
			} finally {
				this.loading = false;
				this.inflight = null;
			}
		})();

		return this.inflight;
	}

	async refreshReferences(): Promise<MediaReference[]> {
		const answer = await RuntimeService.postOp('media.list_references');
		const rec = mediaRecord(answer);

		if (rec.ok !== true) {
			throw new Error(String(rec.error || 'Unable to list staged reference files.'));
		}

		const list = Array.isArray(rec.references)
			? (rec.references as MediaReference[]).filter((r) => r && typeof r.path === 'string')
			: [];

		this.references = list;

		return list;
	}

	async removeProfile(id: string): Promise<void> {
		const answer = await RuntimeService.postOp('media.remove_profile', { id });
		const rec = mediaRecord(answer);

		if (rec.ok !== true) {
			throw new Error(String(rec.error || 'Failed to remove media profile.'));
		}

		this.applyCatalog(answer);
	}

	async scanModels(directory?: string): Promise<{
		discovered: MediaProfile[];
		scanned_directories: string[];
		files: string[];
	}> {
		const params = directory?.trim() ? { directory: directory.trim() } : {};
		const answer = await RuntimeService.postOp('media.scan_models', params);
		const rec = mediaRecord(answer);

		if (rec.ok !== true) {
			throw new Error(String(rec.error || 'Model scan failed.'));
		}

		return {
			discovered: Array.isArray(rec.discovered) ? (rec.discovered as MediaProfile[]) : [],
			files: Array.isArray(rec.files) ? rec.files.map(String) : [],
			scanned_directories: Array.isArray(rec.scanned_directories)
				? rec.scanned_directories.map(String)
				: []
		};
	}

	/** Persist a default profile change on the server; rolls back local cache on failure. */
	async setDefault(capability: string, profileId: string): Promise<void> {
		clearLegacyLocalStorage();
		const prevDefaults = { ...this.defaults };
		const prevActions = this.actions.map((a) => ({ ...a }));

		this.defaults = { ...this.defaults, [capability]: profileId };
		this.actions = this.actions.map((a) =>
			a.capability === capability ? { ...a, default_profile: profileId } : a
		);
		try {
			const answer = await RuntimeService.postOp('media.set_default', {
				capability,
				profile_id: profileId
			});
			const rec = mediaRecord(answer);

			if (rec.ok !== true) {
				throw new Error(String(rec.error || 'Failed to save default media profile.'));
			}

			const nextDefaults = mediaDefaults(answer);

			if (Object.keys(nextDefaults).length > 0) this.defaults = nextDefaults;

			const nextActions = mediaActions(answer);

			if (nextActions.length > 0) this.actions = nextActions;

			this.error = '';
		} catch (e) {
			this.defaults = prevDefaults;
			this.actions = prevActions;
			const msg = e instanceof Error ? e.message : String(e);

			this.error = msg;

			throw new Error(msg);
		}
	}

	async updateProfile(originalId: string, profile: Record<string, unknown>): Promise<MediaProfile> {
		const answer = await RuntimeService.postOp('media.update_profile', {
			original_id: originalId,
			profile
		});
		const rec = mediaRecord(answer);

		if (rec.ok !== true) {
			throw new Error(String(rec.error || 'Failed to update media profile.'));
		}

		this.applyCatalog(answer);

		return rec.profile as MediaProfile;
	}

	async uploadReference(file: File, kind: 'image' | 'audio'): Promise<MediaReference> {
		const buf = await file.arrayBuffer();
		const bytes = new Uint8Array(buf);

		let binary = '';

		const chunk = 0x8000;

		for (let i = 0; i < bytes.length; i += chunk) {
			binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
		}
		const data_base64 = btoa(binary);
		const answer = await RuntimeService.postOp('media.upload_reference', {
			data_base64,
			filename: file.name,
			kind
		});
		const rec = mediaRecord(answer);

		if (rec.ok !== true || typeof rec.path !== 'string') {
			throw new Error(String(rec.error || 'Reference upload failed.'));
		}

		const ref: MediaReference = {
			bytes: Number(rec.bytes ?? bytes.length),
			filename: String(rec.filename ?? file.name),
			kind,
			mime: String(rec.mime ?? (kind === 'audio' ? 'audio/wav' : 'image/png')),
			path: String(rec.path),
			sha256: typeof rec.sha256 === 'string' ? rec.sha256 : undefined
		};

		this.references = [ref, ...this.references.filter((r) => r.path !== ref.path)];

		return ref;
	}

	private applyCatalog(answer: unknown): void {
		this.profiles = mediaProfiles(answer);
		this.actions = mediaActions(answer);
		this.defaults = mediaDefaults(answer);
		const nextSchemas = readSchemas(answer);

		if (nextSchemas.length > 0) this.schemas = nextSchemas;

		const root = mediaRecord(answer);

		if (Array.isArray(root.model_roots)) {
			this.modelRoots = root.model_roots.filter((r): r is string => typeof r === 'string');
		}

		const wi = readWorkerInfo(answer);

		if (wi) this.workerInfo = wi;

		const policy = readPolicy(answer);

		if (policy) this.policy = policy;
	}
}

export const mediaDefaultsStore = new MediaDefaultsStore();

export type MediaProfileKind = 'image' | 'video' | 'audio' | 'speech' | 'stt';
export type MediaCapability =
	| 'image'
	| 'video'
	| 'video_audio_conditioned'
	| 'video_audio_joint'
	| 'audio'
	| 'speech';
export interface MediaProfile extends Record<string, unknown> {
	id: string;
	kind: MediaProfileKind;
	family?: string;
	task?: string;
	capabilities?: string[];
	valid?: boolean;
	error?: string;
	label?: string;
	already_configured?: boolean;
}
export interface MediaFamilySchema {
	family: string;
	label: string;
	kind: MediaProfileKind;
	task?: string;
	capabilities: string[];
	required_fields: string[];
	optional_fields: string[];
	defaults?: Record<string, string | number>;
	placement?: Record<string, string | number | boolean>;
}
export interface MediaPolicy {
	queue: { max_jobs: number; max_concurrent: number };
	retention: { max_jobs: number; max_age_hours: number; max_total_bytes: number };
	limits: { max_output_bytes_per_job: number; min_free_disk_bytes: number };
}
export interface MediaWorkerInfo {
	config_path: string;
	worker_path: string;
	worker_exists: boolean;
	audio_worker_path: string;
	audio_worker_exists: boolean;
	output_root: string;
	model_catalog_path?: string;
}
export interface MediaReference {
	path: string;
	filename: string;
	kind: 'image' | 'audio';
	mime: string;
	bytes: number;
	sha256?: string;
}
export interface MediaAction extends Record<string, unknown> {
	id: string;
	label: string;
	capability: MediaCapability | string;
	op: string;
	icon: string;
	output_mime: string[];
	required_fields: string[];
	optional_fields: string[];
	default_profile: string;
	available: boolean;
}
export interface MediaJobStatus extends Record<string, unknown> {
	id: string;
	state: string;
	kind?: string;
	capability?: string;
	profile_id?: string;
	action?: string | null;
	prompt?: string;
	conversation_id?: string | null;
	started_at?: number;
}
export const MEDIA_CAPABILITIES: readonly MediaCapability[];
export const MEDIA_CAPABILITY_LABELS: Record<string, string>;
export function mediaRecord(value: unknown): Record<string, unknown>;
export function mediaProfileCapabilities(profile: unknown): string[];
export function mediaProfiles(value: unknown): MediaProfile[];
export function mediaProfilesForCapability(profiles: MediaProfile[], capability: string, onlyValid?: boolean): MediaProfile[];
export function mediaActions(value: unknown): MediaAction[];
export function mediaDefaults(value: unknown): Record<string, string>;
export function mediaActionPlaceholder(action: MediaAction | string | null | undefined): string;
export function mediaValidateActionFields(action: MediaAction | null | undefined, prompt: string, fields?: Record<string, string>): string;
export function mediaKindFromOp(op: string): MediaProfileKind;
export function mediaJob(value: unknown): MediaJobStatus | null;
export function mediaReceipt(value: unknown): string;
export function mediaReceiptFromText(text: string | undefined): string;
export function mediaArtifacts(job: MediaJobStatus | null): Record<string, unknown>[];
export function mediaPreview(value: unknown): string | null;
export function mediaTerminal(state: string): boolean;
export function mediaRequest(profileId: string, prompt: string, options?: { seed?: number; replay?: boolean; values?: Record<string, string | number> }): Record<string, unknown>;
export function mediaOptions(fields: Record<string, string>, kind: MediaProfileKind): Record<string, string | number>;
export const MEDIA_INTERP_KEYS: string[];
export function mediaInterpDefaults(fields: Record<string, string>, packaged: boolean): Record<string, string | number | boolean>;
export function mediaInterpPackagedFromDefaults(defaults: Record<string, unknown> | null | undefined): boolean;
export function loadMediaAvi(fetchChunk: (offset: number, length: number) => Promise<unknown>): Promise<ArrayBuffer>;

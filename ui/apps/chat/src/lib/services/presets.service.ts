/**
 * PresetsService - custom preset store API layer (`/rdna2/presets`).
 *
 * The store lives server-side in user-data/custom-presets.json (shared with
 * the RDNA2 launcher GUI); the server validates every write with the same
 * ranges the launcher enforces. Built-in catalog presets are read-only.
 */

import { apiFetch } from '#lib/utils/index.ts';
import type { PresetPayload, StoredPreset } from '#lib/utils/preset-editor.ts';

export interface PresetsListResponse {
	presets: StoredPreset[];
	store_available: boolean;
}

export interface PresetWriteResponse {
	success: boolean;
	preset?: StoredPreset;
}

export class PresetsService {
	static async list(): Promise<PresetsListResponse> {
		return apiFetch<PresetsListResponse>('/rdna2/presets');
	}

	static async create(payload: PresetPayload): Promise<PresetWriteResponse> {
		return apiFetch<PresetWriteResponse>('/rdna2/presets', {
			method: 'POST',
			body: JSON.stringify(payload)
		});
	}

	static async update(payload: PresetPayload): Promise<PresetWriteResponse> {
		return apiFetch<PresetWriteResponse>('/rdna2/presets', {
			method: 'PUT',
			body: JSON.stringify(payload)
		});
	}

	static async remove(modelId: string): Promise<PresetWriteResponse> {
		return apiFetch<PresetWriteResponse>('/rdna2/presets', {
			method: 'DELETE',
			body: JSON.stringify({ model_id: modelId })
		});
	}
}

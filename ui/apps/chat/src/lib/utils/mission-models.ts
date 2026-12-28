import type { MissionState } from '#lib/types/index.ts';
import { isMissionTerminal, missionStateLabel } from '#lib/utils/missions.ts';

/** Retain the user's order while removing models no longer offered by the runtime. */
export function availableMissionSelection(saved: string[] | null, available: string[]): string[] {
	if (saved === null) return available.length === 1 ? [...available] : [];

	return [...new Set(saved)].filter((model) => available.includes(model));
}

export function moveMissionModel(models: string[], index: number, delta: -1 | 1): string[] {
	const target = index + delta;

	if (index < 0 || index >= models.length || target < 0 || target >= models.length) return models;

	const result = [...models];

	[result[index], result[target]] = [result[target], result[index]];

	return result;
}

export function missionPhaseLabel(phase: string, state?: MissionState): string {
	if (state && isMissionTerminal(state)) return missionStateLabel(state);

	return ({ blocked: 'Needs attention', complete: 'Complete', execute: 'Working',
		plan: 'Planning', review: 'Reviewing', rework: 'Reworking' } as Record<string, string>)[phase] ?? (phase || 'Planned');
}

function preferenceKey(): string | null {
	return typeof window === 'undefined' ? null : `argus-model-order:${window.location.origin}`;
}

export function readMissionModelPreference(): string[] | null {
	try {
		const key = preferenceKey();
		const raw = key && localStorage.getItem(key);

		if (!raw) return null;

		const parsed: unknown = JSON.parse(raw);

		return Array.isArray(parsed) && parsed.every((m) => typeof m === 'string') ? parsed : null;
	} catch { return null; }
}

export function saveMissionModelPreference(models: string[]): void {
	try {
		const key = preferenceKey();

		if (key) localStorage.setItem(key, JSON.stringify(models));
	} catch { /* Storage may be unavailable in private browsing. */ }
}

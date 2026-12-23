// 1225 glass-box UI: data mapping for the interactive panels.
//
// Every route below is an existing server op (tools/server/server-runtime-hub.cpp),
// served by the one runtime path GET /v1/runtime?op=<op>:
//   op=status      -> guard memory, VRAM telemetry, radix prefix cache
//   op=checkpoints -> { ok, checkpoints, active_adapter_identity, restore, fork }
//   op=receipts    -> { ok, count, receipts }
// No endpoint is invented here, and the mapping only reads keys the API sends.

import { ApiError, apiFetch } from '#lib/utils/index.ts';

export const RUNTIME_ROUTES = Object.freeze({
	checkpoints: '/v1/runtime?op=checkpoints',
	receipts: '/v1/runtime?op=receipts',
	status: '/v1/runtime?op=status'
});

/**
 * The panel phase from the current fetch state.
 * @param {{ loading?: boolean, error?: string | null, items?: unknown[] }} state
 * @returns {'loading' | 'error' | 'empty' | 'ready'}
 */
export function panelPhase({ error = null, items = [], loading = false } = {}) {
	if (loading) return 'loading';

	if (error) return 'error';

	if (!items || items.length === 0) return 'empty';

	return 'ready';
}

/**
 * A short deterministic one-line summary of an arbitrary JSON value.
 * @param {any} value
 * @returns {string}
 */
export function summarize(value) {
	if (value === null || value === undefined) return '';

	if (typeof value !== 'object') return String(value);

	if (Array.isArray(value)) {
		return value
			.map((item) => summarize(item))
			.filter(Boolean)
			.join(', ');
	}

	const parts = [];

	for (const key of Object.keys(value).sort()) {
		const item = value[key];

		if (item === null || item === undefined) continue;

		const nested = typeof item === 'object' ? summarize(item) : String(item);

		if (nested) parts.push(`${key}=${nested}`);
	}

	return parts.join(', ');
}

/**
 * KV/cache panel view over GET /v1/runtime/status.
 * @param {Record<string, any>} payload
 */
export function mapKvStatus(payload = {}) {
	/** @type {{ label: string, value: string }[]} */
	const rows = [];
	/**
	 * @param {string} label
	 * @param {any} value
	 */
	const push = (label, value) => {
		if (value === null || value === undefined || value === '') return;

		rows.push({ label, value: typeof value === 'object' ? summarize(value) : String(value) });
	};

	push('Radix prefix nodes', payload.radix_nodes);
	push('Radix branches', payload.radix_branches);
	push('Guard', payload.guard);
	push('VRAM', payload.vram);
	push('Embedded chunks', payload.embedded_chunks_cpu);

	if (payload.cpu && typeof payload.cpu === 'object') {
		// 1222 - the CPU sample: temperature is firmware-reported and may be
		// unavailable; never print a made-up number for it.
		push(
			'CPU temperature',
			payload.cpu.temperature_valid ? `${payload.cpu.temperature_celsius} C` : 'unavailable'
		);
		push('CPU utilization', payload.cpu.utilization_ratio);
		push(
			'CPU clock',
			payload.cpu.clock_valid ? `${payload.cpu.current_mhz}/${payload.cpu.max_mhz} MHz` : ''
		);
	}

	return { phase: panelPhase({ items: rows }), rows };
}

/**
 * Session/conversation panel view over GET /v1/runtime/checkpoints.
 * @param {Record<string, any>} payload
 */
export function mapSessions(payload = {}) {
	const list = Array.isArray(payload.checkpoints) ? payload.checkpoints : [];
	const items = list.map((entry, index) => ({
		detail: summarize(entry),
		id: String(entry?.id ?? entry?.checkpoint_id ?? index),
		label: String(entry?.label ?? entry?.name ?? entry?.id ?? `checkpoint ${index}`),
		pinned: entry?.pinned === true
	}));

	return {
		adapter: String(payload.active_adapter_identity ?? ''),
		fork: payload.fork ?? null,
		items,
		phase: panelPhase({ items }),
		restore: payload.restore ?? null
	};
}

/**
 * Tool/agent activity panel view over GET /v1/runtime/receipts.
 * @param {Record<string, any>} payload
 */
export function mapActivity(payload = {}) {
	const list = Array.isArray(payload.receipts) ? payload.receipts : [];
	const items = list.map((entry, index) => ({
		detail: summarize(entry),
		id: String(entry?.id ?? entry?.receipt_id ?? index),
		label: String(entry?.kind ?? entry?.type ?? entry?.action ?? 'receipt'),
		ok: entry?.ok !== false
	}));

	return {
		count: Number(payload.count ?? items.length),
		items,
		phase: panelPhase({ items })
	};
}

/**
 * Fetches one runtime route through the app's API layer: the request goes to the
 * configured server base (not the static host) and carries the API key.
 * @param {string} url
 * @returns {Promise<{ loading: boolean, error: string | null, data: Record<string, any> | null }>}
 */
export async function fetchPanel(url) {
	try {
		return { data: await apiFetch(url), error: null, loading: false };
	} catch (error) {
		const message = error instanceof Error ? error.message : String(error);
		const status = error instanceof ApiError ? `HTTP ${error.status} ` : '';

		return { data: null, error: `${status}${message}`.trim(), loading: false };
	}
}

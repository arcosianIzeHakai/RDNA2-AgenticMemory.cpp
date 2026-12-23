// 1225 glass-box UI panel data mapping - pure logic, no DOM, no dependencies.
import {
	fetchPanel,
	mapActivity,
	mapKvStatus,
	mapSessions,
	panelPhase,
	RUNTIME_ROUTES,
	summarize
} from '#lib/components/app/glassbox/glassbox-data.mjs';
import { describe, expect, it, vi } from 'vitest';

describe('glassbox-data', () => {
	it('routes are ops on the one runtime endpoint', () => {
		expect(RUNTIME_ROUTES).toEqual({
			checkpoints: '/v1/runtime?op=checkpoints',
			receipts: '/v1/runtime?op=receipts',
			status: '/v1/runtime?op=status'
		});
	});

	it('panelPhase covers loading, error, empty and ready', () => {
		expect(panelPhase({ loading: true })).toBe('loading');
		expect(panelPhase({ error: 'boom', items: [1] })).toBe('error');
		expect(panelPhase({ items: [] })).toBe('empty');
		expect(panelPhase({})).toBe('empty');
		expect(panelPhase({ items: [1] })).toBe('ready');
	});

	it('summarize is deterministic and skips null fields', () => {
		expect(summarize(5)).toBe('5');
		expect(summarize(null)).toBe('');
		expect(summarize({ a: 1, b: 2, c: null })).toBe('a=1, b=2');
		expect(summarize({ outer: { z: 'x' } })).toBe('outer=z=x');
		expect(summarize([1, 2])).toBe('1, 2');
	});

	it('KV panel maps the status payload', () => {
		const view = mapKvStatus({
			embedded_chunks_cpu: 7,
			guard: { available: 1024, mode: 'normal' },
			radix_branches: 3,
			radix_nodes: 12,
			vram: { used: 2048 }
		});

		expect(view.phase).toBe('ready');
		const labels = view.rows.map((row) => row.label);

		expect(labels).toEqual([
			'Radix prefix nodes',
			'Radix branches',
			'Guard',
			'VRAM',
			'Embedded chunks'
		]);
		expect(view.rows[0].value).toBe('12');
		expect(view.rows[2].value).toBe('available=1024, mode=normal');
		// Missing fields are simply absent - no invented metrics.
		const empty = mapKvStatus({});

		expect(empty.phase).toBe('empty');
		expect(empty.rows).toEqual([]);
	});

	it('session panel maps checkpoints and reports empty', () => {
		const empty = mapSessions({ checkpoints: [], ok: true });

		expect(empty.phase).toBe('empty');
		const view = mapSessions({
			active_adapter_identity: 'adapter-1',
			checkpoints: [{ id: 'cp-1', label: 'after turn 3', pinned: true }, { id: 'cp-2' }],
			fork: { pending: 0 },
			ok: true,
			restore: { ok: true }
		});

		expect(view.phase).toBe('ready');
		expect(view.adapter).toBe('adapter-1');
		expect(view.items.length).toBe(2);
		expect(view.items[0].id).toBe('cp-1');
		expect(view.items[0].label).toBe('after turn 3');
		expect(view.items[0].pinned).toBe(true);
		expect(view.items[1].label).toBe('cp-2');
		expect(view.restore).toEqual({ ok: true });
	});

	it('KV panel maps the CPU sample and reports an unavailable temperature', () => {
		const view = mapKvStatus({
			cpu: {
				clock_valid: true,
				current_mhz: 3200,
				max_mhz: 4400,
				temperature_celsius: 0,
				temperature_valid: false,
				utilization_ratio: 0.5
			}
		});
		const byLabel = Object.fromEntries(view.rows.map((row) => [row.label, row.value]));

		expect(byLabel['CPU temperature']).toBe('unavailable');
		expect(byLabel['CPU utilization']).toBe('0.5');
		expect(byLabel['CPU clock']).toBe('3200/4400 MHz');
		const hot = mapKvStatus({ cpu: { temperature_celsius: 61.5, temperature_valid: true } });

		expect(hot.rows.find((row) => row.label === 'CPU temperature').value).toBe('61.5 C');
	});

	it('activity panel maps receipts with their ok flag', () => {
		const empty = mapActivity({ count: 0, ok: true, receipts: [] });

		expect(empty.phase).toBe('empty');
		const view = mapActivity({
			count: 2,
			ok: true,
			receipts: [
				{ kind: 'tool_call', ok: true },
				{ kind: 'tool_result', ok: false }
			]
		});

		expect(view.phase).toBe('ready');
		expect(view.count).toBe(2);
		expect(view.items.length).toBe(2);
		expect(view.items[0].label).toBe('tool_call');
		expect(view.items[0].ok).toBe(true);
		expect(view.items[1].ok).toBe(false);
	});

	it('fetchPanel normalizes success and failure through the API layer', async () => {
		const seen = [];

		vi.stubGlobal('fetch', async (url) => {
			seen.push(url);

			return { json: async () => ({ ok: true }), ok: true, status: 200 };
		});
		const good = await fetchPanel(RUNTIME_ROUTES.status);

		expect(good.error).toBe(null);
		expect(good.data).toEqual({ ok: true });
		expect(seen).toEqual(['/v1/runtime?op=status']);

		vi.stubGlobal('fetch', async () => ({ json: async () => ({}), ok: false, status: 503 }));
		const failed = await fetchPanel(RUNTIME_ROUTES.receipts);

		expect(failed.error).toMatch(/HTTP 503/);
		expect(failed.data).toBe(null);

		vi.stubGlobal('fetch', async () => {
			throw new Error('offline');
		});
		const thrown = await fetchPanel(RUNTIME_ROUTES.checkpoints);

		expect(thrown.error).toMatch(/offline/);
		expect(thrown.data).toBe(null);
		vi.unstubAllGlobals();
	});
});

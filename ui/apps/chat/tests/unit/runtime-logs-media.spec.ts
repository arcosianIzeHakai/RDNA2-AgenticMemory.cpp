import { describe, expect, it } from 'vitest';
import { RUNTIME_LOG_FEATURES, RUNTIME_LOG_LEVELS } from '#lib/constants/runtime-logs.constants.ts';

describe('runtime logs media wiring', () => {
	it('exposes media in top-level feature filters', () => {
		expect(RUNTIME_LOG_FEATURES).toContain('media');
	});

	it('exposes all five log severity levels from trace to error', () => {
		expect(RUNTIME_LOG_LEVELS).toEqual(['trace', 'debug', 'info', 'warn', 'error']);
	});
});

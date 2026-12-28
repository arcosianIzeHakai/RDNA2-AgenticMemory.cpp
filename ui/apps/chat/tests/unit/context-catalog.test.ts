// Guards the Setup & rules accounting: the cache-hit rate only speaks when both fresh and
// cached tokens were counted, and the tool catalog is the breakdown's tool groups alone.

import {
	cacheHitPercent,
	toolCatalogParts,
	toolCatalogTotal
} from '#lib/components/app/chat/ChatForm/ChatFormContextGauge/context-gauge.ts';
import { describe, expect, it } from 'vitest';

describe('cache hit percent', () => {
	it('is null until a turn counted tokens on either side', () => {
		expect(cacheHitPercent(0, 0)).toBeNull();
	});

	it('shares the prefill between cached and fresh tokens', () => {
		expect(cacheHitPercent(50, 50)).toBe(50);
		expect(cacheHitPercent(0, 10)).toBe(0);
		expect(cacheHitPercent(10, 0)).toBe(100);
	});
});

describe('tool catalog parts', () => {
	const parts = [
		{ estimated: false, key: 'messages', label: 'Messages', percent: 40, tokens: 400 },
		{ estimated: false, key: 'system-prompt', label: 'System prompt', percent: 5, tokens: 50 },
		{ estimated: false, key: 'server:Memory & archive', label: 'Tools · Memory', percent: 10, tokens: 100 },
		{ estimated: true, key: 'browser', label: 'Tools · Browser', percent: 2, tokens: 20 },
		{ estimated: false, key: 'free', label: 'Free', percent: 43, tokens: 430 }
	];

	it('keeps only the tool groups, in breakdown order', () => {
		expect(toolCatalogParts(parts).map((part) => part.key)).toEqual([
			'server:Memory & archive',
			'browser'
		]);
	});

	it('totals the catalog from the same parts', () => {
		expect(toolCatalogTotal(parts)).toBe(120);
	});
});

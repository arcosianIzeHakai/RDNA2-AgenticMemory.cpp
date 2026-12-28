import { HUGGING_FACE_LOGO_URL } from '../../src/lib/constants/huggingface-account.constants';
import { MODELS_DISCOVER_CATALOG_URL } from '../../src/lib/constants/models-discover.constants';
import { SETTING_CONFIG_DEFAULT } from '../../src/lib/constants/settings.constants';
import { SETTINGS_KEYS } from '../../src/lib/constants/settings-keys.constants';
import { MCP_SERVER_URL_PLACEHOLDER } from '../../src/lib/extensions/mcp/constants/mcp-form.constants';
import { RECOMMENDED_MCP_SERVERS } from '../../src/lib/extensions/mcp/constants/recommended-mcp-servers.constants';
import { HEIC_TO_LOCAL_ASSET_PATH } from '../../src/lib/utils/heic-to-jpeg';
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it, vi } from 'vitest';

describe('offline defaults and bundled assets', () => {
	it('bundles heic-to locally with no CDN URL', () => {
		expect(HEIC_TO_LOCAL_ASSET_PATH).toBe('/vendor/heic-to/heic-to.js');
		expect(HEIC_TO_LOCAL_ASSET_PATH).not.toMatch(/^https?:\/\//i);
		const bundled = resolve(process.cwd(), 'static/vendor/heic-to/heic-to.js');

		expect(existsSync(bundled)).toBe(true);
		const src = readFileSync(
			resolve(process.cwd(), 'src/lib/utils/heic-to-jpeg.ts'),
			'utf8'
		);

		expect(src).not.toMatch(/cdn\.jsdelivr\.net/i);
		expect(src).not.toMatch(/https?:\/\//i);
	});

	it('clears dormant remote references from the offline UI constants', () => {
		expect(RECOMMENDED_MCP_SERVERS).toEqual([]);
		expect(HUGGING_FACE_LOGO_URL).toBe('/pwa-512x512.png');
		expect(HUGGING_FACE_LOGO_URL).not.toMatch(/^https?:\/\//i);
		expect(MODELS_DISCOVER_CATALOG_URL).toBe('');
		expect(MCP_SERVER_URL_PLACEHOLDER).toMatch(/^http:\/\/127\.0\.0\.1:/);
	});

	it('keeps Hugging Face service calls dormant while Hub API is off', async () => {
		const fetchSpy = vi.spyOn(globalThis, 'fetch');
		const { HuggingFaceService } = await import('../../src/lib/services/huggingface.service');

		expect(HuggingFaceService.isEnabled()).toBe(false);
		expect(await HuggingFaceService.getCatalog()).toEqual([]);
		expect(await HuggingFaceService.searchByQuery('qwen')).toEqual([]);
		expect(await HuggingFaceService.getDetails('org/model')).toBeNull();
		expect(await HuggingFaceService.getReadme('org/model')).toBeNull();
		expect(fetchSpy).not.toHaveBeenCalled();
		fetchSpy.mockRestore();
	});

	it('keeps Models Manager and Hugging Face Hub API disabled by default', () => {
		expect(SETTING_CONFIG_DEFAULT[SETTINGS_KEYS.SHOW_MODELS_MANAGER]).toBe(false);
		expect(SETTING_CONFIG_DEFAULT[SETTINGS_KEYS.USE_HUGGING_FACE_HUB]).toBe(false);
	});

	it('makes no network request in modelsDiscoverStore.fetch() while Hub API is off', async () => {
		const fetchSpy = vi.spyOn(globalThis, 'fetch');
		const { modelsDiscoverStore } = await import(
			'../../src/lib/stores/models-discover/index.svelte'
		);

		await modelsDiscoverStore.fetch();
		expect(fetchSpy).not.toHaveBeenCalled();
		fetchSpy.mockRestore();
	});
});

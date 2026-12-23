/**
 * Turning parsed servers into an import plan: duplicates are refused, remote
 * servers go to the app's list, local ones to llama-server's MCP host when it
 * offers one, and everything else stays copyable JSON.
 */

import {
	canonicalServerUrl,
	normalizeMcpConfig,
	planMcpImport,
	toNativeServerRequest,
	toSettingsEntry,
	validateMcpServer
} from '#lib/extensions/mcp/import/index.ts';
import type { MCPServerSettingsEntry } from '#lib/types/index.ts';
import { describe, expect, it } from 'vitest';

function parsed(entries: Record<string, unknown>) {
	return normalizeMcpConfig({ mcpServers: entries }).servers;
}

function existing(overrides: Partial<MCPServerSettingsEntry>): MCPServerSettingsEntry {
	return { enabled: true, id: 'id', name: 'name', url: '', ...overrides };
}

describe('canonicalServerUrl', () => {
	it('ignores case in the host and a trailing slash', () => {
		expect(canonicalServerUrl('https://MCP.Example.com/sse/')).toBe(
			canonicalServerUrl('https://mcp.example.com/sse')
		);
	});

	it('keeps a query and different paths apart', () => {
		expect(canonicalServerUrl('https://a.test/mcp?v=1')).not.toBe(
			canonicalServerUrl('https://a.test/mcp?v=2')
		);
		expect(canonicalServerUrl('https://a.test/a')).not.toBe(canonicalServerUrl('https://a.test/b'));
	});
});

describe('validateMcpServer', () => {
	it('accepts a command or url server', () => {
		expect(validateMcpServer(parsed({ a: { command: 'a' } })[0]!)).toBe('');
		expect(validateMcpServer(parsed({ b: { url: 'https://b.test/mcp' } })[0]!)).toBe('');
	});

	it('rejects one with neither', () => {
		const server = { ...parsed({ a: { command: 'a' } })[0]!, command: '', url: '' };

		expect(validateMcpServer(server)).toMatch(/no command or url/);
	});
});

describe('planMcpImport', () => {
	it('splits remote from local and keeps local servers when the runtime hosts them', () => {
		const servers = parsed({
			local: { command: 'local' },
			remote: { url: 'https://remote.test/mcp' }
		});
		const plan = planMcpImport(servers, [], { nativeHostAvailable: true });

		expect(plan.remote.map((s) => s.name)).toEqual(['remote']);
		expect(plan.native.map((s) => s.name)).toEqual(['local']);
		expect(plan.runtimeOnly).toEqual([]);
		expect(plan.skipped).toEqual([]);
	});

	it('leaves local servers as runtime-only JSON when there is no native host', () => {
		const plan = planMcpImport(parsed({ local: { command: 'local' } }), [], {
			nativeHostAvailable: false
		});

		expect(plan.native).toEqual([]);
		expect(plan.runtimeOnly.map((s) => s.name)).toEqual(['local']);
	});

	it('refuses a name that is already configured', () => {
		const plan = planMcpImport(
			parsed({ taken: { url: 'https://new.test/mcp' } }),
			[existing({ displayName: 'Taken', url: 'https://old.test/mcp' })],
			{ nativeHostAvailable: true }
		);

		expect(plan.remote).toEqual([]);
		expect(plan.skipped[0]?.reason).toMatch(/name is already configured/);
	});

	it('refuses an endpoint that is already configured', () => {
		const plan = planMcpImport(
			parsed({ other: { url: 'https://same.test/mcp/' } }),
			[existing({ name: 'existing', url: 'https://same.test/mcp' })],
			{ nativeHostAvailable: true }
		);

		expect(plan.remote).toEqual([]);
		expect(plan.skipped[0]?.reason).toMatch(/endpoint is already configured/);
	});

	it('refuses a duplicate within the selection: the first wins', () => {
		const servers = parsed({ a: { url: 'https://same.test/mcp' } });
		const plan = planMcpImport([servers[0]!, { ...servers[0]!, name: 'A' }], [], {
			nativeHostAvailable: true
		});

		expect(plan.remote).toHaveLength(1);
		expect(plan.skipped[0]?.name).toBe('A');
	});
});

describe('toSettingsEntry', () => {
	it('carries the name, url and headers, enabled only when asked', () => {
		const server = parsed({
			remote: { headers: { Authorization: 'Bearer t' }, url: 'https://remote.test/mcp' }
		})[0]!;

		expect(toSettingsEntry(server, true)).toEqual({
			displayName: 'remote',
			enabled: true,
			headers: '{"Authorization":"Bearer t"}',
			name: 'remote',
			url: 'https://remote.test/mcp',
			useProxy: false
		});
		expect(toSettingsEntry(server, false).enabled).toBe(false);
		expect(toSettingsEntry(parsed({ local: { command: 'x' } })[0]!, true).headers).toBeUndefined();
	});
});

describe('toNativeServerRequest', () => {
	it('names the server, its command and its args', () => {
		const server = parsed({ local: { args: ['-y', 'pkg'], command: 'npx' } })[0]!;

		expect(toNativeServerRequest(server)).toEqual({
			action: 'native_add_server',
			args: ['-y', 'pkg'],
			command: 'npx',
			server: 'local'
		});
	});
});

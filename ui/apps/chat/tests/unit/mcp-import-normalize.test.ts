/**
 * The MCP import normalizer: every agent writes its server list in a
 * different shape, and all of them have to come out as the runtime's
 * Cursor-compatible `mcpServers` JSON (`server-mcp.h`).
 */

import {
	McpImportError,
	normalizeMcpConfig,
	readMcpConfigText,
	serializeRuntimeMcpConfig,
	toRuntimeMcpServers
} from '#lib/extensions/mcp/import/index.ts';
import { describe, expect, it } from 'vitest';

describe('normalizeMcpConfig', () => {
	it('reads Cursor / Claude Desktop / workspace .mcp.json (mcpServers)', () => {
		const result = normalizeMcpConfig({
			mcpServers: {
				filesystem: {
					args: ['-y', 'server-filesystem'],
					command: 'npx',
					cwd: 'C:/work',
					env: { LOG: '1' }
				},
				remote: { headers: { Authorization: 'Bearer t' }, url: 'https://mcp.example.com/sse' }
			}
		});

		expect(result.shapes).toEqual(['cursor']);
		expect(result.warnings).toEqual([]);
		expect(result.servers).toHaveLength(2);

		const [filesystem, remote] = result.servers;

		expect(filesystem).toMatchObject({
			args: ['-y', 'server-filesystem'],
			command: 'npx',
			cwd: 'C:/work',
			env: { LOG: '1' },
			name: 'filesystem',
			transport: 'stdio',
			url: ''
		});
		expect(remote).toMatchObject({
			headers: { Authorization: 'Bearer t' },
			name: 'remote',
			transport: 'sse',
			url: 'https://mcp.example.com/sse'
		});
	});

	it('reads VS Code (servers) with its type field', () => {
		const result = normalizeMcpConfig({
			servers: {
				http: { type: 'http', url: 'https://example.com/mcp' },
				local: { args: ['server.js'], command: 'node', type: 'stdio' }
			}
		});

		expect(result.shapes).toEqual(['vscode']);
		expect(Object.fromEntries(result.servers.map((s) => [s.name, s.transport]))).toEqual({
			http: 'http',
			local: 'stdio'
		});
	});

	it('reads opencode (mcp.servers): command array, environment, enabled', () => {
		const result = normalizeMcpConfig({
			mcp: {
				servers: {
					local: {
						command: ['npx', '-y', 'pkg'],
						enabled: true,
						environment: { KEY: 'value' },
						type: 'local'
					},
					remote: { enabled: false, type: 'remote', url: 'https://remote.example.com/mcp' }
				}
			}
		});

		expect(result.shapes).toEqual(['opencode']);
		const local = result.servers.find((s) => s.name === 'local');

		expect(local).toMatchObject({
			args: ['-y', 'pkg'],
			command: 'npx',
			env: { KEY: 'value' },
			sourceEnabled: true
		});
		expect(result.servers.find((s) => s.name === 'remote')).toMatchObject({
			sourceEnabled: false,
			url: 'https://remote.example.com/mcp'
		});
	});

	it('reads Codex / older opencode (mcp as the server map)', () => {
		const result = normalizeMcpConfig({
			mcp: { codex: { args: ['server.py'], command: 'python' } },
			model: 'a-model'
		});

		expect(result.shapes).toEqual(['mcp-map']);
		expect(result.servers).toHaveLength(1);
		expect(result.servers[0]).toMatchObject({ command: 'python', name: 'codex' });
	});

	it('reads a snake_case mcp_servers map', () => {
		const result = normalizeMcpConfig({ mcp_servers: { one: { command: 'one' } } });

		expect(result.shapes).toEqual(['snake']);
		expect(result.servers[0]?.name).toBe('one');
	});

	it('reads a bare map of entries (flat)', () => {
		const result = normalizeMcpConfig({
			first: { command: 'first' },
			second: { url: 'https://second.example.com/mcp' }
		});

		expect(result.shapes).toEqual(['flat']);
		expect(result.servers.map((s) => s.name)).toEqual(['first', 'second']);
	});

	it('reads an array of named entries', () => {
		const result = normalizeMcpConfig({
			mcpServers: [
				{ command: 'a', name: 'a' },
				{ id: 'b', url: 'https://b.example.com/mcp' },
				{ command: 'no-name' }
			]
		});

		expect(result.servers.map((s) => s.name)).toEqual(['a', 'b']);
		expect(result.warnings.join('\n')).toContain('has no name');
	});

	it('keeps a single-string args as one argument and stringifies scalars', () => {
		const result = normalizeMcpConfig({
			mcpServers: {
				a: { args: '--one --two', command: 'a', env: { NONE: null, ON: true, PORT: 8080 } }
			}
		});

		expect(result.servers[0]?.args).toEqual(['--one --two']);
		expect(result.servers[0]?.env).toEqual({ ON: 'true', PORT: '8080' });
	});

	it('reads headers written as a list of pairs', () => {
		const result = normalizeMcpConfig({
			mcpServers: {
				a: { headers: [{ name: 'X-Key', value: 'v' }], url: 'https://a.example.com/mcp' }
			}
		});

		expect(result.servers[0]?.headers).toEqual({ 'X-Key': 'v' });
	});

	it('refuses a duplicate server name instead of merging it', () => {
		const result = normalizeMcpConfig({
			mcpServers: {
				dup: { command: 'first' }
			},
			servers: {
				DUP: { command: 'second' }
			}
		});

		expect(result.servers).toHaveLength(1);
		expect(result.servers[0]?.command).toBe('first');
		expect(result.warnings.join('\n')).toContain('appears more than once');
	});

	it('skips an entry with no command and no url, and one that is not an object', () => {
		const result = normalizeMcpConfig({
			mcpServers: { empty: {}, good: { command: 'good' }, text: 'nope' }
		});

		expect(result.servers.map((s) => s.name)).toEqual(['good']);
		expect(result.warnings.join('\n')).toContain('no command or url');
		expect(result.warnings.join('\n')).toContain('not an object');
	});

	it('records the source path on every server', () => {
		const result = normalizeMcpConfig(
			{ mcpServers: { a: { command: 'a' } } },
			{ sourcePath: 'C:/home/.mcp.json' }
		);

		expect(result.servers[0]?.sourcePath).toBe('C:/home/.mcp.json');
	});

	it('throws a typed error when there is no server map at all', () => {
		expect(() => normalizeMcpConfig({ theme: 'dark' })).toThrow(McpImportError);
		expect(() => normalizeMcpConfig([])).toThrow(McpImportError);
	});
});

describe('readMcpConfigText', () => {
	it('reports malformed JSON with the parser detail', () => {
		expect(() => readMcpConfigText('{ "mcpServers": ')).toThrow(/malformed/i);
	});

	it('reports empty text', () => {
		expect(() => readMcpConfigText('   ')).toThrow(/empty/i);
	});

	it('parses and normalizes in one step', () => {
		const result = readMcpConfigText('{"mcpServers":{"a":{"command":"a"}}}');

		expect(result.servers[0]?.name).toBe('a');
	});
});

describe('toRuntimeMcpServers', () => {
	it('writes the runtime shape: command + args + env, or url + headers', () => {
		const { servers } = normalizeMcpConfig({
			mcpServers: {
				local: { args: ['-y', 'pkg'], command: 'npx', env: { K: 'v' } },
				remote: { headers: { Authorization: 'Bearer t' }, url: 'https://example.com/mcp' }
			}
		});

		expect(toRuntimeMcpServers(servers)).toEqual({
			local: { args: ['-y', 'pkg'], command: 'npx', env: { K: 'v' } },
			remote: { headers: { Authorization: 'Bearer t' }, url: 'https://example.com/mcp' }
		});
	});

	it('serializes a document the runtime can read back', () => {
		const { servers } = normalizeMcpConfig({
			servers: { one: { type: 'http', url: 'https://one.example.com/mcp' } }
		});
		const document = JSON.parse(serializeRuntimeMcpConfig(servers)) as {
			mcpServers: Record<string, unknown>;
		};

		expect(Object.keys(document.mcpServers)).toEqual(['one']);
		// What the runtime's own parser understands.
		expect(normalizeMcpConfig(document).servers[0]?.url).toBe('https://one.example.com/mcp');
	});
});

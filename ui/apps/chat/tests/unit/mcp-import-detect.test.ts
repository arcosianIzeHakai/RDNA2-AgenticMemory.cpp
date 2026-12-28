/**
 * Detection over real fixture directories: the known agent config locations
 * are scanned under a root the user picked, by the same file-system interface
 * the browser adapter implements.
 */

import { nodeDetectionFileSystem } from '../helpers/detection-fs';
import { createFileListFileSystem, detectAgentConfigs } from '#lib/extensions/mcp/import/index.ts';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, describe, expect, it } from 'vitest';

const FIXTURES = fileURLToPath(new URL('./fixtures/mcp-detect', import.meta.url));
const fs = nodeDetectionFileSystem(FIXTURES);
const created: string[] = [];

afterAll(() => {
	for (const path of created) rmSync(path, { force: true, recursive: true });
});

function temporaryRoot(): string {
	const path = mkdtempSync(join(tmpdir(), 'mcp-detect-'));

	created.push(path);

	return path;
}

describe('detectAgentConfigs', () => {
	it('finds the Claude Desktop, opencode, Codex and workspace configs', async () => {
		const result = await detectAgentConfigs(fs, [
			{ label: 'home', path: 'home', scopes: ['user'] },
			{ label: 'workspace', path: 'workspace', scopes: ['workspace'] }
		]);
		const bySource = Object.fromEntries(
			result.configs.map((config) => [config.sourceId, config.servers.map((s) => s.name)])
		);

		expect(bySource['claude-desktop']).toEqual(['filesystem', 'remote-sse']);
		expect(bySource['opencode-config']).toEqual(['local-tool', 'remote-tool']);
		expect(bySource['codex-config']).toEqual(['codex-server']);
		expect(bySource['workspace-mcp']).toEqual(['workspace-server']);
		expect(result.problems).toEqual([]);
	});

	it('keeps the source path on every server and on every config', async () => {
		const result = await detectAgentConfigs(fs, [
			{ label: 'home', path: 'home', scopes: ['user'] }
		]);
		const claude = result.configs.find((config) => config.sourceId === 'claude-desktop');

		expect(claude?.path).toBe('home/AppData/Roaming/Claude/claude_desktop_config.json');
		expect(claude?.servers.every((server) => server.sourcePath === claude.path)).toBe(true);
	});

	it('finds skill folders under the user and workspace skill roots', async () => {
		const result = await detectAgentConfigs(fs, [
			{ label: 'home', path: 'home', scopes: ['user'] },
			{ label: 'workspace', path: 'workspace', scopes: ['workspace'] }
		]);

		expect(result.skills.map((skill) => skill.name).sort()).toEqual(['notes', 'pdf', 'reviewer']);
		const pdf = result.skills.find((skill) => skill.name === 'pdf');

		expect(pdf).toMatchObject({ sourceId: 'claude-skills', summary: 'Read and fill PDF forms.' });
		expect(pdf?.skillMdPath.endsWith('SKILL.md')).toBe(true);
	});

	it('reports a malformed config and still reads the others', async () => {
		const result = await detectAgentConfigs(fs, [
			{ label: 'broken', path: 'broken-home', scopes: ['user'] }
		]);

		expect(result.configs).toEqual([]);
		expect(result.problems).toHaveLength(1);
		expect(result.problems[0]?.path).toContain('claude_desktop_config.json');
		expect(result.problems[0]?.message).toMatch(/malformed JSON/);
	});

	it('does not report a Codex config without an mcp section', async () => {
		const result = await detectAgentConfigs(fs, [
			{ label: 'no-mcp', path: 'no-mcp-home', scopes: ['user'] }
		]);

		expect(result.configs).toEqual([]);
		expect(result.problems).toEqual([]);
	});

	it('finds nothing, without throwing, for a missing root', async () => {
		const result = await detectAgentConfigs(fs, [
			{ label: 'gone', path: 'does-not-exist', scopes: ['user', 'workspace', 'package'] }
		]);

		expect(result.configs).toEqual([]);
		expect(result.skills).toEqual([]);
		expect(result.problems).toEqual([]);
		expect(result.scanned).toHaveLength(1);
	});

	it('only scans the scopes a root asks for', async () => {
		const result = await detectAgentConfigs(fs, [
			{ label: 'home', path: 'home', scopes: ['workspace'] }
		]);

		// The user configs under home are out of scope; no .mcp.json lives there.
		expect(result.configs).toEqual([]);
		expect(result.skills).toEqual([]);
	});

	it('dedupes a path reachable through two roots', async () => {
		const result = await detectAgentConfigs(fs, [
			{ label: 'home', path: 'home', scopes: ['user'] },
			{ label: 'home again', path: 'home', scopes: ['user'] }
		]);

		expect(result.scanned).toHaveLength(1);
		expect(result.configs.filter((config) => config.sourceId === 'claude-desktop')).toHaveLength(1);
	});

	it('reads a real Windows-style directory tree', async () => {
		const root = temporaryRoot();

		mkdirSync(join(root, 'AppData', 'Roaming', 'Claude'), { recursive: true });
		writeFileSync(
			join(root, 'AppData', 'Roaming', 'Claude', 'claude_desktop_config.json'),
			JSON.stringify({ mcpServers: { live: { command: 'live-server' } } })
		);

		const result = await detectAgentConfigs(nodeDetectionFileSystem(root), [
			{ label: 'picked', path: '', scopes: ['user'] }
		]);

		expect(result.configs[0]?.servers[0]?.name).toBe('live');
		expect(result.configs[0]?.path.split('/').join(sep)).toContain('Claude');
	});
});

/** A File-shaped object: the adapter reads name, webkitRelativePath, slice and text. */
function fakeFile(relativePath: string, text: string): File {
	const name = relativePath.split('/').pop() ?? relativePath;

	return {
		name,
		slice: (start?: number, end?: number) => ({
			text: async () => text.slice(start ?? 0, end)
		}),
		text: async () => text,
		webkitRelativePath: relativePath
	} as unknown as File;
}

describe('createFileListFileSystem', () => {
	it('projects the picked folder onto the detection paths', async () => {
		const { fs: pickedFs, rootName } = createFileListFileSystem([
			fakeFile('home/.codex/config.json', '{"mcp": {}}'),
			fakeFile('home/.codex/skills/reviewer/SKILL.md', '---\nname: reviewer\n---\nReview.')
		]);

		expect(rootName).toBe('home');
		expect(await pickedFs.kind('')).toBe('dir');
		expect(await pickedFs.kind('.codex')).toBe('dir');
		expect(await pickedFs.kind('.codex/config.json')).toBe('file');
		expect(await pickedFs.kind('nope')).toBe('missing');
		expect((await pickedFs.list('.codex')).map((entry) => entry.name)).toEqual([
			'config.json',
			'skills'
		]);
		expect((await pickedFs.list('.codex')).map((entry) => entry.kind)).toEqual(['file', 'dir']);
		expect(await pickedFs.readText('.codex/config.json')).toBe('{"mcp": {}}');
	});

	it('matches Windows paths case-insensitively and bounds reads', async () => {
		const { fs: pickedFs } = createFileListFileSystem([
			fakeFile('home/.Codex/Config.json', 'abcdef')
		]);

		expect(await pickedFs.kind('.codex/config.json')).toBe('file');
		expect(await pickedFs.readText('.CODEX/CONFIG.JSON', 3)).toBe('abc');
	});

	it('scans a folder picked by the input like the directory handle adapter', async () => {
		const { fs: pickedFs } = createFileListFileSystem([
			fakeFile(
				'home/AppData/Roaming/Claude/claude_desktop_config.json',
				JSON.stringify({ mcpServers: { filesystem: { command: 'npx' } } })
			),
			fakeFile('home/.claude/skills/pdf/SKILL.md', '---\nname: pdf\ndescription: Read PDFs.\n---\n')
		]);		const result = await detectAgentConfigs(pickedFs, [
			{ label: 'home', path: '', scopes: ['user'] }
		]);

		expect(result.configs.map((config) => config.sourceId)).toEqual(['claude-desktop']);
		expect(result.skills.map((skill) => skill.name)).toEqual(['pdf']);
		expect(result.problems).toEqual([]);
	});
});

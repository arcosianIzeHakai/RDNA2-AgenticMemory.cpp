// The tools store and the tool policy know tools only through the `tools`
// extension point: an extension's tools are listed, keyed, switched and
// labelled like Llama Chat's own, which come through the same point, and are
// gone once the extension is off.

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('#lib/services/database.service.ts', () => ({
	DatabaseService: {}
}));

import { activateBuiltInTools } from '../helpers/built-in-tools';
import { TOOL_SERVER_LABELS } from '#lib/constants/index.ts';
import { BuiltInTool, ToolSource } from '#lib/enums/index.ts';
import { customToolProvider } from '#lib/extensions/built-in-tools/custom.ts';
import { llamaServerToolProvider } from '#lib/extensions/built-in-tools/llama-server.ts';
import { ToolsService } from '#lib/services/tools.service.ts';
import type { Extension, ToolProvider } from '#lib/extensions/index.ts';
import { extensions } from '#lib/extensions/index.ts';
import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import type { OpenAIToolDefinition, ToolEntry, ToolGroup } from '#lib/types/index.ts';
import { getToolDisplay } from '#lib/utils/index.ts';

const SERVER_ID = 'srv-1';
const ICON_URL = 'https://example.com/favicon.ico';

function definition(name: string, description?: string): OpenAIToolDefinition {
	return {
		function: { name, parameters: {}, ...(description ? { description } : {}) },
		type: 'function'
	};
}

function makeProvider(overrides: Partial<ToolProvider> = {}): ToolProvider {
	return {
		entries: () => [
			{ definition: definition('search'), groupId: SERVER_ID, groupLabel: 'Docs' },
			{ definition: definition('fetch'), groupId: SERVER_ID, groupLabel: 'Docs' }
		],
		execute: async () => ({ content: '', isError: false }),
		groupIcon: (groupId) => (groupId === SERVER_ID ? ICON_URL : null),
		isConfigured: () => true,
		source: ToolSource.MCP,
		toolIcon: (toolName) => (toolName === 'search' ? ICON_URL : null),
		...overrides
	};
}

// the registry has no way to forget an extension, so every test registers its own
let nextExtensionId = 0;

const activeIds: string[] = [];

async function activate(extension: Extension): Promise<string> {
	const id = `tools-test-${nextExtensionId++}`;

	extensions.register({
		id,
		load: async () => ({ default: extension })
	});
	await extensions.activate(id);
	activeIds.push(id);

	return id;
}

function activateProvider(provider: ToolProvider = makeProvider()): Promise<string> {
	return activate({ activate: (ctx) => ctx.contribute('tools', provider) });
}

function entry(name: string): ToolEntry {
	return toolsStore.allTools.find((t) => t.definition.function.name === name)!;
}

function group(serverId: string): ToolGroup {
	return toolsStore.toolGroups.find((g) => g.serverId === serverId)!;
}

beforeEach(async () => {
	// as against a llama-server started with --agent
	agentMode.serverHasTools = true;
	vi.restoreAllMocks();
	await activateBuiltInTools();
	(toolsStore as unknown as { _serverTools: OpenAIToolDefinition[] })._serverTools = [
		definition(BuiltInTool.SERVER_READ_FILE)
	];
	vi.spyOn(customToolProvider, 'entries').mockReturnValue([{ definition: definition('my_tool') }]);
});

afterEach(async () => {
	for (const id of activeIds.splice(0)) extensions.deactivate(id);

	(toolsStore as unknown as { _serverTools: OpenAIToolDefinition[] })._serverTools = [];

	for (const key of [...toolsStore.disabledTools]) toolsStore.setToolEnabled(key, true);
});

describe('tools from an extension', () => {
	// these strings are stored in localStorage and on conversation rows
	it('keeps the stored key formats', async () => {
		await activateProvider();

		const keys = toolsStore.allTools.map((t) => t.key);

		expect(keys).toContain('server:read_file');
		expect(keys).toContain('browser:get_datetime');
		expect(keys).toContain('mcp-srv-1:search');
		expect(keys).toContain('mcp-srv-1:fetch');
		expect(keys).toContain('custom:my_tool');
		expect(group(SERVER_ID).key).toBe('mcp:srv-1');
		expect(toolsStore.getGroupKey(ToolSource.MCP, SERVER_ID)).toBe('mcp:srv-1');
		expect(toolsStore.getToolKey(ToolSource.MCP, 'search', SERVER_ID)).toBe('mcp-srv-1:search');
		expect(toolsStore.getPermissionKey('search')).toBe('mcp-srv-1:search');
	});

	it('lists them with their group id and label', async () => {
		await activateProvider();

		expect(entry('search')).toMatchObject({
			serverId: SERVER_ID,
			serverName: 'Docs',
			source: ToolSource.MCP
		});
		expect(group(SERVER_ID)).toMatchObject({ label: 'Docs', source: ToolSource.MCP });
		expect(group(SERVER_ID).tools.map((t) => t.definition.function.name)).toEqual([
			'search',
			'fetch'
		]);
		expect(toolsStore.getToolSource('search')).toBe(ToolSource.MCP);
		expect(toolsStore.getToolServerLabel('search')).toBe('Docs');
	});

	it("sends them to the model after Llama Chat's own tools", async () => {
		await activateProvider();

		const names = toolsStore
			.getEnabledToolsForLLM(new Set(), new Set())
			.map((def) => def.function.name);

		expect(names[0]).toBe('read_file');
		expect(names.slice(-3)).toEqual(['my_tool', 'search', 'fetch']);
		expect(names.indexOf('get_datetime')).toBeLessThan(names.indexOf('search'));
	});

	it('switches a tool, its group or its category off', async () => {
		await activateProvider();

		const offered = (disabledTools: string[], disabledCategories: ToolSource[] = []) =>
			toolsStore
				.getEnabledToolsForLLM(new Set(disabledTools), new Set(disabledCategories))
				.map((def) => def.function.name);

		expect(offered(['mcp-srv-1:search'])).not.toContain('search');
		expect(offered(['mcp-srv-1:search'])).toContain('fetch');
		expect(offered(['mcp:srv-1'])).not.toContain('search');
		expect(offered(['mcp:srv-1'])).not.toContain('fetch');
		expect(offered([], [ToolSource.MCP])).not.toContain('fetch');
		expect(offered([], [ToolSource.MCP])).toContain('my_tool');
	});

	it('asks the provider for the icon of a group and of a tool call', async () => {
		await activateProvider();

		expect(toolsStore.getGroupIcon(group(SERVER_ID))).toBe(ICON_URL);
		expect(toolsStore.getGroupIcon(toolsStore.toolGroups[0])).toBeNull();
		expect(toolsStore.getToolIcon('search')).toBe(ICON_URL);
		expect(toolsStore.getToolIcon('fetch')).toBeNull();
		expect(toolsStore.getToolIcon(undefined)).toBeNull();
		expect(toolsStore.getGroupIdentity(group(SERVER_ID))).toBeNull();
	});

	it('toggles a group through the tool policy by its group key', async () => {
		await activateProvider();

		const preferences = conversationsStore.preferences;

		expect(preferences.isGroupChecked(group(SERVER_ID))).toBe(true);
		expect(preferences.isServerToolsEnabled(SERVER_ID)).toBe(true);
		expect(preferences.isToolParentDisabled(entry('search'))).toBe(false);

		await preferences.toggleGroup(group(SERVER_ID));

		expect([...toolsStore.disabledTools]).toEqual(['mcp:srv-1']);
		expect(preferences.isGroupChecked(group(SERVER_ID))).toBe(false);
		expect(preferences.isServerToolsEnabled(SERVER_ID)).toBe(false);
		expect(preferences.isToolParentDisabled(entry('search'))).toBe(true);
		expect(preferences.isToolActive(entry('search'))).toBe(false);
		// the tool's own key is untouched
		expect(preferences.isToolEnabled(entry('search').key)).toBe(true);

		await preferences.toggleServerTools(SERVER_ID);

		expect([...toolsStore.disabledTools]).toEqual([]);
		expect(preferences.isToolActive(entry('search'))).toBe(true);
	});

	it('enables several keys in one go', async () => {
		toolsStore.setToolEnabled('mcp:srv-1', false);
		toolsStore.setToolEnabled('mcp-srv-1:search', false);
		toolsStore.setToolEnabled('server:read_file', false);

		toolsStore.enableTools(['mcp:srv-1', 'mcp-srv-1:search']);

		expect([...toolsStore.disabledTools]).toEqual(['server:read_file']);
	});

	it('drops the tools once the extension is deactivated', async () => {
		const id = await activateProvider();

		expect(toolsStore.getToolSource('search')).toBe(ToolSource.MCP);

		extensions.deactivate(id);

		expect(toolsStore.providerFor(ToolSource.MCP)).toBeUndefined();
		expect(toolsStore.getToolSource('search')).toBeNull();
		expect(toolsStore.getPermissionKey('search')).toBeNull();
		expect(toolsStore.getToolServerLabel('search')).toBe('');
		expect(toolsStore.getToolIcon('search')).toBeNull();
	});
});

describe("Llama Chat's own tools alone", () => {
	it('lists only their categories', () => {
		const groups = toolsStore.toolGroups;

		expect(toolsStore.providers.map((provider) => provider.source)).toEqual([
			ToolSource.SERVER,
			ToolSource.BROWSER,
			ToolSource.CUSTOM
		]);
		expect(groups.map((g) => g.source)).toEqual([
			ToolSource.SERVER,
			ToolSource.BROWSER,
			ToolSource.CUSTOM
		]);
		expect(groups.every((g) => g.serverId === undefined)).toBe(true);
		expect(groups.map((g) => g.key)).toEqual(['server', 'browser', 'custom']);
		expect(toolsStore.getGroupIcon(groups[0])).toBeNull();
		expect(toolsStore.getGroupIdentity(groups[0])).toBeNull();
	});

	it('groups the computer-use tools under Computer use, on by default', async () => {
		(toolsStore as unknown as { _serverTools: OpenAIToolDefinition[] })._serverTools = [
			definition(BuiltInTool.SERVER_READ_FILE),
			definition('glance'),
			definition('capture_screen'),
			definition('hid_input')
		];

		const computerUse = group('computer-use');

		expect(computerUse).toMatchObject({ label: 'Computer use', source: ToolSource.SERVER });
		expect(computerUse.key).toBe('server:computer-use');
		expect(computerUse.tools.map((t) => t.definition.function.name)).toEqual([
			'glance',
			'capture_screen',
			'hid_input'
		]);
		expect(entry('glance').key).toBe('server-computer-use:glance');
		expect(toolsStore.getToolSource('glance')).toBe(ToolSource.SERVER);
		expect(toolsStore.getToolServerLabel('glance')).toBe('Computer use');

		const offered = (disabled: string[]) =>
			toolsStore
				.getEnabledToolsForLLM(new Set(disabled), new Set())
				.map((def) => def.function.name);

		expect(offered([])).toContain('glance');
		expect(offered(['server:computer-use'])).not.toContain('glance');
		expect(offered(['server:computer-use'])).toContain('read_file');

		const preferences = conversationsStore.preferences;

		expect(preferences.isGroupChecked(computerUse)).toBe(true);
		await preferences.toggleGroup(computerUse);
		expect(preferences.isGroupChecked(computerUse)).toBe(false);
		expect(preferences.isToolParentDisabled(entry('glance'))).toBe(true);
		await preferences.toggleGroup(computerUse);
		expect(preferences.isGroupChecked(computerUse)).toBe(true);
	});

	it('labels server tools and groups the extended families', () => {
		(toolsStore as unknown as { _serverTools: OpenAIToolDefinition[] })._serverTools = [
			definition(BuiltInTool.SERVER_READ_FILE, 'Read a file. Extra detail.'),
			definition('code_exec', 'Execute code in a sandbox. More detail here.'),
			definition(BuiltInTool.SERVER_EXEC_SHELL_COMMAND, 'Run a shell command. Extra.'),
			definition('pty_exec'),
			definition('core_memory_write'),
			definition('memory_archive_search'),
			definition('repo_status'),
			definition('verify_logic'),
			definition('check_hallucination'),
			definition('argus_mission_start'),
			definition('task_create'),
			definition('generate_image'),
			definition('record_audio'),
			definition('load_skill'),
			definition('some_misc_tool'),
			definition('zoom_in'),
			definition('fork_timeline'),
			definition('odd_misc_tool')
		];
		// declared /tools family labels win over name rules (zoom_in/fork_timeline
		// match no prefix) and cover families like Misc with no name rule at all
		(toolsStore as unknown as { _serverToolGroups: Record<string, string> })._serverToolGroups = {
			zoom_in: 'Memory & archive',
			fork_timeline: 'Memory & archive',
			odd_misc_tool: 'Misc',
			some_misc_tool: ''
		};

		// label overrides + first-sentence description subtext
		expect(entry('code_exec').label).toBe('Execute code (PowerShell/Python)');
		expect(entry('code_exec').description).toBe('Execute code in a sandbox.');
		expect(entry('exec_shell_command').label).toBe('Shell command');
		expect(getToolDisplay(entry('code_exec'))).toMatchObject({
			label: 'Execute code (PowerShell/Python)',
			description: 'Execute code in a sandbox.'
		});
		// no override: the friendly built-in label still shows
		expect(entry('read_file').label).toBeUndefined();
		expect(getToolDisplay(entry('read_file')).label).toBe('Read file');

		const names = (groupId: string) => group(groupId).tools.map((t) => t.definition.function.name);

		expect(names('shell-code')).toEqual(['code_exec', 'pty_exec']);
		expect(names('repo-verify')).toEqual(['repo_status', 'verify_logic', 'check_hallucination']);
		expect(names('argus')).toEqual(['argus_mission_start']);
		expect(names('tasks')).toEqual(['task_create']);
		expect(names('media')).toEqual(['generate_image', 'record_audio']);
		expect(names('skills')).toEqual(['load_skill']);
		expect(names('memory-archive')).toEqual([
			'core_memory_write',
			'memory_archive_search',
			'zoom_in',
			'fork_timeline'
		]);
		expect(group('misc')).toMatchObject({ label: 'Misc', source: ToolSource.SERVER });
		expect(names('misc')).toEqual(['odd_misc_tool']);
		expect(group('shell-code')).toMatchObject({ label: 'Shell & code', source: ToolSource.SERVER });

		// ungrouped tools stay in the Server category, keys unchanged
		expect(entry('read_file').key).toBe('server:read_file');
		expect(entry('some_misc_tool').key).toBe('server:some_misc_tool');
		expect(entry('pty_exec').key).toBe('server-shell-code:pty_exec');

		const offered = (disabled: string[]) =>
			toolsStore
				.getEnabledToolsForLLM(new Set(disabled), new Set())
				.map((def) => def.function.name);

		expect(offered(['server:shell-code'])).not.toContain('pty_exec');
		expect(offered(['server:shell-code'])).toContain('read_file');
		expect(offered([])).toContain('some_misc_tool');
		expect(offered([])).toContain('zoom_in');
		expect(offered(['server:memory-archive'])).not.toContain('zoom_in');

		(toolsStore as unknown as { _serverToolGroups: Record<string, string> })._serverToolGroups = {};
	});

	it('passes the call id to executeTool for computer-use calls only', async () => {
		const execute = vi
			.spyOn(ToolsService, 'executeTool')
			.mockResolvedValue({ content: '', isError: false });
		const context = { conversationId: 'conv-1', model: 'm' };

		await llamaServerToolProvider.execute(
			{ arguments: '{}', id: 'call-cu-1', name: 'glance' },
			context
		);
		await llamaServerToolProvider.execute(
			{ arguments: '{}', id: 'call-1', name: BuiltInTool.SERVER_READ_FILE },
			context
		);

		expect(execute).toHaveBeenCalledTimes(2);
		expect(execute.mock.calls[0][5]).toBe('call-cu-1');
		expect(execute.mock.calls[1][5]).toBeUndefined();
	});

	it("names a tool of no server by its provider's label", () => {
		expect(toolsStore.getToolServerLabel(BuiltInTool.BROWSER_GET_DATETIME)).toBe(
			TOOL_SERVER_LABELS[ToolSource.BROWSER]
		);
	});

	it('toggles a category group by its category', async () => {
		const preferences = conversationsStore.preferences;
		const [serverGroup] = toolsStore.toolGroups;

		expect(preferences.isGroupChecked(serverGroup)).toBe(true);

		await preferences.toggleGroup(serverGroup);

		expect(preferences.isGroupChecked(serverGroup)).toBe(false);
		expect(preferences.isToolParentDisabled(entry('read_file'))).toBe(true);
		expect([...toolsStore.disabledTools]).toEqual([]);

		await preferences.toggleGroup(serverGroup);

		expect(preferences.isGroupChecked(serverGroup)).toBe(true);
	});
});

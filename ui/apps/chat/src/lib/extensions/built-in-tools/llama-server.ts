/**
 * llama-server's own tools, from its `/tools` listing: the ones `--agent` turns on (files,
 * shell, the working folder), but those of a type another provider lists in their place.
 */

import { TOOL_SERVER_LABELS } from '#lib/constants/index.ts';
import { BuiltInTool, ToolSource } from '#lib/enums/index.ts';
import { parseToolArguments } from '#lib/extensions/built-in-tools/arguments.ts';
import { conversationCwd } from '#lib/extensions/built-in-tools/cwd.ts';
import type { ToolProvider, ToolProviderContext } from '#lib/extensions/points/tools.ts';
import { ToolsService } from '#lib/services/tools.service.ts';
import { backgroundTasksStore, toolsStore } from '#lib/stores/index.ts';
import type { ToolExecutionResult } from '#lib/types/index.ts';

/**
 * A shell command shows its output as it comes, and can move to the background from its row
 * while it runs, as a task of the conversation.
 */
async function streamShellCommand(
	callId: string,
	args: Record<string, unknown>,
	{ conversationId, signal }: ToolProviderContext,
	update: (content: string) => void
): Promise<ToolExecutionResult> {
	const cwd = conversationCwd(conversationId);

	let accumulated = '';
	let isError = false;

	// the first update creates the result message, so the output shows live
	update('');

	try {
		for await (const ev of ToolsService.streamTool(
			BuiltInTool.SERVER_EXEC_SHELL_COMMAND,
			args,
			signal,
			cwd,
			conversationId
		)) {
			if (ev.execId !== undefined) backgroundTasksStore.attach(conversationId, callId, ev.execId);

			if (ev.chunk !== null) {
				accumulated += ev.chunk;
				update(accumulated);
			}

			if (ev.done) {
				if (ev.error) {
					accumulated = accumulated ? `${accumulated}\nError: ${ev.error}` : `Error: ${ev.error}`;
					update(accumulated);
					isError = true;
				}

				break;
			}
		}
	} finally {
		backgroundTasksStore.forget(callId);
	}

	return { content: accumulated, isError };
}

/**
 * The screen/UI ops llama-server serves alongside its file/shell tools. They
 * are listed under their own "Computer use" group (like an MCP source),
 * enabled by default and toggleable as a group. Definitions and execution are
 * the server's (`/tools` listing, then `ToolsService.executeTool`); only the
 * grouping is named here.
 */
export const COMPUTER_USE_TOOL_NAMES = new Set([
	'capture_screen',
	'uia_tree',
	'glance',
	'uia_find',
	'uia_invoke',
	'uia_set_value',
	'gui_action_memo',
	'action_verify',
	'browser_cdp',
	'hid_input'
]);

export const COMPUTER_USE_GROUP_ID = 'computer-use';
export const COMPUTER_USE_GROUP_LABEL = 'Computer use';

/** Friendly selection labels for server tools whose function name does not say what they do. */
export const SERVER_TOOL_LABELS: Record<string, string> = {
	code_exec: 'Execute code (PowerShell/Python)',
	exec_shell_command: 'Shell command'
};

/** The extended server families, grouped like Computer use so each switches as one. */
const SHELL_CODE_TOOL_NAMES = new Set([
	'code_exec',
	'pty_exec',
	'rlm_exec',
	'workspace_edit',
	'wasm_exec',
	'compile_and_load_extension',
	'ipc_dispatch',
	'mmap_file'
]);

const SKILL_TOOL_NAMES = new Set([
	'load_skill',
	'read_skill_resource',
	'list_skill_macros',
	'run_skill_macro'
]);

/** Slug for a declared family label: "Memory & archive" -> "memory-archive". */
export function serverGroupIdFromLabel(label: string): string {
	return label
		.trim()
		.toLowerCase()
		.replace(/&/g, ' ')
		.replace(/[^a-z0-9]+/g, '-')
		.replace(/^-+|-+$/g, '');
}

/**
 * The group a server tool is listed under. A family group declared in the
 * `/tools` listing wins (every extended family the server registers shows
 * up, whatever its tools are named); without one, fall back to name-family
 * rules for older servers. Anything still unmatched stays under Server.
 */
export function serverToolGroup(
	name: string,
	declaredLabel?: string
): { groupId: string; groupLabel: string } | undefined {
	const declared = declaredLabel?.trim();

	if (declared) {
		return { groupId: serverGroupIdFromLabel(declared), groupLabel: declared };
	}

	if (COMPUTER_USE_TOOL_NAMES.has(name)) {
		return { groupId: COMPUTER_USE_GROUP_ID, groupLabel: COMPUTER_USE_GROUP_LABEL };
	}

	if (SHELL_CODE_TOOL_NAMES.has(name) || name.endsWith('_exec')) {
		return { groupId: 'shell-code', groupLabel: 'Shell & code' };
	}

	if (SKILL_TOOL_NAMES.has(name) || name.includes('skill')) {
		return { groupId: 'skills', groupLabel: 'Skills' };
	}

	if (name.startsWith('core_memory') || name.includes('archive')) {
		return { groupId: 'memory-archive', groupLabel: 'Memory & archive' };
	}

	if (name.startsWith('repo_') || name.startsWith('verify_') || name === 'check_hallucination') {
		return { groupId: 'repo-verify', groupLabel: 'Repo & verify' };
	}

	if (name.startsWith('argus_')) {
		return { groupId: 'argus', groupLabel: 'Argus' };
	}

	if (name.startsWith('task_')) {
		return { groupId: 'tasks', groupLabel: 'Tasks' };
	}

	if (name.startsWith('generate_') || name === 'record_audio') {
		return { groupId: 'media', groupLabel: 'Media' };
	}

	return undefined;
}

/** The first sentence of a tool description, for the selection list's subtext. */
export function firstSentence(text: string | undefined): string | undefined {
	const trimmed = text?.trim();

	if (!trimmed) return undefined;

	const end = trimmed.search(/\.\s|\.$/);

	return end === -1 ? trimmed : trimmed.slice(0, end + 1);
}

export const llamaServerToolProvider: ToolProvider = {
	entries: () =>
		toolsStore.serverTools.map((definition) => {
			const name = definition.function.name;
			const group = serverToolGroup(name, toolsStore.serverToolGroupOf(name));
			const label = SERVER_TOOL_LABELS[name];
			const description = firstSentence(definition.function.description);

			return {
				definition,
				...(group ? { groupId: group.groupId, groupLabel: group.groupLabel } : {}),
				...(label ? { label } : {}),
				...(description ? { description } : {})
			};
		}),

	async execute(call, context) {
		const args = parseToolArguments(call.arguments);

		if (call.name === BuiltInTool.SERVER_EXEC_SHELL_COMMAND && context.update) {
			return streamShellCommand(call.id, args, context, context.update);
		}

		return ToolsService.executeTool(
			call.name,
			args,
			context.signal,
			conversationCwd(context.conversationId),
			context.conversationId,
			// Preserve the call identity for server tools so the server can
			// scope receipts/dedupe to this one call (never execute it twice).
			COMPUTER_USE_TOOL_NAMES.has(call.name) ? call.id : undefined
		);
	},

	isConfigured: () => toolsStore.hasServerTools,
	label: TOOL_SERVER_LABELS[ToolSource.SERVER],
	source: ToolSource.SERVER
};

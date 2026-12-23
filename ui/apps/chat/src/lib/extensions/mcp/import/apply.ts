/**
 * Turning parsed servers into what the app can actually add.
 *
 * A remote (URL) server goes into the app's own MCP server list, which the
 * browser connects to directly. A local (command) server cannot run in a
 * page: it goes to llama-server's native MCP host when the runtime offers
 * it, and otherwise stays in the normalized JSON to copy into
 * `--mcp-servers-config`. Every entry is checked first: a duplicate name or
 * endpoint is refused, never merged over the existing one.
 */

import type { NormalizedMcpServer } from './normalize.ts';
import type { MCPServerSettingsEntry } from '#lib/types/index.ts';

export interface ImportSkip {
	name: string;
	reason: string;
}

export interface McpImportPlan {
	/** Remote servers to add to the app's MCP server list. */
	remote: NormalizedMcpServer[];
	/** Local servers to add to llama-server's native MCP host. */
	native: NormalizedMcpServer[];
	/** Local servers the runtime cannot host here: their JSON is offered for copy. */
	runtimeOnly: NormalizedMcpServer[];
	skipped: ImportSkip[];
}

/** The comparable form of a server URL: case-insensitive scheme/host, no trailing slash. */
export function canonicalServerUrl(url: string): string {
	const trimmed = url.trim();

	try {
		const parsed = new URL(trimmed);
		const path = parsed.pathname.replace(/\/+$/, '');

		return `${parsed.protocol.toLowerCase()}//${parsed.host.toLowerCase()}${path}${parsed.search}`;
	} catch {
		return trimmed.replace(/\/+$/, '').toLowerCase();
	}
}

function namesOf(entry: MCPServerSettingsEntry): string[] {
	return [entry.name ?? '', entry.displayName ?? '']
		.map((name) => name.trim().toLowerCase())
		.filter((name) => name.length > 0);
}

/** Why a parsed server cannot be imported as it is, or '' when it can. */
export function validateMcpServer(server: NormalizedMcpServer): string {
	if (!server.name.trim()) return 'the server has no name';

	if (!server.url.trim() && !server.command.trim()) return 'the server has no command or url';

	if (server.command.trim() && server.args.some((arg) => typeof arg !== 'string')) {
		return 'the server has a non-text argument';
	}

	return '';
}

/**
 * Splits the ticked servers into what can be added where, refusing
 * duplicates by name and by URL against the servers already configured and
 * against each other (the first ticked entry wins).
 */
export function planMcpImport(
	selected: NormalizedMcpServer[],
	existing: MCPServerSettingsEntry[],
	options: { nativeHostAvailable: boolean }
): McpImportPlan {
	const plan: McpImportPlan = { native: [], remote: [], runtimeOnly: [], skipped: [] };
	const names = new Set<string>();
	const urls = new Set<string>();

	for (const entry of existing) {
		for (const name of namesOf(entry)) names.add(name);

		if (entry.url?.trim()) urls.add(canonicalServerUrl(entry.url));
	}

	for (const server of selected) {
		const name = server.name.trim().toLowerCase();
		const invalid = validateMcpServer(server);

		if (invalid) {
			plan.skipped.push({ name: server.name, reason: invalid });

			continue;
		}

		if (names.has(name)) {
			plan.skipped.push({
				name: server.name,
				reason: 'a server with this name is already configured'
			});

			continue;
		}

		if (server.url.trim() && urls.has(canonicalServerUrl(server.url))) {
			plan.skipped.push({ name: server.name, reason: 'this endpoint is already configured' });

			continue;
		}

		names.add(name);

		if (server.url.trim()) {
			urls.add(canonicalServerUrl(server.url));
			plan.remote.push(server);
		} else if (options.nativeHostAvailable) {
			plan.native.push(server);
		} else {
			plan.runtimeOnly.push(server);
		}
	}

	return plan;
}

/** The settings entry a remote server is stored as; the user ticked it, so it is enabled. */
export function toSettingsEntry(
	server: NormalizedMcpServer,
	enabled: boolean
): Omit<MCPServerSettingsEntry, 'id'> {
	const headers =
		Object.keys(server.headers).length > 0 ? JSON.stringify(server.headers) : undefined;

	return {
		displayName: server.name,
		enabled,
		headers,
		name: server.name,
		url: server.url.trim(),
		useProxy: false
	};
}

/** The `native_add_server` arguments for a local server (llama-server's MCP host). */
export function toNativeServerRequest(server: NormalizedMcpServer): {
	action: 'native_add_server';
	server: string;
	command: string;
	args: string[];
} {
	return {
		action: 'native_add_server',
		args: [...server.args],
		command: server.command,
		server: server.name
	};
}

/**
 * Reading MCP server configs written by other agents.
 *
 * Every agent writes the same idea in a different shape: Cursor, Claude
 * Desktop and a workspace `.mcp.json` use `mcpServers`, VS Code uses
 * `servers`, opencode nests them under `mcp.servers` with `command` as an
 * array and `environment` instead of `env`, and Codex keeps an `mcp` object.
 * This module reads all of them into one canonical form - the runtime's
 * Cursor-compatible `mcpServers` JSON (`server-mcp.h`) - so the import UI
 * shows one kind of row whichever file a server came from.
 *
 * Nothing here enables anything: a parsed server is just data. The caller
 * asks the user per server (an explicit opt-in) before it is added.
 */

export type McpConfigShape = 'cursor' | 'flat' | 'mcp-map' | 'opencode' | 'snake' | 'vscode';

export type McpServerTransport = 'http' | 'sse' | 'stdio';

/** One server in the runtime's canonical form, plus where it came from. */
export interface NormalizedMcpServer {
	/** Config key, e.g. "filesystem". */
	name: string;
	/** Executable of a local (stdio) server. */
	command: string;
	args: string[];
	env: Record<string, string>;
	cwd: string;
	/** http(s) endpoint of a remote server. */
	url: string;
	headers: Record<string, string>;
	transport: McpServerTransport;
	/** What the source config said about it; null when it said nothing. */
	sourceEnabled: boolean | null;
	/** The file it was read from, when it came from one. */
	sourcePath: string;
}

export interface NormalizedMcpConfig {
	servers: NormalizedMcpServer[];
	warnings: string[];
	/** The top-level shapes the document used, for the dialog's summary line. */
	shapes: McpConfigShape[];
}

/** A config document that cannot be read at all (bad JSON, wrong outer type). */
export class McpImportError extends Error {
	constructor(message: string) {
		super(message);
		this.name = 'McpImportError';
	}
}

/** The runtime's Cursor-compatible entry: command OR url, with args/env/headers. */
export interface RuntimeMcpServerEntry {
	command?: string;
	args?: string[];
	env?: Record<string, string>;
	cwd?: string;
	url?: string;
	headers?: Record<string, string>;
}

export interface NormalizeOptions {
	/** Recorded on every server read from this document. */
	sourcePath?: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function asString(value: unknown): string {
	if (typeof value === 'string') return value.trim();

	if (typeof value === 'number' || typeof value === 'boolean') return String(value);

	return '';
}

function stringMap(
	value: unknown,
	warnings: string[],
	what: string,
	server: string
): Record<string, string> {
	const out: Record<string, string> = {};

	if (value === undefined || value === null) return out;

	if (!isRecord(value)) {
		warnings.push(`Server "${server}": ${what} is not an object, ignored.`);

		return out;
	}

	for (const [key, raw] of Object.entries(value)) {
		if (typeof raw === 'string') {
			out[key] = raw;
		} else if (typeof raw === 'number' || typeof raw === 'boolean') {
			out[key] = String(raw);
		} else if (raw !== null && raw !== undefined) {
			warnings.push(`Server "${server}": ${what}.${key} is not text, ignored.`);
		}
	}

	return out;
}

function stringList(value: unknown, warnings: string[], server: string): string[] {
	const out: string[] = [];

	if (value === undefined || value === null) return out;

	if (typeof value === 'string') {
		// A single string is one argument: splitting it would guess where the
		// shell would have split it, and get quoted arguments wrong.
		return [value];
	}

	if (!Array.isArray(value)) {
		warnings.push(`Server "${server}": args is not an array, ignored.`);

		return out;
	}

	for (const item of value) {
		if (typeof item === 'string') {
			out.push(item);
		} else if (typeof item === 'number' || typeof item === 'boolean') {
			out.push(String(item));
		} else {
			warnings.push(`Server "${server}": a non-text argument was ignored.`);
		}
	}

	return out;
}

/** A headers object, or the `[{name, value}]` list some clients write. */
function readHeaders(value: unknown, warnings: string[], server: string): Record<string, string> {
	if (Array.isArray(value)) {
		const out: Record<string, string> = {};

		for (const item of value) {
			if (!isRecord(item)) continue;

			const name = asString(item.name ?? item.key);
			const headerValue = asString(item.value);

			if (name) out[name] = headerValue;
		}

		return out;
	}

	return stringMap(value, warnings, 'headers', server);
}

function readCommand(raw: unknown, args: string[], warnings: string[], server: string): string {
	if (Array.isArray(raw)) {
		// opencode: command is the whole argv, e.g. ["npx", "-y", "pkg"]
		const [first, ...rest] = raw;
		const command = asString(first);

		if (!command) {
			warnings.push(`Server "${server}": the command array is empty, ignored.`);

			return '';
		}

		args.push(...rest.map((item) => asString(item)).filter((item) => item.length > 0));

		return command;
	}

	if (typeof raw === 'string') return raw.trim();

	if (raw !== undefined && raw !== null) {
		warnings.push(`Server "${server}": command is not text or an array, ignored.`);
	}

	return '';
}

function transportOf(raw: Record<string, unknown>, url: string): McpServerTransport {
	const declared = asString(raw.type ?? raw.transport).toLowerCase();

	if (declared === 'stdio' || declared === 'local' || declared === 'process') return 'stdio';

	if (declared === 'sse') return 'sse';

	if (url) {
		// The client picks the transport from the URL; this is only the label.
		return /\/sse\/?$/.test(url) ? 'sse' : 'http';
	}

	return 'stdio';
}

/** True when an object has the fields of a server entry, not of a wrapper. */
function looksLikeServerEntry(value: unknown): value is Record<string, unknown> {
	if (!isRecord(value)) return false;

	return (
		'command' in value ||
		'url' in value ||
		'serverUrl' in value ||
		('type' in value && ('args' in value || 'env' in value || 'environment' in value))
	);
}

/** One raw entry, or null when it names no runnable server. */
function normalizeServer(
	name: string,
	raw: unknown,
	warnings: string[],
	options: NormalizeOptions
): NormalizedMcpServer | null {
	// Control characters would break the name as a JSON key and in tool names.
	const cleanName = Array.from(name.trim())
		.filter((char) => char.charCodeAt(0) >= 0x20)
		.join('');

	if (!cleanName) {
		warnings.push('A server has an empty name, ignored.');

		return null;
	}

	if (!isRecord(raw)) {
		warnings.push(`Server "${cleanName}": the entry is not an object, ignored.`);

		return null;
	}

	const args = stringList(raw.args, warnings, cleanName);
	const command = readCommand(raw.command, args, warnings, cleanName);
	const url = asString(raw.url ?? raw.serverUrl ?? raw.endpoint ?? raw.httpUrl);
	const env = stringMap(raw.env ?? raw.environment, warnings, 'env', cleanName);
	const headers = readHeaders(raw.headers ?? raw.http_headers, warnings, cleanName);
	const cwd = asString(raw.cwd ?? raw.workingDirectory);

	if (!command && !url) {
		warnings.push(`Server "${cleanName}" has no command or url, ignored.`);

		return null;
	}

	let sourceEnabled: boolean | null = null;

	if (typeof raw.enabled === 'boolean') sourceEnabled = raw.enabled;
	else if (typeof raw.disabled === 'boolean') sourceEnabled = !raw.disabled;

	return {
		args,
		command,
		cwd,
		env,
		headers,
		name: cleanName,
		sourceEnabled,
		sourcePath: options.sourcePath ?? '',
		transport: transportOf(raw, url),
		url
	};
}

/** A server map, from an object keyed by name or an array of named entries. */
function readServerMap(value: unknown, warnings: string[]): [string, unknown][] {
	if (Array.isArray(value)) {
		const out: [string, unknown][] = [];

		value.forEach((item, index) => {
			if (!isRecord(item)) {
				warnings.push(`Entry ${index + 1} is not an object, ignored.`);

				return;
			}

			const name = asString(item.name ?? item.id ?? item.server);

			if (!name) {
				warnings.push(`Entry ${index + 1} has no name, ignored.`);

				return;
			}

			out.push([name, item]);
		});

		return out;
	}

	if (isRecord(value)) return Object.entries(value);

	return [];
}

/**
 * Normalizes one parsed config document (any of the known shapes) into the
 * runtime's canonical servers. Never throws for a server entry: a bad entry is
 * a warning and is skipped. Duplicate names are refused - the first entry
 * wins - because the runtime keys its servers by name.
 */
export function normalizeMcpConfig(
	document: unknown,
	options: NormalizeOptions = {}
): NormalizedMcpConfig {
	const warnings: string[] = [];
	const shapes: McpConfigShape[] = [];
	const maps: [McpConfigShape, unknown][] = [];

	if (!isRecord(document)) {
		throw new McpImportError(
			'Expected a JSON object with MCP servers (for example {"mcpServers": {...}}).'
		);
	}

	// The named containers, in the order a document may carry more than one.
	if (document.mcpServers !== undefined) maps.push(['cursor', document.mcpServers]);

	if (document.servers !== undefined) maps.push(['vscode', document.servers]);

	if (document.mcp_servers !== undefined) maps.push(['snake', document.mcp_servers]);

	if (isRecord(document.mcp)) {
		const mcp = document.mcp;

		if (mcp.servers !== undefined) maps.push(['opencode', mcp.servers]);
		else if (mcp.mcpServers !== undefined) maps.push(['cursor', mcp.mcpServers]);
		else if (Object.values(mcp).some((value) => looksLikeServerEntry(value))) {
			// opencode (older) and Codex: the mcp object is the server map itself.
			maps.push(['mcp-map', mcp]);
		}
	}

	if (maps.length === 0 && Object.values(document).some((value) => looksLikeServerEntry(value))) {
		// A bare map of name -> server, what a paste of just the servers is.
		maps.push(['flat', document]);
	}

	const servers: NormalizedMcpServer[] = [];
	const byName = new Map<string, NormalizedMcpServer>();

	for (const [shape, map] of maps) {
		if (!shapes.includes(shape)) shapes.push(shape);

		for (const [name, raw] of readServerMap(map, warnings)) {
			const server = normalizeServer(name, raw, warnings, options);

			if (!server) continue;

			const existing = byName.get(server.name.toLowerCase());

			if (existing) {
				warnings.push(
					`Server "${server.name}" appears more than once; the first one (${existing.sourcePath || 'pasted JSON'}) was kept.`
				);

				continue;
			}

			byName.set(server.name.toLowerCase(), server);
			servers.push(server);
		}
	}

	if (maps.length === 0) {
		throw new McpImportError(
			'No MCP servers found. Expected "mcpServers", "servers", "mcp.servers" or a map of server entries.'
		);
	}

	return { servers, shapes, warnings };
}

/** Parses pasted/loaded text; a JSON error is reported as an import error. */
export function parseMcpConfigText(text: string): unknown {
	const trimmed = text.trim();

	if (!trimmed) throw new McpImportError('The JSON is empty.');

	try {
		return JSON.parse(trimmed);
	} catch (error) {
		throw new McpImportError(
			`The JSON is malformed: ${error instanceof Error ? error.message : String(error)}`
		);
	}
}

/** Parses text and normalizes it in one step. */
export function readMcpConfigText(
	text: string,
	options: NormalizeOptions = {}
): NormalizedMcpConfig {
	return normalizeMcpConfig(parseMcpConfigText(text), options);
}

/** The servers as the runtime's `mcpServers` object (`server-mcp.cpp` reads exactly this). */
export function toRuntimeMcpServers(
	servers: NormalizedMcpServer[]
): Record<string, RuntimeMcpServerEntry> {
	const out: Record<string, RuntimeMcpServerEntry> = {};

	for (const server of servers) {
		const entry: RuntimeMcpServerEntry = {};

		if (server.command) {
			entry.command = server.command;
			entry.args = [...server.args];

			if (Object.keys(server.env).length > 0) entry.env = { ...server.env };

			if (server.cwd) entry.cwd = server.cwd;
		} else {
			entry.url = server.url;

			if (Object.keys(server.headers).length > 0) entry.headers = { ...server.headers };
		}

		out[server.name] = entry;
	}

	return out;
}

/** The canonical document as text: what `--mcp-servers-config` takes. */
export function serializeRuntimeMcpConfig(servers: NormalizedMcpServer[], space = 2): string {
	return JSON.stringify({ mcpServers: toRuntimeMcpServers(servers) }, null, space);
}

/** A one-line description of a server for the import list. */
export function describeMcpServer(server: NormalizedMcpServer): string {
	if (server.url) return server.url;

	return [server.command, ...server.args].filter(Boolean).join(' ');
}

/**
 * Finding MCP configs and skill folders already on this machine.
 *
 * A page cannot read arbitrary files, so detection runs over a small file
 * system interface: the browser adapter walks a directory the user picked
 * with the File System Access API (`showDirectoryPicker`, the same pattern as
 * the working-directory picker), and the unit tests use a real directory on
 * disk. Nothing is enabled by a scan: the result is a list the user ticks
 * from, one server or skill at a time.
 */

import { McpImportError, type NormalizedMcpServer, normalizeMcpConfig } from './normalize.ts';
import { type DetectedSkill, scanSkillsDirectory } from './skills.ts';

export type DetectionScope = 'package' | 'user' | 'workspace';

/** The minimal file access a scan needs; browser and tests provide their own. */
export interface DetectionFileSystem {
	kind(path: string): Promise<'dir' | 'file' | 'missing'>;
	list(path: string): Promise<{ name: string; kind: 'dir' | 'file' }[]>;
	/** Reads a text file, at most `maxBytes` of it. */
	readText(path: string, maxBytes?: number): Promise<string>;
}

/** A folder to scan, and which kinds of config live under it. */
export interface DetectionRoot {
	label: string;
	path: string;
	scopes: DetectionScope[];
}

/** One config location to look for under a root. */
export interface DetectSourceDefinition {
	id: string;
	label: string;
	kind: 'mcp' | 'skills';
	scope: DetectionScope;
	/** Path under the root, '/'-separated. */
	segments: string[];
}

/**
 * Where the agents on this machine keep their MCP servers and skills,
 * relative to a picked folder. Picking the home folder finds the user
 * configs; picking the workspace finds the workspace ones.
 */
export const DETECT_SOURCES: DetectSourceDefinition[] = [
	{
		id: 'claude-desktop',
		kind: 'mcp',
		label: 'Claude Desktop',
		scope: 'user',
		segments: ['AppData', 'Roaming', 'Claude', 'claude_desktop_config.json']
	},
	{
		id: 'opencode-config',
		kind: 'mcp',
		label: 'opencode',
		scope: 'user',
		segments: ['.config', 'opencode', 'opencode.json']
	},
	{
		id: 'codex-config',
		kind: 'mcp',
		label: 'Codex',
		scope: 'user',
		segments: ['.codex', 'config.json']
	},
	{
		id: 'workspace-mcp',
		kind: 'mcp',
		label: 'Workspace .mcp.json',
		scope: 'workspace',
		segments: ['.mcp.json']
	},
	{
		id: 'claude-skills',
		kind: 'skills',
		label: 'Claude skills',
		scope: 'user',
		segments: ['.claude', 'skills']
	},
	{
		id: 'codex-skills',
		kind: 'skills',
		label: 'Codex skills',
		scope: 'user',
		segments: ['.codex', 'skills']
	},
	{
		id: 'package-skills',
		kind: 'skills',
		label: 'Packaged skills',
		scope: 'package',
		segments: ['skills']
	},
	{
		id: 'workspace-skills',
		kind: 'skills',
		label: 'Runtime skills',
		scope: 'workspace',
		segments: ['.rdna2', 'skills']
	}
];

/** One config file a scan read, with the servers it held. */
export interface DetectedMcpConfig {
	sourceId: string;
	label: string;
	path: string;
	scope: DetectionScope;
	servers: NormalizedMcpServer[];
}

export interface DetectionProblem {
	sourceId: string;
	path: string;
	message: string;
}

export interface McpDetectionResult {
	configs: DetectedMcpConfig[];
	skills: DetectedSkill[];
	problems: DetectionProblem[];
	/** The roots actually scanned, for the dialog's "nothing found under X" line. */
	scanned: { label: string; path: string }[];
}

/** A config file larger than this is not an agent config worth reading. */
export const DETECT_FILE_MAX_BYTES = 1024 * 1024;

function joinPath(root: string, segments: string[]): string {
	const base = root.replace(/[\\/]+$/, '');
	const relative = segments.join('/');

	return base ? `${base}/${relative}` : relative;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function messageOf(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}

/**
 * Scans the given roots for MCP configs and skill folders. A missing file is
 * not a problem; an unreadable or malformed one is reported beside the ones
 * that were read, so one broken config never hides the rest.
 */
export async function detectAgentConfigs(
	fs: DetectionFileSystem,
	roots: DetectionRoot[]
): Promise<McpDetectionResult> {
	const result: McpDetectionResult = { configs: [], problems: [], scanned: [], skills: [] };
	const seenPaths = new Set<string>();
	const seenRoots = new Set<string>();

	for (const root of roots) {
		const rootPath = root.path.replace(/[\\/]+$/, '');
		// An empty path is the folder the caller picked itself.
		const rootKey = rootPath || '.';

		if (seenRoots.has(rootKey)) continue;

		seenRoots.add(rootKey);
		result.scanned.push({ label: root.label, path: rootKey });

		for (const source of DETECT_SOURCES) {
			if (!root.scopes.includes(source.scope)) continue;

			const path = joinPath(rootPath, source.segments);

			if (seenPaths.has(path)) continue;

			seenPaths.add(path);

			if (source.kind === 'skills') {
				if ((await fs.kind(path)) !== 'dir') continue;

				const skills = await scanSkillsDirectory(fs, path, {
					id: source.id,
					label: source.label
				});

				result.skills.push(...skills);

				continue;
			}

			if ((await fs.kind(path)) !== 'file') continue;

			let text: string;

			try {
				text = await fs.readText(path, DETECT_FILE_MAX_BYTES);
			} catch (error) {
				result.problems.push({ message: messageOf(error), path, sourceId: source.id });

				continue;
			}

			let document: unknown;

			try {
				document = JSON.parse(text);
			} catch (error) {
				result.problems.push({
					message: `malformed JSON: ${messageOf(error)}`,
					path,
					sourceId: source.id
				});

				continue;
			}

			// The Codex config holds much more than MCP; scan it only when it
			// actually has an mcp section.
			if (source.id === 'codex-config' && !(isRecord(document) && 'mcp' in document)) {
				continue;
			}

			try {
				const normalized = normalizeMcpConfig(document, { sourcePath: path });

				if (normalized.servers.length > 0) {
					result.configs.push({
						label: source.label,
						path,
						scope: source.scope,
						servers: normalized.servers,
						sourceId: source.id
					});
				}
			} catch (error) {
				// A file with no MCP section is not a problem; a broken one is.
				if (error instanceof McpImportError && /^No MCP servers found/.test(error.message)) {
					continue;
				}

				result.problems.push({ message: messageOf(error), path, sourceId: source.id });
			}
		}
	}

	// A folder may be reachable through two roots; keep the first copy.
	const seenSkills = new Set<string>();

	result.skills = result.skills.filter((skill) => {
		if (seenSkills.has(skill.path)) return false;

		seenSkills.add(skill.path);

		return true;
	});

	return result;
}

/** Splits a '/'-separated path. */
function segmentsOf(path: string): string[] {
	return path.split('/').filter((segment) => segment.length > 0);
}

/**
 * The browser adapter: detection over a directory the user picked. The
 * File System Access API only reveals names under the handle, which is why
 * the scan takes one folder at a time and shows the relative path it read.
 */
export function createDirectoryHandleFileSystem(
	root: FileSystemDirectoryHandle
): DetectionFileSystem {
	async function child(
		directory: FileSystemDirectoryHandle,
		name: string
	): Promise<FileSystemDirectoryHandle | FileSystemFileHandle | null> {
		try {
			return await directory.getFileHandle(name);
		} catch {
			// not a file; try a directory
		}
		try {
			return await directory.getDirectoryHandle(name);
		} catch {
			// not there under this exact name; Windows names are case-insensitive
		}
		const lower = name.toLowerCase();

		for await (const [entryName, handle] of directory.entries()) {
			if (entryName.toLowerCase() === lower) return handle;
		}

		return null;
	}

	async function resolve(path: string): Promise<{
		kind: 'dir' | 'file' | 'missing';
		handle: FileSystemDirectoryHandle | FileSystemFileHandle | null;
	}> {
		let directory: FileSystemDirectoryHandle = root;

		const segments = segmentsOf(path);

		for (let i = 0; i < segments.length; i++) {
			const found = await child(directory, segments[i] as string);

			if (!found) return { handle: null, kind: 'missing' };

			const last = i === segments.length - 1;

			if (last) return { handle: found, kind: found.kind === 'directory' ? 'dir' : 'file' };

			if (found.kind !== 'directory') return { handle: null, kind: 'missing' };

			directory = found as FileSystemDirectoryHandle;
		}

		return { handle: root, kind: 'dir' };
	}

	return {
		async kind(path) {
			return (await resolve(path)).kind;
		},
		async list(path) {
			const { handle } = await resolve(path);

			if (!handle || handle.kind !== 'directory') return [];

			const entries: { name: string; kind: 'dir' | 'file' }[] = [];

			for await (const [name, entry] of (handle as FileSystemDirectoryHandle).entries()) {
				entries.push({ kind: entry.kind === 'directory' ? 'dir' : 'file', name });
			}

			return entries.sort((a, b) => a.name.localeCompare(b.name));
		},
		async readText(path, maxBytes) {
			const { handle } = await resolve(path);

			if (!handle || handle.kind !== 'file') {
				throw new Error(`Cannot read ${path}: not a file`);
			}

			const file = await (handle as FileSystemFileHandle).getFile();
			const slice = maxBytes === undefined ? file : file.slice(0, maxBytes);

			return slice.text();
		}
	};
}

/**
 * The fallback adapter: detection over the files of a folder picked with the
 * plain folder input (`webkitdirectory`). Browsers that do not expose the File
 * System Access API (Brave, some embedded webviews) still list a picked
 * folder's files this way; the paths are relative to the picked folder.
 */
export function createFileListFileSystem(files: File[]): {
	fs: DetectionFileSystem;
	/** The picked folder's name: the first path segment. */
	rootName: string;
} {
	const byPath = new Map<string, File>();

	let rootName = '';

	for (const file of files) {
		const relative =
			(file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
		const segments = relative.split('/').filter((segment) => segment.length > 0);

		// The picked folder itself is the first segment; a loose file has none.
		if (segments.length < 2) continue;

		rootName ||= segments[0] as string;
		byPath.set(segments.slice(1).join('/').toLowerCase(), file);
	}

	function directoryExists(path: string): boolean {
		const prefix = path ? `${path.toLowerCase()}/` : '';

		for (const key of byPath.keys()) {
			if (key.startsWith(prefix)) return true;
		}

		return false;
	}

	return {
		fs: {
			async kind(path) {
				if (!path) return 'dir';

				if (byPath.has(path.toLowerCase())) return 'file';

				return directoryExists(path) ? 'dir' : 'missing';
			},
			async list(path) {
				const prefix = path ? `${path.toLowerCase()}/` : '';
				const entries = new Map<string, { name: string; kind: 'dir' | 'file' }>();

				for (const [key, file] of byPath) {
					if (!key.startsWith(prefix)) continue;

					const rest = key.slice(prefix.length);
					const name = rest.split('/')[0];

					if (!name) continue;

					const kind = rest === name ? 'file' : 'dir';

					// A file keeps its real name; a folder is the path segment.
					entries.set(name, { kind, name: kind === 'file' ? file.name : name });
				}

				return [...entries.values()].sort((a, b) => a.name.localeCompare(b.name));
			},
			async readText(path, maxBytes) {
				const file = byPath.get(path.toLowerCase());

				if (!file) throw new Error(`Cannot read ${path}: not a file`);

				const slice = maxBytes === undefined ? file : file.slice(0, maxBytes);

				return slice.text();
			}
		},
		rootName
	};
}

/** Whether this browser can pick a folder at all. */
export function canPickDetectionFolder(): boolean {
	return typeof window !== 'undefined' && typeof window.showDirectoryPicker === 'function';
}

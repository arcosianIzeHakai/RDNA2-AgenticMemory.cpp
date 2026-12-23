/**
 * The Node adapter of the detection file-system interface, for unit tests:
 * a real directory tree behind the same calls the browser adapter serves
 * from a picked folder handle.
 */

import type { DetectionFileSystem } from '#lib/extensions/mcp/import/index.ts';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';

export function nodeDetectionFileSystem(prefix: string): DetectionFileSystem {
	const resolve = (path: string) => join(prefix, ...path.split('/').filter(Boolean));

	return {
		async kind(path) {
			try {
				const stat = statSync(resolve(path));

				return stat.isDirectory() ? 'dir' : stat.isFile() ? 'file' : 'missing';
			} catch {
				return 'missing';
			}
		},
		async list(path) {
			return readdirSync(resolve(path), { withFileTypes: true }).map((entry) => ({
				kind: entry.isDirectory() ? ('dir' as const) : ('file' as const),
				name: entry.name
			}));
		},
		async readText(path, maxBytes) {
			const text = readFileSync(resolve(path), 'utf8');

			return maxBytes === undefined ? text : text.slice(0, maxBytes);
		}
	};
}

/**
 * RuntimeService - the runtime control surface of llama-server (/v1/runtime)
 *
 * One dispatcher endpoint: `GET /v1/runtime` lists the ops, an op runs with
 * `?op=<name>` and its arguments, and a mutating op posts `{op, params}`.
 * The log tail reads and clears the server's bounded log ring through it, and
 * the Runtime settings section reads the index and the ops it lists.
 */

import { RUNTIME_LOG_TAIL } from '#lib/constants/runtime-logs.constants.ts';
import type { ApiRuntimeLogsResponse, RuntimeOp } from '#lib/types/index.ts';
import {
	apiDelete,
	apiFetch,
	apiPost,
	normalizeRuntimeOps,
	readRuntimeLogsResponse
} from '#lib/utils/index.ts';

const RUNTIME_PATH = '/v1/runtime';

/** The runtime endpoint with its op and arguments as a query, on the app's server path. */
function opPath(params: Record<string, string>): string {
	const search = new URLSearchParams();

	for (const [key, value] of Object.entries(params)) search.set(key, value);

	return `${RUNTIME_PATH}?${search.toString()}`;
}

export class RuntimeService {
	/** Clears the server's log ring. */
	static async clearLogs(): Promise<void> {
		await apiDelete<unknown>(RUNTIME_PATH, { op: 'logs' });
	}

	/** The ops the runtime index lists; empty when the server has no index. */
	static async index(): Promise<RuntimeOp[]> {
		return normalizeRuntimeOps(await apiFetch<unknown>(RUNTIME_PATH));
	}

	/** A page of the log ring after a seq, filtered by feature and minimum level. */
	static async logs(options: {
		after?: number;
		features?: string[];
		level?: string;
		limit?: number;
	}): Promise<ApiRuntimeLogsResponse> {
		const params: Record<string, string> = { op: 'logs' };

		if (options.features && options.features.length > 0) {
			params.feature = options.features.join(',');
		}

		if (options.level) params.level = options.level;

		if (options.after !== undefined) params.after = String(options.after);

		params.limit = String(options.limit ?? RUNTIME_LOG_TAIL.LIMIT);

		return readRuntimeLogsResponse(await apiFetch<unknown>(opPath(params)));
	}

	/** Runs a read op and returns its answer. */
	static async op(name: string, params: Record<string, string> = {}): Promise<unknown> {
		return apiFetch<unknown>(opPath({ ...params, op: name }));
	}

	/** Runs a mutating op with its params, as the dispatcher's envelope. */
	static async postOp(name: string, params: Record<string, unknown> = {}): Promise<unknown> {
		return apiPost<unknown, { op: string; params: Record<string, unknown> }>(RUNTIME_PATH, {
			op: name,
			params
		});
	}
}

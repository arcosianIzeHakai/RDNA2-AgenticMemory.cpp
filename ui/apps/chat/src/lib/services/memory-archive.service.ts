import { API_MEMORY_ARCHIVE, MEMORY_GET_TOOL, MEMORY_SEARCH_TOOL } from '#lib/constants/index.ts';
import type { ToolExecutionResult } from '#lib/types/index.ts';
import { apiPost } from '#lib/utils/api-fetch.ts';

export interface MemoryArchiveHit {
	byte_offset: number;
	branch_id: string;
	kind: string;
	role: string;
	source_id: string;
	text: string;
}

interface MemoryArchiveSearchResponse {
	branch_id: string;
	conversation_id: string;
	results: MemoryArchiveHit[];
}

interface MemoryArchiveGetResponse {
	branch_id: string;
	conversation_id: string;
	has_more: boolean;
	next_offset: number;
	source_id: string;
	text: string;
	text_offset: number;
	total_text_bytes: number;
}

export class MemoryArchiveService {
	/**
	 * Run one of the archive tools the agentic loop offers, the arguments as the model wrote
	 * them. A search returns the hits and the active branch; a get returns the requested source
	 * range with what it takes to read on.
	 */
	static async executeTool(
		toolName: string,
		args: Record<string, unknown>,
		conversationId: string,
		signal?: AbortSignal
	): Promise<ToolExecutionResult> {
		if (toolName === MEMORY_SEARCH_TOOL) {
			const result = await this.search(
				conversationId,
				String(args.query ?? ''),
				Number(args.limit ?? 4),
				signal
			);

			return { content: JSON.stringify(result), isError: false };
		}

		if (toolName === MEMORY_GET_TOOL) {
			const result = await this.getText(
				conversationId,
				String(args.branch_id ?? ''),
				String(args.source_id ?? ''),
				Number(args.text_offset ?? 0),
				Number(args.max_bytes ?? 12000),
				signal
			);

			return { content: JSON.stringify(result), isError: false };
		}

		throw new Error(`Unknown memory archive tool: ${toolName}`);
	}

	static async getText(
		conversationId: string,
		branchId: string,
		sourceId: string,
		offset = 0,
		maxBytes = 12000,
		signal?: AbortSignal
	): Promise<MemoryArchiveGetResponse> {
		return apiPost<MemoryArchiveGetResponse>(
			API_MEMORY_ARCHIVE.GET,
			{
				branch_id: branchId,
				conversation_id: conversationId,
				max_bytes: maxBytes,
				source_id: sourceId,
				text_offset: offset,
				text_only: true
			},
			{ signal }
		);
	}

	static async search(
		conversationId: string,
		query: string,
		limit = 4,
		signal?: AbortSignal
	): Promise<MemoryArchiveSearchResponse> {
		return apiPost<MemoryArchiveSearchResponse>(
			API_MEMORY_ARCHIVE.SEARCH,
			{ conversation_id: conversationId, limit, query },
			{ signal }
		);
	}
}

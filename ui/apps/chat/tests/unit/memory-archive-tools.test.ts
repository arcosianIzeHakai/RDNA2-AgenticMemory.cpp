// The memory archive tools the agentic loop adds beside the enabled tools:
// their definitions, and the service calls each one dispatches to.

import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('#lib/utils/api-fetch.ts', () => ({ apiPost: vi.fn() }));

import { API_MEMORY_ARCHIVE } from '#lib/constants/api-endpoints.constants.ts';
import {
	MEMORY_ARCHIVE_TOOLS,
	MEMORY_GET_TOOL,
	MEMORY_SEARCH_TOOL
} from '#lib/constants/memory-archive.constants.ts';
import { MemoryArchiveService } from '#lib/services/memory-archive.service.ts';
import { apiPost } from '#lib/utils/api-fetch.ts';

const mockedPost = vi.mocked(apiPost);

function parametersOf(name: string): { properties: Record<string, unknown>; required: string[] } {
	const tool = MEMORY_ARCHIVE_TOOLS.find((entry) => entry.function.name === name)!;

	return tool.function.parameters as { properties: Record<string, unknown>; required: string[] };
}

describe('memory archive tools', () => {
	beforeEach(() => mockedPost.mockReset());

	it('lists a search and a get tool, one definition each', () => {
		expect(MEMORY_ARCHIVE_TOOLS.map((tool) => tool.function.name)).toEqual([
			MEMORY_SEARCH_TOOL,
			MEMORY_GET_TOOL
		]);
		expect(new Set(MEMORY_ARCHIVE_TOOLS.map((tool) => tool.function.name)).size).toBe(2);
	});

	it('requires the arguments the service reads', () => {
		expect(parametersOf(MEMORY_SEARCH_TOOL).required).toEqual(['query']);
		expect(Object.keys(parametersOf(MEMORY_SEARCH_TOOL).properties)).toEqual(['limit', 'query']);
		expect(parametersOf(MEMORY_GET_TOOL).required).toEqual(['source_id', 'branch_id']);
		expect(Object.keys(parametersOf(MEMORY_GET_TOOL).properties)).toEqual([
			'branch_id',
			'max_bytes',
			'source_id',
			'text_offset'
		]);
	});

	it('runs a search against the archive search route', async () => {
		mockedPost.mockResolvedValue({ branch_id: 'b1', conversation_id: 'c1', results: [] });

		const result = await MemoryArchiveService.executeTool(
			MEMORY_SEARCH_TOOL,
			{ limit: 2, query: 'what did we decide?' },
			'c1'
		);

		expect(mockedPost).toHaveBeenCalledWith(
			API_MEMORY_ARCHIVE.SEARCH,
			{ conversation_id: 'c1', limit: 2, query: 'what did we decide?' },
			{ signal: undefined }
		);
		expect(result.isError).toBe(false);
		expect(JSON.parse(result.content)).toMatchObject({ branch_id: 'b1' });
	});

	it('runs a get against the archive get route with its range', async () => {
		mockedPost.mockResolvedValue({ branch_id: 'b1', has_more: true, text: 'more' });

		const result = await MemoryArchiveService.executeTool(
			MEMORY_GET_TOOL,
			{ branch_id: 'b1', max_bytes: 512, source_id: 's1', text_offset: 128 },
			'c1'
		);

		expect(mockedPost).toHaveBeenCalledWith(
			API_MEMORY_ARCHIVE.GET,
			{
				branch_id: 'b1',
				conversation_id: 'c1',
				max_bytes: 512,
				source_id: 's1',
				text_offset: 128,
				text_only: true
			},
			{ signal: undefined }
		);
		expect(result.isError).toBe(false);
		expect(JSON.parse(result.content)).toMatchObject({ has_more: true });
	});

	it('rejects a tool that is not an archive tool', async () => {
		await expect(MemoryArchiveService.executeTool('other_tool', {}, 'c1')).rejects.toThrow(
			/Unknown memory archive tool/
		);
		expect(mockedPost).not.toHaveBeenCalled();
	});
});

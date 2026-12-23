import { JsonSchemaType, ToolCallType } from '#lib/enums/index.ts';
import type { OpenAIToolDefinition } from '#lib/types/index.ts';

/**
 * The tools of the conversation's durable memory archive: the ones the agentic loop adds to a
 * flow's tools, so the model can search what earlier turns folded away and read a source back
 * before relying on it. Their routes are `API_MEMORY_ARCHIVE`.
 */

export const MEMORY_SEARCH_TOOL = 'llama_memory_search';
export const MEMORY_GET_TOOL = 'llama_memory_get';

export const MEMORY_ARCHIVE_TOOLS: OpenAIToolDefinition[] = [
	{
		function: {
			description:
				'Search this conversation’s durable archive for relevant prior messages, tool results, and source passages. Returns exact source IDs and the active branch ID. Use llama_memory_get to fetch the original text before relying on a result.',
			name: MEMORY_SEARCH_TOOL,
			parameters: {
				additionalProperties: false,
				properties: {
					limit: { maximum: 8, minimum: 1, type: 'integer' },
					query: { minLength: 1, type: JsonSchemaType.STRING }
				},
				required: ['query'],
				type: JsonSchemaType.OBJECT
			}
		},
		type: ToolCallType.FUNCTION
	},
	{
		function: {
			description:
				'Read an exact source from this conversation archive. Use the branch_id returned by llama_memory_search and source_id from its result. For a long document that the user asks you to read or summarize, process ranges in ascending order, write source-linked notes with exact values and caveats after each range, and continue until has_more is false. Pass next_offset as text_offset exactly; do not claim to have read the full source before reaching its end. Retrieve only the relevant range for a narrow factual question.',
			name: MEMORY_GET_TOOL,
			parameters: {
				additionalProperties: false,
				properties: {
					branch_id: { type: JsonSchemaType.STRING },
					max_bytes: { maximum: 16000, minimum: 1, type: 'integer' },
					source_id: { minLength: 1, type: JsonSchemaType.STRING },
					text_offset: { minimum: 0, type: 'integer' }
				},
				required: ['source_id', 'branch_id'],
				type: JsonSchemaType.OBJECT
			}
		},
		type: ToolCallType.FUNCTION
	}
];

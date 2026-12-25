import type { RecommendedMCPServer } from '#lib/extensions/mcp/types.ts';

// Offline build: no remote MCP endpoints are suggested in the bundled UI.
// The Add New Server dialog still accepts an explicit user-entered URL.
export const RECOMMENDED_MCP_SERVERS: RecommendedMCPServer[] = [];

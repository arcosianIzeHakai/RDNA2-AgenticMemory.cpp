import type { MissionStartInput } from './missions.service.ts';

/** Translate the chat's resolved options into chat completion fields. */
export function missionRequestOptions(options: Record<string, unknown>): Record<string, unknown> {
	const result: Record<string, unknown> = {};
	const omitted = new Set(['stream', 'timings_per_token', 'model', 'systemMessage',
		'disableReasoningParsing', 'excludeReasoningFromContext', 'custom',
		'enableThinking', 'reasoningEffort', 'thinkingBudgetTokens']);

	for (const [key, value] of Object.entries(options)) {
		if (!omitted.has(key) && value !== undefined) result[key] = value;
	}

	if (options.disableReasoningParsing) result.reasoning_format = 'none';

	if (options.enableThinking !== undefined)
		result.chat_template_kwargs = { enable_thinking: options.enableThinking };

	if (options.reasoningEffort) result.reasoning_effort = options.reasoningEffort;

	if (options.thinkingBudgetTokens !== undefined) result.thinking_budget_tokens = options.thinkingBudgetTokens;

	if (options.custom) {
		try {
			const custom = typeof options.custom === 'string' ? JSON.parse(options.custom) : options.custom;

			if (custom && typeof custom === 'object' && !Array.isArray(custom)) Object.assign(result, custom);
		} catch { /* Match chat's handling of invalid custom JSON. */ }
	}

	return result;
}

/** Resolve the same conversation policy and tool definitions used by chat. */
export async function currentMissionContext(): Promise<Partial<MissionStartInput>> {
	const [{ chatStore }, { agenticStore }, { conversationsStore }, { settingsStore }] = await Promise.all([
		import('#lib/stores/chat/index.svelte.ts'),
		import('#lib/stores/agentic/index.svelte.ts'),
		import('#lib/stores/conversations/index.svelte.ts'),
		import('#lib/stores/settings/index.svelte.ts')
	]);
	const conversation = conversationsStore.activeConversation;
	const systemMessages = conversationsStore.activeMessages
		.filter((m) => m.role === 'system' && m.content?.trim())
		.map((m) => m.content.trim());
	const systemPrompt = systemMessages.join('\n\n') ||
		chatStore.pendingSystemMessage?.trim() || settingsStore.config.systemMessage?.toString().trim();
	const policy = {
		disabledToolCategories: conversationsStore.preferences.getDisabledToolCategories(),
		disabledTools: conversationsStore.preferences.getDisabledTools()
	};
	const { tools } = await agenticStore.requestFor([], policy);

	return {
		request_options: missionRequestOptions(chatStore.getApiOptions()),
		system_prompt: systemPrompt || undefined,
		tools,
		workspace: conversation?.cwd || undefined
	};
}

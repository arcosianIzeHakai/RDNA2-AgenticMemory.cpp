import { currentMissionContext } from '#lib/services/mission-context.ts';
import { describe, expect, it, vi } from 'vitest';

const fixture = vi.hoisted(() => ({
	activeMessages: [{ content: 'Active persona', role: 'system' }, { content: 'Question', role: 'user' }],
	disabledCategories: ['external'],
	disabledTools: ['shell'],
	requestFor: vi.fn(async () => ({ tools: [{ function: { name: 'read_file' }, type: 'function' }] }))
}));

vi.mock('#lib/stores/chat/index.svelte.ts', () => ({
	chatStore: {
		getApiOptions: () => ({ enableThinking: true, max_tokens: 4096, model: 'chat model', temperature: 0.4 }),
		pendingSystemMessage: 'Pending persona'
	}
}));
vi.mock('#lib/stores/agentic/index.svelte.ts', () => ({ agenticStore: { requestFor: fixture.requestFor } }));
vi.mock('#lib/stores/conversations/index.svelte.ts', () => ({
	conversationsStore: {
		activeConversation: { cwd: 'D:/fixture' },
		activeMessages: fixture.activeMessages,
		preferences: {
			getDisabledToolCategories: () => fixture.disabledCategories,
			getDisabledTools: () => fixture.disabledTools
		}
	}
}));
vi.mock('#lib/stores/settings/index.svelte.ts', () => ({ settingsStore: { config: { systemMessage: 'Default persona' } } }));

describe('Argus chat context', () => {
	it('uses active persona, workspace, tool policy and chat sampling options', async () => {
		const context = await currentMissionContext();

		expect(fixture.requestFor).toHaveBeenCalledWith([], {
			disabledToolCategories: fixture.disabledCategories,
			disabledTools: fixture.disabledTools
		});
		expect(context).toEqual({
			request_options: { chat_template_kwargs: { enable_thinking: true }, max_tokens: 4096, temperature: 0.4 },
			system_prompt: 'Active persona',
			tools: [{ function: { name: 'read_file' }, type: 'function' }],
			workspace: 'D:/fixture'
		});
	});
});

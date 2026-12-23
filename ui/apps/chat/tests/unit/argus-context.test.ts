import { currentMissionContext } from '#lib/services/mission-context.ts';
import { describe, expect, it, vi } from 'vitest';

const fixture = vi.hoisted(() => ({
	requestFor: vi.fn(async () => ({ tools: [{ type: 'function', function: { name: 'read_file' } }] })),
	activeMessages: [{ role: 'system', content: 'Active persona' }, { role: 'user', content: 'Question' }],
	disabledTools: ['shell'],
	disabledCategories: ['external']
}));

vi.mock('#lib/stores/chat/index.svelte.ts', () => ({
	chatStore: {
		pendingSystemMessage: 'Pending persona',
		getApiOptions: () => ({ model: 'chat model', temperature: 0.4, enableThinking: true, max_tokens: 4096 })
	}
}));
vi.mock('#lib/stores/agentic/index.svelte.ts', () => ({ agenticStore: { requestFor: fixture.requestFor } }));
vi.mock('#lib/stores/conversations/index.svelte.ts', () => ({
	conversationsStore: {
		activeConversation: { cwd: 'D:/fixture' },
		activeMessages: fixture.activeMessages,
		preferences: {
			getDisabledTools: () => fixture.disabledTools,
			getDisabledToolCategories: () => fixture.disabledCategories
		}
	}
}));
vi.mock('#lib/stores/settings/index.svelte.ts', () => ({ settingsStore: { config: { systemMessage: 'Default persona' } } }));

describe('Argus chat context', () => {
	it('uses active persona, workspace, tool policy and chat sampling options', async () => {
		const context = await currentMissionContext();
		expect(fixture.requestFor).toHaveBeenCalledWith([], {
			disabledTools: fixture.disabledTools,
			disabledToolCategories: fixture.disabledCategories
		});
		expect(context).toEqual({
			system_prompt: 'Active persona',
			workspace: 'D:/fixture',
			tools: [{ type: 'function', function: { name: 'read_file' } }],
			request_options: { temperature: 0.4, max_tokens: 4096, chat_template_kwargs: { enable_thinking: true } }
		});
	});
});

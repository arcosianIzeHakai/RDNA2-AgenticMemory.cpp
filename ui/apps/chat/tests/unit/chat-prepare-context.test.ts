// Automatic context preparation: what a flow sends and where its next node
// attaches. The branch is read from the live conversation or from the stored
// leaf, evidence from messages folded behind a compaction is recalled, and the
// prompt is compacted once it crosses the trigger share of the model context.

import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('#lib/services/database.service.ts', () => ({
	DatabaseService: {
		createMessageBranch: vi.fn(),
		deleteMessage: vi.fn(),
		getConversationMessages: vi.fn(),
		updateCurrentNode: vi.fn(),
		updateMessage: vi.fn()
	}
}));

import { COMPACTION } from '#lib/constants/index.ts';
import { MessageRole, MessageType } from '#lib/enums/index.ts';
import { ChatService } from '#lib/services/chat.service.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
import { agenticStore } from '#lib/stores/agentic/index.svelte.ts';
import { chatStore } from '#lib/stores/chat/index.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import type { ApiChatMessageData } from '#lib/types/api.js';
import type { DatabaseConversation, DatabaseMessage } from '#lib/types/database.js';

const CONV_ID = 'conv-1';

type Prepared = { leafId?: string; messages: DatabaseMessage[] };

// the store keeps these private: the flows call them, the test reaches them
const internals = chatStore as unknown as {
	prepareAutomaticContext(
		convId: string,
		branch: DatabaseMessage[],
		model: string | null | undefined,
		signal?: AbortSignal
	): Promise<Prepared>;
	branchForConversation(convId: string): Promise<DatabaseMessage[]>;
};

function makeMessage(
	id: string,
	role: MessageRole,
	content: string,
	overrides: Partial<DatabaseMessage> = {}
): DatabaseMessage {
	return {
		children: [],
		content,
		convId: CONV_ID,
		id,
		parent: null,
		role,
		timestamp: 0,
		type: MessageType.TEXT,
		...overrides
	} as DatabaseMessage;
}

function makeConversation(overrides: Partial<DatabaseConversation> = {}): DatabaseConversation {
	return {
		currNode: 'node-1',
		id: CONV_ID,
		lastModified: 1000,
		name: 'conversation',
		...overrides
	};
}

function makeBranch(): DatabaseMessage[] {
	return [
		makeMessage('root', MessageRole.USER, '', { type: MessageType.ROOT }),
		makeMessage('u1', MessageRole.USER, 'first question'),
		makeMessage('a1', MessageRole.ASSISTANT, 'first answer'),
		makeMessage('u2', MessageRole.USER, 'second question')
	];
}

function ids(messages: DatabaseMessage[]): string[] {
	return messages.map((message) => message.id);
}

beforeEach(() => {
	vi.restoreAllMocks();
	conversationsStore.activeConversation = null;
	conversationsStore.activeMessages = [];
	conversationsStore.conversations = [];

	for (const mock of [
		DatabaseService.createMessageBranch,
		DatabaseService.deleteMessage,
		DatabaseService.getConversationMessages,
		DatabaseService.updateCurrentNode,
		DatabaseService.updateMessage
	]) {
		vi.mocked(mock).mockReset();
		vi.mocked(mock).mockResolvedValue(undefined as never);
	}

	vi.mocked(DatabaseService.createMessageBranch).mockImplementation(async (message, parent) => ({
		...message,
		id: 'compaction-1',
		parent
	}));

	vi.spyOn(agentMode, 'enabled', 'get').mockReturnValue(false);
	vi.spyOn(agenticStore, 'requestFor').mockImplementation(async (messages) => ({
		messages,
		tools: []
	}));
	vi.spyOn(ChatService, 'normalizeMessagesForApi').mockImplementation(
		async (messages) => messages as ApiChatMessageData[]
	);
	vi.spyOn(ChatService, 'areAllSlotsIdle').mockResolvedValue(false);
});

describe('prepareContextForFlow', () => {
	it('returns the model-visible branch and its leaf when the prompt fits', async () => {
		const branch = makeBranch();

		conversationsStore.activeConversation = makeConversation();
		conversationsStore.activeMessages = [...branch];
		vi.spyOn(serverStore, 'contextSize', 'get').mockReturnValue(1000);
		const count = vi.spyOn(ChatService, 'countInputTokens').mockResolvedValue(100);
		const prepared = await chatStore.prepareContextForFlow(CONV_ID, [...branch]);

		expect(ids(prepared.messages)).toEqual(['root', 'u1', 'a1', 'u2']);
		expect(prepared.leafId).toBe('u2');
		expect(count).toHaveBeenCalledOnce();
	});

	it('slices at the last compaction before counting', async () => {
		const node = makeMessage('c1', MessageRole.USER, 'summary', {
			type: MessageType.COMPACTION
		});
		const branch = [
			makeMessage('root', MessageRole.USER, '', { type: MessageType.ROOT }),
			makeMessage('u1', MessageRole.USER, 'old question'),
			makeMessage('a1', MessageRole.ASSISTANT, 'old answer'),
			node,
			makeMessage('u2', MessageRole.USER, 'new question')
		];

		conversationsStore.activeConversation = makeConversation();
		conversationsStore.activeMessages = [...branch];
		vi.spyOn(serverStore, 'contextSize', 'get').mockReturnValue(1000);
		const count = vi.spyOn(ChatService, 'countInputTokens').mockResolvedValue(100);
		const prepared = await chatStore.prepareContextForFlow(CONV_ID, [...branch]);

		expect(prepared.leafId).toBe('u2');
		expect(prepared.messages.map((message) => message.id)).not.toContain('u1');
		expect(prepared.messages.at(-1)?.id).toBe('u2');
		expect(count.mock.calls[0][0]).toEqual(prepared.messages);
	});

	it('recalls evidence from behind the compaction for the current question', async () => {
		const node = makeMessage('c1', MessageRole.USER, 'summary', {
			type: MessageType.COMPACTION
		});
		const archived = makeMessage('a1', MessageRole.ASSISTANT, 'the answer is ZETA-9918');
		const question = makeMessage('u2', MessageRole.USER, 'what was ZETA-9918?');
		const branch = [
			makeMessage('root', MessageRole.USER, '', { type: MessageType.ROOT }),
			makeMessage('u1', MessageRole.USER, 'earlier question'),
			archived,
			node,
			question
		];

		conversationsStore.activeConversation = makeConversation();
		conversationsStore.activeMessages = [...branch];
		vi.spyOn(serverStore, 'contextSize', 'get').mockReturnValue(1000);
		vi.spyOn(ChatService, 'countInputTokens').mockResolvedValue(100);

		const prepared = await chatStore.prepareContextForFlow(CONV_ID, [...branch]);
		const preparedQuestion = prepared.messages.find((message) => message.id === 'u2');

		expect(preparedQuestion?.content).toContain('ZETA-9918');
		expect(preparedQuestion?.content).toContain('Automatically retrieved excerpts');
		// the stored message is left as the user wrote it
		expect(question.content).toBe('what was ZETA-9918?');
	});

	it('leaves a large tool result for the server to archive', async () => {
		const branch = [
			makeMessage('root', MessageRole.USER, '', { type: MessageType.ROOT }),
			makeMessage('u1', MessageRole.USER, 'run it'),
			makeMessage('t1', MessageRole.TOOL, 'x'.repeat(3000))
		];

		conversationsStore.activeConversation = makeConversation();
		conversationsStore.activeMessages = [...branch];
		vi.spyOn(serverStore, 'contextSize', 'get').mockReturnValue(100);
		const count = vi.spyOn(ChatService, 'countInputTokens').mockResolvedValue(99);
		const prepared = await chatStore.prepareContextForFlow(CONV_ID, [...branch]);

		expect(prepared.leafId).toBe('t1');
		expect(count).not.toHaveBeenCalled();
	});

	it('compacts once past the trigger and continues under the target', async () => {
		const branch = makeBranch();

		conversationsStore.activeConversation = makeConversation();
		conversationsStore.activeMessages = [...branch];
		vi.spyOn(serverStore, 'contextSize', 'get').mockReturnValue(100);
		vi.spyOn(ChatService, 'countInputTokens')
			.mockResolvedValueOnce(COMPACTION.AUTO_TRIGGER_RATIO * 100 + 1)
			.mockResolvedValueOnce(COMPACTION.AUTO_TARGET_RATIO * 100);
		vi.spyOn(ChatService, 'sendMessage').mockImplementation(async (_messages, options) => {
			(options as { onChunk?: (chunk: string) => void }).onChunk?.('a summary');
		});

		const prepared = await chatStore.prepareContextForFlow(CONV_ID, [...branch]);

		expect(DatabaseService.createMessageBranch).toHaveBeenCalledWith(
			expect.objectContaining({ convId: CONV_ID, type: MessageType.COMPACTION }),
			'u2'
		);
		expect(prepared.leafId).toBe('compaction-1');
		expect(
			prepared.messages.find((message) => message.type === MessageType.COMPACTION)?.content
		).toContain('a summary');
	});

	it('stops at an aborted signal', async () => {
		const controller = new AbortController();

		controller.abort();

		await expect(
			internals.prepareAutomaticContext(CONV_ID, makeBranch(), undefined, controller.signal)
		).rejects.toMatchObject({ name: 'AbortError' });
	});
});

describe('branchForConversation', () => {
	it('reads the live branch of the conversation on screen', async () => {
		const branch = makeBranch();

		conversationsStore.activeConversation = makeConversation();
		conversationsStore.activeMessages = [...branch];

		await expect(internals.branchForConversation(CONV_ID)).resolves.toEqual(branch);
	});

	it('walks a stored conversation from its current leaf', async () => {
		const all = [
			makeMessage('root', MessageRole.USER, '', { children: ['u1'], type: MessageType.ROOT }),
			makeMessage('u1', MessageRole.USER, 'question', { children: ['a1', 'a2'], parent: 'root' }),
			makeMessage('a1', MessageRole.ASSISTANT, 'first answer', { parent: 'u1' }),
			makeMessage('a2', MessageRole.ASSISTANT, 'second answer', { parent: 'u1' })
		];

		conversationsStore.activeConversation = null;
		conversationsStore.conversations = [makeConversation({ currNode: 'a2', id: 'conv-2' })];
		vi.mocked(DatabaseService.getConversationMessages).mockResolvedValue(all);

		await expect(internals.branchForConversation('conv-2')).resolves.toEqual([
			expect.objectContaining({ id: 'u1' }),
			expect.objectContaining({ id: 'a2' })
		]);
	});

	it('has nothing to read for a conversation without a current leaf', async () => {
		conversationsStore.activeConversation = null;
		conversationsStore.conversations = [makeConversation({ currNode: '', id: 'conv-2' })];

		await expect(internals.branchForConversation('conv-2')).resolves.toEqual([]);
	});
});

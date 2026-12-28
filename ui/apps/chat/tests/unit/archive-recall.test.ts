import { buildArchiveRecall } from '../../src/lib/utils/archive-recall';
import { AttachmentType, MessageRole, MessageType } from '#lib/enums/index.ts';
import type { DatabaseMessage } from '#lib/types/database.js';
import { describe, expect, it } from 'vitest';

function message(
	id: string,
	role: MessageRole,
	content: string,
	extra?: DatabaseMessage['extra'],
	options: Partial<DatabaseMessage> = {}
): DatabaseMessage {
	return {
		children: [],
		content,
		convId: 'chat',
		extra,
		id,
		parent: null,
		role,
		timestamp: 1_800_000_000_000,
		type: MessageType.TEXT,
		...options
	};
}

describe('buildArchiveRecall', () => {
	it('returns exact matching text and identifies its local UI record ID', () => {
		const record = message(
			'tool-17',
			MessageRole.TOOL,
			'Build completed. Artifact: D:\\repo\\out.bin; checksum 918273.'
		);
		const recall = buildArchiveRecall([record], 'What was the checksum for out.bin?');

		expect(recall).toContain('[local chat record id=tool-17 role=tool result');
		expect(recall).toContain('not durable archive source IDs');
		expect(recall).toContain('checksum 918273');
		expect(recall).toContain('D:\\repo\\out.bin');
	});

	it('searches text attachments without reading image or audio payloads', () => {
		const textFile = message('file-4', MessageRole.USER, 'Attached a report.', [
			{
				content: 'The measured peak was 7.64 GB with a 500000-token context.',
				name: 'report.txt',
				type: AttachmentType.TEXT
			}
		]);
		const image = message('image-5', MessageRole.USER, 'Screenshot', [
			{ base64Url: 'do-not-index-this-payload', name: 'plot.png', type: AttachmentType.IMAGE }
		]);
		const recall = buildArchiveRecall(
			[textFile, image],
			'What peak was measured at 500000 context?'
		);

		expect(recall).toContain('7.64 GB');
		expect(recall).not.toContain('do-not-index-this-payload');
	});

	it('does not retrieve synthetic, system, or old compaction rows', () => {
		const records = [
			message('synthetic', MessageRole.USER, 'budget 42', undefined, { isSynthetic: true }),
			message('system', MessageRole.SYSTEM, 'budget 42', undefined, { type: MessageType.SYSTEM }),
			message('summary', MessageRole.USER, 'budget 42', undefined, { type: MessageType.COMPACTION })
		];

		expect(buildArchiveRecall(records, 'budget 42')).toBeNull();
	});

	it('bounds the number and excerpt size of retrieved sources', () => {
		const records = Array.from({ length: 6 }, (_, index) =>
			message(`record-${index}`, MessageRole.USER, `token ${index} ` + 'x'.repeat(2_000))
		);
		const recall = buildArchiveRecall(records, 'token x', { limit: 2, maxCharsPerSource: 100 });

		expect(recall?.match(/\[local chat record id=/g)).toHaveLength(2);
		expect(recall).not.toContain('[source id=');
		const excerpts = recall?.split('\n\n').slice(1) ?? [];

		expect(excerpts).toHaveLength(2);
		for (const excerpt of excerpts) {
			expect(excerpt.split('\n')[1]?.length).toBeLessThanOrEqual(102);
		}
	});

	it('returns null when the prompt has no searchable terms or no match', () => {
		const records = [message('a', MessageRole.USER, 'unrelated memory')];

		expect(buildArchiveRecall(records, 'it is what it is')).toBeNull();
		expect(buildArchiveRecall(records, 'distinctive absent token')).toBeNull();
	});
});

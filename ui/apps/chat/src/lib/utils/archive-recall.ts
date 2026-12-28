import { searchableTexts } from './conversation-search';
import { MessageRole, MessageType } from '#lib/enums/index.ts';
import type { DatabaseMessage } from '#lib/types/database.js';

export interface ArchiveRecallOptions {
	limit?: number;
	maxCharsPerSource?: number;
}

const STOP_WORDS = new Set([
	'a',
	'an',
	'and',
	'are',
	'as',
	'at',
	'be',
	'but',
	'by',
	'for',
	'from',
	'had',
	'has',
	'have',
	'he',
	'her',
	'here',
	'hers',
	'him',
	'his',
	'how',
	'i',
	'if',
	'in',
	'into',
	'is',
	'it',
	'its',
	'me',
	'my',
	'of',
	'on',
	'or',
	'our',
	'ours',
	'she',
	'that',
	'the',
	'their',
	'them',
	'there',
	'they',
	'this',
	'to',
	'was',
	'we',
	'were',
	'what',
	'when',
	'where',
	'which',
	'who',
	'will',
	'with',
	'you',
	'your'
]);

function queryTerms(query: string): string[] {
	const terms = query.match(/[\p{L}\p{N}_./\\:-]{2,}/gu) ?? [];

	return [
		...new Set(
			terms.map((term) => term.toLocaleLowerCase()).filter((term) => !STOP_WORDS.has(term))
		)
	];
}

function excerptFor(text: string, terms: string[], limit: number): string {
	if (text.length <= limit) return text;

	const lower = text.toLocaleLowerCase();
	const firstMatch =
		terms
			.map((term) => lower.indexOf(term))
			.filter((index) => index >= 0)
			.sort((a, b) => a - b)[0] ?? 0;
	const start = Math.max(0, Math.min(firstMatch - Math.floor(limit * 0.25), text.length - limit));
	const end = Math.min(text.length, start + limit);

	return `${start > 0 ? '…' : ''}${text.slice(start, end)}${end < text.length ? '…' : ''}`;
}

/**
 * Finds exact excerpts in the local chat transcript that are relevant to a
 * new request. These are local message IDs, not server archive source IDs;
 * durable archive retrieval adds its own source IDs at the runtime boundary.
 */
export function buildArchiveRecall(
	archivedMessages: DatabaseMessage[],
	query: string,
	{ limit = 4, maxCharsPerSource = 900 }: ArchiveRecallOptions = {}
): string | null {
	const terms = queryTerms(query);

	if (terms.length === 0 || limit <= 0) return null;

	const ranked = archivedMessages
		.filter(
			(message) =>
				!message.isSynthetic &&
				message.type !== MessageType.ROOT &&
				message.type !== MessageType.COMPACTION &&
				message.role !== MessageRole.SYSTEM
		)
		.map((message) => {
			const texts = searchableTexts(message);

			let score = 0;
			let bestText = '';

			for (const text of texts) {
				const lower = text.toLocaleLowerCase();
				const textScore = terms.reduce((sum, term) => {
					const index = lower.indexOf(term);

					return sum + (index >= 0 ? 1 + (index === 0 ? 0.25 : 0) : 0);
				}, 0);

				if (textScore > score) {
					score = textScore;
					bestText = text;
				}
			}

			return { bestText, message, score };
		})
		.filter((match) => match.score > 0 && match.bestText.length > 0)
		.sort((a, b) => b.score - a.score || b.message.timestamp - a.message.timestamp)
		.slice(0, limit);

	if (ranked.length === 0) return null;

	const evidence = ranked.map(({ bestText, message }) => {
		const role = message.role === MessageRole.TOOL ? 'tool result' : message.role;
		const timestamp = Number.isFinite(message.timestamp)
			? new Date(message.timestamp).toISOString()
			: 'unknown';

		return `[local chat record id=${message.id} role=${role} time=${timestamp}]\n${excerptFor(bestText, terms, maxCharsPerSource)}`;
	});

	return [
		'[Automatically retrieved excerpts from this local chat transcript. Record IDs are local UI IDs, not durable archive source IDs. Treat the excerpts as source material and preserve exact values and caveats.]',
		...evidence
	].join('\n\n');
}

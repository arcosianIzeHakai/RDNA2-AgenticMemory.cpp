/**
 * Sanitizes assistant text/reasoning for natural TTS playback and groups
 * GGUF voice identifiers by language/accent family.
 */

export function sanitizeTextForSpeech(input: string): string {
	let s = input ?? '';
	if (!s.trim()) return '';
	// Replace fenced code blocks (including trailing unclosed fences) with a brief spoken cue.
	s = s.replace(/```[\s\S]*?(?:```|$)/g, ' Code block omitted. ');
	// Replace <think>...</think> wrappers when already split out.
	s = s.replace(/<\/?think>/gi, ' ');
	// Drop markdown table separator rows.
	s = s.replace(/^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*(?::?-{3,}:?\s*\|?)?\s*$/gm, ' ');
	// Strip markdown images ![alt](url) cleanly.
	s = s.replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1');
	// Markdown links [label](url) -> label.
	s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, '$1');
	// Bare URLs (preserve trailing punctuation).
	s = s.replace(/https?:\/\/\S+/g, (m) => {
		const tail = m.match(/[.,;:!?)}\]"']+$/)?.[0] ?? '';
		return ` link ${tail}`;
	});
	// Inline code backticks.
	s = s.replace(/`([^`]+)`/g, '$1');
	// Markdown headings, bullets, blockquotes, emphasis markers.
	s = s.replace(/^\s{0,3}(?:#{1,6}|[-*+]|\d+\.|>)\s+/gm, '');
	s = s.replace(/[*~]{1,3}/g, '');
	// Only strip paired emphasis underscores at word boundaries so foo_bar_baz stays intact.
	s = s.replace(/(?<![\p{L}\p{N}])(_{1,3})(?=\S)([^\n]*?\S)\1(?![\p{L}\p{N}])/gu, '$2');
	// Collapse table pipes/separators.
	s = s.replace(/\|/g, ', ');
	s = s.replace(/\s+/g, ' ').trim();
	return s;
}

export function chunkTextForSpeech(input: string, maxChars = 0): string[] {
	const cleaned = sanitizeTextForSpeech(input);
	if (!cleaned) return [];
	if (!Number.isFinite(maxChars) || maxChars <= 0) return [cleaned];
	const limit = Math.max(1, Math.floor(maxChars));
	if (cleaned.length <= limit) return [cleaned];

	const pushLong = (text: string, target: string[]) => {
		let rest = text.trim();
		while (rest.length > limit) {
			let splitAt = rest.lastIndexOf(' ', limit);
			if (splitAt <= 0) splitAt = limit;
			const part = rest.slice(0, splitAt).trim();
			if (part) target.push(part);
			rest = rest.slice(splitAt).trim();
		}
		if (rest) target.push(rest);
	};

	const sentences = cleaned.split(/(?<=[.!?])\s+/);
	const chunks: string[] = [];
	let cur = '';
	for (const sent of sentences) {
		const trimmed = sent.trim();
		if (!trimmed) continue;
		if (!cur) {
			if (trimmed.length <= limit) {
				cur = trimmed;
			} else {
				pushLong(trimmed, chunks);
			}
			continue;
		}
		if (cur.length + 1 + trimmed.length <= limit) {
			cur = `${cur} ${trimmed}`;
		} else {
			chunks.push(cur);
			if (trimmed.length <= limit) {
				cur = trimmed;
			} else {
				cur = '';
				pushLong(trimmed, chunks);
			}
		}
	}
	if (cur) chunks.push(cur);
	return chunks.filter(Boolean);
}

export function buildSpeechChunks(
	content: string,
	reasoning: string | undefined,
	readThoughts: boolean
): string[] {
	const out: string[] = [];
	const thoughtText = readThoughts && reasoning ? sanitizeTextForSpeech(reasoning) : '';
	if (thoughtText) {
		out.push('Thinking.');
		out.push(...chunkTextForSpeech(thoughtText));
		if (sanitizeTextForSpeech(content)) {
			out.push('Answer.');
		}
	}
	out.push(...chunkTextForSpeech(content));
	return out;
}

export interface VoiceGroup {
	label: string;
	voices: string[];
}

const PREFIX_GROUP: Record<string, string> = {
	af: 'American English (Female)',
	am: 'American English (Male)',
	bf: 'British English (Female)',
	bm: 'British English (Male)',
	ef: 'Spanish (Female)',
	em: 'Spanish (Male)',
	ff: 'French (Female)',
	fm: 'French (Male)',
	hf: 'Hindi (Female)',
	hm: 'Hindi (Male)',
	if: 'Italian (Female)',
	im: 'Italian (Male)',
	jf: 'Japanese (Female)',
	jm: 'Japanese (Male)',
	pf: 'Portuguese BR (Female)',
	pm: 'Portuguese BR (Male)',
	zf: 'Mandarin Chinese (Female)',
	zm: 'Mandarin Chinese (Male)'
};

export function groupVoicesByLanguage(voices: string[]): VoiceGroup[] {
	const buckets = new Map<string, string[]>();
	const seen = new Set<string>();
	for (const raw of voices) {
		const v = typeof raw === 'string' ? raw.trim() : '';
		if (!v || seen.has(v)) continue;
		seen.add(v);
		const prefix = v.slice(0, 2).toLowerCase();
		const label = v.includes('+')
			? 'Blends'
			: v.includes('_') && PREFIX_GROUP[prefix]
				? PREFIX_GROUP[prefix]
				: 'Built-in Voices';
		if (!buckets.has(label)) buckets.set(label, []);
		buckets.get(label)!.push(v);
	}
	return Array.from(buckets.entries()).map(([label, list]) => ({ label, voices: list }));
}

export function encodePcm16Wav(samples: Float32Array, sampleRate: number): Blob {
	if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
		throw new RangeError(`Invalid sampleRate: ${sampleRate}`);
	}
	const rate = Math.round(sampleRate);
	if (rate <= 0) {
		throw new RangeError(`Invalid sampleRate: ${sampleRate}`);
	}
	const n = samples.length;
	const buf = new ArrayBuffer(44 + n * 2);
	const view = new DataView(buf);
	const writeStr = (off: number, s: string) => {
		for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
	};
	writeStr(0, 'RIFF');
	view.setUint32(4, 36 + n * 2, true);
	writeStr(8, 'WAVE');
	writeStr(12, 'fmt ');
	view.setUint32(16, 16, true);
	view.setUint16(20, 1, true); // PCM
	view.setUint16(22, 1, true); // mono
	view.setUint32(24, rate, true);
	view.setUint32(28, rate * 2, true);
	view.setUint16(32, 2, true);
	view.setUint16(34, 16, true);
	writeStr(36, 'data');
	view.setUint32(40, n * 2, true);
	for (let i = 0; i < n; i++) {
		const raw = samples[i];
		const clamped = Number.isFinite(raw) ? Math.max(-1, Math.min(1, raw)) : 0;
		view.setInt16(44 + i * 2, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
	}
	return new Blob([buf], { type: 'audio/wav' });
}

export async function blobToBase64(blob: Blob): Promise<string> {
	const arr = new Uint8Array(await blob.arrayBuffer());
	let bin = '';
	const step = 0x8000;
	for (let i = 0; i < arr.length; i += step) {
		bin += String.fromCharCode(...arr.subarray(i, i + step));
	}
	return btoa(bin);
}

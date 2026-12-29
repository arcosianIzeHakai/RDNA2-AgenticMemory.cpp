/**
 * Sanitizes assistant text/reasoning for natural TTS playback and groups
 * GGUF voice identifiers by language/accent family.
 */

export function sanitizeTextForSpeech(input: string): string {
	let s = input ?? '';
	if (!s.trim()) return '';
	// Replace fenced code blocks with a brief spoken cue.
	s = s.replace(/```[\s\S]*?```/g, ' Code block omitted. ');
	// Replace <think>...</think> wrappers when already split out.
	s = s.replace(/<\/?think>/gi, ' ');
	// Markdown links [label](url) -> label.
	s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, '$1');
	// Bare URLs.
	s = s.replace(/https?:\/\/\S+/g, ' link ');
	// Inline code backticks.
	s = s.replace(/`([^`]+)`/g, '$1');
	// Markdown headings, bullets, blockquotes, emphasis markers.
	s = s.replace(/^\s{0,3}(?:#{1,6}|[-*+]|\d+\.|>)\s+/gm, '');
	s = s.replace(/[*_~]{1,3}/g, '');
	// Collapse table pipes/separators.
	s = s.replace(/\|/g, ', ');
	s = s.replace(/\s+/g, ' ').trim();
	return s;
}

export function chunkTextForSpeech(input: string, maxChars = 240): string[] {
	const cleaned = sanitizeTextForSpeech(input);
	if (!cleaned) return [];
	if (cleaned.length <= maxChars) return [cleaned];

	const sentences = cleaned.split(/(?<=[.!?])\s+/);
	const chunks: string[] = [];
	let cur = '';
	for (const sent of sentences) {
		const trimmed = sent.trim();
		if (!trimmed) continue;
		if (!cur) {
			if (trimmed.length <= maxChars) {
				cur = trimmed;
			} else {
				for (let i = 0; i < trimmed.length; i += maxChars) {
					chunks.push(trimmed.slice(i, i + maxChars).trim());
				}
			}
			continue;
		}
		if (cur.length + 1 + trimmed.length <= maxChars) {
			cur = `${cur} ${trimmed}`;
		} else {
			chunks.push(cur);
			cur = trimmed.length <= maxChars ? trimmed : '';
			if (!cur) {
				for (let i = 0; i < trimmed.length; i += maxChars) {
					chunks.push(trimmed.slice(i, i + maxChars).trim());
				}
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
	for (const v of voices) {
		const prefix = v.slice(0, 2).toLowerCase();
		const label = v.includes('_') && PREFIX_GROUP[prefix] ? PREFIX_GROUP[prefix] : 'Built-in Voices';
		if (!buckets.has(label)) buckets.set(label, []);
		buckets.get(label)!.push(v);
	}
	return Array.from(buckets.entries()).map(([label, list]) => ({ label, voices: list }));
}

export function encodePcm16Wav(samples: Float32Array, sampleRate: number): Blob {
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
	view.setUint32(24, sampleRate, true);
	view.setUint32(28, sampleRate * 2, true);
	view.setUint16(32, 2, true);
	view.setUint16(34, 16, true);
	writeStr(36, 'data');
	view.setUint32(40, n * 2, true);
	for (let i = 0; i < n; i++) {
		const clamped = Math.max(-1, Math.min(1, samples[i]));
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

/** Read the worker's uncompressed 24-bit bottom-up AVI container + optional PCM16 audio stream. */
export function readMediaAvi(bytes) {
	const data = new Uint8Array(bytes);
	const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
	const tag = (i) => String.fromCharCode(...data.subarray(i, i + 4));
	const u32 = (i) => view.getUint32(i, true);
	const u16 = (i) => view.getUint16(i, true);

	if (data.length < 12 || tag(0) !== 'RIFF' || tag(8) !== 'AVI ' || u32(4) + 8 > data.length) {
		throw new Error('Invalid AVI container.');
	}

	let fps = 0, height = 0, width = 0;
	let currentStream = '';
	let audioFormat = null;

	const frames = [];
	const audioChunks = [];

	let audioBytes = 0;

	function scan(start, end, depth) {
		if (depth > 5) throw new Error('Invalid AVI nesting.');

		for (let at = start; at + 8 <= end;) {
			const body = at + 8, name = tag(at), size = u32(at + 4), next = body + size;

			if (next > end || next > data.length) throw new Error('Truncated AVI chunk.');

			if (name === 'LIST' && size >= 4) {
				const listType = tag(body);

				if (listType === 'strl') currentStream = '';

				scan(body + 4, next, depth + 1);

				if (listType === 'strl') currentStream = '';
			} else if (name === 'strh' && size >= 32) {
				const stype = tag(body);

				currentStream = stype;

				if (stype === 'vids') {
					const rate = u32(body + 24), scale = u32(body + 20);

					if (scale) fps = rate / scale;
				}
			} else if (name === 'strf') {
				if (currentStream === 'vids' && size >= 40) {
					if (u32(body) !== 40 || u16(body + 12) !== 1 || u16(body + 14) !== 24 || u32(body + 16) !== 0) {
						throw new Error('Unsupported AVI format.');
					}

					width = u32(body + 4);
					height = u32(body + 8);
				} else if (currentStream === 'auds' && size >= 16) {
					const wFormatTag = u16(body);
					const channels = u16(body + 2);
					const sampleRate = u32(body + 4);
					const blockAlign = u16(body + 12);
					const bitsPerSample = u16(body + 14);

					if (wFormatTag === 1 && bitsPerSample === 16 && channels >= 1 && channels <= 8 && sampleRate >= 8000 && sampleRate <= 192000) {
						audioFormat = { bitsPerSample, blockAlign: blockAlign || channels * 2, channels, sampleRate };
					}
				}
			} else if (name === '00db') {
				frames.push({ offset: body, size });
			} else if (name === '01wb' && size > 0) {
				audioChunks.push({ offset: body, size });
				audioBytes += size;
			}

			at = next + (size & 1);
		}
	}
	scan(12, u32(4) + 8, 0);

	if (!width || !height || width > 4096 || height > 4096 || !fps || fps > 120 || !frames.length) {
		throw new Error('Invalid AVI dimensions or timing.');
	}

	const stride = (width * 3 + 3) & ~3;

	if (frames.some((f) => f.size !== stride * height)) throw new Error('Invalid AVI frame size.');

	let audio = null;

	if (audioFormat && audioBytes > 0) {
		const pcm = new Uint8Array(audioBytes);

		let pos = 0;

		for (const c of audioChunks) {
			pcm.set(data.subarray(c.offset, c.offset + c.size), pos);
			pos += c.size;
		}
		const alignedBytes = pcm.length - (pcm.length % audioFormat.blockAlign);
		const pcmAligned = alignedBytes === pcm.length ? pcm : pcm.subarray(0, alignedBytes);
		const sampleFrames = Math.floor(pcmAligned.length / audioFormat.blockAlign);

		audio = {
			bitsPerSample: audioFormat.bitsPerSample,
			blockAlign: audioFormat.blockAlign,
			channels: audioFormat.channels,
			durationSeconds: sampleFrames / audioFormat.sampleRate,
			pcmBytes: pcmAligned,
			sampleFrames,
			sampleRate: audioFormat.sampleRate
		};
	}

	return { audio, data, fps, frames, height, stride, width };
}

/** Build a standard RIFF/WAVE PCM16 buffer from parsed AVI audio so browsers can play it with sound. */
export function buildMediaAviWav(avi) {
	const audio = avi?.audio;

	if (!audio || !audio.pcmBytes || audio.pcmBytes.length === 0) return null;

	const pcm = audio.pcmBytes;
	const out = new ArrayBuffer(44 + pcm.length);
	const view = new DataView(out);
	const bytes = new Uint8Array(out);
	const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) bytes[off + i] = s.charCodeAt(i); };
	const byteRate = audio.sampleRate * audio.blockAlign;

	writeStr(0, 'RIFF');
	view.setUint32(4, 36 + pcm.length, true);
	writeStr(8, 'WAVE');
	writeStr(12, 'fmt ');
	view.setUint32(16, 16, true);
	view.setUint16(20, 1, true); // PCM
	view.setUint16(22, audio.channels, true);
	view.setUint32(24, audio.sampleRate, true);
	view.setUint32(28, byteRate, true);
	view.setUint16(32, audio.blockAlign, true);
	view.setUint16(34, audio.bitsPerSample, true);
	writeStr(36, 'data');
	view.setUint32(40, pcm.length, true);
	bytes.set(pcm, 44);

	return out;
}

export function paintMediaAvi(avi, frame, rgba) {
	const offset = avi.frames[frame].offset;

	for (let y = 0; y < avi.height; y++) {
		for (let x = 0; x < avi.width; x++) {
			const src = offset + (avi.height - 1 - y) * avi.stride + x * 3;
			const dst = (y * avi.width + x) * 4;

			rgba[dst] = avi.data[src + 2]; rgba[dst + 1] = avi.data[src + 1];
			rgba[dst + 2] = avi.data[src]; rgba[dst + 3] = 255;
		}
	}
}

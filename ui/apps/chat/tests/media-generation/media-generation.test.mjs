import { strict as assert } from 'node:assert';
import { test } from 'node:test';
import {
	mediaArtifacts, mediaJob, mediaPreview, mediaProfiles, mediaReceipt, mediaRequest, mediaTerminal
} from '../../src/lib/utils/media-generation.mjs';

test('profiles and status ignore malformed responses', () => {
	assert.deepEqual(mediaProfiles({ profiles: [null, { id: 'x', kind: 'image' }, { id: 'bad' }] }), [{ id: 'x', kind: 'image' }]);
	assert.equal(mediaJob({ job: { id: 'x' } }), null);
	const job = mediaJob({ job: { id: 'x', state: 'completed', artifacts: [{ mime: 'image/png' }] } });
	assert.equal(mediaArtifacts(job).length, 1);
	assert.equal(mediaTerminal(job.state), true);
	assert.equal(mediaTerminal('restoring'), false);
});

test('replay uses explicit seed and fresh variation omits it', () => {
	assert.deepEqual(mediaRequest('p', ' hello ', { seed: 0, replay: true }), { profile_id: 'p', prompt: 'hello', replay: true, seed: 0 });
	assert.deepEqual(mediaRequest('p', 'hello'), { profile_id: 'p', prompt: 'hello', replay: false });
	assert.throws(() => mediaRequest('p', 'hello', { replay: true }));
	assert.equal(mediaReceipt({ job_id: 'abc' }), 'abc');
});

test('preview accepts only verified response types', () => {
	assert.equal(mediaPreview({ ok: true, mime: 'image/png', data_base64: 'AA==' }), 'data:image/png;base64,AA==');
	assert.equal(mediaPreview({ ok: true, mime: 'text/html', data_base64: 'AA==' }), null);
	assert.equal(mediaPreview({ ok: false, mime: 'image/png', data_base64: 'AA==' }), null);
});

import { readMediaAvi, buildMediaAviWav, paintMediaAvi } from '../../src/lib/utils/media-avi.mjs';
import { mediaOptions } from '../../src/lib/utils/media-generation.mjs';

function chunk(name, body) {
	const header = Buffer.alloc(8);
	header.write(name, 0);
	header.writeUInt32LE(body.length, 4);
	return Buffer.concat([header, body, ...(body.length % 2 ? [Buffer.alloc(1)] : [])]);
}
function list(name, ...children) {
	return chunk('LIST', Buffer.concat([Buffer.from(name), ...children]));
}
function aviFixture() {
	const stream = Buffer.alloc(56);
	stream.write('vids'); stream.write('DIB ', 4);
	stream.writeUInt32LE(1, 20); stream.writeUInt32LE(2, 24);
	const format = Buffer.alloc(40);
	format.writeUInt32LE(40, 0); format.writeUInt32LE(1, 4); format.writeUInt32LE(2, 8);
	format.writeUInt16LE(1, 12); format.writeUInt16LE(24, 14);
	// Bottom row blue, top row red, each padded to a four-byte stride.
	const frame = Buffer.from([255, 0, 0, 0, 0, 0, 255, 0]);
	const body = Buffer.concat([Buffer.from('AVI '), list('hdrl', list('strl', chunk('strh', stream), chunk('strf', format))), list('movi', chunk('00db', frame))]);
	const header = Buffer.alloc(8); header.write('RIFF'); header.writeUInt32LE(body.length, 4);
	const bytes = Buffer.concat([header, body]);
	return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}
test('worker AVI decodes bottom-up BGR frames and rejects truncation', () => {
	const bytes = aviFixture();
	const avi = readMediaAvi(bytes);
	assert.equal(avi.fps, 2);
	assert.equal(avi.audio, null);
	const pixels = new Uint8ClampedArray(8);
	paintMediaAvi(avi, 0, pixels);
	assert.deepEqual([...pixels], [255, 0, 0, 255, 0, 0, 255, 255]);
	assert.throws(() => readMediaAvi(bytes.slice(0, -1)));
});
test('worker AVI extracts PCM16 audio stream and builds valid WAV header', () => {
	const vstream = Buffer.alloc(56);
	vstream.write('vids'); vstream.write('DIB ', 4);
	vstream.writeUInt32LE(1, 20); vstream.writeUInt32LE(2, 24);
	const vformat = Buffer.alloc(40);
	vformat.writeUInt32LE(40, 0); vformat.writeUInt32LE(1, 4); vformat.writeUInt32LE(2, 8);
	vformat.writeUInt16LE(1, 12); vformat.writeUInt16LE(24, 14);
	const astream = Buffer.alloc(56);
	astream.write('auds');
	astream.writeUInt32LE(4, 20); astream.writeUInt32LE(48000 * 4, 24);
	const aformat = Buffer.alloc(18);
	aformat.writeUInt16LE(1, 0); // PCM
	aformat.writeUInt16LE(2, 2); // stereo
	aformat.writeUInt32LE(48000, 4);
	aformat.writeUInt32LE(48000 * 4, 8);
	aformat.writeUInt16LE(4, 12);
	aformat.writeUInt16LE(16, 14);
	const frame = Buffer.from([255, 0, 0, 0, 0, 0, 255, 0]);
	const pcm = Buffer.from([0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04, 0x00]);
	const body = Buffer.concat([
		Buffer.from('AVI '),
		list('hdrl',
			list('strl', chunk('strh', vstream), chunk('strf', vformat)),
			list('strl', chunk('strh', astream), chunk('strf', aformat))),
		list('movi', chunk('00db', frame), chunk('01wb', pcm))
	]);
	const header = Buffer.alloc(8); header.write('RIFF'); header.writeUInt32LE(body.length, 4);
	const bytes = Buffer.concat([header, body]);
	const avi = readMediaAvi(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
	assert.ok(avi.audio);
	assert.equal(avi.audio.sampleRate, 48000);
	assert.equal(avi.audio.channels, 2);
	assert.equal(avi.audio.sampleFrames, 2);
	const wavBuf = buildMediaAviWav(avi);
	assert.ok(wavBuf);
	const wav = Buffer.from(wavBuf);
	assert.equal(wav.subarray(0, 4).toString(), 'RIFF');
	assert.equal(wav.subarray(8, 12).toString(), 'WAVE');
	assert.equal(wav.readUInt32LE(24), 48000);
	assert.equal(wav.readUInt16LE(22), 2);
	assert.equal(wav.readUInt32LE(40), pcm.length);
	assert.deepEqual([...wav.subarray(44)], [...pcm]);
});
test('options use only supported fields and validate dimensions', () => {
	assert.deepEqual(mediaOptions({ width: '512', fps: '16', other: 'x' }, 'image'), { width: 512 });
	assert.deepEqual(mediaOptions({ fps: '16', guidance: '3.5' }, 'video'), { guidance: 3.5, fps: 16 });
	assert.throws(() => mediaOptions({ width: '-1' }, 'image'));
});
import { loadMediaAvi } from '../../src/lib/utils/media-generation.mjs';
test('chunked video loading validates ranges and reconstructs bytes', async () => {
	const data = Buffer.from([1, 2, 3, 4]);
	const result = await loadMediaAvi(async (offset) => {
		const next = Math.min(offset + 2, data.length);
		return { ok: true, mime: 'video/x-msvideo', offset, next_offset: next, total_bytes: data.length, data_base64: data.subarray(offset, next).toString('base64') };
	});
	assert.deepEqual([...new Uint8Array(result)], [...data]);
	await assert.rejects(() => loadMediaAvi(async () => ({ ok: false })));
});
test('reference images are retained in generation and replay options', () => {
	const values = mediaOptions({ reference_image: ' D:\\images\\input.png ' }, 'image');
	assert.equal(values.reference_image, 'D:\\images\\input.png');
	assert.equal(mediaRequest('p', 'hello', { seed: 12, replay: true, values }).reference_image, values.reference_image);
});

import {
	mediaActions,
	mediaActionPlaceholder,
	mediaDefaults,
	mediaKindFromOp,
	mediaProfileCapabilities,
	mediaProfilesForCapability,
	mediaValidateActionFields
} from '../../src/lib/utils/media-generation.mjs';

test('profile capabilities classify image, plain video, S2V, joint, audio, speech', () => {
	assert.deepEqual(mediaProfileCapabilities({ id: 'f', kind: 'image' }), ['image']);
	assert.deepEqual(mediaProfileCapabilities({ id: 'ti2v-named-s2v-ltx', kind: 'video' }), ['video']);
	assert.deepEqual(
		mediaProfileCapabilities({ id: 'wan22-s2v-14b', kind: 'video', audio_encoder_path: 'D:/m/aenc.gguf' }),
		['video_audio_conditioned']
	);
	assert.deepEqual(
		mediaProfileCapabilities({ id: 'ltx23', kind: 'video', audio_vae_path: 'D:/m/avae.gguf' }),
		['video_audio_joint']
	);
	assert.deepEqual(mediaProfileCapabilities({ id: 'sa3', kind: 'audio', capabilities: ['audio'] }), ['audio']);
	assert.deepEqual(mediaProfileCapabilities({ id: 'tts', kind: 'speech' }), ['speech']);
});

test('actions and defaults parse server catalog and filter compatible valid profiles', () => {
	const payload = {
		ok: true,
		profiles: [
			{ id: 'img-ok', kind: 'image', valid: true, capabilities: ['image'] },
			{ id: 'img-bad', kind: 'image', valid: false, capabilities: ['image'] },
			{ id: 's2v', kind: 'video', valid: true, capabilities: ['video', 'video_audio_conditioned'] },
			{ id: 'ltx', kind: 'video', valid: true, capabilities: ['video', 'video_audio_joint'] }
		],
		actions: [
			{ id: 'create_video_from_audio', label: 'Create video from audio', capability: 'video_audio_conditioned', op: 'media.generate_video', required_fields: ['prompt', 'reference_image', 'ref_audio'], optional_fields: ['fps'], default_profile: 's2v', available: true },
			null,
			{ id: 'bad' }
		],
		defaults: { image: 'img-ok', video_audio_conditioned: 's2v', bad: 123 }
	};
	assert.equal(mediaProfilesForCapability(payload.profiles, 'image', true).length, 1);
	assert.equal(mediaProfilesForCapability(payload.profiles, 'video_audio_conditioned', true)[0].id, 's2v');
	assert.equal(mediaProfilesForCapability(payload.profiles, 'video_audio_joint', true)[0].id, 'ltx');
	const acts = mediaActions(payload);
	assert.equal(acts.length, 1);
	assert.equal(acts[0].available, true);
	assert.equal(acts[0].op, 'media.generate_video');
	assert.deepEqual(mediaDefaults(payload), { image: 'img-ok', video_audio_conditioned: 's2v' });
	assert.equal(mediaKindFromOp('media.generate_speech'), 'speech');
	assert.equal(mediaKindFromOp('media.generate_audio'), 'audio');
	assert.match(mediaActionPlaceholder(acts[0]), /driving WAV/i);
});

test('mediaValidateActionFields enforces prompt and required S2V inputs', () => {
	const s2v = { required_fields: ['prompt', 'reference_image', 'ref_audio'] };
	assert.match(mediaValidateActionFields(s2v, '   ', {}), /prompt/i);
	assert.match(mediaValidateActionFields(s2v, 'hello', { ref_audio: 'a.wav' }), /reference_image/i);
	assert.match(mediaValidateActionFields(s2v, 'hello', { reference_image: 'i.png' }), /ref_audio/i);
	assert.equal(mediaValidateActionFields(s2v, 'hello', { reference_image: 'i.png', ref_audio: 'a.wav' }), '');
});

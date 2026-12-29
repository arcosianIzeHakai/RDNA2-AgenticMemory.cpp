/** Read only the fields used by the media UI. Unknown responses fail closed. */
export const MEDIA_CAPABILITIES = [
	'image',
	'video',
	'video_audio_conditioned',
	'video_audio_joint',
	'audio',
	'speech'
];

export const MEDIA_CAPABILITY_LABELS = {
	audio: 'Audio / music / SFX',
	image: 'Image generation',
	speech: 'Speech / TTS narration',
	video: 'Video generation',
	video_audio_conditioned: 'Video from audio (S2V)',
	video_audio_joint: 'Video + audio (joint)'
};

export function mediaRecord(value) {
	return value !== null && typeof value === 'object' && !Array.isArray(value) ? value : {};
}

export function mediaProfileCapabilities(profile) {
	const p = mediaRecord(profile);

	if (Array.isArray(p.capabilities) && p.capabilities.length > 0) {
		return p.capabilities.filter((c) => typeof c === 'string' && c.length > 0);
	}

	const kind = typeof p.kind === 'string' ? p.kind : '';

	if (!['image', 'video', 'audio', 'speech', 'stt'].includes(kind)) return [];

	if (kind === 'video') {
		const hasAudioEnc = typeof p.audio_encoder_path === 'string' && p.audio_encoder_path.trim().length > 0;
		const hasAudioVae = typeof p.audio_vae_path === 'string' && p.audio_vae_path.trim().length > 0;
		const hasEmbConn = typeof p.embeddings_connectors_path === 'string' && p.embeddings_connectors_path.trim().length > 0;
		const caps = [];

		if (hasAudioEnc) caps.push('video_audio_conditioned');

		if (hasAudioVae || hasEmbConn) caps.push('video_audio_joint');

		if (caps.length === 0) caps.push('video');

		return caps;
	}

	return [kind];
}

export function mediaProfiles(value) {
	const root = mediaRecord(value);

	if (!Array.isArray(root.profiles)) return [];

	return root.profiles
		.map(mediaRecord)
		.filter((p) => typeof p.id === 'string' && ['image', 'video', 'audio', 'speech', 'stt'].includes(p.kind));
}

export function mediaProfilesForCapability(profiles, capability, onlyValid = false) {
	if (!Array.isArray(profiles) || !capability) return [];

	return profiles.filter((p) => {
		if (onlyValid && p.valid === false) return false;

		return mediaProfileCapabilities(p).includes(capability);
	});
}

export function mediaActions(value) {
	const root = mediaRecord(value);

	if (!Array.isArray(root.actions)) return [];

	return root.actions
		.map(mediaRecord)
		.filter((a) => typeof a.id === 'string' && typeof a.capability === 'string' && typeof a.op === 'string')
		.map((a) => ({
			...a,
			available: a.available === true,
			default_profile: typeof a.default_profile === 'string' ? a.default_profile : '',
			icon: typeof a.icon === 'string' ? a.icon : a.capability,
			label: typeof a.label === 'string' && a.label ? a.label : a.id,
			optional_fields: Array.isArray(a.optional_fields) ? a.optional_fields.filter((f) => typeof f === 'string') : [],
			output_mime: Array.isArray(a.output_mime) ? a.output_mime.filter((m) => typeof m === 'string') : [],
			required_fields: Array.isArray(a.required_fields) ? a.required_fields.filter((f) => typeof f === 'string') : ['prompt']
		}));
}

export function mediaDefaults(value) {
	const root = mediaRecord(value);
	const raw = mediaRecord(root.defaults);
	const out = {};

	for (const [key, val] of Object.entries(raw)) {
		if (typeof val === 'string') out[key] = val;
	}

	return out;
}

export function mediaActionPlaceholder(action) {
	const cap = typeof action === 'string' ? action : action?.capability ?? '';

	switch (cap) {
		case 'image': return 'Describe the image to generate…';
		case 'video': return 'Describe the video scene to generate…';
		case 'video_audio_conditioned': return 'Describe the talking/audio-driven video (set reference image and driving WAV below)…';
		case 'video_audio_joint': return 'Describe the video + audio scene to generate…';
		case 'audio': return 'Describe the music or sound effect to generate…';
		case 'speech': return 'Enter the text to speak aloud…';
		default: return 'Describe the media to generate…';
	}
}

export function mediaValidateActionFields(action, prompt, fields = {}) {
	const required = Array.isArray(action?.required_fields) ? action.required_fields : ['prompt'];

	if (!String(prompt ?? '').trim()) return 'Enter a prompt first.';

	for (const key of required) {
		if (key === 'prompt') continue;

		if (!String(fields[key] ?? '').trim()) {
			if (key === 'ref_audio') return 'A driving WAV file path (ref_audio) is required for this action.';

			if (key === 'reference_image') return 'A reference image path (reference_image) is required for this action.';

			return `Field "${key}" is required.`;
		}
	}

	return '';
}

export function mediaKindFromOp(op) {
	if (typeof op !== 'string') return 'image';

	if (op.endsWith('_video')) return 'video';

	if (op.endsWith('_audio')) return 'audio';

	if (op.endsWith('_speech')) return 'speech';

	return 'image';
}

export function mediaJob(value) {
	const root = mediaRecord(value);
	const job = mediaRecord(root.job);

	return typeof job.id === 'string' && typeof job.state === 'string' ? job : null;
}

export function mediaReceipt(value) {
	const root = mediaRecord(value);

	return typeof root.job_id === 'string' ? root.job_id : '';
}

export function mediaArtifacts(job) {
	return Array.isArray(job?.artifacts)
		? job.artifacts.map(mediaRecord).filter((a) => typeof a.mime === 'string')
		: [];
}

export function mediaPreview(value) {
	const root = mediaRecord(value);

	if (root.ok !== true || typeof root.data_base64 !== 'string' ||
		!['image/png', 'image/jpeg', 'image/webp', 'video/mp4', 'video/webm', 'video/x-msvideo',
			'audio/wav', 'audio/x-wav', 'audio/mpeg', 'audio/ogg'].includes(root.mime)) return null;

	return 'data:' + root.mime + ';base64,' + root.data_base64;
}

export function mediaTerminal(state) {
	return ['completed', 'succeeded', 'failed', 'cancelled', 'canceled', 'error'].includes(state);
}

export function mediaRequest(profileId, prompt, options = {}) {
	const request = { profile_id: profileId, prompt: prompt.trim(), replay: options.replay === true };

	for (const key of [
		'width', 'height', 'steps', 'sampler', 'scheduler', 'guidance', 'video_frames', 'fps',
		'negative_prompt', 'reference_image', 'ref_audio',
		'duration_seconds', 'speaker', 'language', 'instruct', 'text',
		'latent_interp_2x', 'latent_interp_alpha', 'latent_interp_mode', 'interp_flow_scale', 'interp_rife_weights'
	]) {
		if (options.values?.[key] !== undefined) request[key] = options.values[key];
	}

	if (Number.isSafeInteger(options.seed) && options.seed >= 0) request.seed = options.seed;

	if (request.replay && request.seed === undefined) throw new Error('Replay requires an explicit seed.');

	return request;
}

export function mediaReceiptFromText(text) {
	try { return mediaReceipt(JSON.parse(text || '')); }
	catch { return ''; }
}

export function mediaOptions(fields, kind) {
	if (kind === 'stt') return {};
	const result = {};
	const isAudio = kind === 'audio' || kind === 'speech';
	const keys = isAudio
		? ['steps', 'guidance', 'duration_seconds', 'negative_prompt', 'speaker', 'language', 'instruct']
		: ['width', 'height', 'steps', 'guidance', 'video_frames', 'fps', 'sampler', 'scheduler', 'negative_prompt', 'reference_image', 'ref_audio'];

	for (const key of keys) {
		if (kind === 'image' && (key === 'video_frames' || key === 'fps' || key === 'ref_audio')) continue;

		const value = String(fields[key] ?? '').trim();

		if (!value) continue;

		if (['sampler', 'scheduler', 'negative_prompt', 'reference_image', 'ref_audio', 'speaker', 'language', 'instruct'].includes(key)) {
			result[key] = value;
		} else {
			const number = Number(value);
			const allowFloat = key === 'guidance' || key === 'duration_seconds';

			if (!Number.isFinite(number) || number < 0 || (!allowFloat && (!Number.isSafeInteger(number) || number === 0)) || (key === 'duration_seconds' && number === 0)) {
				throw new Error('Invalid value for ' + key + '.');
			}

			result[key] = number;
		}
	}

	if (!isAudio && kind !== 'image') {
		const interpToggle = String(fields.latent_interp_2x ?? '').trim();

		if (interpToggle) {
			if (interpToggle !== 'true' && interpToggle !== 'false') throw new Error('Invalid value for latent_interp_2x.');
			result.latent_interp_2x = interpToggle === 'true';
		}

		const alpha = String(fields.latent_interp_alpha ?? '').trim();

		if (alpha) {
			const number = Number(alpha);

			if (!Number.isFinite(number) || number < 0 || number > 1) throw new Error('Invalid value for latent_interp_alpha.');
			result.latent_interp_alpha = number;
		}

		const mode = String(fields.latent_interp_mode ?? '').trim();

		if (mode) result.latent_interp_mode = mode;

		const flowScale = String(fields.interp_flow_scale ?? '').trim();

		if (flowScale) {
			const number = Number(flowScale);

			if (!Number.isFinite(number) || number <= 0) throw new Error('Invalid value for interp_flow_scale.');
			result.interp_flow_scale = number;
		}

		const weights = String(fields.interp_rife_weights ?? '').trim();
		const packaged = String(fields.interp_rife_weights_packaged ?? '').trim();

		// Packaged default: omit the path entirely and let the server resolve
		// its shipped licenses/rife/rife-4.25.packed.
		if (packaged !== 'true' && weights) result.interp_rife_weights = weights;
	}

	return result;
}

export const MEDIA_INTERP_KEYS = [
	'latent_interp_2x', 'latent_interp_alpha', 'latent_interp_mode', 'interp_flow_scale', 'interp_rife_weights'
];

const MEDIA_INTERP_MODES = new Set(['slerp', 'lerp', 'cog', 'block_flow', 'dis_flow', 'fsr3_of', 'rife_hip']);

/**
 * Typed profile-defaults record for the Settings interp controls. Field
 * values are editor strings; blank fields fall back to the server defaults
 * (off / 0.7 / slerp / 0.5). Packaged weights persist as "" so the server
 * packaged-file fallback governs; a custom path persists verbatim.
 */
export function mediaInterpDefaults(fields, packaged) {
	const toggle = String(fields?.latent_interp_2x ?? '').trim();

	if (toggle !== '' && toggle !== 'true' && toggle !== 'false') {
		throw new Error('Invalid value for latent_interp_2x.');
	}

	const alphaRaw = String(fields?.latent_interp_alpha ?? '').trim();
	const alpha = alphaRaw === '' ? 0.7 : Number(alphaRaw);

	if (!Number.isFinite(alpha) || alpha < 0 || alpha > 1) {
		throw new Error('Invalid value for latent_interp_alpha.');
	}

	const mode = String(fields?.latent_interp_mode ?? '').trim() || 'slerp';

	if (!MEDIA_INTERP_MODES.has(mode)) throw new Error('Invalid value for latent_interp_mode.');

	const flowRaw = String(fields?.interp_flow_scale ?? '').trim();
	const flowScale = flowRaw === '' ? 0.5 : Number(flowRaw);

	if (![0.25, 0.5, 1].some((v) => Math.abs(flowScale - v) < 1e-9)) {
		throw new Error('Invalid value for interp_flow_scale.');
	}

	return {
		latent_interp_2x: toggle === 'true',
		latent_interp_alpha: alpha,
		latent_interp_mode: mode,
		interp_flow_scale: flowScale,
		interp_rife_weights: packaged === true ? '' : String(fields?.interp_rife_weights ?? '').trim()
	};
}

/** A profile with no custom weights path uses the packaged server default. */
export function mediaInterpPackagedFromDefaults(defaults) {
	const weights = defaults?.interp_rife_weights;

	return !(typeof weights === 'string' && weights.trim());
}

/** Fetch verified chunks with bounded client memory and reject inconsistent replies. */
export async function loadMediaAvi(fetchChunk) {
	const chunkSize = 4 * 1024 * 1024;
	const maxPreview = 512 * 1024 * 1024;

	let bytes = null, offset = 0;

	do {
		const reply = mediaRecord(await fetchChunk(offset, chunkSize));

		if (reply.ok !== true || reply.mime !== 'video/x-msvideo' || reply.offset !== offset ||
			!Number.isSafeInteger(reply.next_offset) || !Number.isSafeInteger(reply.total_bytes) ||
			typeof reply.data_base64 !== 'string') throw new Error('Invalid video chunk.');

		const total = reply.total_bytes;

		if (total <= 0 || total > maxPreview) throw new Error('Video exceeds the 512 MiB browser preview limit.');

		if (!bytes) bytes = new Uint8Array(total);

		if (bytes.length !== total || reply.next_offset <= offset || reply.next_offset > total) throw new Error('Invalid video chunk range.');

		const binary = atob(reply.data_base64);

		if (binary.length !== reply.next_offset - offset) throw new Error('Invalid video chunk length.');

		for (let i = 0; i < binary.length; i++) bytes[offset + i] = binary.charCodeAt(i);
		offset = reply.next_offset;
	} while (offset < bytes.length);

	return bytes.buffer;
}

import {
	resolveMicrophone,
	VOICE_MICROPHONE_AUTO,
	type VoiceCaptureOptions,
	type VoiceServerContext,
	type VoiceSessionOptions,
	VoiceTranscriptionError
} from '@ggml-org/llama-voice';
import {
	HEADERS,
	SETTINGS_KEYS,
	VOICE_MODE_MESSAGE,
	VOICE_NOT_SUPPORTED_STATUS,
	VOICE_RELATIVE_PATH_PATTERN
} from '#lib/constants/index.ts';
import type { SettingsConfigType } from '#lib/types/index.ts';
import { getAuthHeaders } from '#lib/utils/api-headers.ts';
import {
	mediaArtifacts,
	mediaJob,
	mediaPreview,
	mediaReceipt,
	mediaRecord,
	mediaTerminal
} from '#lib/utils/media-generation.mjs';
import { serverUrl } from '#lib/utils/server-config.ts';
import { RuntimeService } from './runtime.service.ts';

/** What a feature asks of the voice wiring, besides the settings. */
export interface VoiceSessionRequest {
	/** The model that transcribes, from resolveVoiceMode(); null leaves it to the server */
	model: string | null;
	/** Router mode: the model goes in the request, as the router routes on it */
	isRouter: boolean;
	/** False records without transcribing, e.g. a voice message when transcripts are off */
	transcribe?: boolean;
	/**
	 * The microphone processing to ask for, in place of what the Voice settings switch on,
	 * e.g. echo cancellation for a spoken conversation that plays replies aloud
	 */
	constraints?: MediaTrackConstraints;
}

/**
 * The session options voice features share: where to capture from, and how to transcribe.
 * The capture is always plain options, so a feature can also open a VoiceCapture of its own
 * with them.
 */
export type VoiceSessionWiring = Pick<VoiceSessionOptions, 'realtime' | 'transcribe'> & {
	capture: VoiceCaptureOptions;
};

/**
 * **VoiceService** - How the voice engine (@ggml-org/llama-voice) reaches this app's server and settings
 *
 * The engine imports no app code: it is handed a VoiceServerContext and plain capture
 * options. This builds both from the active server and the Voice settings, once for every
 * feature that records (the chat form's dictation and voice messages, voice mode), so they
 * reach the server the same way and follow the same settings.
 */
function extractErrorMessage(raw: string, fallback = 'Request failed'): string {
	const trimmed = (raw || '').trim();
	if (!trimmed) return fallback;
	try {
		const parsed = JSON.parse(trimmed) as { error?: unknown; message?: unknown };
		if (parsed && typeof parsed === 'object') {
			if (typeof parsed.error === 'string' && parsed.error.trim()) return parsed.error.trim();
			if (parsed.error && typeof parsed.error === 'object') {
				const nested = (parsed.error as { message?: unknown }).message;
				if (typeof nested === 'string' && nested.trim()) return nested.trim();
			}
			if (typeof parsed.message === 'string' && parsed.message.trim()) return parsed.message.trim();
		}
	} catch {
		// not JSON, return raw text
	}
	return trimmed;
}

export class VoiceService {
	/**
	 * Why a transcription failed, where the app can say more than the server did, else null.
	 * A model that only transcribes live (Voxtral Realtime) has no HTTP route, and the
	 * realtime socket is left out for a server with an API key (see serverContext), so
	 * there it cannot transcribe at all.
	 */
	static failureReason(error: unknown): string | null {
		const liveOnly =
			error instanceof VoiceTranscriptionError && error.status === VOICE_NOT_SUPPORTED_STATUS;

		return liveOnly && !VoiceService.serverContext().realtime
			? VOICE_MODE_MESSAGE.realtimeOnlyBehindKey
			: null;
	}

	/** The transcription language from the Voice settings, undefined to let the model tell. */
	static language(config: SettingsConfigType): string | undefined {
		return String(config[SETTINGS_KEYS.VOICE_TRANSCRIPTION_LANGUAGE] ?? '').trim() || undefined;
	}

	/**
	 * The microphone processing the Voice settings switch on, laid over the engine's raw
	 * signal; undefined when none is.
	 */
	static processing(config: SettingsConfigType): MediaTrackConstraints | undefined {
		const processing: MediaTrackConstraints = {
			...(config[SETTINGS_KEYS.VOICE_NOISE_SUPPRESSION] === true ? { noiseSuppression: true } : {}),
			...(config[SETTINGS_KEYS.VOICE_ECHO_CANCELLATION] === true ? { echoCancellation: true } : {}),
			...(config[SETTINGS_KEYS.VOICE_AUTO_GAIN] === true ? { autoGainControl: true } : {})
		};

		return Object.keys(processing).length > 0 ? processing : undefined;
	}

	/**
	 * The server's routes and auth for the engine, and whether its realtime socket can be
	 * used: a browser websocket can not send the API key, so a server that needs one gets
	 * HTTP only.
	 */
	static serverContext(): { context: VoiceServerContext; realtime: boolean } {
		const hasAuth = Object.keys(getAuthHeaders()).some(
			(key) => key.toLowerCase() === HEADERS.AUTHORIZATION.toLowerCase()
		);

		return {
			context: {
				getHeaders: () => getAuthHeaders(),
				resolveUrl: (path) => serverUrl(path.replace(VOICE_RELATIVE_PATH_PATTERN, ''))
			},
			realtime: !hasAuth
		};
	}

	/**
	 * The capture, realtime and transcribe options of a voice session, from the Voice
	 * settings (microphone, processing, boost, language) and the active server. Async:
	 * picking the microphone may list the devices.
	 */
	static async sessionOptions(
		config: SettingsConfigType,
		request: VoiceSessionRequest
	): Promise<VoiceSessionWiring> {
		const { context, realtime } = VoiceService.serverContext();
		const deviceId = await resolveMicrophone(
			String(config[SETTINGS_KEYS.VOICE_MICROPHONE] ?? VOICE_MICROPHONE_AUTO)
		);
		const constraints = request.constraints ?? VoiceService.processing(config);

		return {
			capture: {
				boost: config[SETTINGS_KEYS.VOICE_BOOST] !== false,
				...(deviceId ? { deviceId } : {}),
				...(constraints ? { constraints } : {})
			},
			realtime,
			transcribe:
				request.transcribe === false
					? undefined
					: {
							context,
							language: VoiceService.language(config),
							model: request.isRouter && request.model ? request.model : undefined
						}
		};
	}

	/**
	 * File-upload fallback for mic-less environments: submits an audio File/Blob
	 * to POST /v1/audio/transcriptions using the active server and auth headers.
	 */
	static async transcribeFile(
		file: Blob,
		options: { filename?: string; model?: string; language?: string; signal?: AbortSignal } = {}
	): Promise<string> {
		const { context } = VoiceService.serverContext();
		const form = new FormData();
		form.append('file', file, options.filename ?? 'upload.wav');
		if (options.model) form.append('model', options.model);
		if (options.language) form.append('language', options.language);
		form.append('response_format', 'json');
		const headers = { ...context.getHeaders?.() };
		for (const k of Object.keys(headers)) {
			if (k.toLowerCase() === 'content-type') delete headers[k];
		}
		const res = await fetch(context.resolveUrl('/v1/audio/transcriptions'), {
			method: 'POST',
			headers,
			body: form,
			signal: options.signal
		});
		if (!res.ok) {
			throw new VoiceTranscriptionError(
				extractErrorMessage(await res.text(), `Transcription failed (HTTP ${res.status})`),
				res.status
			);
		}
		let data: { text?: unknown };
		try {
			data = (await res.json()) as { text?: unknown };
		} catch {
			throw new VoiceTranscriptionError('Invalid JSON response from transcription server', res.status);
		}
		if (typeof data?.text !== 'string') {
			throw new VoiceTranscriptionError('No transcript returned by server', res.status);
		}
		return data.text.trim();
	}

	/**
	 * Synthesizes reply text and returns playable audio bytes.
	 * Defaults to the server-owned /v1/runtime media.generate_speech pipeline
	 * (Kokoro / Qwen3-TTS, zero extra LLM load). Pass `model` to call the
	 * OpenAI-compatible POST /v1/audio/speech route directly instead.
	 */
	static async synthesizeSpeech(
		text: string,
		options: {
			model?: string;
			profileId?: string;
			voice?: string;
			responseFormat?: 'wav' | 'mp3';
			autoplay?: boolean;
			signal?: AbortSignal;
		} = {}
	): Promise<{ blob: Blob; url: string; audio?: HTMLAudioElement; jobId?: string }> {
		const trimmed = text.trim();
		if (!trimmed) {
			throw new VoiceTranscriptionError('No text to speak', 400);
		}
		let blob: Blob;
		let jobId: string | undefined;

		if (options.model) {
			const { context } = VoiceService.serverContext();
			const headers = { ...context.getHeaders?.(), 'Content-Type': 'application/json' };
			const res = await fetch(context.resolveUrl('/v1/audio/speech'), {
				method: 'POST',
				headers,
				body: JSON.stringify({
					input: trimmed,
					model: options.model,
					voice: options.voice,
					response_format: options.responseFormat ?? 'wav'
				}),
				signal: options.signal
			});
			if (!res.ok) {
				throw new VoiceTranscriptionError(
					extractErrorMessage(await res.text(), `Speech synthesis failed (HTTP ${res.status})`),
					res.status
				);
			}
			const contentType = res.headers.get('content-type') ?? '';
			if (
				contentType &&
				!contentType.toLowerCase().includes('audio/') &&
				!contentType.toLowerCase().includes('octet-stream')
			) {
				throw new VoiceTranscriptionError(
					`Unexpected speech response content-type: ${contentType}`,
					res.status
				);
			}
			blob = await res.blob();
		} else {
			const params: Record<string, unknown> = { prompt: trimmed };
			if (options.profileId) params.profile_id = options.profileId;
			if (options.voice) {
				params.voice_id = options.voice;
				params.speaker = options.voice;
			}
			const submit = mediaRecord(await RuntimeService.postOp('media.generate_speech', params));
			const id = mediaReceipt(submit);
			if (submit.ok !== true || !id) {
				throw new VoiceTranscriptionError(
					String(submit.error || 'No speech profile configured — set one up in Settings → Media generation.'),
					400
				);
			}
			jobId = id;
			if (options.signal?.aborted) {
				void RuntimeService.postOp('media.cancel', { job_id: id }).catch(() => {});
				throw new DOMException('Speech synthesis aborted', 'AbortError');
			}
			const abortHandler = () => {
				void RuntimeService.postOp('media.cancel', { job_id: id }).catch(() => {});
			};
			options.signal?.addEventListener('abort', abortHandler, { once: true });
			try {
				let terminalJob: ReturnType<typeof mediaJob> = null;
				while (!options.signal?.aborted) {
					const statusAnswer = await RuntimeService.postOp('media.status', { job_id: id });
					const statusRec = mediaRecord(statusAnswer);
					if (statusRec.ok === false) {
						throw new VoiceTranscriptionError(
							String(statusRec.error || 'Speech job status check failed'),
							500
						);
					}
					const next = mediaJob(statusAnswer);
					if (next && mediaTerminal(next.state)) {
						terminalJob = next;
						break;
					}
					await new Promise<void>((resolve, reject) => {
						if (options.signal?.aborted) {
							reject(new DOMException('Speech synthesis aborted', 'AbortError'));
							return;
						}
						const onAbort = () => {
							clearTimeout(timer);
							reject(new DOMException('Speech synthesis aborted', 'AbortError'));
						};
						const timer = setTimeout(() => {
							options.signal?.removeEventListener('abort', onAbort);
							resolve();
						}, 400);
						options.signal?.addEventListener('abort', onAbort, { once: true });
					});
				}
				if (!terminalJob) {
					throw new DOMException('Speech synthesis aborted', 'AbortError');
				}
				if (terminalJob.state !== 'completed' && terminalJob.state !== 'succeeded') {
					throw new VoiceTranscriptionError(
						String(terminalJob.error || `Speech job ended in state: ${terminalJob.state}`),
						500
					);
				}
				const artifacts = mediaArtifacts(terminalJob);
				if (artifacts.length === 0) {
					throw new VoiceTranscriptionError('Speech job produced no audio artifact', 500);
				}
				const artReply = await RuntimeService.postOp('media.artifact', { job_id: id, index: 0 });
				const dataUrl = mediaPreview(artReply);
				if (!dataUrl) {
					throw new VoiceTranscriptionError('Could not load speech audio artifact', 500);
				}
				const commaIdx = dataUrl.indexOf(',');
				const header = commaIdx >= 0 ? dataUrl.slice(0, commaIdx) : '';
				const b64 = commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : '';
				const mimeMatch = header.match(/^data:([^;]+);base64$/i);
				if (!mimeMatch || !b64) {
					throw new VoiceTranscriptionError('Invalid speech audio artifact payload', 500);
				}
				const binary = atob(b64);
				const bytes = new Uint8Array(binary.length);
				for (let i = 0; i < binary.length; i++) {
					bytes[i] = binary.charCodeAt(i);
				}
				blob = new Blob([bytes], { type: mimeMatch[1] });
			} finally {
				options.signal?.removeEventListener('abort', abortHandler);
			}
		}

		const url = URL.createObjectURL(blob);
		if (options.autoplay && typeof Audio !== 'undefined') {
			const audio = new Audio(url);
			const revoke = () => {
				audio.removeEventListener('ended', revoke);
				audio.removeEventListener('error', revoke);
				URL.revokeObjectURL(url);
			};
			audio.addEventListener('ended', revoke, { once: true });
			audio.addEventListener('error', revoke, { once: true });
			void audio.play().catch(revoke);
			return { blob, url, audio, jobId };
		}
		return { blob, url, jobId };
	}
}

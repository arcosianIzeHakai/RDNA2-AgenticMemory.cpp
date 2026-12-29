/**
 * Persistent reactive state for the CPU-first offline Voice Chat bar:
 * - Zero GPU parking for Kokoro CPU TTS and Whisper CPU STT
 * - Voice picker (all GGUF voices + Kokoro blends) per role (main/argus/round_table)
 * - Auto-read replies + opt-in "Read thoughts / reasoning" (OFF by default)
 * - Barge-in cancellation on PTT/Stop
 * - Non-destructive steering dispatch to active Argus missions / Round Table
 */

import { RuntimeService } from '#lib/services/runtime.service.ts';
import { VoiceService } from '#lib/services/voice.service.ts';
import { mediaDefaultsStore } from '#lib/stores/media-defaults.svelte.ts';
import { blobToBase64, buildSpeechChunks } from '#lib/utils/speech-text.ts';

export type VoiceTargetRole = 'main' | 'argus' | 'round_table';

const PREFS_KEY = 'rdna2.voiceChat.prefs.v1';

interface SavedPrefs {
	expanded?: boolean;
	autoReadReplies?: boolean;
	readThoughts?: boolean;
	target?: VoiceTargetRole;
	voiceByRole?: Partial<Record<VoiceTargetRole, string>>;
	customBlend?: string;
}

function loadPrefs(): SavedPrefs {
	if (typeof window === 'undefined') return {};
	try {
		return JSON.parse(window.localStorage.getItem(PREFS_KEY) || '{}') as SavedPrefs;
	} catch {
		return {};
	}
}

function savePrefs(p: SavedPrefs): void {
	if (typeof window === 'undefined') return;
	try {
		window.localStorage.setItem(PREFS_KEY, JSON.stringify(p));
	} catch {
		// ignore quota/privacy errors
	}
}

class VoiceChatStore {
	expanded = $state(false);
	autoReadReplies = $state(false);
	readThoughts = $state(false); // OFF by default: reads final answer only
	target = $state<VoiceTargetRole>('main');
	activeMissionId = $state('');
	voiceByRole = $state<Record<VoiceTargetRole, string>>({
		main: 'af_heart',
		argus: 'bm_daniel',
		round_table: 'am_adam'
	});
	customBlend = $state('');
	isGenerating = $state(false);
	isSpeaking = $state(false);
	isTranscribing = $state(false);
	isRecording = $state(false);
	lastError = $state('');
	lastSteerReceipt = $state('');

	private abortCtrl: AbortController | null = null;
	private activeAudio: HTMLAudioElement | null = null;
	private activeUrl: string | null = null;
	private spokenMessageIds = new Set<string>();

	constructor() {
		const p = loadPrefs();
		if (typeof p.expanded === 'boolean') this.expanded = p.expanded;
		if (typeof p.autoReadReplies === 'boolean') this.autoReadReplies = p.autoReadReplies;
		if (typeof p.readThoughts === 'boolean') this.readThoughts = p.readThoughts;
		if (p.target === 'main' || p.target === 'argus' || p.target === 'round_table') {
			this.target = p.target;
		}
		if (p.voiceByRole) {
			this.voiceByRole = { ...this.voiceByRole, ...p.voiceByRole };
		}
		if (typeof p.customBlend === 'string') this.customBlend = p.customBlend;
	}

	private persist(): void {
		savePrefs({
			expanded: this.expanded,
			autoReadReplies: this.autoReadReplies,
			readThoughts: this.readThoughts,
			target: this.target,
			voiceByRole: this.voiceByRole,
			customBlend: this.customBlend
		});
	}

	toggleExpanded(): void {
		this.expanded = !this.expanded;
		this.persist();
	}

	setAutoRead(on: boolean): void {
		this.autoReadReplies = on;
		this.persist();
	}

	setReadThoughts(on: boolean): void {
		this.readThoughts = on;
		this.persist();
	}

	setTarget(t: VoiceTargetRole): void {
		this.target = t;
		this.persist();
	}

	setCustomBlend(expr: string): void {
		this.customBlend = expr.trim();
		this.persist();
	}

	get speechProfile(): Record<string, unknown> | null {
		const defId = mediaDefaultsStore.defaults?.speech;
		const list = mediaDefaultsStore.profiles as Array<Record<string, unknown>>;
		return (
			(defId ? list.find((p) => p.id === defId && p.kind === 'speech') : undefined) ??
			list.find((p) => p.kind === 'speech' && p.valid !== false) ??
			null
		);
	}

	get sttProfile(): Record<string, unknown> | null {
		const list = mediaDefaultsStore.profiles as Array<Record<string, unknown>>;
		return list.find((p) => p.kind === 'stt' && p.valid !== false) ?? null;
	}

	get availableVoices(): string[] {
		const vs = this.speechProfile?.voices;
		return Array.isArray(vs) ? vs.map(String) : [];
	}

	get supportsBlending(): boolean {
		return this.speechProfile?.supports_blending === true;
	}

	get ttsBackendLabel(): string {
		if (!this.speechProfile) return 'TTS: None';
		const b = String(this.speechProfile.backend ?? 'hip').toUpperCase();
		return `TTS: ${b}`;
	}

	get sttBackendLabel(): string {
		if (!this.sttProfile) return 'STT: Unset';
		const b = String(this.sttProfile.backend ?? 'cpu').toUpperCase();
		return `STT: ${b}`;
	}

	activeVoice(role: VoiceTargetRole = this.target): string {
		if (role === this.target && this.customBlend.trim()) return this.customBlend.trim();
		return this.voiceByRole[role] || String(this.speechProfile?.default_voice ?? 'af_heart');
	}

	async setVoiceForRole(role: VoiceTargetRole, voiceId: string): Promise<void> {
		this.voiceByRole = { ...this.voiceByRole, [role]: voiceId };
		this.persist();
		try {
			await RuntimeService.postOp('media.set_default', { voice_role: role, voice_id: voiceId });
		} catch {
			// Local pref remains active if server defaults file is read-only.
		}
	}

	async syncVoicesFromServer(): Promise<void> {
		await mediaDefaultsStore.refresh();
		try {
			const res = (await RuntimeService.postOp('media.models', {})) as {
				voice_roles?: Partial<Record<VoiceTargetRole, string>>;
			};
			if (res?.voice_roles && typeof res.voice_roles === 'object') {
				this.voiceByRole = { ...this.voiceByRole, ...res.voice_roles };
				this.persist();
			}
		} catch {
			// ignore offline/startup errors
		}
	}

	stopSpeaking(): void {
		if (this.abortCtrl) {
			this.abortCtrl.abort();
			this.abortCtrl = null;
		}
		if (this.activeAudio) {
			this.activeAudio.pause();
			this.activeAudio.src = '';
			this.activeAudio = null;
		}
		if (this.activeUrl) {
			URL.revokeObjectURL(this.activeUrl);
			this.activeUrl = null;
		}
		this.isGenerating = false;
		this.isSpeaking = false;
	}

	async speakMessage(
		content: string,
		options: { messageId?: string; reasoning?: string; role?: VoiceTargetRole; voice?: string } = {}
	): Promise<void> {
		this.stopSpeaking();
		this.lastError = '';
		const chunks = buildSpeechChunks(content, options.reasoning, this.readThoughts);
		if (chunks.length === 0) return;
		if (options.messageId) this.spokenMessageIds.add(options.messageId);
		const ctrl = new AbortController();
		this.abortCtrl = ctrl;
		const chosenVoice = options.voice ?? this.activeVoice(options.role ?? this.target);
		const profileId = this.speechProfile?.id ? String(this.speechProfile.id) : undefined;

		try {
			for (const chunk of chunks) {
				if (ctrl.signal.aborted) return;
				this.isGenerating = true;
				const res = await VoiceService.synthesizeSpeech(chunk, {
					autoplay: false,
					profileId,
					signal: ctrl.signal,
					voice: chosenVoice
				});
				if (ctrl.signal.aborted) {
					URL.revokeObjectURL(res.url);
					return;
				}
				this.isGenerating = false;
				this.activeUrl = res.url;
				if (typeof Audio !== 'undefined') {
					await new Promise<void>((resolve) => {
						const audio = new Audio(res.url);
						this.activeAudio = audio;
						this.isSpeaking = true;
						const done = () => {
							audio.removeEventListener('ended', done);
							audio.removeEventListener('error', done);
							URL.revokeObjectURL(res.url);
							if (this.activeUrl === res.url) this.activeUrl = null;
							if (this.activeAudio === audio) this.activeAudio = null;
							this.isSpeaking = false;
							resolve();
						};
						audio.addEventListener('ended', done, { once: true });
						audio.addEventListener('error', done, { once: true });
						ctrl.signal.addEventListener('abort', () => {
							audio.pause();
							done();
						}, { once: true });
						void audio.play().catch(done);
					});
				} else {
					URL.revokeObjectURL(res.url);
					this.activeUrl = null;
				}
			}
		} catch (e) {
			if (!ctrl.signal.aborted) {
				this.lastError = e instanceof Error ? e.message : String(e);
			}
		} finally {
			if (this.abortCtrl === ctrl) {
				this.abortCtrl = null;
				this.isGenerating = false;
				this.isSpeaking = false;
			}
		}
	}

	hasSpoken(messageId: string): boolean {
		return this.spokenMessageIds.has(messageId);
	}

	async transcribeWavBlob(wav: Blob): Promise<string> {
		this.isTranscribing = true;
		this.lastError = '';
		try {
			if (this.sttProfile) {
				const audio_base64 = await blobToBase64(wav);
				const res = (await RuntimeService.postOp('media.transcribe', {
					audio_base64,
					profile_id: String(this.sttProfile.id)
				})) as { ok?: boolean; text?: string; error?: string };
				if (!res || res.ok !== true) {
					throw new Error(res?.error || 'CPU transcription failed');
				}
				return (res.text ?? '').trim();
			}
			return await VoiceService.transcribeFile(wav, { filename: 'ptt.wav' });
		} finally {
			this.isTranscribing = false;
		}
	}

	async steer(target: 'argus' | 'round_table', text: string, source: 'voice' | 'text' = 'voice'): Promise<string> {
		const trimmed = text.trim();
		if (!trimmed) throw new Error('Steering note is empty');
		const payload: Record<string, unknown> = {
			op: 'steer',
			target,
			text: trimmed,
			source
		};
		if (target === 'argus') {
			if (!this.activeMissionId.trim()) throw new Error('Enter an active Argus mission ID to steer');
			payload.mission_id = this.activeMissionId.trim();
		}
		const res = (await RuntimeService.postOp('argus', payload)) as {
			ok?: boolean;
			note_id?: string;
			error?: string;
			state?: string;
		};
		if (!res || res.ok !== true || !res.note_id) {
			throw new Error(res?.error || 'Steering rejected');
		}
		this.lastSteerReceipt = `${res.note_id} (${res.state ?? 'queued'} → ${target})`;
		return res.note_id;
	}
}

export const voiceChatStore = new VoiceChatStore();

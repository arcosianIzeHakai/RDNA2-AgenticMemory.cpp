<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import {
		Brain,
		ChevronDown,
		ChevronUp,
		LoaderCircle,
		Mic,
		Square,
		Volume2,
		VolumeX
	} from '@lucide/svelte';
	import { voiceChatStore, type VoiceTargetRole } from '#lib/stores/voice-chat.svelte.ts';
	import { encodePcm16Wav, groupVoicesByLanguage } from '#lib/utils/speech-text.ts';
	import { onDestroy, onMount } from 'svelte';
	import { toast } from 'svelte-sonner';

	let {
		onMainTranscript
	}: {
		onMainTranscript?: (text: string) => void;
	} = $props();

	const MAX_RECORDING_MS = 300_000;

	let audioCtx: AudioContext | null = null;
	let mediaStream: MediaStream | null = null;
	let sourceNode: MediaStreamAudioSourceNode | null = null;
	let processorNode: ScriptProcessorNode | null = null;
	let maxDurationTimer: ReturnType<typeof setTimeout> | null = null;
	let pcmChunks: Float32Array[] = [];
	let pcmRate = 16000;
	let destroyed = false;
	let pttStarting = false;
	let pttGen = 0;

	const voiceGroups = $derived(groupVoicesByLanguage(voiceChatStore.availableVoices));
	const speechActive = $derived(voiceChatStore.isGenerating || voiceChatStore.isSpeaking);

	onMount(() => {
		void voiceChatStore.syncVoicesFromServer();
	});

	function teardownRecorder() {
		if (maxDurationTimer !== null) {
			clearTimeout(maxDurationTimer);
			maxDurationTimer = null;
		}
		try {
			processorNode?.disconnect();
			sourceNode?.disconnect();
			mediaStream?.getTracks().forEach((t) => t.stop());
			void audioCtx?.close();
		} catch {
			// ignore teardown errors
		}
		processorNode = null;
		sourceNode = null;
		mediaStream = null;
		audioCtx = null;
		voiceChatStore.isRecording = false;
	}

	async function startPtt() {
		if (destroyed || pttStarting || voiceChatStore.isRecording || voiceChatStore.isTranscribing) {
			return;
		}
		if (voiceChatStore.target === 'argus' && !voiceChatStore.activeMissionId.trim()) {
			toast.error('Enter an active Argus mission ID before recording');
			return;
		}
		pttStarting = true;
		const gen = ++pttGen;
		// Barge-in: speaking immediately cancels any queued/active TTS.
		voiceChatStore.stopSpeaking();
		let stream: MediaStream | null = null;
		let ctx: AudioContext | null = null;
		try {
			if (!navigator.mediaDevices?.getUserMedia) {
				throw new Error('Microphone API unavailable in this browser context');
			}
			stream = await navigator.mediaDevices.getUserMedia({ audio: true });
			if (destroyed || gen !== pttGen) {
				stream.getTracks().forEach((t) => t.stop());
				return;
			}
			try {
				ctx = new AudioContext({ sampleRate: 16000 });
			} catch {
				try {
					ctx = new AudioContext();
				} catch (ctxErr) {
					stream.getTracks().forEach((t) => t.stop());
					throw ctxErr;
				}
			}
			if (ctx.state === 'suspended') {
				await ctx.resume();
			}
			if (destroyed || gen !== pttGen) {
				stream.getTracks().forEach((t) => t.stop());
				void ctx.close().catch(() => {});
				return;
			}
			pcmRate = ctx.sampleRate;
			pcmChunks = [];
			const src = ctx.createMediaStreamSource(stream);
			const proc = ctx.createScriptProcessor(4096, 1, 1);
			proc.onaudioprocess = (ev) => {
				const ch = ev.inputBuffer.getChannelData(0);
				pcmChunks.push(new Float32Array(ch));
			};
			src.connect(proc);
			proc.connect(ctx.destination);
			mediaStream = stream;
			audioCtx = ctx;
			sourceNode = src;
			processorNode = proc;
			voiceChatStore.isRecording = true;
			maxDurationTimer = setTimeout(() => {
				if (!destroyed && voiceChatStore.isRecording) {
					toast.info('Maximum recording duration reached — stopping and sending');
					void stopPttAndSend();
				}
			}, MAX_RECORDING_MS);
		} catch (e) {
			stream?.getTracks().forEach((t) => t.stop());
			if (ctx && ctx !== audioCtx) void ctx.close().catch(() => {});
			teardownRecorder();
			toast.error(e instanceof Error ? e.message : 'Microphone access failed');
		} finally {
			pttStarting = false;
		}
	}

	async function stopPttAndSend() {
		const chunks = pcmChunks.slice();
		const sr = pcmRate;
		pcmChunks = [];
		teardownRecorder();
		const total = chunks.reduce((acc, c) => acc + c.length, 0);
		if (total === 0) return;
		if (voiceChatStore.target === 'argus' && !voiceChatStore.activeMissionId.trim()) {
			toast.error('Enter an active Argus mission ID to steer');
			return;
		}
		const merged = new Float32Array(total);
		let off = 0;
		for (const c of chunks) {
			merged.set(c, off);
			off += c.length;
		}
		const wav = encodePcm16Wav(merged, sr);
		try {
			const text = await voiceChatStore.transcribeWavBlob(wav);
			if (!text) {
				toast.error('No speech recognized');
				return;
			}
			if (voiceChatStore.target === 'main') {
				if (onMainTranscript) {
					onMainTranscript(text);
					toast.success('Voice message transcribed');
				}
			} else {
				const noteId = await voiceChatStore.steer(voiceChatStore.target, text, 'voice');
				toast.success(`Steered ${voiceChatStore.target}: ${noteId}`);
			}
		} catch (e) {
			toast.error(e instanceof Error ? e.message : 'Voice dispatch failed');
		}
	}

	async function handlePttClick() {
		if (voiceChatStore.isRecording) {
			await stopPttAndSend();
		} else {
			await startPtt();
		}
	}

	async function handleTestVoice() {
		await voiceChatStore.speakMessage('Voice check complete. Running offline on CPU.', {
			role: voiceChatStore.target
		});
		if (voiceChatStore.lastError) toast.error(voiceChatStore.lastError);
	}

	onDestroy(() => {
		destroyed = true;
		pttGen++;
		teardownRecorder();
		voiceChatStore.stopSpeaking();
	});
</script>

<div
	class="mx-auto mb-1.5 w-full max-w-3xl rounded-xl border border-divider/70 bg-background/80 px-2.5 py-1.5 text-caption backdrop-blur-sm"
	data-testid="voice-chat-bar"
>
	<div class="flex flex-wrap items-center justify-between gap-2">
		<div class="flex items-center gap-1.5">
			<button
				aria-expanded={voiceChatStore.expanded}
				class="flex items-center gap-1.5 rounded-md px-1.5 py-0.5 font-medium text-foreground hover:bg-muted"
				data-testid="voice-bar-toggle"
				onclick={() => voiceChatStore.toggleExpanded()}
				type="button"
			>
				{#if voiceChatStore.isSpeaking || voiceChatStore.isGenerating}
					<Volume2 class="size-3.5 text-primary" />
				{:else}
					<Mic class="size-3.5 text-muted-foreground" />
				{/if}
				<span>Voice Chat</span>
				{#if voiceChatStore.expanded}
					<ChevronUp class="size-3 text-muted-foreground" />
				{:else}
					<ChevronDown class="size-3 text-muted-foreground" />
				{/if}
			</button>

			<span
				class="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground"
				data-testid="voice-tts-status"
			>
				{voiceChatStore.ttsBackendLabel}
			</span>
			<span
				class="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground"
				data-testid="voice-stt-status"
			>
				{voiceChatStore.sttBackendLabel}
			</span>
		</div>

		<div class="flex items-center gap-1.5">
			<Button
				class="h-6 gap-1 px-2 text-[11px]"
				data-testid="voice-ptt-button"
				disabled={voiceChatStore.isTranscribing}
				onclick={() => void handlePttClick()}
				size="sm"
				type="button"
				variant={voiceChatStore.isRecording ? 'destructive' : 'outline'}
			>
				{#if voiceChatStore.isTranscribing}
					<LoaderCircle class="size-3 animate-spin" />
					<span>Transcribing…</span>
				{:else if voiceChatStore.isRecording}
					<Square class="size-3 fill-current" />
					<span>Stop & Send</span>
				{:else}
					<Mic class="size-3" />
					<span>Talk</span>
				{/if}
			</Button>

			{#if speechActive}
				<Button
					aria-label="Stop speech"
					class="h-6 px-2 text-[11px]"
					data-testid="voice-stop-button"
					onclick={() => voiceChatStore.stopSpeaking()}
					size="sm"
					type="button"
					variant="ghost"
				>
					<Square class="size-3" />
					<span>Stop</span>
				</Button>
			{/if}
		</div>
	</div>

	{#if voiceChatStore.expanded}
		<div class="mt-2 flex flex-wrap items-center gap-2 border-t border-divider/60 pt-2">
			<label class="flex cursor-pointer items-center gap-1.5" data-testid="voice-autoread-label">
				<input
					checked={voiceChatStore.autoReadReplies}
					data-testid="voice-autoread-toggle"
					onchange={(e) => voiceChatStore.setAutoRead((e.currentTarget as HTMLInputElement).checked)}
					type="checkbox"
				/>
				{#if voiceChatStore.autoReadReplies}
					<Volume2 class="size-3 text-primary" />
				{:else}
					<VolumeX class="size-3 text-muted-foreground" />
				{/if}
				<span>Auto-read replies</span>
			</label>

			<label class="flex cursor-pointer items-center gap-1.5" data-testid="voice-thoughts-label">
				<input
					checked={voiceChatStore.readThoughts}
					data-testid="voice-thoughts-toggle"
					onchange={(e) => voiceChatStore.setReadThoughts((e.currentTarget as HTMLInputElement).checked)}
					type="checkbox"
				/>
				<Brain class="size-3 {voiceChatStore.readThoughts ? 'text-primary' : 'text-muted-foreground'}" />
				<span>Read thoughts</span>
			</label>

			<label class="flex items-center gap-1">
				<span class="text-muted-foreground">Target</span>
				<select
					class="rounded border border-divider bg-background px-1.5 py-0.5 text-[11px]"
					data-testid="voice-target-select"
					onchange={(e) => voiceChatStore.setTarget((e.currentTarget as HTMLSelectElement).value as VoiceTargetRole)}
					value={voiceChatStore.target}
				>
					<option value="main">Main chat</option>
					<option value="argus">Argus mission</option>
					<option value="round_table">Round Table</option>
				</select>
			</label>

			{#if voiceChatStore.target === 'argus'}
				<input
					aria-label="Argus mission ID"
					bind:value={voiceChatStore.activeMissionId}
					class="w-32 rounded border border-divider bg-background px-1.5 py-0.5 text-[11px]"
					data-testid="voice-argus-mission-id"
					placeholder="Mission ID…"
					type="text"
				/>
			{/if}

			{#if voiceGroups.length > 0}
				<label class="flex items-center gap-1">
					<span class="text-muted-foreground">Voice</span>
					<select
						class="max-w-44 rounded border border-divider bg-background px-1.5 py-0.5 text-[11px]"
						data-testid="voice-picker-select"
						onchange={(e) => {
							voiceChatStore.setCustomBlend('');
							void voiceChatStore.setVoiceForRole(
								voiceChatStore.target,
								(e.currentTarget as HTMLSelectElement).value
							);
						}}
						value={voiceChatStore.voiceByRole[voiceChatStore.target]}
					>
						{#each voiceGroups as grp (grp.label)}
							<optgroup label={grp.label}>
								{#each grp.voices as v (v)}
									<option value={v}>{v}</option>
								{/each}
							</optgroup>
						{/each}
					</select>
				</label>
			{/if}

			{#if voiceChatStore.supportsBlending}
				<input
					aria-label="Custom voice blend"
					class="w-40 rounded border border-divider bg-background px-1.5 py-0.5 font-mono text-[10px]"
					data-testid="voice-blend-input"
					oninput={(e) => voiceChatStore.setCustomBlend((e.currentTarget as HTMLInputElement).value)}
					placeholder="Blend: af_heart+bm_george"
					type="text"
					value={voiceChatStore.customBlend}
				/>
			{/if}

			<Button
				class="h-6 px-2 text-[11px]"
				data-testid="voice-test-button"
				disabled={!voiceChatStore.speechProfile ||
					voiceChatStore.isGenerating ||
					voiceChatStore.isSpeaking ||
					voiceChatStore.isTranscribing}
				onclick={() => void handleTestVoice()}
				size="sm"
				type="button"
				variant="outline"
			>
				Test voice
			</Button>
		</div>

		{#if voiceChatStore.lastSteerReceipt}
			<p class="mt-1 font-mono text-[10px] text-muted-foreground" data-testid="voice-steer-receipt">
				Steered: {voiceChatStore.lastSteerReceipt}
			</p>
		{/if}
		{#if voiceChatStore.lastError}
			<p class="mt-1 text-[10px] text-destructive" role="alert">{voiceChatStore.lastError}</p>
		{/if}
	{/if}
</div>

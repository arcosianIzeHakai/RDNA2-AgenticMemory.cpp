<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Volume2, VolumeX } from '@lucide/svelte';
	import { ICON_CLASS_SM } from '#lib/constants/index.ts';
	import {
		buildMediaAviWav,
		type MediaAvi,
		paintMediaAvi,
		readMediaAvi	} from '#lib/utils/media-avi.mjs';
	import { onMount } from 'svelte';

	let { bytes }: { bytes: ArrayBuffer } = $props();
	let downloadUrl = $state('');
	let audioUrl = $state('');
	let hasAudio = $state(false);
	let audioInfo = $state('');
	let muted = $state(false);
	let canvas: HTMLCanvasElement;
	let audioEl: HTMLAudioElement | undefined = $state();
	let avi: MediaAvi | null = null;
	let frame = $state(0);
	let count = $state(0);
	let playing = $state(false);
	let error = $state('');
	let rafId: number | null = null;
	let timer: ReturnType<typeof setInterval> | undefined;
	let pixels: ImageData | null = null;

	function draw() {
		if (!avi || !pixels) return;

		const ctx = canvas.getContext('2d');

		if (!ctx) return;

		paintMediaAvi(avi, frame, pixels.data);
		ctx.putImageData(pixels, 0, 0);
	}

	function stopLoops() {
		if (rafId !== null) {
			cancelAnimationFrame(rafId);
			rafId = null;
		}

		if (timer !== undefined) {
			clearInterval(timer);
			timer = undefined;
		}
	}

	function pause() {
		stopLoops();

		if (audioEl && !audioEl.paused) {
			audioEl.pause();
		}

		playing = false;
	}

	function tickAudioSync() {
		if (!playing || !avi || !audioEl) return;

		const target = Math.min(count - 1, Math.max(0, Math.floor(audioEl.currentTime * avi.fps)));

		if (target !== frame) {
			frame = target;
			draw();
		}

		if (!audioEl.ended && !audioEl.paused) {
			rafId = requestAnimationFrame(tickAudioSync);
		}
	}

	function play() {
		if (!avi) return;

		if (playing) {
			pause();

			return;
		}

		if (frame >= count - 1) {
			frame = 0;
			draw();

			if (audioEl) audioEl.currentTime = 0;
		}

		playing = true;

		if (hasAudio && audioEl && audioUrl) {
			audioEl.muted = muted;
			audioEl.currentTime = Math.min(
				audioEl.duration || frame / avi.fps,
				frame / avi.fps
			);
			void audioEl.play().then(() => {
				if (playing) rafId = requestAnimationFrame(tickAudioSync);
			}).catch(() => {
				// Fallback to silent canvas timer if autoplay is blocked.
				timer = setInterval(() => {
					frame = (frame + 1) % count;
					draw();
				}, 1000 / avi!.fps);
			});
		} else {
			timer = setInterval(() => {
				frame = (frame + 1) % count;
				draw();
			}, 1000 / avi.fps);
		}
	}

	function seek(nextFrame: number) {
		if (!avi) return;

		const clamped = Math.min(count - 1, Math.max(0, nextFrame));

		frame = clamped;
		draw();

		if (audioEl && hasAudio) {
			audioEl.currentTime = clamped / avi.fps;
		}
	}

	function toggleMute() {
		muted = !muted;

		if (audioEl) audioEl.muted = muted;
	}

	function handleAudioEnded() {
		stopLoops();
		frame = 0;
		draw();
		playing = false;
	}

	onMount(() => {
		try {
			avi = readMediaAvi(bytes);
			downloadUrl = URL.createObjectURL(new Blob([bytes], { type: 'video/x-msvideo' }));
			const wav = buildMediaAviWav(avi);

			if (wav && avi.audio) {
				audioUrl = URL.createObjectURL(new Blob([wav], { type: 'audio/wav' }));
				hasAudio = true;
				audioInfo = `${avi.audio.durationSeconds.toFixed(2)} s · ${avi.audio.sampleRate} Hz · ${avi.audio.channels} ch PCM16`;
			}

			canvas.width = avi.width;
			canvas.height = avi.height;
			pixels = canvas.getContext('2d')?.createImageData(avi.width, avi.height) ?? null;
			count = avi.frames.length;
			draw();
		} catch (e) {
			error = e instanceof Error ? e.message : 'Unable to preview this video.';
		}

		return () => {
			pause();

			if (downloadUrl) URL.revokeObjectURL(downloadUrl);

			if (audioUrl) URL.revokeObjectURL(audioUrl);
		};
	});
</script>

<div class="space-y-2" data-has-audio={hasAudio} data-testid="media-avi-preview">
	{#if error}<p class="text-caption text-destructive" role="alert">{error}</p>{/if}

	<canvas bind:this={canvas} aria-label="Generated video preview" class="max-h-[60vh] max-w-full rounded-lg"></canvas>

	{#if hasAudio && audioUrl}
		<!-- svelte-ignore a11y_media_has_caption -->
		<audio
			bind:this={audioEl}
			class="hidden"
			onended={handleAudioEnded}
			preload="auto"
			src={audioUrl}
		></audio>
	{/if}

	{#if count}
		<div class="flex items-center gap-2">
			<Button onclick={play} size="sm" variant="outline">{playing ? 'Pause' : 'Play'}</Button>

			{#if hasAudio}
				<Button
					aria-label={muted ? 'Unmute audio' : 'Mute audio'}
					class="size-8 p-0"
					onclick={toggleMute}
					size="sm"
					variant="outline"
				>
					{#if muted}
						<VolumeX class={ICON_CLASS_SM} />
					{:else}
						<Volume2 class={ICON_CLASS_SM} />
					{/if}
				</Button>
			{/if}

			<input
				aria-label="Video frame"
				class="min-w-0 flex-1"
				max={count - 1}
				min="0"
				oninput={(e) => {
					const wasPlaying = playing;

					if (wasPlaying) pause();

					seek(Number(e.currentTarget.value));
				}}
				type="range"
				value={frame}
			/>

			<span class="text-caption tabular-nums">{frame + 1} / {count}</span>
		</div>
	{/if}

	<div class="flex flex-wrap items-center gap-3 text-caption">
		{#if downloadUrl}
			<a class="underline" download="generated-video.avi" href={downloadUrl}>Download AVI</a>
		{/if}

		{#if hasAudio && audioUrl}
			<a class="underline" download="generated-video-audio.wav" href={audioUrl}>Download WAV</a>

			<span class="text-muted-foreground">Audio: {audioInfo}</span>
		{/if}
	</div>
</div>

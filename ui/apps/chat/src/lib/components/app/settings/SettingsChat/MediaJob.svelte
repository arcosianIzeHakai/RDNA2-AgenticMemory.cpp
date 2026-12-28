<script lang="ts">
	import MediaAviPreview from './MediaAviPreview.svelte';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { RuntimeService } from '#lib/services/index.ts';
	import {
		loadMediaAvi, mediaArtifacts, mediaJob, mediaPreview, mediaRecord, mediaTerminal
	} from '#lib/utils/media-generation.mjs';

	let { jobId, onReplay, onVariation }: {
		jobId: string;
		onReplay?: (seed: number) => void;
		onVariation?: () => void;
	} = $props();

	let job = $state<ReturnType<typeof mediaJob>>(null);
	let error = $state('');
	let preview = $state<Record<number, string>>({});
	let aviPreview = $state<Record<number, ArrayBuffer>>({});
	let pending = $state(false);
	let canceling = $state(false);

	$effect(() => {
		const id = jobId;

		let active = true;
		let timer: ReturnType<typeof setTimeout>;

		job = null;
		error = '';
		preview = {};
		aviPreview = {};
		async function poll() {
			try {
				const answer = await RuntimeService.postOp('media.status', { job_id: id });

				if (!active) return;

				const root = mediaRecord(answer);
				const next = mediaJob(answer);

				if (root.ok === false || !next) throw new Error(String(root.error || 'Job status unavailable.'));

				job = next;
				error = '';

				if (mediaTerminal(next.state)) return;
			} catch (e) {
				if (!active) return;

				error = e instanceof Error ? e.message : String(e);
			}

			if (active) timer = setTimeout(poll, 1500);
		}

		if (id) void poll();

		return () => { active = false; clearTimeout(timer); };
	});

	async function cancel() {
		canceling = true;
		try {
			const answer = mediaRecord(await RuntimeService.postOp('media.cancel', { job_id: jobId }));

			if (answer.ok !== true) throw new Error(String(answer.error || 'Cancellation refused.'));
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		} finally {
			canceling = false;
		}
	}

	async function showArtifact(index: number) {
		pending = true;
		try {
			if (mediaArtifacts(job)[index]?.mime === 'video/x-msvideo') {
				const bytes = await loadMediaAvi((offset, length) =>
					RuntimeService.postOp('media.artifact', { index, job_id: jobId, length, offset })
				);

				aviPreview = { ...aviPreview, [index]: bytes };
				error = '';

				return;
			}

			const url = mediaPreview(await RuntimeService.postOp('media.artifact', { index, job_id: jobId }));

			if (!url) throw new Error('The server could not provide this artifact.');

			preview = { ...preview, [index]: url };
			error = '';
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		} finally {
			pending = false;
		}
	}
</script>

<div class="space-y-3 rounded-md border border-divider p-3">
	<div class="flex flex-wrap items-center justify-between gap-2">
		<div aria-live="polite" class="text-body-sm" role="status">
			{job
				? (job.state === 'queued' && typeof job.queue_position === 'number' && job.queue_position > 0
					? `queued · position ${job.queue_position}`
					: String(job.state))
				: 'Reading job status'}{job?.stage && job.state !== 'queued' ? ' · ' + String(job.stage) : ''}
		</div>

		{#if job && !mediaTerminal(job.state)}
			<Button disabled={canceling} onclick={() => void cancel()} size="sm" variant="outline">
				Cancel generation
			</Button>
		{/if}
	</div>

	{#if job && typeof job.current === 'number' && typeof job.total === 'number' && job.total > 0}
		<progress aria-label="Generation progress" class="w-full" max={job.total} value={job.current}></progress>
	{/if}

	{#if error || job?.error}
		<p class="text-caption text-destructive" role="alert">{error || String(job?.error)}</p>
	{/if}

	{#each mediaArtifacts(job) as artifact, index (index)}
		<div class="space-y-2">
			{#if aviPreview[index]}
				<MediaAviPreview bytes={aviPreview[index]} />
			{:else if preview[index]}
				{#if String(artifact.mime).startsWith('video/')}
					<!-- svelte-ignore a11y_media_has_caption -->
					<video class="max-h-[60vh] max-w-full rounded-lg" controls src={preview[index]}></video>
				{:else if String(artifact.mime).startsWith('audio/')}
					<!-- svelte-ignore a11y_media_has_caption -->
					<audio class="w-full" controls src={preview[index]}></audio>
				{:else}
					<img alt="Generated media" class="max-h-[60vh] max-w-full rounded-lg object-contain" src={preview[index]} />
				{/if}

				<a class="text-caption underline" download={String(artifact.mime).startsWith('audio/') ? 'generated-audio.wav' : 'generated-media'} href={preview[index]}>Download media</a>
			{:else}
				<Button disabled={pending} onclick={() => void showArtifact(index)} size="sm" variant="outline">
					{String(artifact.mime).startsWith('video/') ? 'View video' : String(artifact.mime).startsWith('audio/') ? 'Play audio' : 'View image'}
				</Button>
			{/if}

			{#if String(artifact.mime).startsWith('audio/')}
				<p class="text-caption text-muted-foreground">
					{String(artifact.duration_seconds ?? '–')} s · {String(artifact.sample_rate ?? '–')} Hz · {String(artifact.channels ?? '–')} ch · Seed {String(artifact.seed ?? '–')}
				</p>
			{:else}
				<p class="text-caption text-muted-foreground">
					{String(artifact.width ?? '–')} × {String(artifact.height ?? '–')} · Seed {String(artifact.seed ?? '–')}
				</p>
			{/if}

			{#if onReplay && Number.isSafeInteger(artifact.seed)}
				<Button onclick={() => onReplay?.(Number(artifact.seed))} size="sm" variant="outline">Replay</Button>
			{/if}

			{#if onVariation}
				<Button onclick={onVariation} size="sm" variant="outline">Fresh variation</Button>
			{/if}
		</div>
	{/each}
</div>

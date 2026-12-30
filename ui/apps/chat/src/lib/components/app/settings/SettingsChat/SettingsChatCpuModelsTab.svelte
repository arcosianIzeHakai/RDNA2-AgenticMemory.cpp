<!--
	The CPU models & media defaults section of the advanced settings:
	- Three CPU-only helper workers (embed, rank, reason) read live from cpu.models.
	- Server-owned Media, Video + Audio & Speech default profiles read from media.models
	  and persisted via media.set_default (rendered independently of cpu.models availability).
-->
<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Select from '@ggml-org/llama-ui/ui/select';
	import { ChevronRight, RefreshCw } from '@lucide/svelte';
	import { ICON_CLASS_SM, SETTINGS_SECTION_SLUGS } from '#lib/constants/index.ts';
	import { RuntimeService } from '#lib/services/index.ts';
	import { uiStore } from '#lib/stores/index.ts';
	import { mediaDefaultsStore } from '#lib/stores/media-defaults.svelte.ts';
	import type { CpuModelSlot, CpuModelsSnapshot, RuntimeOp } from '#lib/types/index.ts';
	import {
		findRuntimeOp,
		formatFileSize,
		readCpuModels,
		runtimeAnswerError
	} from '#lib/utils/index.ts';
	import {
		MEDIA_CAPABILITIES,
		MEDIA_CAPABILITY_LABELS,
		mediaProfilesForCapability
	} from '#lib/utils/media-generation.mjs';
	import { onMount } from 'svelte';

	type Action = 'load' | 'unload';
	type IndexState = 'empty' | 'loading' | 'ready' | 'unavailable';

	interface SlotEntry {
		label: string;
		slot: CpuModelSlot;
	}

	const CARD_CLASS = 'group rounded-md border border-divider';
	const SUMMARY_CLASS =
		'flex cursor-pointer list-none items-center gap-2 px-3 py-2.5 text-body-sm [&::-webkit-details-marker]:hidden';
	const BODY_CLASS = 'space-y-2 border-t border-divider p-3';
	const REFRESH_MS = 5000;
	const SLOTS: SlotEntry[] = [
		{ label: 'Embedding', slot: 'embed' },
		{ label: 'Reranking', slot: 'rank' },
		{ label: 'Reasoning', slot: 'reason' }
	];
	const CAPABILITY_HINTS: Record<string, string> = {
		audio: 'Default standalone audio / music / SFX profile (e.g. Stable Audio 3).',
		image: 'Default profile used by Create image (e.g. FLUX.2, Qwen-Image).',
		speech: 'Default TTS narration profile (Kokoro runs on CPU without parking the GPU).',
		stt: 'Default CPU speech-to-text (STT) profile (e.g. Whisper Large v3 Turbo). Never parks the GPU.',
		video: 'Default plain video profile used by Create video (e.g. Wan 2.2 TI2V).',
		video_audio_conditioned:
			'Default audio-driven talking video (S2V) profile (e.g. Wan 2.2 S2V). Requires reference_image and ref_audio.',
		video_audio_joint:
			'Default joint video + audio generation profile (e.g. LTX-2.3 / LTX-2.5).'
	};

	let busy = $state<Record<string, boolean>>({});
	let mediaBusy = $state<Record<string, boolean>>({});
	let mediaErrors = $state<Record<string, string>>({});
	let draft = $state<Record<string, string>>({});
	let reported = $state<Record<string, string>>({});
	let refreshing = false;
	let index = $state<RuntimeOp[]>([]);
	let indexError = $state('');
	let indexState = $state<IndexState>('loading');
	let models = $state<CpuModelsSnapshot | null>(null);
	let modelsError = $state('');

	const readOp = $derived(findRuntimeOp(index, 'cpu.models', 'GET'));
	const writeOp = $derived(findRuntimeOp(index, 'cpu.models', 'POST'));
	const exposed = $derived(readOp !== undefined);
	const statusBySlot = $derived(new Map((models?.slots ?? []).map((entry) => [entry.slot, entry])));
	const mediaCards = $derived.by(() => {
		if (mediaDefaultsStore.actions.length > 0) {
			const cards = mediaDefaultsStore.actions.map((a) => ({
				capability: String(a.capability),
				hint: CAPABILITY_HINTS[String(a.capability)] ?? `Default profile for ${String(a.label)}.`,
				label: MEDIA_CAPABILITY_LABELS[String(a.capability)] ?? String(a.label)
			}));
			if (!cards.some((c) => c.capability === 'stt')) {
				cards.push({
					capability: 'stt',
					hint: CAPABILITY_HINTS.stt,
					label: MEDIA_CAPABILITY_LABELS.stt
				});
			}
			return cards;
		}

		return MEDIA_CAPABILITIES.map((cap) => ({
			capability: cap,
			hint: CAPABILITY_HINTS[cap] ?? '',
			label: MEDIA_CAPABILITY_LABELS[cap] ?? cap
		}));
	});

	onMount(() => {
		void loadAll();

		const timer = setInterval(() => {
			if (document.visibilityState === 'visible' && !Object.values(busy).some(Boolean)) {
				void loadModels();
			}
		}, REFRESH_MS);

		return () => clearInterval(timer);
	});

	function messageOf(error: unknown): string {
		return error instanceof Error ? error.message : String(error);
	}

	function isBusy(slot: CpuModelSlot): boolean {
		return busy[slot] === true;
	}

	function setBusy(slot: CpuModelSlot, value: boolean): void {
		busy = { ...busy, [slot]: value };
	}

	function fileName(path: string): string {
		return path.split(/[\\/]/).pop() || path;
	}

	async function loadAll(): Promise<void> {
		await Promise.all([loadIndex(), mediaDefaultsStore.refresh()]);
	}

	async function loadIndex(): Promise<void> {
		indexState = 'loading';
		indexError = '';

		try {
			index = await RuntimeService.index();
			indexState = index.length === 0 ? 'empty' : 'ready';

			if (findRuntimeOp(index, 'cpu.models', 'GET')) await loadModels();
		} catch (error: unknown) {
			indexError = messageOf(error);
			indexState = 'unavailable';
		}
	}

	async function loadModels(): Promise<void> {
		const op = findRuntimeOp(index, 'cpu.models', 'GET');

		if (!op || refreshing) return;

		refreshing = true;
		try {
			models = readCpuModels(await RuntimeService.op(op.name));
			modelsError = '';

			const next = { ...draft };

			for (const entry of models.slots) {
				if (!next[entry.slot] || next[entry.slot] === reported[entry.slot]) {
					next[entry.slot] = entry.path;
				}

				reported[entry.slot] = entry.path;
			}
			draft = next;
		} catch (error: unknown) {
			modelsError = messageOf(error);
		} finally {
			refreshing = false;
		}
	}

	async function act(slot: CpuModelSlot, action: Action): Promise<void> {
		const op = findRuntimeOp(index, 'cpu.models', 'POST');

		if (!op || isBusy(slot)) return;

		setBusy(slot, true);
		try {
			const refusal = runtimeAnswerError(await RuntimeService.postOp(op.name, { action, slot }));

			if (refusal) throw new Error(refusal);

			modelsError = '';
			await loadModels();
		} catch (error: unknown) {
			modelsError = messageOf(error);
		} finally {
			setBusy(slot, false);
		}
	}

	async function chooseModel(slot: CpuModelSlot, path: string): Promise<void> {
		const op = findRuntimeOp(index, 'cpu.models', 'POST');

		if (!op || isBusy(slot)) return;

		draft = { ...draft, [slot]: path };
		setBusy(slot, true);
		try {
			for (const params of [
				{ action: 'set', path, slot },
				{ action: 'load', slot }
			]) {
				const refusal = runtimeAnswerError(await RuntimeService.postOp(op.name, params));

				if (refusal) throw new Error(refusal);
			}
			modelsError = '';
		} catch (error: unknown) {
			modelsError = messageOf(error);
		} finally {
			setBusy(slot, false);
			await loadModels();
		}
	}

	async function chooseMediaDefault(capability: string, profileId: string): Promise<void> {
		if (mediaBusy[capability]) return;

		mediaBusy = { ...mediaBusy, [capability]: true };
		mediaErrors = { ...mediaErrors, [capability]: '' };
		try {
			await mediaDefaultsStore.setDefault(capability, profileId);
		} catch (error: unknown) {
			mediaErrors = { ...mediaErrors, [capability]: messageOf(error) };
		} finally {
			mediaBusy = { ...mediaBusy, [capability]: false };
		}
	}
</script>

<div class="space-y-6">
	<div class="flex items-start justify-between gap-4">
		<p class="text-body-sm text-muted-foreground">
			Helper models run on the CPU beside the main model (never the GPU/iGPU), plus server-owned
			default profiles for direct media, video+audio, audio, and speech generation.
		</p>

		<Button
			disabled={indexState === 'loading' && mediaDefaultsStore.loading}
			onclick={() => void loadAll()}
			size="sm"
			variant="outline"
		>
			<RefreshCw class={ICON_CLASS_SM} />
			Refresh
		</Button>
	</div>

	{#if indexState === 'loading'}
		<p class="text-body-sm text-muted-foreground">Reading the runtime index…</p>
	{:else if indexState === 'unavailable'}
		<div
			class="flex flex-col items-center gap-3 rounded-md border border-divider px-4 py-6 text-center"
		>
			<p class="text-body-sm text-muted-foreground">
				The runtime index is not available on this server.
			</p>

			{#if indexError}
				<p class="text-caption text-muted-foreground">{indexError}</p>
			{/if}

			<Button onclick={() => void loadAll()} size="sm" variant="outline">Try again</Button>
		</div>
	{:else if indexState === 'empty'}
		<p class="text-body-sm text-muted-foreground">The runtime index lists no ops on this server.</p>
	{:else}
		<div class="space-y-4">
			{#if !exposed}
				<div class="rounded-md border border-divider px-4 py-6 text-center">
					<p class="text-body-sm text-muted-foreground">This server does not expose cpu.models.</p>
				</div>
			{/if}

			{#if modelsError}
				<p class="text-caption text-destructive">{modelsError}</p>
			{/if}

			{#each SLOTS as entry (entry.slot)}
				{@const status = statusBySlot.get(entry.slot)}
				{@const available = models?.available ?? []}
				{@const picked = draft[entry.slot] ?? status?.path ?? ''}
				{@const pickable = exposed && available.length > 0 && !isBusy(entry.slot)}
				{@const changeable = exposed && Boolean(writeOp) && !isBusy(entry.slot)}

				<details class={CARD_CLASS} open>
					<summary class={SUMMARY_CLASS}>
						<ChevronRight class="size-icon-sm transition-transform group-open:rotate-90" />

						<span class="flex-1">{entry.label}</span>

						<span class="text-caption text-muted-foreground">{entry.slot}</span>

						<span
							class="rounded-full border border-divider px-2 py-0.5 text-caption {status?.loaded
								? 'text-emerald-600 dark:text-emerald-400'
								: 'text-muted-foreground'}"
						>
							{status?.loaded ? 'Loaded' : 'Not loaded'}
						</span>
					</summary>

					<div class={BODY_CLASS}>
						<div class="space-y-0.5">
							<p class="truncate text-label" title={status?.path || 'No path configured'}>
								{status?.id || fileName(status?.path || '') || 'No model selected'}
							</p>
						</div>

						{#if status?.loaded}
							<p class="text-caption text-muted-foreground">
								Context {status.nCtx ?? '–'} · Device {status.device || 'CPU'}
							</p>
						{/if}

						<p class="text-caption text-muted-foreground">
							Runs on the CPU only - never the GPU or iGPU.
						</p>

						{#if status?.usesIgpu}
							<p class="text-caption text-destructive">
								The server reports this worker on the iGPU; it must run on the CPU.
							</p>
						{/if}

						{#if status?.error}
							<p class="text-caption text-destructive">{status.error}</p>
						{/if}

						<div class="space-y-1.5 border-t border-divider pt-2">
							<Select.Root
								disabled={!pickable}
								onValueChange={(value) => {
									if (value) void chooseModel(entry.slot, value);
								}}
								type="single"
								value={picked}
							>
								<Select.Trigger class="w-full">
									{picked ? fileName(picked) : 'Choose a model file'}
								</Select.Trigger>

								<Select.Content>
									{#each available as file (file.path)}
										<Select.Item label={fileName(file.path)} value={file.path}>
											<div class="flex items-center gap-2">
												<span class="truncate">{fileName(file.path)}</span>

												{#if file.bytes !== undefined}
													<span class="text-caption text-muted-foreground">
														{formatFileSize(file.bytes)}
													</span>
												{/if}
											</div>
										</Select.Item>
									{/each}
								</Select.Content>
							</Select.Root>

							{#if exposed && available.length === 0}
								<p class="text-caption text-muted-foreground">
									The server lists no model files; the configured path still loads.
								</p>
							{/if}

							<div class="flex flex-wrap gap-2">
								<Button
									disabled={!changeable || !status?.path || status?.loaded === true}
									onclick={() => void act(entry.slot, 'load')}
									size="sm"
									variant="outline"
								>
									Load
								</Button>

								<Button
									disabled={!changeable || status?.loaded !== true}
									onclick={() => void act(entry.slot, 'unload')}
									size="sm"
									variant="outline"
								>
									Unload
								</Button>
							</div>
						</div>
					</div>
				</details>
			{/each}
		</div>
	{/if}

	<!-- Server-owned media defaults render independently of cpu.models / runtime index state -->
	<div class="space-y-3 border-t border-divider pt-5" data-testid="media-defaults-section">
		<div class="flex flex-wrap items-start justify-between gap-2">
			<div>
				<h3 class="text-label">Media, Video + Audio &amp; Speech Models</h3>

				<p class="text-caption text-muted-foreground">
					Server-owned default profiles used by the chat + menu and /v1/runtime clients. Changes
					persist on the server via <code>media.set_default</code> and apply across every client.
				</p>
			</div>

			<Button
				onclick={() => uiStore.openSettingsSection(SETTINGS_SECTION_SLUGS.MEDIA)}
				size="sm"
				variant="outline"
			>
				Manage profiles
			</Button>
		</div>

		{#if mediaDefaultsStore.error}
			<p class="text-caption text-destructive" role="alert">{mediaDefaultsStore.error}</p>
		{/if}

		{#each mediaCards as card (card.capability)}
			{@const options = mediaProfilesForCapability(mediaDefaultsStore.profiles, card.capability)}
			{@const validOptions = options.filter((p) => p.valid !== false)}
			{@const chosen = mediaDefaultsStore.get(card.capability)}
			{@const cardError = mediaErrors[card.capability]}
			<details class={CARD_CLASS} data-capability={card.capability} open>
				<summary class={SUMMARY_CLASS}>
					<ChevronRight class="size-icon-sm transition-transform group-open:rotate-90" />

					<span class="flex-1">{card.label}</span>

					<span class="text-caption text-muted-foreground">{card.capability}</span>

					<span class="rounded-full border border-divider px-2 py-0.5 text-caption text-muted-foreground">
						{chosen || 'None'}
					</span>
				</summary>

				<div class={BODY_CLASS}>
					<p class="text-caption text-muted-foreground">{card.hint}</p>

					{#if cardError}
						<p class="text-caption text-destructive" role="alert">{cardError}</p>
					{/if}

					{#each options.filter((p) => p.valid === false) as invalid (invalid.id)}
						<p class="text-caption text-destructive" role="alert">
							{invalid.id} · invalid profile: {String(invalid.error ?? 'validation failed')}
						</p>
					{/each}

					{#if options.length === 0}
						<p class="text-caption text-muted-foreground">
							No matching profile configured for {card.label.toLowerCase()}.
						</p>
					{:else}
						<Select.Root
							disabled={mediaBusy[card.capability] === true || validOptions.length === 0}
							onValueChange={(value) => {
								if (value) void chooseMediaDefault(card.capability, value);
							}}
							type="single"
							value={chosen}
						>
							<Select.Trigger class="w-full">
								{chosen || `Choose a ${card.capability} profile`}
							</Select.Trigger>

							<Select.Content>
								{#each options as prof (prof.id)}
									<Select.Item
										disabled={prof.valid === false}
										label={`${prof.id} · ${prof.kind}`}
										value={prof.id}
									>
										<div class="flex flex-col">
											<span class="truncate">{prof.id}</span>

											<span class="text-caption text-muted-foreground">
												{prof.kind} · {String(prof.backend ?? 'hip')} {String(prof.architecture ?? '')}
												{#if prof.valid === false} · invalid{/if}
											</span>
										</div>
									</Select.Item>
								{/each}
							</Select.Content>
						</Select.Root>
					{/if}
				</div>
			</details>
		{/each}
	</div>
</div>

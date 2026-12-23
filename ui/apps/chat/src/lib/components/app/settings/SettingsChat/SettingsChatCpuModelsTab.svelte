<!--
	The CPU models section of the advanced settings: the three helper workers the
	server runs on the CPU beside the main model (embedding, reranking and small
	reasoning), read live from the runtime op cpu.models. Each card shows the
	worker's model and path, whether it is loaded, its context and device, its
	last error, and lets a model file be picked - which sets and loads the worker
	in one step - or the worker be loaded or unloaded. The cards re-read the
	server while the section is open. The workers are CPU-only: they never use
	the GPU or the iGPU. Only ops the index lists are shown; an older server
	without cpu.models says so.
-->
<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Select from '@ggml-org/llama-ui/ui/select';
	import { ChevronRight, RefreshCw } from '@lucide/svelte';
	import { ICON_CLASS_SM } from '#lib/constants/index.ts';
	import { RuntimeService } from '#lib/services/index.ts';
	import type { CpuModelSlot, CpuModelsSnapshot, RuntimeOp } from '#lib/types/index.ts';
	import {
		findRuntimeOp,
		formatFileSize,
		readCpuModels,
		runtimeAnswerError
	} from '#lib/utils/index.ts';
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
	/** How often the cards re-read the server while the section is open. */
	const REFRESH_MS = 5000;
	const SLOTS: SlotEntry[] = [
		{ label: 'Embedding', slot: 'embed' },
		{ label: 'Reranking', slot: 'rank' },
		{ label: 'Reasoning', slot: 'reason' }
	];

	// which slot has a request running
	let busy = $state<Record<string, boolean>>({});
	// the file picked in each slot's select, applied as soon as it is chosen
	let draft = $state<Record<string, string>>({});
	// what the server last reported per slot, to tell a fresh pick from a stale one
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

	onMount(() => {
		void loadIndex();

		// The cards show the server's state, not the tab's: re-read while the
		// section is open so a load, an unload or another client shows up.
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

	/** The last segment of a model path: the file's name. */
	function fileName(path: string): string {
		return path.split(/[\\/]/).pop() || path;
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

	/** Reads the workers again, so every card shows the server's real state. */
	async function loadModels(): Promise<void> {
		const op = findRuntimeOp(index, 'cpu.models', 'GET');

		if (!op || refreshing) return;

		refreshing = true;
		try {
			models = readCpuModels(await RuntimeService.op(op.name));
			modelsError = '';

			const next = { ...draft };

			for (const entry of models.slots) {
				// A pick the user made but has not applied yet survives the refresh.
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
			const params: Record<string, unknown> = { action, slot };

			const refusal = runtimeAnswerError(await RuntimeService.postOp(op.name, params));

			if (refusal) throw new Error(refusal);

			modelsError = '';
			// the action's real outcome is the server's state, not what was asked for
			await loadModels();
		} catch (error: unknown) {
			modelsError = messageOf(error);
		} finally {
			setBusy(slot, false);
		}
	}

	/** Choosing a file applies it: point the slot at it and warm it, in one step. */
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
</script>

<div class="space-y-6">
	<div class="flex items-start justify-between gap-4">
		<p class="text-body-sm text-muted-foreground">
			The helper models the server runs on the CPU beside the main model. They never use the GPU or
			the iGPU.
		</p>

		<Button
			disabled={indexState === 'loading'}
			onclick={() => void loadIndex()}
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
			class="flex flex-col items-center gap-3 rounded-md border border-divider px-4 py-10 text-center"
		>
			<p class="text-body-sm text-muted-foreground">
				The runtime index is not available on this server.
			</p>

			{#if indexError}
				<p class="text-caption text-muted-foreground">{indexError}</p>
			{/if}

			<Button onclick={() => void loadIndex()} size="sm" variant="outline">Try again</Button>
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
</div>

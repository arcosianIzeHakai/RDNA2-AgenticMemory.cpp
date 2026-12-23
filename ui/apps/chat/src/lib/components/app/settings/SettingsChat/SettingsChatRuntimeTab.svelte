<!--
	The Runtime section of the advanced settings: what the server's runtime
	control surface (/v1/runtime) lists in its op index, read live. Telemetry and
	status answers show as read-only fields, the features as switches and the
	checkpoints as rows with their on-demand restore and delete, and the whole
	index stays listed below with each op's documented arguments. Only ops the
	index lists are shown; an older server without it says so instead.
-->
<script lang="ts">
	import SettingsInfoTooltip from '../SettingsInfoTooltip.svelte';
	import RuntimeValueList from './RuntimeValueList.svelte';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { ChevronRight, RefreshCw } from '@lucide/svelte';
	import { ICON_CLASS_SM } from '#lib/constants/index.ts';
	import { RuntimeService } from '#lib/services/index.ts';
	import type {
		ApiRuntimeFeature,
		ApiWhiflashConversation,
		RuntimeCheckpointSummary,
		RuntimeOp,
		RuntimeValueRow
	} from '#lib/types/index.ts';
	import {
		canonicalRuntimeOpName,
		findRuntimeOp,
		flattenRuntimeValue,
		formatFileSize,
		hasRuntimeOp,
		readCheckpointSummaries,
		readRuntimeFeatures,
		readWhiflashConversations,
		runtimeAnswerError
	} from '#lib/utils/index.ts';
	import { onMount } from 'svelte';

	type IndexState = 'empty' | 'loading' | 'ready' | 'unavailable';

	interface OpValue {
		error: string;
		rows: RuntimeValueRow[];
	}

	interface PendingAction {
		id: string;
		kind: 'delete' | 'restore';
	}

	const CARD_CLASS = 'group rounded-md border border-divider';
	const SUMMARY_CLASS =
		'flex cursor-pointer list-none items-center gap-2 px-3 py-2.5 text-body-sm [&::-webkit-details-marker]:hidden';
	const BODY_CLASS = 'space-y-2 border-t border-divider p-3';

	// which rows have a request running, by key (`feature:<name>`, `checkpoint:<id>`, `read:<op>`)
	let busy = $state<Record<string, boolean>>({});
	let checkpoints = $state<RuntimeCheckpointSummary[]>([]);
	let checkpointsError = $state('');
	let features = $state<ApiRuntimeFeature[]>([]);
	let featuresError = $state('');
	let gameMode = $state<OpValue | null>(null);
	let index = $state<RuntimeOp[]>([]);
	let indexError = $state('');
	let indexState = $state<IndexState>('loading');
	// bumps on every index load, so an older answer cannot overwrite a newer one
	let indexGeneration = 0;
	let inspected = $state<Record<string, OpValue>>({});
	// the row waiting for a second click, and the timer that takes the offer back
	let pendingAction = $state<PendingAction | null>(null);
	let pendingTimer: ReturnType<typeof setTimeout> | null = null;
	let status = $state<OpValue | null>(null);
	let telemetry = $state<OpValue | null>(null);
	let whiflash = $state<ApiWhiflashConversation[]>([]);
	let whiflashError = $state('');

	const checkpointsOp = $derived(
		findRuntimeOp(index, 'runtime.checkpoints', 'GET') ??
			findRuntimeOp(index, 'runtime.checkpoints')
	);
	const featuresOp = $derived(findRuntimeOp(index, 'runtime.features', 'GET'));
	const whiflashOp = $derived(findRuntimeOp(index, 'runtime.whiflash', 'GET'));

	const opGroups = $derived.by(() => {
		const groups: Record<string, RuntimeOp[]> = {};

		for (const op of index) {
			const canonical = canonicalRuntimeOpName(op.name);
			const cut = canonical.lastIndexOf('.');
			const title = cut > 0 ? canonical.slice(0, cut) : canonical;

			groups[title] = [...(groups[title] ?? []), op];
		}

		return Object.entries(groups)
			.map(([title, ops]) => ({ ops, title }))
			.sort((a, b) => a.title.localeCompare(b.title));
	});

	onMount(() => {
		void loadIndex();

		return () => {
			if (pendingTimer) clearTimeout(pendingTimer);
		};
	});

	function messageOf(error: unknown): string {
		return error instanceof Error ? error.message : String(error);
	}

	function isBusy(key: string): boolean {
		return busy[key] === true;
	}

	function setBusy(key: string, value: boolean): void {
		busy = { ...busy, [key]: value };
	}

	/** Takes back the second-click offer, by cancel or by its timer. */
	function clearPending(): void {
		if (pendingTimer) clearTimeout(pendingTimer);

		pendingTimer = null;
		pendingAction = null;
	}

	/**
	 * A checkpoint action asks for a second click before it runs - restore too,
	 * since it overwrites the live slot - and the offer is taken back after a few
	 * seconds or by Cancel.
	 */
	function requestAction(kind: PendingAction['kind'], id: string): void {
		if (pendingAction?.kind === kind && pendingAction.id === id) {
			clearPending();
			void checkpointAction(
				kind === 'restore' ? 'runtime.checkpoints.restore' : 'runtime.checkpoints.delete',
				id
			);

			return;
		}

		if (pendingTimer) clearTimeout(pendingTimer);

		pendingAction = { id, kind };
		pendingTimer = setTimeout(clearPending, 5000);
	}

	async function readOp(name: string): Promise<OpValue> {
		try {
			return { error: '', rows: flattenRuntimeValue(await RuntimeService.op(name)) };
		} catch (error: unknown) {
			return { error: messageOf(error), rows: [] };
		}
	}

	async function loadIndex(): Promise<void> {
		const generation = ++indexGeneration;

		indexState = 'loading';
		indexError = '';

		try {
			const ops = await RuntimeService.index();

			// a newer load started meanwhile: its answer is the one to show
			if (generation !== indexGeneration) return;

			index = ops;

			if (ops.length === 0) {
				indexState = 'empty';

				return;
			}

			indexState = 'ready';
			await loadCurated();
		} catch (error: unknown) {
			if (generation !== indexGeneration) return;

			indexError = messageOf(error);
			indexState = 'unavailable';
		}
	}

	async function loadCurated(): Promise<void> {
		const jobs: Promise<void>[] = [];

		if (hasRuntimeOp(index, 'runtime.telemetry')) jobs.push(loadTelemetry());

		if (hasRuntimeOp(index, 'runtime.status')) jobs.push(loadStatus());

		if (hasRuntimeOp(index, 'runtime.game-mode')) jobs.push(loadGameMode());

		if (featuresOp) jobs.push(loadFeatures());

		if (whiflashOp) jobs.push(loadWhiflash());

		if (checkpointsOp) jobs.push(loadCheckpoints());

		await Promise.all(jobs);
	}

	async function loadTelemetry(): Promise<void> {
		const op = findRuntimeOp(index, 'runtime.telemetry', 'GET');

		if (op) telemetry = await readOp(op.name);
	}

	async function loadStatus(): Promise<void> {
		const op = findRuntimeOp(index, 'runtime.status', 'GET');

		if (op) status = await readOp(op.name);
	}

	async function loadGameMode(): Promise<void> {
		const op = findRuntimeOp(index, 'runtime.game-mode', 'GET');

		if (op) gameMode = await readOp(op.name);
	}

	async function loadFeatures(): Promise<void> {
		if (!featuresOp) return;

		try {
			features = readRuntimeFeatures(await RuntimeService.op(featuresOp.name));
			featuresError = '';
		} catch (error: unknown) {
			featuresError = messageOf(error);
		}
	}

	async function loadWhiflash(): Promise<void> {
		if (!whiflashOp) return;

		try {
			whiflash = readWhiflashConversations(await RuntimeService.op(whiflashOp.name));
			whiflashError = '';
		} catch (error: unknown) {
			whiflashError = messageOf(error);
		}
	}

	async function loadCheckpoints(): Promise<void> {
		if (!checkpointsOp) return;

		try {
			checkpoints = readCheckpointSummaries(await RuntimeService.op(checkpointsOp.name));
			checkpointsError = '';
		} catch (error: unknown) {
			checkpointsError = messageOf(error);
		}
	}

	/** The op to post an action to: the exact name, else the method variant the index lists. */
	function mutationOp(base: string): RuntimeOp | undefined {
		return findRuntimeOp(index, base, 'POST');
	}

	async function toggleFeature(feature: ApiRuntimeFeature, enabled: boolean): Promise<void> {
		const op = mutationOp('runtime.features');
		const key = `feature:${feature.name}`;

		if (!op || isBusy(key)) return;

		setBusy(key, true);

		try {
			const refusal = runtimeAnswerError(
				await RuntimeService.postOp(op.name, { enabled, name: feature.name })
			);

			if (refusal) throw new Error(refusal);

			features = features.map((entry) =>
				entry.name === feature.name ? { ...entry, enabled } : entry
			);
			featuresError = '';
		} catch (error: unknown) {
			featuresError = messageOf(error);
		} finally {
			setBusy(key, false);
		}
	}

	async function checkpointAction(base: string, id: string): Promise<void> {
		const op = mutationOp(base);
		const key = `checkpoint:${id}`;

		if (!op || isBusy(key)) return;

		setBusy(key, true);

		try {
			// a refused action is answered with HTTP 200 and ok:false
			const refusal = runtimeAnswerError(await RuntimeService.postOp(op.name, { id }));

			if (refusal) throw new Error(refusal);

			checkpointsError = '';
			await loadCheckpoints();
		} catch (error: unknown) {
			checkpointsError = messageOf(error);
		} finally {
			setBusy(key, false);
		}
	}

	async function inspect(op: RuntimeOp): Promise<void> {
		const key = `read:${op.name}`;

		if (isBusy(key)) return;

		setBusy(key, true);

		try {
			inspected = { ...inspected, [op.name]: await readOp(op.name) };
		} finally {
			setBusy(key, false);
		}
	}
</script>

<div class="space-y-6">
	<div class="flex items-start justify-between gap-4">
		<p class="text-body-sm text-muted-foreground">
			Live values and controls the server exposes at <code>/v1/runtime</code>.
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
			{#if featuresOp}
				<details class={CARD_CLASS} open>
					<summary class={SUMMARY_CLASS}>
						<ChevronRight class="size-icon-sm transition-transform group-open:rotate-90" />

						<span class="flex-1">Features</span>

						<span class="text-caption text-muted-foreground">{features.length}</span>
					</summary>

					<div class={BODY_CLASS}>
						{#if featuresError}
							<p class="text-caption text-destructive">{featuresError}</p>
						{/if}

						{#if features.length === 0}
							<p class="text-caption text-muted-foreground">No features listed.</p>
						{/if}

						{#each features as feature (feature.name)}
							<div class="flex items-center justify-between gap-6 py-1">
								<div class="flex min-w-0 items-center gap-1.5">
									<p class="text-label">{feature.name.replaceAll('_', ' ')}</p>

									{#if feature.cost}
										<SettingsInfoTooltip text={feature.cost} />
									{/if}
								</div>

								<Switch
									checked={feature.enabled}
									disabled={isBusy(`feature:${feature.name}`) || !mutationOp('runtime.features')}
									onCheckedChange={(checked) => void toggleFeature(feature, checked)}
									size="md"
								/>
							</div>
						{/each}
					</div>
				</details>
			{/if}

			{#if telemetry}
				<details class={CARD_CLASS}>
					<summary class={SUMMARY_CLASS}>
						<ChevronRight class="size-icon-sm transition-transform group-open:rotate-90" />

						<span class="flex-1">Telemetry</span>
					</summary>

					<div class={BODY_CLASS}>
						<div class="flex justify-end">
							<Button onclick={() => void loadTelemetry()} size="sm" variant="ghost">
								Refresh
							</Button>
						</div>

						{#if telemetry.error}
							<p class="text-caption text-destructive">{telemetry.error}</p>
						{:else}
							<RuntimeValueList rows={telemetry.rows} />
						{/if}
					</div>
				</details>
			{/if}

			{#if status}
				<details class={CARD_CLASS}>
					<summary class={SUMMARY_CLASS}>
						<ChevronRight class="size-icon-sm transition-transform group-open:rotate-90" />

						<span class="flex-1">Status</span>
					</summary>

					<div class={BODY_CLASS}>
						<div class="flex justify-end">
							<Button onclick={() => void loadStatus()} size="sm" variant="ghost">Refresh</Button>
						</div>

						{#if status.error}
							<p class="text-caption text-destructive">{status.error}</p>
						{:else}
							<RuntimeValueList rows={status.rows} />
						{/if}
					</div>
				</details>
			{/if}

			{#if gameMode}
				<details class={CARD_CLASS}>
					<summary class={SUMMARY_CLASS}>
						<ChevronRight class="size-icon-sm transition-transform group-open:rotate-90" />

						<span class="flex-1">Game mode</span>
					</summary>

					<div class={BODY_CLASS}>
						<div class="flex justify-end">
							<Button onclick={() => void loadGameMode()} size="sm" variant="ghost">Refresh</Button>
						</div>

						{#if gameMode.error}
							<p class="text-caption text-destructive">{gameMode.error}</p>
						{:else}
							<RuntimeValueList rows={gameMode.rows} />
						{/if}
					</div>
				</details>
			{/if}

			{#if whiflashOp}
				<details class={CARD_CLASS}>
					<summary class={SUMMARY_CLASS}>
						<ChevronRight class="size-icon-sm transition-transform group-open:rotate-90" />

						<span class="flex-1">WhiFlash routing</span>

						<span class="text-caption text-muted-foreground">{whiflash.length}</span>
					</summary>

					<div class={BODY_CLASS}>
						{#if whiflashError}
							<p class="text-caption text-destructive">{whiflashError}</p>
						{/if}

						{#each whiflash as conversation (conversation.conversation_id)}
							<div
								class="flex flex-wrap items-baseline gap-2 border-b border-divider py-1.5 last:border-b-0"
							>
								<span class="min-w-0 flex-1 truncate font-mono text-caption">
									{conversation.conversation_id}
								</span>

								<span class="text-caption">{conversation.paradigm ?? 'unknown'}</span>

								{#if conversation.switched}
									<span class="text-caption text-amber-600 dark:text-amber-400">switched</span>
								{/if}

								<span class="text-caption text-muted-foreground">
									ar {conversation.ar_score ?? '–'} · diff {conversation.diffusion_score ?? '–'}
								</span>

								{#if conversation.reason}
									<span class="text-caption text-muted-foreground">
										{conversation.reason}
									</span>
								{/if}
							</div>
						{:else}
							<p class="text-caption text-muted-foreground">No conversation has been routed yet.</p>
						{/each}
					</div>
				</details>
			{/if}

			{#if checkpointsOp}
				<details class={CARD_CLASS}>
					<summary class={SUMMARY_CLASS}>
						<ChevronRight class="size-icon-sm transition-transform group-open:rotate-90" />

						<span class="flex-1">Checkpoints</span>

						<span class="text-caption text-muted-foreground">{checkpoints.length}</span>
					</summary>

					<div class={BODY_CLASS}>
						{#if checkpointsError}
							<p class="text-caption text-destructive">{checkpointsError}</p>
						{/if}

						{#each checkpoints as checkpoint (checkpoint.id)}
							<div
								class="flex flex-wrap items-center gap-2 rounded border border-divider px-2.5 py-2"
							>
								<span class="min-w-0 flex-1 truncate font-mono text-caption">
									{checkpoint.label || checkpoint.id}
								</span>

								<span class="text-caption text-muted-foreground">{checkpoint.kind}</span>

								<span class="text-caption text-muted-foreground">
									{formatFileSize(checkpoint.sizeBytes)}
								</span>

								{#if checkpoint.conversationId}
									<span class="text-caption text-muted-foreground">
										{checkpoint.conversationId}
									</span>
								{/if}

								{#if !checkpoint.available}
									<span class="text-caption text-muted-foreground">unavailable</span>
								{/if}

								{#if checkpoint.corrupt}
									<span class="text-caption text-destructive">corrupt</span>
								{/if}

								<Button
									disabled={isBusy(`checkpoint:${checkpoint.id}`) ||
										!mutationOp('runtime.checkpoints.restore')}
									onclick={() => requestAction('restore', checkpoint.id)}
									size="sm"
									variant="outline"
								>
									{pendingAction?.kind === 'restore' && pendingAction.id === checkpoint.id
										? 'Restore?'
										: 'Restore'}
								</Button>

								<Button
									disabled={isBusy(`checkpoint:${checkpoint.id}`) ||
										!mutationOp('runtime.checkpoints.delete')}
									onclick={() => requestAction('delete', checkpoint.id)}
									size="sm"
									variant="destructive"
								>
									{pendingAction?.kind === 'delete' && pendingAction.id === checkpoint.id
										? 'Delete?'
										: 'Delete'}
								</Button>

								{#if pendingAction?.id === checkpoint.id}
									<Button onclick={clearPending} size="sm" variant="ghost">Cancel</Button>
								{/if}
							</div>
						{:else}
							<p class="text-caption text-muted-foreground">No checkpoints saved.</p>
						{/each}
					</div>
				</details>
			{/if}

			<details class={CARD_CLASS}>
				<summary class={SUMMARY_CLASS}>
					<ChevronRight class="size-icon-sm transition-transform group-open:rotate-90" />

					<span class="flex-1">All runtime ops</span>

					<span class="text-caption text-muted-foreground">{index.length}</span>
				</summary>

				<div class={BODY_CLASS}>
					{#each opGroups as group (group.title)}
						<div class="space-y-1.5 py-1">
							<h5 class="text-caption text-muted-foreground">{group.title}</h5>

							{#each group.ops as op (op.name)}
								{@const result = inspected[op.name]}

								<div class="rounded border border-divider px-2.5 py-2">
									<div class="flex flex-wrap items-center gap-2">
										<code class="text-caption">{op.name}</code>

										{#each op.methods as method (method)}
											<span class="rounded bg-muted px-1 text-caption">{method}</span>
										{/each}

										{#if op.args.length > 0}
											<span class="text-caption text-muted-foreground">
												({op.args.join(', ')})
											</span>
										{/if}

										{#if op.methods.length === 0 || op.methods.includes('GET')}
											<Button
												class="ml-auto"
												disabled={isBusy(`read:${op.name}`)}
												onclick={() => void inspect(op)}
												size="sm"
												variant="ghost"
											>
												{isBusy(`read:${op.name}`) ? 'Reading…' : 'Read'}
											</Button>
										{/if}
									</div>

									{#if op.description}
										<p class="mt-1 text-caption text-muted-foreground">
											{op.description}
										</p>
									{/if}

									{#if result}
										<div class="mt-2 border-t border-divider pt-2">
											{#if result.error}
												<p class="text-caption text-destructive">{result.error}</p>
											{:else}
												<RuntimeValueList rows={result.rows} />
											{/if}
										</div>
									{/if}
								</div>
							{/each}
						</div>
					{/each}
				</div>
			</details>
		</div>
	{/if}
</div>

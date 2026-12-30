<!--
	The Logs section of the settings: the filters of the server's runtime log ring
	(features, minimum level) over a live tail that reads it once a second while
	open. The tail can be paused and resumed, cleared on the server, and exported
	as a text file. An older server without the endpoint says so instead.
-->
<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Label } from '@ggml-org/llama-ui/ui/label';
	import * as ToggleGroup from '@ggml-org/llama-ui/ui/toggle-group';
	import { Download, Pause, Play, Trash2 } from '@lucide/svelte';
	import { ICON_CLASS_SM, RUNTIME_LOG_FEATURES, RUNTIME_LOG_LEVELS } from '#lib/constants/index.ts';
	import { runtimeLogsStore } from '#lib/stores/index.ts';
	import { runtimeLogLevelClass, runtimeLogsToText } from '#lib/utils/index.ts';
	import { tick, untrack } from 'svelte';

	// the tail runs while this tab is on screen, and stops when it leaves
	$effect(() => untrack(() => runtimeLogsStore.watch()));

	let listEl = $state<HTMLDivElement | null>(null);
	// follow new entries unless the reader scrolled up
	let stick = $state(true);
	// a clear is on its way: one at a time
	let clearing = $state(false);

	$effect(() => {
		void runtimeLogsStore.entries.length;

		if (!stick) return;

		void tick().then(() => listEl?.scrollTo({ top: listEl.scrollHeight }));
	});

	function handleScroll(event: Event & { currentTarget: HTMLDivElement }): void {
		const el = event.currentTarget;

		stick = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
	}

	function timeOf(tsMs: number): string {
		const date = new Date(tsMs);

		return `${date.toLocaleTimeString([], { hour12: false })}.${String(
			date.getMilliseconds()
		).padStart(3, '0')}`;
	}

	async function clearLogs(): Promise<void> {
		if (clearing) return;

		clearing = true;

		try {
			await runtimeLogsStore.clear();
		} finally {
			clearing = false;
		}
	}

	function exportLogs(): void {
		const text = runtimeLogsToText(runtimeLogsStore.entries, {
			features: runtimeLogsStore.features,
			level: runtimeLogsStore.level
		});
		const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
		const anchor = document.createElement('a');

		anchor.href = url;
		anchor.download = `runtime-logs-${new Date().toISOString().replace(/[:.]/g, '-')}.txt`;
		document.body.appendChild(anchor);
		anchor.click();
		anchor.remove();
		URL.revokeObjectURL(url);
	}
</script>

<div class="flex flex-col gap-5">
	<div class="space-y-4">
		<div class="space-y-2">
			<div class="flex items-center justify-between gap-4">
				<Label class="text-label">Features</Label>

				<Button onclick={() => void runtimeLogsStore.toggleAll()} size="sm" variant="ghost">
					{runtimeLogsStore.features.length === RUNTIME_LOG_FEATURES.length ? 'None' : 'All'}
				</Button>
			</div>

			<div class="flex flex-wrap gap-1.5" role="group" aria-label="Log feature filters">
				{#each RUNTIME_LOG_FEATURES as feature (feature)}
					{@const active = runtimeLogsStore.features.includes(feature)}
					<button
						aria-pressed={active}
						class={[
							'rounded-md border px-2.5 py-1 text-caption font-medium transition-colors',
							active
								? 'border-primary bg-primary text-primary-foreground'
								: 'border-divider bg-background text-foreground hover:bg-muted'
						]}
						onclick={() => {
							const next = active
								? runtimeLogsStore.features.filter((f) => f !== feature)
								: [...runtimeLogsStore.features, feature];
							void runtimeLogsStore.setFeatures(next);
						}}
						type="button"
					>
						{feature}
					</button>
				{/each}
			</div>

			<p class="text-caption text-muted-foreground">Nothing selected reads every feature.</p>
		</div>

		<div class="space-y-2">
			<Label class="text-label" for="runtime-log-level">Level</Label>

			<ToggleGroup.Root
				id="runtime-log-level"
				onValueChange={(value) => {
					if (typeof value === 'string' && value) void runtimeLogsStore.setLevel(value);
				}}
				type="single"
				value={runtimeLogsStore.level}
			>
				{#each RUNTIME_LOG_LEVELS as level (level)}
					<ToggleGroup.Item value={level}>{level}</ToggleGroup.Item>
				{/each}
			</ToggleGroup.Root>

			<p class="text-caption text-muted-foreground">Shows this level and above.</p>
		</div>
	</div>

	<div class="flex flex-wrap items-center gap-2">
		<Button
			onclick={() => {
				if (runtimeLogsStore.paused) void runtimeLogsStore.resume();
				else runtimeLogsStore.pause();
			}}
			size="sm"
			variant="outline"
		>
			{#if runtimeLogsStore.paused}
				<Play class={ICON_CLASS_SM} />
				Resume
			{:else}
				<Pause class={ICON_CLASS_SM} />
				Pause
			{/if}
		</Button>

		<Button disabled={clearing} onclick={() => void clearLogs()} size="sm" variant="outline">
			<Trash2 class={ICON_CLASS_SM} />
			Clear
		</Button>

		<Button
			disabled={runtimeLogsStore.entries.length === 0}
			onclick={exportLogs}
			size="sm"
			variant="outline"
		>
			<Download class={ICON_CLASS_SM} />
			Export
		</Button>

		<span class="ml-auto text-caption text-muted-foreground">
			{runtimeLogsStore.entries.length} entries
			{#if runtimeLogsStore.dropped > 0}
				· {runtimeLogsStore.dropped} dropped
			{/if}
		</span>
	</div>

	{#if runtimeLogsStore.isUnavailable}
		<div
			class="flex flex-col items-center gap-3 rounded-md border border-divider px-4 py-10 text-center"
		>
			<p class="text-body-sm text-muted-foreground">
				The logs endpoint is not available on this server.
			</p>

			<Button onclick={() => void runtimeLogsStore.retry()} size="sm" variant="outline">
				Try again
			</Button>
		</div>
	{:else}
		<div
			bind:this={listEl}
			class="h-72 overflow-y-auto rounded-md border border-divider bg-muted/30 p-3 font-mono text-caption"
			onscroll={handleScroll}
		>
			{#each runtimeLogsStore.entries as entry (entry.seq)}
				<div class="flex items-baseline gap-2 py-0.5">
					<span class="shrink-0 text-muted-foreground/60">{entry.seq}</span>

					<span class="shrink-0 text-muted-foreground">{timeOf(entry.ts_ms)}</span>

					<span class="w-10 shrink-0 uppercase {runtimeLogLevelClass(entry.level)}">
						{entry.level}
					</span>

					<span class="shrink-0 text-muted-foreground">{entry.feature}</span>

					<span class="min-w-0 break-words whitespace-pre-wrap">{entry.text}</span>
				</div>
			{:else}
				<p class="py-8 text-center text-muted-foreground">
					{runtimeLogsStore.available === null ? 'Reading logs…' : 'No log entries yet'}
				</p>
			{/each}
		</div>

		{#if runtimeLogsStore.error}
			<p class="text-caption text-destructive">{runtimeLogsStore.error}</p>
		{/if}
	{/if}
</div>

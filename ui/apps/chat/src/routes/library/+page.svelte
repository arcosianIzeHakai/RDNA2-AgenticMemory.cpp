<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { COPY_FEEDBACK_RESET_MS } from '#lib/constants/index.ts';
	import { RuntimeService } from '#lib/services/index.ts';
	import { type LibrarySearchHit, readLibrarySearch } from '#lib/utils/index.ts';

	let query = $state('');
	let searching = $state(false);
	let error = $state('');
	let answer = $state('');
	let embeddingModel = $state('');
	let hits = $state<LibrarySearchHit[]>([]);
	let copied = $state('');
	let path = $state('');
	let vectors = $state(0);

	async function search(forceDeliberate = false): Promise<void> {
		const q = query.trim();

		if (!q || searching) return;

		searching = true;
		error = '';
		copied = '';

		try {
			const parsed = readLibrarySearch(
				await RuntimeService.postOp('index.search', {
					deliberate: forceDeliberate,
					limit: 8,
					query: q
				})
			);

			answer = parsed.memoryAnswer;
			embeddingModel = parsed.embeddingModel;
			path = parsed.path;
			vectors = parsed.vectors;
			hits = parsed.hits;
		} catch (cause: unknown) {
			error = cause instanceof Error ? cause.message : String(cause);
		} finally {
			searching = false;
		}
	}

	function referenceOf(hit: LibrarySearchHit): string {
		return `@${hit.filePath}#L${hit.startLine}`;
	}

	async function copyReference(hit: LibrarySearchHit): Promise<void> {
		const reference = referenceOf(hit);

		try {
			await navigator.clipboard.writeText(reference);
			copied = reference;
			setTimeout(() => {
				if (copied === reference) copied = '';
			}, COPY_FEEDBACK_RESET_MS);
		} catch {
			error = 'The clipboard is unavailable in this browser.';
		}
	}
</script>

<svelte:head>
	<title>Library - runtime</title>
</svelte:head>

<div class="mx-auto max-w-3xl space-y-4 p-4">
	<h1 class="text-title">Library</h1>

	<p class="text-body-sm text-muted-foreground">
		Searches the indexed workspace and the runtime's memory. Copy a reference
		(<code class="font-mono">@file#Lline</code>) into any client's prompt to point the model at the
		source.
	</p>

	<form
		class="flex gap-2"
		onsubmit={(event) => {
			event.preventDefault();
			void search();
		}}
	>
		<Input bind:value={query} placeholder="What are you looking for?" />

		<Button disabled={searching || !query.trim()} type="submit">
			{searching ? 'Searching…' : 'Search'}
		</Button>

		<Button
			disabled={searching || !query.trim()}
			onclick={() => void search(true)}
			type="button"
			variant="outline"
		>
			Reason about this
		</Button>
	</form>

	{#if path || vectors > 0}
		<p class="text-caption text-muted-foreground">
			Memory path: <span class="font-mono">{path || '–'}</span> · Vectors:
			<span class="font-mono">{vectors}</span>

			{#if embeddingModel}· Embeddings: <span class="font-mono">{embeddingModel}</span>{/if}
		</p>
	{/if}

	{#if error}
		<p
			class="rounded-md border border-destructive/40 bg-destructive/10 px-2.5 py-2 text-caption text-destructive"
		>
			{error}
		</p>
	{/if}

	{#if copied}
		<p class="text-caption text-muted-foreground">Copied {copied}</p>
	{/if}

	<section class="space-y-2">
		<h2 class="text-label font-semibold">
			Memory answer
			{#if path === 'fast'}
				<span class="font-normal text-muted-foreground"> - best source excerpt</span>
			{:else if path === 'deliberate'}
				<span class="font-normal text-muted-foreground"> - CPU helper synthesis</span>
			{/if}
		</h2>

		<p class="text-body-sm">{answer || 'No answer yet.'}</p>
	</section>

	<section class="space-y-2">
		<h2 class="text-label font-semibold">
			Sources
			{#if embeddingModel}<span class="text-caption font-normal text-muted-foreground"
					> - embeddings {embeddingModel}</span
				>{/if}
		</h2>

		{#if hits.length === 0}
			<p class="text-caption text-muted-foreground">No sources yet.</p>
		{:else}
			<ul class="space-y-2">
				{#each hits as hit (hit.filePath + hit.startLine)}
					<li class="rounded-md border border-divider px-2.5 py-2">
						<div class="flex items-start justify-between gap-2">
							<p class="truncate font-mono text-caption text-muted-foreground" title={hit.filePath}>
								{hit.filePath}:{hit.startLine}
							</p>

							<Button onclick={() => void copyReference(hit)} size="sm" variant="outline">
								Copy ref
							</Button>
						</div>

						{#if hit.snippet}
							<p class="mt-1 line-clamp-3 text-caption">{hit.snippet}</p>
						{/if}
					</li>
				{/each}
			</ul>
		{/if}
	</section>
</div>

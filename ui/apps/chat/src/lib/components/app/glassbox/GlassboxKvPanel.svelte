<script>
	import { fetchPanel, mapKvStatus, RUNTIME_ROUTES } from './glassbox-data.mjs';
	import GlassboxState from './GlassboxState.svelte';
	import { onMount } from 'svelte';

	let loading = $state(true);
	let error = $state('');
	let view = $state(mapKvStatus({}));

	async function refresh() {
		loading = true;
		error = '';
		const outcome = await fetchPanel(RUNTIME_ROUTES.status);

		loading = false;
		error = outcome.error ?? '';
		view = mapKvStatus(outcome.data ?? {});
	}

	onMount(refresh);
</script>

<section class="rounded-md border border-border p-3">
	<header class="mb-2 flex items-center justify-between">
		<h2 class="text-label font-semibold">KV &amp; cache</h2>

		<button class="text-caption underline" onclick={refresh}>refresh</button>
	</header>

	<GlassboxState
		emptyLabel="no cache metrics reported"
		{error}
		phase={loading ? 'loading' : error ? 'error' : view.phase}
	>
		<ul class="space-y-1 text-caption">
			{#each view.rows as row (row.label)}
				<li><span class="text-muted-foreground">{row.label}:</span> {row.value}</li>
			{/each}
		</ul>
	</GlassboxState>
</section>

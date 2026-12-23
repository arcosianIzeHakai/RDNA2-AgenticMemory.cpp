<script>
	import { fetchPanel, mapSessions, RUNTIME_ROUTES } from './glassbox-data.mjs';
	import GlassboxState from './GlassboxState.svelte';
	import { onMount } from 'svelte';

	let loading = $state(true);
	let error = $state('');
	let view = $state(mapSessions({}));

	async function refresh() {
		loading = true;
		error = '';
		const outcome = await fetchPanel(RUNTIME_ROUTES.checkpoints);

		loading = false;
		error = outcome.error ?? '';
		view = mapSessions(outcome.data ?? {});
	}

	onMount(refresh);
</script>

<section class="rounded-md border border-border p-3">
	<header class="mb-2 flex items-center justify-between">
		<h2 class="text-label font-semibold">Sessions &amp; conversations</h2>

		<button class="text-caption underline" onclick={refresh}>refresh</button>
	</header>

	{#if view.adapter}
		<p class="text-muted-foreground mb-1 text-caption">adapter: {view.adapter}</p>
	{/if}

	<GlassboxState
		emptyLabel="no checkpoints stored"
		{error}
		phase={loading ? 'loading' : error ? 'error' : view.phase}
	>
		<ul class="space-y-1 text-caption">
			{#each view.items as item (item.id)}
				<li>
					<span class="font-medium">{item.label}</span>{#if item.pinned}<span
							class="text-muted-foreground"
						>
							(pinned)</span
						>{/if}

					{#if item.detail}<span class="text-muted-foreground"> - {item.detail}</span>{/if}
				</li>
			{/each}
		</ul>
	</GlassboxState>
</section>

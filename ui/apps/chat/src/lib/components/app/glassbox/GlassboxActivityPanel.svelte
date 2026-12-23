<script>
	import { fetchPanel, mapActivity, RUNTIME_ROUTES } from './glassbox-data.mjs';
	import GlassboxState from './GlassboxState.svelte';
	import { onMount } from 'svelte';

	let loading = $state(true);
	let error = $state('');
	let view = $state(mapActivity({}));

	async function refresh() {
		loading = true;
		error = '';
		const outcome = await fetchPanel(RUNTIME_ROUTES.receipts);

		loading = false;
		error = outcome.error ?? '';
		view = mapActivity(outcome.data ?? {});
	}

	onMount(refresh);
</script>

<section class="rounded-md border border-border p-3">
	<header class="mb-2 flex items-center justify-between">
		<h2 class="text-label font-semibold">Tool &amp; agent activity</h2>

		<button class="text-caption underline" onclick={refresh}>refresh</button>
	</header>

	<GlassboxState
		emptyLabel="no activity receipts"
		{error}
		phase={loading ? 'loading' : error ? 'error' : view.phase}
	>
		<p class="text-muted-foreground mb-1 text-caption">{view.count} receipts</p>

		<ul class="space-y-1 text-caption">
			{#each view.items as item (item.id)}
				<li>
					<span class={item.ok ? 'font-medium' : 'text-destructive font-medium'}
						>{item.ok ? 'ok' : 'failed'}</span
					>

					<span> {item.label}</span>

					{#if item.detail}<span class="text-muted-foreground"> - {item.detail}</span>{/if}
				</li>
			{/each}
		</ul>
	</GlassboxState>
</section>

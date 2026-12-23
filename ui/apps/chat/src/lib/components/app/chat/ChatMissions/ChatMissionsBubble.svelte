<script lang="ts">
	// The floating Argus bubble: a Messenger-style key that opens the missions
	// drawer. The badge counts missions that are still running; a dot marks
	// helper suggestions waiting for confirmation.
	import ArgusMark from './ArgusMark.svelte';
	import { missionsStore } from '#lib/stores/index.ts';

	const active = $derived(missionsStore.activeCount);
	const hasSuggestions = $derived(missionsStore.suggestions.length > 0);
</script>

<button
	aria-expanded={missionsStore.drawerOpen}
	aria-label={active > 0 ? `Missions (${active} active)` : 'Missions'}
	class={[
		'fixed right-4 bottom-24 z-30 flex size-12 items-center justify-center rounded-full border shadow-(--elevation-raised) transition-transform',
		'border-border/70 bg-background/95 text-foreground backdrop-blur hover:scale-105 active:scale-95',
		missionsStore.drawerOpen && 'border-info/60 text-info'
	]}
	onclick={() =>
		missionsStore.drawerOpen ? missionsStore.closeDrawer() : missionsStore.openDrawer()}
	type="button"
>
	<ArgusMark class="size-6" />

	{#if active > 0}
		<span
			class="absolute -top-1 -right-1 flex size-5 items-center justify-center rounded-full bg-info text-caption-sm font-semibold text-info-foreground"
		>
			{active > 9 ? '9+' : active}
		</span>
	{:else if hasSuggestions}
		<span class="absolute top-1 right-1 size-2 rounded-full bg-warning"></span>
	{/if}
</button>

<script lang="ts">
	import MissionBoom from './MissionBoom.svelte';
	import MissionErrorBoundary from '#lib/components/app/chat/ChatMissions/MissionErrorBoundary.svelte';

	let { explode = false }: { explode?: boolean } = $props();
</script>

<MissionErrorBoundary label="Test surface">
	{#if explode}
		<MissionBoom />
	{:else}
		<p>boundary content</p>
	{/if}
</MissionErrorBoundary>

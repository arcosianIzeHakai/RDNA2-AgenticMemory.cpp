<script>
	import GlassboxActivityPanel from '#lib/components/app/glassbox/GlassboxActivityPanel.svelte';
	import GlassboxKvPanel from '#lib/components/app/glassbox/GlassboxKvPanel.svelte';
	import GlassboxSessionsPanel from '#lib/components/app/glassbox/GlassboxSessionsPanel.svelte';
</script>

<svelte:head>
	<title>Glass box - runtime</title>
</svelte:head>

<div class="mx-auto grid max-w-5xl gap-3 p-4 md:grid-cols-2">
	<h1 class="text-title md:col-span-2">Glass box</h1>

	<GlassboxKvPanel />

	<GlassboxSessionsPanel />

	<div class="md:col-span-2">
		<GlassboxActivityPanel />
	</div>
</div>

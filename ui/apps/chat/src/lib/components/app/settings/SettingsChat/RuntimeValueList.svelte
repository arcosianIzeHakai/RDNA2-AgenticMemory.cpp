<!--
	A runtime answer as read-only rows: the dotted key of each value in a mono
	column beside it, as a telemetry or status answer flattens to.
-->
<script lang="ts">
	import type { RuntimeValueRow } from '#lib/types/index.ts';

	interface Props {
		emptyLabel?: string;
		rows: RuntimeValueRow[];
	}

	let { emptyLabel = 'No values', rows }: Props = $props();
</script>

{#if rows.length === 0}
	<p class="text-caption text-muted-foreground">{emptyLabel}</p>
{:else}
	<dl class="grid grid-cols-[minmax(8rem,auto)_1fr] gap-x-4 gap-y-1 font-mono text-caption">
		{#each rows as row (row.key)}
			<dt class="truncate text-muted-foreground" title={row.key}>{row.key}</dt>

			<dd class="min-w-0 break-all">{row.value}</dd>
		{/each}
	</dl>
{/if}

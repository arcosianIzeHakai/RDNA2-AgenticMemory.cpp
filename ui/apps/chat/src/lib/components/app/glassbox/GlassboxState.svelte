<script>
	import { panelPhase } from './glassbox-data.mjs';

	/**
	 * Renders the loading / error / empty / ready states of a glass-box panel.
	 * @type {{ phase: 'loading' | 'error' | 'empty' | 'ready', error?: string,
	 *          emptyLabel?: string, children: import('svelte').Snippet }}
	 */
	let { children, emptyLabel = 'nothing to show yet', error = '', phase } = $props();

	const resolved = $derived(phase === 'ready' ? panelPhase({ items: [true] }) : phase);
</script>

{#if resolved === 'loading'}
	<p class="text-muted-foreground text-caption">loading…</p>
{:else if resolved === 'error'}
	<p class="text-destructive text-caption" role="alert">{error || 'request failed'}</p>
{:else if resolved === 'empty'}
	<p class="text-muted-foreground text-caption">{emptyLabel}</p>
{:else}
	{@render children()}
{/if}

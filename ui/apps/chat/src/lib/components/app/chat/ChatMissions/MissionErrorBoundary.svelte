<script lang="ts">
	// Keeps a rendering fault in one mission surface from taking the chat down:
	// the failed snippet replaces the drawer/board and offers a reset.
	import type { Snippet } from 'svelte';

	interface Props {
		children: Snippet;
		/** What the boundary wraps, for the fallback's text. */
		label?: string;
		onError?: (error: unknown) => void;
	}

	let { children, label = 'The mission view', onError }: Props = $props();

	function textOf(error: unknown): string {
		return error instanceof Error ? error.message : String(error);
	}
</script>

<svelte:boundary onerror={(error) => onError?.(error)}>
	{@render children()}

	{#snippet failed(error, reset)}
		<div class="m-2 rounded-lg border border-destructive/40 bg-destructive/5 p-3 text-body-sm">
			<p class="font-medium text-destructive">{label} hit an error.</p>

			<p class="mt-1 break-words text-muted-foreground">{textOf(error)}</p>

			<button
				class="mt-2 rounded-md border border-border px-2 py-1 text-caption hover:bg-muted"
				onclick={reset}
				type="button"
			>
				Try again
			</button>
		</div>
	{/snippet}
</svelte:boundary>

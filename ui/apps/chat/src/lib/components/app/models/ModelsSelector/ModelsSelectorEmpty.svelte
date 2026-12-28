<script lang="ts">
	import { ROUTES } from '#lib/constants/index.ts';
	import { goto } from '#lib/utils/navigation.ts';
	import { resolve } from '$app/paths';

	interface Props {
		/** Compact (composer trigger) instead of the picker's padded block. */
		compact?: boolean;
	}

	let { compact = false }: Props = $props();
</script>

<div class={compact ? '' : 'px-4 py-3'}>
	<p
		class={compact
			? 'text-caption font-medium text-foreground'
			: 'text-body-sm font-medium text-foreground'}
	>
		No models yet
	</p>
	<p
		class={compact
			? 'mt-0.5 text-caption text-muted-foreground'
			: 'mt-1 text-body-sm text-muted-foreground'}
	>
		Models come from the RDNA2 launcher presets. Start a model from the launcher, or add a model
		folder in Settings.
	</p>
	<button
		aria-label="Open Settings to add a model folder"
		class={compact
			? 'mt-0.5 text-caption font-medium text-foreground underline underline-offset-4'
			: 'mt-2 text-body-sm font-medium text-foreground underline underline-offset-4'}
		onclick={() => goto(resolve(ROUTES.SETTINGS))}
		type="button"
	>
		Open Settings
	</button>
</div>

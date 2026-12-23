<script lang="ts">
	import type { MissionState } from '#lib/types/index.ts';
	import { missionStateLabel } from '#lib/utils/missions.ts';

	interface Props {
		state: MissionState;
	}

	let { state }: Props = $props();

	const TONE: Record<MissionState, string> = {
		aborted: 'border-border text-muted-foreground',
		bounded: 'border-warning/40 text-warning',
		completed: 'border-success/40 text-success',
		planned: 'border-border text-muted-foreground',
		rejected: 'border-destructive/40 text-destructive',
		reviewing: 'border-info/40 text-info',
		running: 'border-info/40 text-info',
		unknown: 'border-border text-muted-foreground'
	};
</script>

<span
	class={[
		'inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 text-caption font-medium',
		TONE[state]
	]}
>
	{#if state === 'running' || state === 'reviewing'}
		<span class="size-1.5 animate-pulse rounded-full bg-current"></span>
	{/if}
	{missionStateLabel(state)}
</span>

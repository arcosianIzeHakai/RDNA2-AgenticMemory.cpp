<script lang="ts">
	// A mission's (or one member's) background tasks, straight from the
	// server's task_list/task_result state: list, state, responsible owner,
	// log tail, stop and send-to-agent. Nothing here is client-owned state.
	import MissionTaskRow from './MissionTaskRow.svelte';
	import { missionsStore } from '#lib/stores/index.ts';
	import type { MissionBackgroundTask } from '#lib/types/index.ts';

	interface Props {
		missionId: string;
		tasks: MissionBackgroundTask[];
		title?: string;
	}

	let { missionId, tasks, title = 'Background tasks' }: Props = $props();
</script>

<section aria-label={title} class="flex flex-col gap-1.5">
	<div class="flex items-center justify-between gap-2">
		<h3 class="text-caption font-medium tracking-wide text-muted-foreground uppercase">{title}</h3>

		<button
			aria-label={`Refresh ${title.toLowerCase()}`}
			class="rounded-md border border-border px-2 py-0.5 text-caption hover:bg-muted"
			onclick={() => void missionsStore.loadTasks(missionId)}
			type="button"
		>
			Refresh
		</button>
	</div>

	{#if tasks.length === 0}
		<p
			class="rounded-md border border-dashed border-border px-2 py-2 text-caption text-muted-foreground"
		>
			No background tasks yet. Tasks adopted or created by panel models appear here from the server.
		</p>
	{:else}
		{#each tasks as task (task.id)}
			<MissionTaskRow {task} />
		{/each}
	{/if}
</section>

<script lang="ts">
	// One background task: its server-reported state, the responsible agent,
	// the log tail, and the stop/send controls. All state arrives from the
	// server (task_list/task_result); this row only invokes the contract ops.
	import { missionsStore } from '#lib/stores/index.ts';
	import type { MissionBackgroundTask } from '#lib/types/index.ts';
	import {
		isMissionTaskTerminal,
		missionTaskStateLabel,
		taskResponsibleLabel
	} from '#lib/utils/missions.ts';

	let { task }: { task: MissionBackgroundTask } = $props();
	let message = $state('');
	const terminal = $derived(isMissionTaskTerminal(task.state));
	const attention = $derived(task.state === 'blocked' || task.state === 'handoff_pending');
</script>

<article
	aria-label={`Background task ${task.title}`}
	class="rounded-md border border-border/60 px-2 py-1.5"
>
	<div class="flex flex-wrap items-center gap-1.5">
		<span class="min-w-0 flex-1 break-words text-body-sm font-medium">{task.title}</span>

		<span
			class={[
				'rounded-full border px-2 py-0.5 text-caption-sm font-medium',
				attention
					? 'border-warning/40 bg-warning/10 text-warning'
					: 'border-border text-muted-foreground'
			]}
		>
			{missionTaskStateLabel(task.state)}
		</span>
	</div>

	<p class={['mt-0.5 text-caption', attention ? 'text-warning' : 'text-muted-foreground']}>
		{taskResponsibleLabel(task)}{task.owner && !attention ? ` · ${task.owner}` : ''}
		{#if task.missionId}<span class="font-mono"> · {task.missionId}</span>{/if}
	</p>

	{#if task.error}
		<p class="mt-0.5 text-caption text-destructive">{task.error}</p>
	{/if}

	<details class="mt-1 rounded-md border border-border/60">
		<summary class="cursor-pointer px-2 py-1 text-caption font-medium">Log tail</summary>

		<p
			class="max-h-40 overflow-y-auto border-t border-border/60 px-2 py-1 font-mono text-caption break-words whitespace-pre-wrap"
		>
			{task.logs || 'No log output recorded yet.'}
		</p>
	</details>

	{#if task.commandScript}
		<details class="mt-1 rounded-md border border-border/60">
			<summary class="cursor-pointer px-2 py-1 text-caption font-medium">
				Command{task.commandKind ? ` (${task.commandKind})` : ''}
			</summary>

			<p
				class="border-t border-border/60 px-2 py-1 font-mono text-caption break-words whitespace-pre-wrap"
			>
				{task.commandScript}{#if task.cwd}
					<span class="block text-muted-foreground">cwd: {task.cwd}</span>
				{/if}
			</p>
		</details>
	{/if}

	{#if task.artifacts.length > 0}
		<p class="mt-1 text-caption text-muted-foreground">Artifacts: {task.artifacts.join(', ')}</p>
	{/if}

	<div class="mt-1.5 flex flex-wrap items-center gap-1.5">
		<button
			aria-label={`Stop task ${task.id}`}
			class="rounded-md border border-border px-2 py-0.5 text-caption text-destructive hover:bg-muted disabled:opacity-40"
			disabled={terminal}
			onclick={() => void missionsStore.stopTask(task.id)}
			type="button"
		>
			Stop task
		</button>

		<button
			aria-label={`Load log for task ${task.id}`}
			class="rounded-md border border-border px-2 py-0.5 text-caption hover:bg-muted"
			onclick={() => void missionsStore.loadTaskResult(task.id)}
			type="button"
		>
			Load log
		</button>

		<span class="flex min-w-0 flex-1 items-center gap-1.5">
			<input
				bind:value={message}
				aria-label={`Message for the agent owning task ${task.id}`}
				class="min-w-0 flex-1 rounded-md border border-border bg-background px-2 py-0.5 text-caption"
				onkeydown={(event) => {
					if (event.key === 'Enter' && message.trim()) {
						void missionsStore.sendTask(task.id, message);
						message = '';
					}
				}}
				placeholder="Message for the next panel agent…"
				type="text"
			/>

			<button
				aria-label={`Send to agent for task ${task.id}`}
				class="rounded-md border border-border px-2 py-0.5 text-caption hover:bg-muted disabled:opacity-40"
				disabled={!message.trim()}
				onclick={() => {
					void missionsStore.sendTask(task.id, message);
					message = '';
				}}
				type="button"
			>
				Send to agent
			</button>
		</span>
	</div>
</article>

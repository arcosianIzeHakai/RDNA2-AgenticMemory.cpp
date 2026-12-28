<script lang="ts">
	// The per-member Expand tab of the missions drawer (a drawer tab, not a
	// route): model + preset identity, the exact prompt the server sent, live
	// reasoning/content/tool activity, tool calls and results, the final
	// response, review verdicts, and this member's own background tasks.
	// Everything shown is server-returned state; opening any client and
	// reloading reconstructs the identical view from the server.
	import MissionTaskPanel from './MissionTaskPanel.svelte';
	import { missionsStore } from '#lib/stores/index.ts';
	import type { MissionBackgroundTask, MissionMember } from '#lib/types/index.ts';

	interface Props {
		missionId: string;
		model: string;
		member: MissionMember | null;
		tasks?: MissionBackgroundTask[];
	}

	let { member, missionId, model, tasks = [] }: Props = $props();

	function display(value: unknown): string {
		if (typeof value === 'string') return value;

		return value == null ? '' : JSON.stringify(value, null, 2);
	}

	const panels = $derived(
		member
			? [
					{ content: member.prompt || 'No prompt recorded yet.', title: 'Prompt' },
					{ content: member.reasoning, title: 'Reasoning' },
					{ content: display(member.toolActivity), title: 'Tool activity' },
					{ content: member.response, title: 'Response' },
					{
						content: display({
							reasoning: member.reviewReasoning,
							toolActivity: member.reviewToolActivity,
							verdict: member.review
						}),
						title: 'Review verdicts'
					}
				]
			: []
	);
</script>

<section
	aria-label={`Expanded member ${model}`}
	class="flex flex-col gap-2"
	data-testid="mission-member-expand"
>
	<div class="flex flex-wrap items-center gap-2">
		<button
			class="rounded-md border border-border px-2 py-0.5 text-caption hover:bg-muted"
			onclick={() => missionsStore.closeMemberExpand()}
			type="button"
		>
			Back to mission
		</button>

		{#if member}
			<span class="min-w-0 flex-1">
				<span class="block truncate text-body-sm font-medium">{member.model}</span>

				<span class="block text-caption text-muted-foreground">
					{member.preset || member.backend || 'preset not recorded'}
					{#if member.backend && member.preset}· {member.backend}{/if}
					· {member.status || 'pending'}
					{#if member.actor}· invoked by {member.actor}{/if}

					{#if member.tokens > 0}· {member.tokens.toLocaleString()} tokens{/if}
				</span>
			</span>
		{/if}
	</div>

	{#if !member}
		<p
			class="rounded-md border border-dashed border-border px-3 py-4 text-center text-body-sm text-muted-foreground"
		>
			This member is not in the server's current transcript for mission {missionId}. Refresh the
			mission to reload its members from the server.
		</p>
	{:else}
		{#if member.error}
			<p
				class="rounded-md border border-destructive/40 bg-destructive/5 px-2 py-1.5 text-caption text-destructive"
			>
				{member.error}
			</p>
		{/if}

		{#each panels as panel (panel.title)}
			<details class="rounded-md border border-border/60" open={panel.title === 'Prompt'}>
				<summary class="cursor-pointer px-2 py-1 text-caption font-medium">{panel.title}</summary>

				<p
					class="max-h-80 overflow-y-auto border-t border-border/60 px-2 py-1 font-mono text-body-sm break-words whitespace-pre-wrap"
				>
					{panel.content || 'No activity recorded yet.'}
				</p>
			</details>
		{/each}

		<MissionTaskPanel {missionId} {tasks} title="This model's background tasks" />
	{/if}
</section>

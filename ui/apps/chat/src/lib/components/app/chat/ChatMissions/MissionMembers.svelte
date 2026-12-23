<script lang="ts">
	import type { MissionRoundTable, MissionState } from '#lib/types/index.ts';
	import { missionPhaseLabel } from '#lib/utils/mission-models.ts';
	import { isMissionTerminal } from '#lib/utils/missions.ts';
	let { table, expanded = false, state }: { table: MissionRoundTable; expanded?: boolean; state?: MissionState } = $props();
	const members = $derived(table.models.map((model) => table.members.find((m) => m.model === model)
		?? { model, status: 'pending', reasoning: '', response: '', toolActivity: [], review: null,
			reviewReasoning: '', reviewToolActivity: [], error: '' }));
	function display(value: unknown): string {
		if (typeof value === 'string') return value;
		return value == null ? '' : JSON.stringify(value, null, 2);
	}
	function evidence(review: unknown): unknown {
		if (!review || typeof review !== 'object') return null;
		const r = review as Record<string, unknown>;
		return r.evidence ?? (Array.isArray(r.verdicts)
			? r.verdicts.map((v: Record<string, unknown>) => ({ criterion: v.id, evidence: v.evidence }))
			: null);
	}
	const progress = $derived(table.phase === 'review' || table.resumePhase === 'review'
		? table.reviewIndex : table.memberIndex);
</script>

<section class="flex flex-col gap-2" aria-label="Mission model activity">
	<p class="text-caption text-muted-foreground">
		{missionPhaseLabel(table.phase, state)}{table.paused && (!state || !isMissionTerminal(state)) ? ' · paused' : ''} ·
		{Math.min(progress, table.models.length)}/{table.models.length} models
		{#if table.phase === 'plan' && (!state || !isMissionTerminal(state))} · Planning acceptance criteria{/if}
	</p>
	{#if table.error}<p class="text-caption text-destructive">{table.error}</p>{/if}
	<div class={expanded ? 'grid grid-cols-1 items-start gap-3 lg:grid-cols-2' : 'flex flex-col gap-2'}>
	{#each members as member, index (index)}
		{@const live = index === (table.phase === 'review' ? table.reviewIndex : table.memberIndex) ? table.live : null}
		<details class="rounded-lg border border-border p-2" open={expanded}>
			<summary class="flex cursor-pointer items-center justify-between gap-2">
				<p class="min-w-0 break-all text-body-sm font-medium">{index + 1}. {member.model}</p>
				<span class="text-caption text-muted-foreground">{member.status || 'pending'}</span>
			</summary>
			{#if member.error}<p class="text-caption text-destructive">{member.error}</p>{/if}
			{#each [
				{ title: 'Reasoning', content: live?.reasoning || member.reasoning },
				{ title: 'Tool activity', content: display(live?.toolActivity?.length ? live.toolActivity : member.toolActivity) },
				{ title: 'Response', content: live?.content || member.response },
				{ title: 'Evidence', content: display(evidence(member.review)) },
				{ title: 'Review', content: display({ verdict: member.review, reasoning: member.reviewReasoning,
					toolActivity: member.reviewToolActivity }) }
			] as panel (panel.title)}
				<details class="mt-1 rounded-md border border-border/60">
					<summary class="cursor-pointer px-2 py-1 text-caption font-medium">{panel.title}</summary>
					<p class="border-t border-border/60 px-2 py-1 text-body-sm break-words whitespace-pre-wrap">{panel.content || 'No activity recorded yet.'}</p>
				</details>
			{/each}
		</details>
	{/each}
	</div>
</section>

<script lang="ts">
	import { missionsStore } from '#lib/stores/index.ts';
	import type { MissionRoundTable, MissionState } from '#lib/types/index.ts';
	import { missionPhaseLabel } from '#lib/utils/mission-models.ts';
	import { isMissionTerminal } from '#lib/utils/missions.ts';
	let {
		expanded = false,
		missionId = '',
		state,
		table
	}: {
		table: MissionRoundTable;
		expanded?: boolean;
		missionId?: string;
		state?: MissionState;
	} = $props();
	const members = $derived(
		table.models.map(
			(model) =>
				table.members.find((m) => m.model === model) ?? {
					actor: '' as const,
					backend: '',
					error: '',
					model,
					preset: '',
					prompt: '',
					reasoning: '',
					response: '',
					review: null,
					reviewReasoning: '',
					reviewToolActivity: [],
					status: 'pending',
					tokens: 0,
					toolActivity: []
				}
		)
	);
	function display(value: unknown): string {
		if (typeof value === 'string') return value;

		return value == null ? '' : JSON.stringify(value, null, 2);
	}
	function evidence(review: unknown): unknown {
		if (!review || typeof review !== 'object') return null;

		const r = review as Record<string, unknown>;

		return (
			r.evidence ??
			(Array.isArray(r.verdicts)
				? r.verdicts.map((v: Record<string, unknown>) => ({
						criterion: v.id,
						evidence: v.evidence
					}))
				: null)
		);
	}
	const progress = $derived(
		table.phase === 'review' || table.resumePhase === 'review'
			? table.reviewIndex
			: table.memberIndex
	);
	// each member's own token count against the mission total: separate shares, never one pool
	const totalTokens = $derived(members.reduce((sum, m) => sum + (m.tokens ?? 0), 0));
</script>

<section aria-label="Mission model activity" class="flex flex-col gap-2">
	<p class="text-caption text-muted-foreground">
		{missionPhaseLabel(table.phase, state)}{table.paused && (!state || !isMissionTerminal(state))
			? ' · paused'
			: ''} ·
		{Math.min(progress, table.models.length)}/{table.models.length} models
		{#if table.phase === 'plan' && (!state || !isMissionTerminal(state))}
			· Planning acceptance criteria{/if}
		{#if totalTokens > 0}· {totalTokens.toLocaleString()} mission tok{/if}
	</p>

	{#if totalTokens > 0}
		<p class="text-caption text-muted-foreground">
			Per-member tool-catalog and KV-cache costs are not reported by the server.
		</p>
	{/if}

	{#if table.error}<p class="text-caption text-destructive">{table.error}</p>{/if}

	<div
		class={expanded ? 'grid grid-cols-1 items-start gap-3 lg:grid-cols-2' : 'flex flex-col gap-2'}
	>
		{#each members as member, index (index)}
			{@const live =
				index === (table.phase === 'review' ? table.reviewIndex : table.memberIndex)
					? table.live
					: null}
			<details class="rounded-lg border border-border p-2" open={expanded}>
				<summary class="flex cursor-pointer items-center justify-between gap-2">
					<p class="min-w-0 break-all text-body-sm font-medium">{index + 1}. {member.model}</p>

					<span class="text-caption text-muted-foreground">{member.status || 'pending'}</span>
				</summary>

				{#if member.preset || member.backend}
					<p class="text-caption text-muted-foreground">{member.preset || member.backend}</p>
				{/if}

				{#if member.tokens > 0}
					<p class="text-caption text-muted-foreground">
						{member.tokens.toLocaleString()} tok · {totalTokens > 0
							? ((member.tokens / totalTokens) * 100).toFixed(1)
							: '0.0'}% of mission
					</p>
				{/if}

				{#if member.error}<p class="text-caption text-destructive">{member.error}</p>{/if}

				{#if missionId}
					<p class="mt-1">
						<button
							aria-label={`Expand ${member.model}`}
							class="rounded-md border border-border px-2 py-0.5 text-caption hover:bg-muted"
							onclick={() => missionsStore.openMemberExpand(missionId, member.model)}
							type="button">Expand</button
						>
					</p>
				{/if}

				{#each [{ content: member.prompt, title: 'Prompt' }, { content: live?.reasoning || member.reasoning, title: 'Reasoning' }, { content: display(live?.toolActivity?.length ? live.toolActivity : member.toolActivity), title: 'Tool activity' }, { content: live?.content || member.response, title: 'Response' }, { content: display(evidence(member.review)), title: 'Evidence' }, { content: display( { reasoning: member.reviewReasoning, toolActivity: member.reviewToolActivity, verdict: member.review } ), title: 'Review' }] as panel (panel.title)}
					<details class="mt-1 rounded-md border border-border/60">
						<summary class="cursor-pointer px-2 py-1 text-caption font-medium"
							>{panel.title}</summary
						>

						<p
							class="border-t border-border/60 px-2 py-1 text-body-sm break-words whitespace-pre-wrap"
						>
							{panel.content ||
								(panel.title === 'Prompt'
									? 'No prompt recorded yet.'
									: 'No activity recorded yet.')}
						</p>
					</details>
				{/each}
			</details>
		{/each}
	</div>
</section>

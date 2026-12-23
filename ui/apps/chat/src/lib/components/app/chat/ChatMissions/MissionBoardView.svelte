<script lang="ts">
	// The Round Table's latest review: each member's take, the synthesis and
	// the per-criterion verdicts. Inline in the chat it stays collapsed; the
	// drawer shows it whole.
	import MissionDoDChecklist from './MissionDoDChecklist.svelte';
	import RoundTableMark from './RoundTableMark.svelte';
	import type { BoardReview, DoDCriterion, DoDTask } from '#lib/types/index.ts';
	import { formatRelativeTime } from '#lib/utils/index.ts';

	interface Props {
		review: BoardReview | null;
		task?: DoDTask | null;
		full?: boolean;
		onOverride?: (criterion: DoDCriterion) => void;
	}

	let { full = false, onOverride, review, task = null }: Props = $props();

	const VERDICT_TONE: Record<string, string> = {
		failed: 'border-destructive/40 bg-destructive/10 text-destructive',
		pending: 'border-border bg-muted text-muted-foreground',
		unknown: 'border-border bg-muted text-muted-foreground',
		verified: 'border-success/40 bg-success/10 text-success',
		waived: 'border-warning/40 bg-warning/10 text-warning'
	};

	const when = $derived(review?.timestamp ? formatRelativeTime(review.timestamp * 1000) : '');
</script>

<div class="flex flex-col gap-2" data-testid="mission-board-view">
	<div class="flex items-center gap-2">
		<RoundTableMark class="size-5 text-muted-foreground" />

		<p class="text-body-sm font-medium">Round Table</p>

		{#if review}
			<span class="text-caption text-muted-foreground">
				{review.mode === 'roundtable' ? 'multi-model review' : 'board review'}
				{#if when}· {when}{/if}
			</span>
		{/if}
	</div>

	{#if !review}
		<p
			class="rounded-md border border-dashed border-border px-3 py-4 text-center text-body-sm text-muted-foreground"
		>
			No Round Table review yet. Select a mission with a declared DoD and run one.
		</p>
	{:else}
		{#if review.error}
			<p
				class="rounded-md border border-destructive/40 bg-destructive/5 px-2 py-1.5 text-caption text-destructive"
			>
				{review.error}
			</p>
		{/if}

		{#if review.members.length > 0}
			<div class="flex flex-col gap-1">
				<p class="text-caption font-medium tracking-wide text-muted-foreground uppercase">
					Members
				</p>

				{#each review.members as member (member.name + member.answer.slice(0, 12))}
					<details class="group rounded-md border border-border/60">
						<summary class="flex cursor-pointer items-center gap-2 px-2 py-1.5 text-body-sm">
							<span class={['size-1.5 rounded-full', member.ok ? 'bg-success' : 'bg-destructive']}
							></span>

							<span class="min-w-0 flex-1 truncate font-medium">{member.name}</span>

							{#if member.backend}
								<span class="text-caption text-muted-foreground">{member.backend}</span>
							{/if}

							{#if member.elapsedMs > 0}
								<span class="text-caption text-muted-foreground">{member.elapsedMs} ms</span>
							{/if}
						</summary>

						<div class="border-t border-border/60 px-2 py-1.5">
							{#if member.error}
								<p class="text-caption text-destructive">{member.error}</p>
							{/if}

							<p class="text-body-sm break-words whitespace-pre-wrap">
								{member.answer || '(no answer)'}
							</p>
						</div>
					</details>
				{/each}
			</div>
		{/if}

		{#if review.synthesis}
			<div class="rounded-md border border-info/40 bg-info/5 px-2 py-1.5">
				<p class="text-caption font-medium tracking-wide text-info uppercase">Synthesis</p>

				<p class="mt-0.5 text-body-sm break-words whitespace-pre-wrap">{review.synthesis}</p>

				{#if review.selectedMember}
					<p class="mt-1 text-caption text-muted-foreground">
						Selected: {review.selectedMember}
						{#if review.meanAgreement > 0}
							· agreement {(review.meanAgreement * 100).toFixed(0)}%
						{/if}
					</p>
				{/if}
			</div>
		{/if}

		{#if review.helperVerdict && full}
			<p class="text-caption text-muted-foreground">Helper: {review.helperVerdict}</p>
		{/if}

		{#if review.criterionVerdicts.length > 0}
			<div class="flex flex-col gap-1">
				<p class="text-caption font-medium tracking-wide text-muted-foreground uppercase">
					Criterion verdicts
				</p>

				{#each review.criterionVerdicts as verdict (verdict.criterionId)}
					<div class="flex items-start gap-2 rounded-md border border-border/60 px-2 py-1.5">
						<span
							class={[
								'mt-0.5 shrink-0 rounded-full border px-1.5 py-0.5 text-caption-sm font-medium uppercase',
								VERDICT_TONE[verdict.verdict] ?? VERDICT_TONE.pending
							]}
						>
							{verdict.verdict}
						</span>

						<div class="min-w-0">
							<p class="font-mono text-caption">{verdict.criterionId}</p>

							{#if verdict.reason}
								<p class="text-caption text-muted-foreground">{verdict.reason}</p>
							{/if}

							{#if verdict.members.length > 0}
								<p class="text-caption text-muted-foreground">
									{verdict.members.join(', ')}
								</p>
							{/if}
						</div>
					</div>
				{/each}
			</div>
		{/if}

		{#if review.dodTaskId}
			<p class="text-caption text-muted-foreground">
				DoD {review.dodState || 'unknown'}{review.dodReason ? ` · ${review.dodReason}` : ''}
			</p>
		{/if}

		{#if task}
			<div class="border-t border-border/60 pt-2">
				<MissionDoDChecklist {onOverride} {task} />
			</div>
		{/if}
	{/if}
</div>

<script lang="ts">
	// The mission's definition of done: each criterion with its verdict and
	// who judged it (the board, a reviewer or the user).
	import type { DoDCriterion, DoDTask } from '#lib/types/index.ts';
	import { criterionJudgeLabel, gateBlockReason } from '#lib/utils/missions.ts';

	interface Props {
		task: DoDTask | null;
		/** Opens the approve/override dialog for one criterion. */
		onOverride?: (criterion: DoDCriterion) => void;
		compact?: boolean;
	}

	let { compact = false, onOverride, task }: Props = $props();

	const VERDICT_TONE: Record<string, string> = {
		failed: 'border-destructive/40 bg-destructive/10 text-destructive',
		pending: 'border-border bg-muted text-muted-foreground',
		unknown: 'border-border bg-muted text-muted-foreground',
		verified: 'border-success/40 bg-success/10 text-success',
		waived: 'border-warning/40 bg-warning/10 text-warning'
	};

	const blockReason = $derived(gateBlockReason(task));
</script>

{#if !task}
	<p class="px-1 py-2 text-body-sm text-muted-foreground">
		No definition of done is declared for this mission.
	</p>
{:else}
	<div class="flex flex-col gap-2">
		<div class="flex flex-wrap items-center justify-between gap-2">
			<p class="text-caption font-medium tracking-wide text-muted-foreground uppercase">
				Definition of done
			</p>

			<p class="text-caption text-muted-foreground">
				{task.progress.satisfied}/{task.progress.required} satisfied
			</p>
		</div>

		{#if task.criteria.length === 0}
			<p class="px-1 text-body-sm text-muted-foreground">The declared DoD has no criteria.</p>
		{:else}
			<ul class="flex flex-col gap-1.5">
				{#each task.criteria as criterion (criterion.id)}
					<li class="rounded-md border border-border/60 px-2 py-1.5">
						<div class="flex items-start gap-2">
							<span
								class={[
									'mt-0.5 shrink-0 rounded-full border px-1.5 py-0.5 text-caption-sm font-medium uppercase',
									VERDICT_TONE[criterion.verdict] ?? VERDICT_TONE.pending
								]}
							>
								{criterion.verdict}
							</span>

							<div class="min-w-0 flex-1">
								<p class="text-body-sm break-words">{criterion.text || criterion.id}</p>

								<p class="text-caption text-muted-foreground">
									<span class="font-mono">{criterion.id}</span>
									· {criterionJudgeLabel(criterion)}
								</p>

								{#if criterion.reason && !compact}
									<p class="mt-0.5 text-caption text-muted-foreground italic">
										{criterion.reason}
									</p>
								{/if}
							</div>

							{#if onOverride}
								<button
									class="shrink-0 rounded-md border border-border px-1.5 py-0.5 text-caption text-muted-foreground hover:bg-muted hover:text-foreground"
									onclick={() => onOverride(criterion)}
									title="Judge or override this criterion"
									type="button"
								>
									Judge
								</button>
							{/if}
						</div>
					</li>
				{/each}
			</ul>
		{/if}

		{#if blockReason}
			<p class="text-caption text-warning">{blockReason}</p>
		{/if}
	</div>
{/if}

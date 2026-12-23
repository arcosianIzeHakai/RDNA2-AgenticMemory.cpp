<script lang="ts">
	// The editable draft between "make this a mission" (or a helper
	// suggestion) and the mission actually starting: the goal and the DoD
	// criteria are the user's to change.
	import { DialogConfirmation } from '#lib/components/app/index.ts';
	import { missionsStore } from '#lib/stores/index.ts';

	const draft = $derived(missionsStore.draft);
	const title = $derived(
		draft?.source === 'Helper suggestion'
			? 'Confirm mission suggestion'
			: draft?.source?.startsWith('From a')
				? 'Make this a mission'
				: 'New mission'
	);
</script>

<DialogConfirmation
	cancelText="Cancel"
	confirmText="Start mission"
	description={draft?.source ?? ''}
	onCancel={() => missionsStore.cancelDraft()}
	onConfirm={() => void missionsStore.startDraft()}
	open={draft !== null}
	{title}
>
	{#if draft}
		<div class="flex max-h-[60dvh] flex-col gap-3 overflow-y-auto py-2">
			<label class="flex flex-col gap-1">
				<span class="text-caption font-medium text-muted-foreground">Goal</span>

				<textarea
					class="min-h-20 w-full rounded-md border border-border bg-background px-2 py-1.5 text-body-sm"
					oninput={(event) => missionsStore.updateDraftGoal(event.currentTarget.value)}
					placeholder="What should the mission accomplish?"
					value={draft.goal}
				></textarea>
			</label>

			<div class="flex flex-col gap-1.5">
				<div class="flex items-center justify-between">
					<span class="text-caption font-medium text-muted-foreground"> Definition of done </span>

					<button
						class="rounded-md border border-border px-2 py-0.5 text-caption hover:bg-muted"
						onclick={() => missionsStore.addDraftCriterion()}
						type="button"
					>
						Add criterion
					</button>
				</div>

				{#if draft.criteria.length === 0}
					<p class="text-caption text-muted-foreground">
						No criteria: the mission runs ungated. Add one to require a review.
					</p>
				{/if}

				{#each draft.criteria as criterion, index (index)}
					<div class="flex items-center gap-1.5">
						<input
							class="min-w-0 flex-1 rounded-md border border-border bg-background px-2 py-1 text-body-sm"
							oninput={(event) =>
								missionsStore.updateDraftCriterion(index, event.currentTarget.value)}
							placeholder={`Criterion ${index + 1}`}
							value={criterion}
						/>

						<button
							aria-label="Remove criterion"
							class="rounded-md border border-border px-2 py-1 text-caption hover:bg-muted"
							onclick={() => missionsStore.removeDraftCriterion(index)}
							type="button"
						>
							×
						</button>
					</div>
				{/each}
			</div>

			{#if missionsStore.error}
				<p
					class="rounded-md border border-destructive/40 bg-destructive/5 px-2 py-1.5 text-caption text-destructive"
				>
					{missionsStore.error}
				</p>
			{/if}
		</div>
	{/if}
</DialogConfirmation>

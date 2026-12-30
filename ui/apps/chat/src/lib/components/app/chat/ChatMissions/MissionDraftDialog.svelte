<script lang="ts">
	// The editable draft between "make this a mission" (or a helper
	// suggestion) and the mission actually starting: the goal and the DoD
	// criteria are the user's to change.
	import { DialogConfirmation } from '#lib/components/app/index.ts';
	import { missionsStore } from '#lib/stores/index.ts';

	const draft = $derived(missionsStore.draft);
	let query = $state('');
	let pickerOpen = $state(false);
	const matchingModels = $derived(
		missionsStore.availableModels.filter((model) =>
			model.toLowerCase().includes(query.trim().toLowerCase())
		)
	);
	$effect(() => {
		if (!draft) {
			query = '';
			pickerOpen = false;
		}
	});
	const roundTable = $derived(draft?.mode === 'round_table');
	const title = $derived(
		roundTable
			? 'Review / get help with the Round Table'
			: draft?.source === 'Helper suggestion'
				? 'Confirm mission suggestion'
				: draft?.source?.startsWith('From a')
					? 'Make this a mission'
					: 'New mission'
	);
</script>

<DialogConfirmation
	cancelText="Cancel"
	confirmDisabled={!draft?.goal.trim() || !draft?.models.length || missionsStore.busy === 'start'}
	confirmText={roundTable ? 'Ask the Round Table' : 'Start mission'}
	description={draft?.source ?? ''}
	onCancel={() => missionsStore.cancelDraft()}
	onConfirm={() => void missionsStore.startDraft()}
	open={draft !== null}
	{title}
>
	{#if draft}
		<div class="flex max-h-[60dvh] flex-col gap-3 overflow-y-auto py-2">
			<fieldset class="flex flex-col gap-1.5">
				<legend class="text-caption font-medium text-muted-foreground"
					>How should the models help?</legend
				>

				<label class="flex items-start gap-2 text-body-sm">
					<input
						checked={!roundTable}
						name="mission-draft-mode"
						onchange={() => missionsStore.setDraftMode('mission')}
						type="radio"
					/>

					<span
						><span class="font-medium">Make this a mission</span>

						<span class="block text-caption text-muted-foreground"
							>A driven mission with a definition of done.</span
						></span
					>
				</label>

				<label class="flex items-start gap-2 text-body-sm">
					<input
						checked={roundTable}
						name="mission-draft-mode"
						onchange={() => missionsStore.setDraftMode('round_table')}
						type="radio"
					/>

					<span
						><span class="font-medium">Review / get help with the Round Table</span>

						<span class="block text-caption text-muted-foreground"
							>The models review or answer the seeded text. No definition of done required.</span
						></span
					>
				</label>
			</fieldset>

			<label class="flex flex-col gap-1">
				<span class="text-caption font-medium text-muted-foreground"
					>{roundTable ? 'Question' : 'Goal'}</span
				>

				<textarea
					class="min-h-20 w-full rounded-md border border-border bg-background px-2 py-1.5 text-body-sm"
					oninput={(event) => missionsStore.updateDraftGoal(event.currentTarget.value)}
					placeholder={roundTable
						? 'What should the Round Table review or answer?'
						: 'What should the mission accomplish?'}
					value={draft.goal}
				></textarea>
			</label>

			<fieldset class="flex flex-col gap-1.5">
				<legend class="text-caption font-medium text-muted-foreground"
					>{roundTable ? 'Round Table models' : 'Mission models'}</legend
				>

				<p class="text-caption text-muted-foreground">
					Models work through the mission in this order.
				</p>

				{#if draft.models.length}
					<ol class="flex flex-col gap-1">
						{#each draft.models as model, index (model)}
							<li class="flex items-center gap-1 rounded-md border border-border px-2 py-1">
								<span class="min-w-0 flex-1 truncate text-body-sm" title={model}>{index + 1}. {model}</span>

								<button
									aria-label={`Move ${model} up`}
									class="px-2 text-caption disabled:opacity-40"
									disabled={index === 0}
									onclick={() => missionsStore.moveDraftModel(index, -1)}
									type="button">↑</button
								>

								<button
									aria-label={`Move ${model} down`}
									class="px-2 text-caption disabled:opacity-40"
									disabled={index === draft.models.length - 1}
									onclick={() => missionsStore.moveDraftModel(index, 1)}
									type="button">↓</button
								>

								<button
									aria-label={`Remove ${model}`}
									class="px-2 text-caption"
									onclick={() => missionsStore.toggleDraftModel(model)}
									type="button">×</button
								>
							</li>
						{/each}
					</ol>
				{:else}
					<p class="text-caption text-muted-foreground">Select at least one model to start.</p>
				{/if}

				<button
					aria-expanded={pickerOpen}
					class="self-start rounded-md border border-border px-2 py-1 text-caption hover:bg-muted"
					onclick={() => (pickerOpen = !pickerOpen)}
					type="button"
				>
					{pickerOpen ? 'Close model picker' : 'Add models'}
				</button>

				{#if pickerOpen}
					<input
						bind:value={query}
						aria-label="Search models"
						class="rounded-md border border-border bg-background px-2 py-1 text-body-sm"
						placeholder="Search models"
						type="search"
					/>

					<div class="max-h-48 overflow-y-auto rounded-md border border-border px-2 py-1">
						{#each matchingModels as model (model)}
							<label class="flex items-center gap-2 py-1 text-body-sm">
								<input
									checked={draft.models.includes(model)}
									onchange={() => missionsStore.toggleDraftModel(model)}
									type="checkbox"
								/>

								<span class="min-w-0 flex-1 break-words" title={model}>{model}</span>
							</label>
						{:else}
							<p class="text-caption text-muted-foreground">No matching models.</p>
						{/each}
					</div>
				{/if}
			</fieldset>

			<div class="flex flex-col gap-1.5">
				<div class="flex items-center justify-between">
					<span class="text-caption font-medium text-muted-foreground">
						{roundTable ? 'Criteria (optional)' : 'Definition of done'}
					</span>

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
						{roundTable
							? 'Optional: give criteria to review against, or leave empty for a plain consult.'
							: 'The runtime can plan criteria when none are provided.'}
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

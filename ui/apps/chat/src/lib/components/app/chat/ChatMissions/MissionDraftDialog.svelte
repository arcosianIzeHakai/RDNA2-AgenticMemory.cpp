<script lang="ts">
	// The editable draft between "make this a mission" (or a helper
	// suggestion) and the mission actually starting: the goal and the DoD
	// criteria are the user's to change.
	import { DialogConfirmation } from '#lib/components/app/index.ts';
	import { missionsStore } from '#lib/stores/index.ts';

	const draft = $derived(missionsStore.draft);
	let query = $state('');
	let pickerOpen = $state(false);
	const matchingModels = $derived(missionsStore.availableModels.filter((model) =>
		model.toLowerCase().includes(query.trim().toLowerCase())));
	$effect(() => {
		if (!draft) { query = ''; pickerOpen = false; }
	});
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
	confirmDisabled={!draft?.goal.trim() || !draft?.models.length || missionsStore.busy === 'start'}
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
				<textarea class="min-h-20 w-full rounded-md border border-border bg-background px-2 py-1.5 text-body-sm"
					oninput={(event) => missionsStore.updateDraftGoal(event.currentTarget.value)}
					placeholder="What should the mission accomplish?" value={draft.goal}></textarea>
			</label>
			<fieldset class="flex flex-col gap-1.5">
				<legend class="text-caption font-medium text-muted-foreground">Mission models</legend>
				<p class="text-caption text-muted-foreground">Models work through the mission in this order.</p>
				{#if draft.models.length}
					<ol class="flex flex-col gap-1">
						{#each draft.models as model, index (model)}
							<li class="flex items-center gap-1 rounded-md border border-border px-2 py-1">
								<span class="min-w-0 flex-1 break-all text-body-sm">{index + 1}. {model}</span>
								<button type="button" aria-label={`Move ${model} up`} disabled={index === 0}
									class="px-2 text-caption disabled:opacity-40" onclick={() => missionsStore.moveDraftModel(index, -1)}>↑</button>
								<button type="button" aria-label={`Move ${model} down`} disabled={index === draft.models.length - 1}
									class="px-2 text-caption disabled:opacity-40" onclick={() => missionsStore.moveDraftModel(index, 1)}>↓</button>
								<button type="button" aria-label={`Remove ${model}`} class="px-2 text-caption"
									onclick={() => missionsStore.toggleDraftModel(model)}>×</button>
							</li>
						{/each}
					</ol>
				{:else}
					<p class="text-caption text-destructive">Select at least one model to start.</p>
				{/if}
				<button type="button" class="self-start rounded-md border border-border px-2 py-1 text-caption hover:bg-muted"
					aria-expanded={pickerOpen} onclick={() => (pickerOpen = !pickerOpen)}>
					{pickerOpen ? 'Close model picker' : 'Add models'}
				</button>
				{#if pickerOpen}
					<input type="search" aria-label="Search models" placeholder="Search models" bind:value={query}
						class="rounded-md border border-border bg-background px-2 py-1 text-body-sm" />
					<div class="max-h-48 overflow-y-auto rounded-md border border-border px-2 py-1">
						{#each matchingModels as model (model)}
							<label class="flex items-center gap-2 py-1 text-body-sm">
								<input type="checkbox" checked={draft.models.includes(model)}
									onchange={() => missionsStore.toggleDraftModel(model)} />
								<span class="break-all">{model}</span>
							</label>
						{:else}
							<p class="text-caption text-muted-foreground">No matching models.</p>
						{/each}
					</div>
				{/if}
			</fieldset>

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
						The runtime can plan criteria when none are provided.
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

<script lang="ts">
	// Helper-proposed missions waiting for the user's decision. A suggestion
	// only opens an editable draft; it never starts anything.
	import { missionsStore } from '#lib/stores/index.ts';
</script>

<div class="mb-2 flex flex-col gap-1.5" data-testid="mission-suggestions">
	{#each missionsStore.suggestions as suggestion (suggestion.id)}
		<article class="rounded-lg border border-warning/40 bg-warning/5 p-2">
			<p class="text-body-sm font-medium break-words">{suggestion.goal}</p>

			{#if suggestion.rationale}
				<p class="mt-0.5 text-caption text-muted-foreground">{suggestion.rationale}</p>
			{/if}

			{#if suggestion.criteria.length > 0}
				<ul class="mt-1 flex flex-col gap-0.5">
					{#each suggestion.criteria as criterion (criterion)}
						<li class="text-caption text-muted-foreground">· {criterion}</li>
					{/each}
				</ul>
			{/if}

			<div class="mt-1.5 flex items-center gap-1.5">
				<button
					class="rounded-md bg-primary px-2 py-0.5 text-caption font-medium text-primary-foreground"
					onclick={() => missionsStore.confirmSuggestion(suggestion)}
					type="button"
				>
					Review draft
				</button>

				<button
					class="rounded-md border border-border px-2 py-0.5 text-caption hover:bg-muted"
					onclick={() => missionsStore.dismissSuggestion(suggestion.id)}
					type="button"
				>
					Dismiss
				</button>
			</div>
		</article>
	{/each}

	<p class="px-1 text-caption text-muted-foreground">
		Suggestions are drafts: nothing starts until you confirm.
	</p>
</div>

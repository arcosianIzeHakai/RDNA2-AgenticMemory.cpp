<script lang="ts">
	// The Round Table's latest review as a collapsible row in the chat. It
	// renders nothing until a review exists, and never grows the chat beyond
	// what it shows.
	import MissionBoardView from './MissionBoardView.svelte';
	import MissionErrorBoundary from './MissionErrorBoundary.svelte';
	import RoundTableMark from './RoundTableMark.svelte';
	import { missionsStore } from '#lib/stores/index.ts';

	const review = $derived(missionsStore.board);
	const task = $derived(
		review?.dodTaskId ? missionsStore.dodFor(review.dodTaskId) : missionsStore.selectedDod
	);
	const summary = $derived(
		review?.synthesis
			? review.synthesis.replace(/\s+/g, ' ').slice(0, 120)
			: review
				? `${review.members.length} member${review.members.length === 1 ? '' : 's'} reviewed`
				: ''
	);
</script>

{#if review}
	<div class="pointer-events-auto mx-auto w-full max-w-3xl">
		<details class="rounded-lg border border-border/70 bg-background/80 backdrop-blur">
			<summary class="flex cursor-pointer items-center gap-2 px-3 py-1.5 text-body-sm">
				<RoundTableMark class="size-4 shrink-0 text-muted-foreground" />

				<span class="shrink-0 font-medium">Round Table review</span>

				<span class="min-w-0 flex-1 truncate text-caption text-muted-foreground">{summary}</span>
			</summary>

			<div class="max-h-80 overflow-y-auto border-t border-border/60 px-3 py-2">
				<MissionErrorBoundary label="The board review">
					<MissionBoardView {review} {task} />
				</MissionErrorBoundary>
			</div>
		</details>
	</div>
{/if}

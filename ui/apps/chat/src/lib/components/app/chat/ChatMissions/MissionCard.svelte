<script lang="ts">
	// One mission: goal, state, current step, rounds against the hard bound,
	// its DoD checklist and the actions that drive it. The server owns the
	// bounds; this card only ever asks for one bounded round.
	import MissionDoDChecklist from './MissionDoDChecklist.svelte';
	import MissionStateBadge from './MissionStateBadge.svelte';
	import { missionsStore } from '#lib/stores/index.ts';
	import type { MissionNode } from '#lib/types/index.ts';
	import { continueBlockReason, missionRounds } from '#lib/utils/missions.ts';

	interface Props {
		mission: MissionNode;
		depth?: number;
		selected?: boolean;
	}

	let { depth = 0, mission, selected = false }: Props = $props();

	let confirmingStop = $state(false);

	const rounds = $derived(missionRounds(mission));
	const dod = $derived(missionsStore.dodFor(mission.id));
	const held = $derived(Boolean(missionsStore.held[mission.id]));
	const driving = $derived(Boolean(missionsStore.driving[mission.id]));
	const blockReason = $derived(continueBlockReason(mission, dod, { driving, held }));
	const currentStep = $derived(mission.steps.at(-1) ?? null);
	const busy = $derived(missionsStore.busy);
	const isBusy = $derived(
		busy === `mission:${mission.id}` ||
			busy === `board:${mission.id}` ||
			busy === `stop:${mission.id}` ||
			busy === `override:${mission.id}`
	);
	const canReview = $derived(
		!isBusy && (dod?.criteria.length ?? 0) > 0 && mission.state !== 'aborted'
	);
</script>

<article
	class={[
		'rounded-lg border bg-background/60 p-2.5',
		selected ? 'border-info/50 ring-1 ring-info/20' : 'border-border/70'
	]}
	data-depth={depth}
	data-mission-id={mission.id}
>
	<button
		class="flex w-full items-start gap-2 text-left"
		onclick={() => void missionsStore.select(mission.id)}
		type="button"
	>
		<span class="min-w-0 flex-1">
			<span class="flex flex-wrap items-center gap-1.5">
				<MissionStateBadge state={mission.state} />

				{#if mission.parentId}
					<span class="text-caption text-muted-foreground">sub-mission</span>
				{/if}

				{#if held}
					<span class="text-caption text-warning">paused</span>
				{/if}
			</span>

			<span class="mt-1 block text-body-sm font-medium break-words">
				{mission.goal || '(no goal recorded)'}
			</span>

			<span class="mt-0.5 block truncate font-mono text-caption text-muted-foreground">
				{mission.id}
			</span>
		</span>

		{#if mission.children.length > 0}
			<span class="shrink-0 text-caption text-muted-foreground">
				{mission.children.length} sub-mission{mission.children.length === 1 ? '' : 's'}
			</span>
		{/if}
	</button>

	<div
		class="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-caption text-muted-foreground"
	>
		<span>
			Rounds
			<strong class="font-medium text-foreground">{rounds.used}</strong>

			{#if rounds.bound > 0}/ {rounds.bound}{/if}
		</span>

		{#if mission.tokensUsed > 0}
			<span>{mission.tokensUsed.toLocaleString()} tokens</span>
		{/if}

		{#if currentStep}
			<span class="min-w-0 truncate">
				Step: {currentStep.tool || currentStep.action || currentStep.actor}
			</span>
		{/if}
	</div>

	{#if mission.stopReason}
		<p class="mt-1 text-caption text-muted-foreground">Stopped: {mission.stopReason}</p>
	{/if}

	{#if selected}
		<div class="mt-2 border-t border-border/60 pt-2">
			<MissionDoDChecklist
				onOverride={(criterion) => missionsStore.openOverride(mission.id, criterion)}
				{...{ compact: true }}
				task={dod}
			/>

			<div class="mt-2 flex flex-wrap items-center gap-1.5">
				<button
					class="rounded-md bg-primary px-2.5 py-1 text-caption font-medium text-primary-foreground disabled:opacity-40"
					disabled={blockReason !== null || driving}
					onclick={() => void missionsStore.continueMission(mission.id)}
					title={blockReason ?? 'Run the next bounded round'}
					type="button"
				>
					{driving ? 'Working…' : held ? 'Resume' : 'Continue'}
				</button>

				{#if held}
					<button
						class="rounded-md border border-border px-2.5 py-1 text-caption hover:bg-muted"
						onclick={() => missionsStore.resume(mission.id)}
						type="button"
					>
						Resume
					</button>
				{:else}
					<button
						class="rounded-md border border-border px-2.5 py-1 text-caption hover:bg-muted disabled:opacity-40"
						disabled={driving || mission.state === 'planned'}
						onclick={() => missionsStore.pause(mission.id)}
						title="Stop driving this mission from the drawer; the server keeps its state"
						type="button"
					>
						Pause
					</button>
				{/if}

				<button
					class="rounded-md border border-border px-2.5 py-1 text-caption hover:bg-muted disabled:opacity-40"
					disabled={!canReview}
					onclick={() => void missionsStore.runBoard(mission.id)}
					title={canReview ? 'Review the DoD with the Round Table' : 'Declare a DoD first'}
					type="button"
				>
					Round Table review
				</button>

				{#if confirmingStop}
					<button
						class="rounded-md bg-destructive px-2.5 py-1 text-caption font-medium text-destructive-foreground"
						onclick={() => {
							confirmingStop = false;
							void missionsStore.stopMission(mission.id);
						}}
						type="button"
					>
						Stop mission
					</button>

					<button
						class="rounded-md border border-border px-2.5 py-1 text-caption hover:bg-muted"
						onclick={() => (confirmingStop = false)}
						type="button"
					>
						Keep going
					</button>
				{:else}
					<button
						class="rounded-md border border-border px-2.5 py-1 text-caption text-destructive hover:bg-destructive/10 disabled:opacity-40"
						disabled={isBusy || ['completed', 'aborted', 'rejected'].includes(mission.state)}
						onclick={() => (confirmingStop = true)}
						type="button"
					>
						Stop
					</button>
				{/if}
			</div>

			{#if blockReason}
				<p class="mt-1 text-caption text-warning">{blockReason}</p>
			{/if}
		</div>
	{/if}
</article>

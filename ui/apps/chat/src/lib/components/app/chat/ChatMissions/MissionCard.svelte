<script lang="ts">
	// One mission: goal, state, current step, rounds against the hard bound,
	// its DoD checklist and the actions that drive it. The server owns the
	// bounds; this card only ever asks for one bounded round.
	import MissionDoDChecklist from './MissionDoDChecklist.svelte';
	import MissionMembers from './MissionMembers.svelte';
	import MissionOutcomeActions from './MissionOutcomeActions.svelte';
	import MissionStateBadge from './MissionStateBadge.svelte';
	import MissionTaskPanel from './MissionTaskPanel.svelte';
	import { missionsStore } from '#lib/stores/index.ts';
	import type { MissionNode } from '#lib/types/index.ts';
	import { missionPhaseLabel } from '#lib/utils/mission-models.ts';
	import { continueBlockReason, isMissionTerminal, missionRounds } from '#lib/utils/missions.ts';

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
	const table = $derived(missionsStore.details[mission.id]?.roundTable ?? mission.roundTable);
	const paused = $derived(!isMissionTerminal(mission.state) && (table?.paused || held));
	const blockReason = $derived(
		continueBlockReason(mission, dod, { driving, held: Boolean(held || table?.paused) })
	);
	const currentStep = $derived(mission.steps.at(-1) ?? null);
	const busy = $derived(missionsStore.busy);
	const isBusy = $derived(
		busy === `mission:${mission.id}` ||
			busy === `board:${mission.id}` ||
			busy === `stop:${mission.id}` ||
			busy === `override:${mission.id}`
	);
	const canReview = $derived(Boolean(table));
	const blocked = $derived(table?.phase === 'blocked' && !isMissionTerminal(mission.state));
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
				{#if blocked}
					<span class="rounded-full border border-warning/40 px-2 py-0.5 text-caption text-warning"
						>Blocked</span
					>
				{:else if paused}
					<span class="rounded-full border border-warning/40 px-2 py-0.5 text-caption text-warning"
						>Paused</span
					>
				{:else}
					<MissionStateBadge state={mission.state} />
				{/if}

				{#if mission.parentId}
					<span class="text-caption text-muted-foreground">sub-mission</span>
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
		{#if table}
			<span class="font-medium text-foreground"
				>{missionPhaseLabel(table.phase, mission.state)}</span
			>

			<span>{table.models.length} model{table.models.length === 1 ? '' : 's'}</span>
		{:else}
			<span>
				Rounds
				<strong class="font-medium text-foreground">{rounds.used}</strong>

				{#if rounds.bound > 0}/ {rounds.bound}{:else}· unlimited{/if}
			</span>
		{/if}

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
			{#if !dod && (table?.phase === 'plan' || table?.resumePhase === 'plan')}
				<p class="text-caption text-muted-foreground">Planning acceptance criteria.</p>
			{:else}
				<MissionDoDChecklist
					onOverride={(criterion) => missionsStore.openOverride(mission.id, criterion)}
					{...{ compact: true }}
					task={dod}
				/>
			{/if}

			{#if table}
				<div class="mt-2">
					<MissionMembers missionId={mission.id} state={mission.state} {table} />
				</div>
			{/if}

			<div class="mt-2">
				<MissionTaskPanel missionId={mission.id} tasks={missionsStore.tasksFor(mission.id)} />
			</div>

			<div class="mt-2 flex flex-wrap items-center gap-1.5">
				<button
					class="rounded-md bg-primary px-2.5 py-1 text-caption font-medium text-primary-foreground disabled:opacity-40"
					disabled={blockReason !== null ||
						driving ||
						paused ||
						(!blocked && ['running', 'reviewing'].includes(mission.state))}
					onclick={() => void missionsStore.continueMission(mission.id)}
					title={blockReason ?? 'Schedule the mission worker'}
					type="button"
				>
					{blocked
						? table?.resumePhase === 'rework'
							? 'Rework'
							: 'Retry'
						: driving || (!paused && ['running', 'reviewing'].includes(mission.state))
							? 'Working…'
							: 'Continue'}
				</button>

				{#if paused}
					<button
						class="rounded-md border border-border px-2.5 py-1 text-caption hover:bg-muted"
						onclick={() => missionsStore.resume(mission.id)}
						type="button"
					>
						Resume
					</button>
				{:else if !blocked}
					<button
						class="rounded-md border border-border px-2.5 py-1 text-caption hover:bg-muted disabled:opacity-40"
						disabled={Boolean(blockReason) || mission.state === 'planned'}
						onclick={() => void missionsStore.pause(mission.id)}
						title="Pause the native mission worker"
						type="button"
					>
						Pause
					</button>
				{/if}

				<button
					class="rounded-md border border-border px-2.5 py-1 text-caption hover:bg-muted disabled:opacity-40"
					disabled={!canReview}
					onclick={() => void missionsStore.runBoard(mission.id)}
					title="View this mission’s model activity and reviews"
					type="button"
				>
					View model reviews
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

			{#if table}
				<MissionOutcomeActions mission={{ ...mission, roundTable: table }} task={dod} />
			{/if}

			{#if blockReason}
				<p class="mt-1 text-caption text-warning">{blockReason}</p>
			{/if}
		</div>
	{/if}
</article>

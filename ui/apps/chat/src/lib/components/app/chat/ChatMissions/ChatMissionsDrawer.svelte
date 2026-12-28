<script lang="ts">
	// The missions drawer: Argus's mission tree on one tab, the Round Table's
	// latest review on the other. Everything it shows comes from the store,
	// which normalizes every server answer, and the whole body sits in an
	// error boundary so a bad payload can never take the chat down.
	import ArgusMark from './ArgusMark.svelte';
	import ChatMissionsSuggestions from './ChatMissionsSuggestions.svelte';
	import MissionApproveDialog from './MissionApproveDialog.svelte';
	import MissionBoardView from './MissionBoardView.svelte';
	import MissionCard from './MissionCard.svelte';
	import MissionDraftDialog from './MissionDraftDialog.svelte';
	import MissionErrorBoundary from './MissionErrorBoundary.svelte';
	import MissionMemberExpand from './MissionMemberExpand.svelte';
	import MissionMembers from './MissionMembers.svelte';
	import RoundTableMark from './RoundTableMark.svelte';
	import { conversationsStore, missionsStore } from '#lib/stores/index.ts';
	import type { MissionNode } from '#lib/types/index.ts';
	import { isMissionTerminal } from '#lib/utils/missions.ts';
	import { onMount, untrack } from 'svelte';

	const MAX_TAIL = 6000;
	let expanded = $state(false);

	// HUD deep link (?argus_mission=…&argus_member=…): open that member's
	// Expand tab. The view is then reconstructed from server state like any
	// other open, so any client reopening the same mission shows the same.
	onMount(() => {
		missionsStore.applyDeepLink(typeof location === 'undefined' ? '' : location.search);
	});

	// Read the drawer's state once per open: no timer, no unbounded loop.
	// Untrack refresh() so synchronous reads/writes of store.busy cannot re-trigger this effect.
	$effect(() => {
		if (missionsStore.drawerOpen) {
			return untrack(() => {
				void missionsStore.refresh();
				const timer = setInterval(() => void missionsStore.poll(), 2500);

				return () => clearInterval(timer);
			});
		}
	});

	function subtree(root: MissionNode): Array<{ mission: MissionNode; depth: number }> {
		const out: Array<{ mission: MissionNode; depth: number }> = [];
		const walk = (nodes: MissionNode[], depth: number): void => {
			if (depth > 12) return;

			for (const node of nodes) {
				out.push({ depth, mission: node });
				walk(node.children, depth + 1);
			}
		};

		walk([root], 0);

		return out;
	}

	const sections = $derived.by(() => {
		const active: MissionNode[] = [];
		const paused: MissionNode[] = [];
		const finished: MissionNode[] = [];

		for (const root of missionsStore.forest) {
			if (isMissionTerminal(root.state)) finished.push(root);
			else if (missionsStore.held[root.id] || root.roundTable?.paused) paused.push(root);
			else active.push(root);
		}

		return [
			{ nodes: active, title: 'Active' },
			{ nodes: paused, title: 'Paused' },
			{ nodes: finished, title: 'Finished' }
		].filter((section) => section.nodes.length > 0);
	});

	/** The conversation tail the helper classifies (or a mission is seeded from). */
	function conversationTail(): string {
		return conversationsStore.activeMessages
			.slice(-14)
			.map((message) => `${message.role}: ${(message.content ?? '').slice(0, 800)}`)
			.join('\n')
			.slice(-MAX_TAIL);
	}

	function seedFromChat(): void {
		const last = [...conversationsStore.activeMessages]
			.reverse()
			.find((message) => message.content?.trim());

		if (!last) {
			missionsStore.beginDraft();

			return;
		}

		missionsStore.seedFromMessage(last.content, last.role);
	}
</script>

{#if missionsStore.drawerOpen}
	<aside
		aria-label="Missions"
		class={[
			'fixed z-40 flex flex-col overflow-hidden rounded-xl border border-border/80 bg-background/98 shadow-(--elevation-surface) backdrop-blur',
			expanded
				? 'inset-2 m-auto h-[calc(100dvh-1rem)] w-[calc(100vw-1rem)] max-w-6xl'
				: 'right-4 bottom-40 max-h-[min(42rem,calc(100dvh-12rem))] w-[min(30rem,calc(100vw-2rem))] max-md:right-2 max-md:left-2 max-md:w-auto'
		]}
		data-testid="missions-drawer"
	>
		<header class="flex items-center gap-2 border-b border-border/70 px-3 py-2">
			<ArgusMark class="size-5 text-info" />

			<div class="min-w-0 flex-1">
				<p class="text-body-sm font-semibold">Missions</p>

				<p class="truncate text-caption text-muted-foreground">
					Your models work, review and verify completion.
				</p>
			</div>

			<button
				aria-pressed={expanded}
				class="rounded-md border border-border px-2 py-0.5 text-caption hover:bg-muted"
				onclick={() => (expanded = !expanded)}
				type="button"
			>
				{expanded ? 'Compact view' : 'Expand workspace'}
			</button>

			<button
				class="rounded-md border border-border px-2 py-0.5 text-caption hover:bg-muted"
				onclick={() => missionsStore.closeDrawer()}
				type="button"
			>
				Close
			</button>
		</header>

		<div class="flex items-center gap-1 border-b border-border/70 px-2 py-1">
			<button
				aria-pressed={missionsStore.drawerView === 'missions'}
				class={[
					'flex items-center gap-1.5 rounded-md px-2 py-1 text-caption',
					missionsStore.drawerView === 'missions' ? 'bg-muted font-medium' : 'hover:bg-muted/60'
				]}
				onclick={() => (missionsStore.drawerView = 'missions')}
				type="button"
			>
				<ArgusMark class="size-4" /> Missions
			</button>

			<button
				aria-pressed={missionsStore.drawerView === 'board'}
				class={[
					'flex items-center gap-1.5 rounded-md px-2 py-1 text-caption',
					missionsStore.drawerView === 'board' ? 'bg-muted font-medium' : 'hover:bg-muted/60'
				]}
				onclick={() => (missionsStore.drawerView = 'board')}
				type="button"
			>
				<RoundTableMark class="size-4" /> Round Table
			</button>

			<button
				aria-pressed={missionsStore.drawerView === 'expand'}
				class={[
					'flex items-center gap-1.5 rounded-md px-2 py-1 text-caption',
					missionsStore.drawerView === 'expand' ? 'bg-muted font-medium' : 'hover:bg-muted/60',
					missionsStore.expandedMember ? '' : 'opacity-40'
				]}
				disabled={!missionsStore.expandedMember}
				onclick={() => (missionsStore.drawerView = 'expand')}
				title={missionsStore.expandedMember
					? `Expanded: ${missionsStore.expandedMember.model}`
					: 'Expand a model first'}
				type="button"
			>
				Expand
			</button>

			<span class="flex-1"></span>

			<button
				class="rounded-md px-2 py-1 text-caption text-muted-foreground hover:bg-muted hover:text-foreground"
				onclick={() => void missionsStore.refresh()}
				type="button"
			>
				Refresh
			</button>
		</div>

		{#if missionsStore.error}
			<div
				class="flex items-start gap-2 border-b border-destructive/30 bg-destructive/5 px-3 py-1.5 text-caption text-destructive"
				role="alert"
			>
				<p class="min-w-0 flex-1 break-words">{missionsStore.error}</p>

				<button class="shrink-0 underline" onclick={() => missionsStore.clearError()} type="button">
					Dismiss
				</button>
			</div>
		{/if}

		{#if missionsStore.note}
			<div
				class="flex items-start gap-2 border-b border-border bg-muted/40 px-3 py-1.5 text-caption"
			>
				<p class="min-w-0 flex-1 break-words">{missionsStore.note}</p>

				<button class="shrink-0 underline" onclick={() => missionsStore.clearNote()} type="button">
					Dismiss
				</button>
			</div>
		{/if}

		<div class="min-h-0 flex-1 overflow-y-auto px-2 py-2">
			<MissionErrorBoundary label="The missions drawer">
				{#if missionsStore.drawerView === 'expand' && missionsStore.expandedMember}
					{@const target = missionsStore.expandedMember}
					{@const targetMission = missionsStore.missionById(target.missionId)}
					<MissionMemberExpand
						member={targetMission?.roundTable?.members.find((m) => m.model === target.model) ??
							null}
						missionId={target.missionId}
						model={target.model}
						tasks={missionsStore.tasksForMember(target.missionId, target.model)}
					/>
				{:else if missionsStore.drawerView === 'missions'}
					<div class="mb-2 flex flex-wrap items-center gap-1.5">
						<button
							class="rounded-md bg-primary px-2.5 py-1 text-caption font-medium text-primary-foreground"
							onclick={() => missionsStore.beginDraft()}
							type="button"
						>
							New mission
						</button>

						<button
							class="rounded-md border border-border px-2.5 py-1 text-caption hover:bg-muted"
							onclick={seedFromChat}
							type="button"
						>
							From this chat
						</button>

						<button
							class="rounded-md border border-border px-2.5 py-1 text-caption hover:bg-muted disabled:opacity-40"
							disabled={missionsStore.suggestionsBusy}
							onclick={() => void missionsStore.findMissions(conversationTail())}
							type="button"
						>
							{missionsStore.suggestionsBusy ? 'Finding…' : 'Find missions'}
						</button>
					</div>

					{#if missionsStore.suggestions.length > 0}
						<ChatMissionsSuggestions />
					{/if}

					{#if missionsStore.status.missions.length === 0}
						<div class="rounded-lg border border-dashed border-border px-3 py-6 text-center">
							<ArgusMark class="mx-auto size-8 text-muted-foreground" />

							<p class="mt-2 text-body-sm font-medium">No missions yet</p>

							<p class="mt-1 text-caption text-muted-foreground">
								Start one from a goal, from a message, or let the helper suggest one.
							</p>
						</div>
					{:else}
						<div class="flex flex-col gap-3">
							{#each sections as section (section.title)}
								<section class="flex flex-col gap-1.5">
									<h3
										class="px-1 text-caption font-medium tracking-wide text-muted-foreground uppercase"
									>
										{section.title}
									</h3>

									{#each section.nodes as root (root.id)}
										{#each subtree(root) as row (row.mission.id)}
											<div style:margin-left={`${Math.min(row.depth, 8) * 10}px`}>
												<MissionCard
													depth={row.depth}
													mission={row.mission}
													selected={missionsStore.selectedId === row.mission.id}
												/>
											</div>
										{/each}
									{/each}
								</section>
							{/each}
						</div>
					{/if}
				{:else}
					{#if missionsStore.board}
						<MissionBoardView
							review={missionsStore.board}
							task={missionsStore.board.dodTaskId
								? missionsStore.dodFor(missionsStore.board.dodTaskId)
								: missionsStore.selectedDod}
						/>
					{:else if missionsStore.selected?.roundTable}
						{#if expanded && missionsStore.selected.goal}
							<h2 class="mb-3 text-body font-medium break-words">{missionsStore.selected.goal}</h2>
						{/if}

						<MissionMembers
							{expanded}
							missionId={missionsStore.selectedId}
							state={missionsStore.selected.state}
							table={missionsStore.selected.roundTable}
						/>
					{:else}
						<p class="px-2 py-3 text-body-sm text-muted-foreground">
							Select a mission to view its selected models and reviews.
						</p>
					{/if}
				{/if}
			</MissionErrorBoundary>
		</div>
	</aside>
{/if}

<MissionDraftDialog />
<MissionApproveDialog />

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
	import RoundTableMark from './RoundTableMark.svelte';
	import { conversationsStore, missionsStore } from '#lib/stores/index.ts';
	import type { MissionNode } from '#lib/types/index.ts';
	import { isMissionTerminal } from '#lib/utils/missions.ts';
	import { untrack } from 'svelte';

	const MAX_TAIL = 6000;

	// Read the drawer's state once per open: no timer, no unbounded loop.
	// Untrack refresh() so synchronous reads/writes of store.busy cannot re-trigger this effect.
	$effect(() => {
		if (missionsStore.drawerOpen) {
			untrack(() => {
				void missionsStore.refresh();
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
			if (missionsStore.held[root.id]) paused.push(root);
			else if (isMissionTerminal(root.state)) finished.push(root);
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

	const boardTask = $derived(
		missionsStore.board?.dodTaskId
			? missionsStore.dodFor(missionsStore.board.dodTaskId)
			: missionsStore.selectedDod
	);
</script>

{#if missionsStore.drawerOpen}
	<aside
		aria-label="Missions"
		class="fixed right-4 bottom-40 z-40 flex max-h-[min(42rem,calc(100dvh-12rem))] w-[min(30rem,calc(100vw-2rem))] flex-col overflow-hidden rounded-xl border border-border/80 bg-background/98 shadow-(--elevation-surface) backdrop-blur max-md:right-2 max-md:left-2 max-md:w-auto"
		data-testid="missions-drawer"
	>
		<header class="flex items-center gap-2 border-b border-border/70 px-3 py-2">
			<ArgusMark class="size-5 text-info" />

			<div class="min-w-0 flex-1">
				<p class="text-body-sm font-semibold">Missions</p>

				<p class="truncate text-caption text-muted-foreground">
					Argus works · Round Table reviews · DoD gates
				</p>
			</div>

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
				{#if missionsStore.drawerView === 'missions'}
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
					<MissionBoardView
						full
						onOverride={(criterion) =>
							missionsStore.openOverride(boardTask?.taskId ?? '', criterion)}
						review={missionsStore.board}
						task={boardTask}
					/>
				{/if}
			</MissionErrorBoundary>
		</div>
	</aside>
{/if}

<MissionDraftDialog />
<MissionApproveDialog />

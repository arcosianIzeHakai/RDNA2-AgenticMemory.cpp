/**
 * missionsStore - Argus missions and the Round Table board
 *
 * Owns the missions drawer's state: the mission list and tree, the selected
 * mission, its DoD checklist, the latest board review and the helper's
 * suggestions. Every server answer goes through the tolerant readers in
 * `#lib/utils/missions.ts`, so malformed or partial data is a default field,
 * never a crash; every op is wrapped so a failure lands in `error` with the
 * previous data still usable.
 *
 * The bounded driver is the only place the UI loops. One Continue runs at
 * most MISSION_DRIVE_MAX_ROUNDS rounds, each at most
 * MISSION_DRIVE_STEPS_PER_ROUND mission steps and never past the mission's own
 * remaining budget; it stops on a terminal state, an open DoD gate, a spent
 * budget, an error or Pause. Nothing here retries on its own.
 */

import { MissionsService } from '#lib/services/missions.service.ts';
import type {
	BoardReview,
	DoDCriterion,
	DoDTask,
	Mission,
	MissionDetail,
	MissionDraft,
	MissionNode,
	MissionStatus,
	MissionSuggestion
} from '#lib/types/index.ts';
import {
	asBoolean,
	asRecord,
	asString,
	buildBoardReviewPrompt,
	buildMissionDiscoveryPrompt,
	buildMissionForest,
	continueBlockReason,
	draftCriteriaFromText,
	emptyMissionStatus,
	flattenMissionForest,
	gateBlockReason,
	isMissionTerminal,
	missionRounds,
	missionSeedExcerpt,
	readAnyBoardReview,
	readArgusAction,
	readDoDTasks,
	readMissionDetail,
	readMissionStatus,
	readMissionSuggestions,
	readRoundtableReview
} from '#lib/utils/missions.ts';

/** The most rounds one Continue press may run. */
export const MISSION_DRIVE_MAX_ROUNDS = 3;
/** The most mission steps one round asks the server for. */
export const MISSION_DRIVE_STEPS_PER_ROUND = 2;
/** The deepest sub-mission level the drawer draws (the server owns the real bound). */
export const MISSION_TREE_MAX_DEPTH = 6;
/** The most helper suggestions kept at once. */
export const MISSION_SUGGESTIONS_MAX = 3;

type DrawerView = 'missions' | 'board';

function messageOf(error: unknown): string {
	if (error instanceof Error) return error.message;

	if (typeof error === 'string' && error) return error;

	return 'The runtime did not answer.';
}

function firstSentence(text: string, max = 200): string {
	const clean = text.replace(/\s+/g, ' ').trim();
	const end = clean.search(/[.!?](\s|$)/);
	const sentence = end >= 0 ? clean.slice(0, end + 1) : clean;

	return sentence.length <= max ? sentence : `${sentence.slice(0, max - 1)}…`;
}

class MissionsStore {
	board = $state<BoardReview | null>(null);
	/** The op in flight, e.g. "status", "start", "board:<id>"; empty when idle. */
	busy = $state('');
	details = $state<Record<string, MissionDetail>>({});
	dodTasks = $state<Record<string, DoDTask>>({});
	draft = $state<MissionDraft | null>(null);
	drawerOpen = $state(false);
	drawerView = $state<DrawerView>('missions');
	driveRounds = $state<Record<string, number>>({});
	driving = $state<Record<string, boolean>>({});
	error = $state('');
	/** Missions the user paused: the drawer stops driving them, the server keeps them. */
	held = $state<Record<string, boolean>>({});
	note = $state('');
	overrideTarget = $state<{ taskId: string; criterion: DoDCriterion } | null>(null);
	selectedId = $state('');
	status = $state<MissionStatus>(emptyMissionStatus());
	suggestions = $state<MissionSuggestion[]>([]);
	suggestionsBusy = $state(false);
	// not reactive on purpose: Pause/Stop must break the loop at once
	#stop = new Set<string>();
	// not reactive on purpose: dedupe overlapping refreshes and avoid reactive read-write loops
	#refreshInFlight: Promise<void> | null = null;
	#statusInFlight = false;

	get activeCount(): number {
		return this.status.missions.filter((mission) => !isMissionTerminal(mission.state)).length;
	}

	/** Every mission of the tree, depth first. */
	get flat(): Array<{ mission: MissionNode; depth: number }> {
		return flattenMissionForest(this.forest, MISSION_TREE_MAX_DEPTH * 4);
	}

	/** The mission tree, cycle- and orphan-safe. */
	get forest(): MissionNode[] {
		return buildMissionForest(this.status.missions);
	}

	get selected(): Mission | null {
		if (!this.selectedId) return null;

		return (
			this.details[this.selectedId] ??
			this.status.missions.find((mission) => mission.id === this.selectedId) ??
			null
		);
	}

	/** The reason Continue is unavailable for the selected mission, or null. */
	get selectedContinueBlock(): string | null {
		if (!this.selectedId) return null;

		const mission = this.selected;

		if (!mission) return null;

		return continueBlockReason(mission, this.selectedDod, {
			driving: this.driving[this.selectedId],
			held: this.held[this.selectedId]
		});
	}

	get selectedDetail(): MissionDetail | null {
		return this.selectedId ? (this.details[this.selectedId] ?? null) : null;
	}

	get selectedDod(): DoDTask | null {
		return this.dodFor(this.selectedId);
	}

	addDraftCriterion(text = ''): void {
		if (this.draft) this.draft = { ...this.draft, criteria: [...this.draft.criteria, text] };
	}

	/** Opens the editable draft. Nothing starts until startDraft(). */
	beginDraft(seed: Partial<MissionDraft> & { goal?: string } = {}): void {
		this.draft = {
			criteria: seed.criteria ?? [],
			goal: seed.goal ?? '',
			parentId: seed.parentId ?? '',
			source: seed.source ?? 'New mission'
		};
		this.openDrawer('missions');
	}

	cancelDraft(): void {
		this.draft = null;
	}

	clearError(): void {
		this.error = '';
	}

	clearNote(): void {
		this.note = '';
	}

	closeDrawer(): void {
		this.drawerOpen = false;
	}

	closeOverride(): void {
		this.overrideTarget = null;
	}

	/**
	 * Records the owner's verdict. The server authenticates the reviewer, so a
	 * refusal is shown as-is and the dialog stays open; nothing is faked
	 * locally.
	 */
	async confirmOverride(
		verdict: 'verified' | 'failed' | 'waived',
		reason: string
	): Promise<boolean> {
		const target = this.overrideTarget;
		const trimmed = reason.trim();

		if (!target) return false;

		if (!trimmed) {
			this.error = 'An override needs a reason.';

			return false;
		}

		this.busy = `override:${target.taskId}`;
		this.error = '';

		try {
			const answer = asRecord(
				await MissionsService.dodVerify({
					criterionId: target.criterion.id,
					reason: trimmed,
					taskId: target.taskId,
					verdict
				})
			);

			if (answer && asBoolean(answer.ok, true) === false) {
				this.error = `The server refused the override: ${asString(answer.error, 'no reviewer principal')}`;

				return false;
			}

			this.overrideTarget = null;
			this.note = `Override recorded for ${target.criterion.id}.`;
			await this.loadDoD(true);

			return true;
		} catch (error) {
			this.error = messageOf(error);

			return false;
		} finally {
			this.busy = '';
		}
	}

	/** A confirmed helper suggestion becomes an editable draft, never a mission. */
	confirmSuggestion(suggestion: MissionSuggestion): void {
		this.beginDraft({
			criteria: suggestion.criteria.length ? suggestion.criteria : ['The goal is met'],
			goal: suggestion.goal,
			source: 'Helper suggestion'
		});
		this.dismissSuggestion(suggestion.id);
	}

	/**
	 * Drives at most MISSION_DRIVE_MAX_ROUNDS bounded rounds. Each round is
	 * one `run` op; the loop re-reads the mission and stops at the first
	 * terminal state, open DoD gate, spent budget, failed round or Pause.
	 */
	async continueMission(missionId: string): Promise<void> {
		if (!missionId || this.driving[missionId]) return;

		this.driving = { ...this.driving, [missionId]: true };
		this.driveRounds = { ...this.driveRounds, [missionId]: 0 };
		this.#stop.delete(missionId);
		this.error = '';

		let rounds = 0;

		try {
			while (rounds < MISSION_DRIVE_MAX_ROUNDS && !this.#stop.has(missionId)) {
				const mission = this.missionById(missionId);

				if (!mission) break;

				const blocked = continueBlockReason(mission, this.dodFor(missionId), {
					held: this.held[missionId]
				});

				if (blocked) {
					this.note = blocked;

					break;
				}

				const roundsLeft = missionRounds(mission).remaining;
				const steps =
					roundsLeft > 0
						? Math.min(MISSION_DRIVE_STEPS_PER_ROUND, roundsLeft)
						: MISSION_DRIVE_STEPS_PER_ROUND;
				const answer = asRecord(await MissionsService.run(missionId, steps));

				rounds += 1;
				this.driveRounds = { ...this.driveRounds, [missionId]: rounds };
				await Promise.all([this.select(missionId), this.loadDoD(true)]);

				if (answer && asBoolean(answer.ok, true) === false) {
					this.error = asString(answer.error ?? answer.stop_reason, 'The round failed.');

					break;
				}

				const updated = this.missionById(missionId);

				if (!updated || isMissionTerminal(updated.state)) break;

				if (gateBlockReason(this.dodFor(missionId))) break;

				const after = missionRounds(updated);

				if (after.bound > 0 && after.remaining <= 0) break;
			}
		} catch (error) {
			this.error = messageOf(error);
		} finally {
			this.driving = { ...this.driving, [missionId]: false };
		}
	}

	// -----------------------------------------------------------------
	// Drafts: new missions, seeds from the chat, helper suggestions
	// -----------------------------------------------------------------

	dismissSuggestion(id: string): void {
		this.suggestions = this.suggestions.filter((suggestion) => suggestion.id !== id);
	}

	dodFor(taskId: string): DoDTask | null {
		return this.dodTasks[taskId] ?? null;
	}

	// A local suggestion when the helper cannot answer: still only a draft.
	fallbackSuggestions(tail: string): MissionSuggestion[] {
		const goal = firstSentence(tail, 160);

		if (!goal) return [];

		return [
			{
				criteria: draftCriteriaFromText(tail),
				goal,
				id: 'suggest-local-1',
				rationale: 'Derived from the conversation (the helper did not answer).'
			}
		];
	}

	/**
	 * Asks the CPU helper to classify a conversation tail. Suggestions are
	 * shown for confirmation; none of them starts a mission.
	 */
	async findMissions(tail: string): Promise<void> {
		const excerpt = missionSeedExcerpt(tail, 4000);

		if (!excerpt.trim()) {
			this.error = 'There is nothing in the chat to find missions in yet.';

			return;
		}

		this.suggestionsBusy = true;
		this.suggestions = [];
		this.error = '';

		try {
			const payload = await MissionsService.suggest(buildMissionDiscoveryPrompt(excerpt));
			const review = readRoundtableReview(payload);
			const helperText = (review?.members ?? []).map((member) => member.answer).join('\n');
			const parsed = readMissionSuggestions(helperText, MISSION_SUGGESTIONS_MAX);

			if (parsed.length > 0) {
				this.suggestions = parsed;
			} else {
				this.suggestions = this.fallbackSuggestions(excerpt);
				this.note =
					'The helper proposed nothing readable; drafts are derived from the conversation.';
			}
		} catch (error) {
			this.error = messageOf(error);
			this.suggestions = this.fallbackSuggestions(excerpt);
		} finally {
			this.suggestionsBusy = false;
		}
	}

	async loadDoD(quiet = false): Promise<void> {
		if (!quiet && !this.#statusInFlight) this.busy = 'dod';

		try {
			const tasks = readDoDTasks(await MissionsService.dodStatus());
			const next: Record<string, DoDTask> = {};

			for (const task of tasks) next[task.taskId] = task;

			this.dodTasks = next;
		} catch (error) {
			// a server without the DoD feature must not empty the mission list
			if (!quiet) this.error = messageOf(error);
		} finally {
			if (this.busy === 'dod') this.busy = '';
		}
	}

	/** Reads the last board decision of the server process, if one exists. */
	async loadLastBoard(): Promise<void> {
		this.busy = 'board:last';

		try {
			const review = readAnyBoardReview(await MissionsService.boardLast());

			if (review && (review.members.length > 0 || review.selectedAnswer)) this.board = review;
		} catch (error) {
			this.error = messageOf(error);
		} finally {
			this.busy = '';
		}
	}

	async loadStatus(quiet = false): Promise<void> {
		if (quiet) this.busy = '';
		else this.busy = 'status';
		this.#statusInFlight = true;

		try {
			this.status = readMissionStatus(await MissionsService.status());
			// keep the detail cache bounded to missions that still exist
			const known = new Set(this.status.missions.map((mission) => mission.id));

			for (const id of Object.keys(this.details)) {
				if (!known.has(id) && id !== this.selectedId) delete this.details[id];
			}

			if (this.selectedId && !known.has(this.selectedId)) this.selectedId = '';
		} catch (error) {
			this.error = messageOf(error);
		} finally {
			this.#statusInFlight = false;
			if (this.busy === 'status') this.busy = '';
		}
	}

	missionById(id: string): Mission | null {
		return this.details[id] ?? this.status.missions.find((mission) => mission.id === id) ?? null;
	}

	openDrawer(view: DrawerView = 'missions'): void {
		this.drawerView = view;
		this.drawerOpen = true;
	}

	openOverride(taskId: string, criterion: DoDCriterion): void {
		this.overrideTarget = { criterion, taskId };
	}

	/** Holds a mission: the drawer stops driving it; the server keeps running it. */
	pause(missionId: string): void {
		this.held = { ...this.held, [missionId]: true };
		this.#stop.add(missionId);
	}

	// -----------------------------------------------------------------
	// The bounded driver
	// -----------------------------------------------------------------

	/** Reloads the mission list and the DoD tasks; each answer is independent. */
	async refresh(quiet = false): Promise<void> {
		if (this.#refreshInFlight) return this.#refreshInFlight;

		if (!quiet) this.error = '';

		const run = Promise.all([this.loadStatus(quiet), this.loadDoD(quiet)]).then(() => undefined);

		this.#refreshInFlight = run;

		try {
			await run;
		} finally {
			if (this.#refreshInFlight === run) this.#refreshInFlight = null;
		}
	}

	removeDraftCriterion(index: number): void {
		if (!this.draft) return;

		this.draft = { ...this.draft, criteria: this.draft.criteria.filter((_, at) => at !== index) };
	}

	/** Restores the store's initial state (tests, and a fresh server). */
	reset(): void {
		this.drawerOpen = false;
		this.drawerView = 'missions';
		this.status = emptyMissionStatus();
		this.details = {};
		this.selectedId = '';
		this.dodTasks = {};
		this.board = null;
		this.suggestions = [];
		this.suggestionsBusy = false;
		this.draft = null;
		this.overrideTarget = null;
		this.busy = '';
		this.error = '';
		this.note = '';
		this.held = {};
		this.driving = {};
		this.driveRounds = {};
		this.#stop.clear();
		this.#refreshInFlight = null;
		this.#statusInFlight = false;
	}

	/** Releases a hold and drives the next bounded round. */
	resume(missionId: string): void {
		this.held = { ...this.held, [missionId]: false };
		this.#stop.delete(missionId);
		void this.continueMission(missionId);
	}

	// -----------------------------------------------------------------
	// The Round Table board
	// -----------------------------------------------------------------

	/** Runs a board review of a mission's declared DoD and shows the result. */
	async runBoard(taskId: string): Promise<void> {
		const mission = this.missionById(taskId);

		if (!mission) {
			this.error = 'Select a mission before reviewing it.';

			return;
		}

		const task = this.dodFor(taskId);
		const criteria = task?.criteria ?? [];

		this.busy = `board:${taskId}`;
		this.error = '';

		try {
			const payload = await MissionsService.boardRun({
				maxMembers: 3,
				prompt: buildBoardReviewPrompt(mission, criteria),
				taskId
			});
			const review = readAnyBoardReview(payload);

			if (review) {
				this.board = review;
				this.drawerView = 'board';

				if (!review.ok && review.error) this.error = review.error;
			} else {
				this.error = 'The board answer was unreadable.';
			}

			await Promise.all([this.loadDoD(true), this.select(taskId)]);
		} catch (error) {
			this.error = messageOf(error);
		} finally {
			this.busy = '';
		}
	}

	/** "Make this a mission" on a message. */
	seedFromMessage(text: string, role: string): void {
		const excerpt = missionSeedExcerpt(text, 4000);
		const goal = firstSentence(excerpt);

		this.beginDraft({
			criteria: draftCriteriaFromText(excerpt),
			goal:
				goal.length < excerpt.length
					? `${goal}\n\nContext:\n${missionSeedExcerpt(excerpt, 600)}`
					: goal,
			source: `From a ${role} message`
		});
	}

	// -----------------------------------------------------------------
	// Helper-driven discovery
	// -----------------------------------------------------------------

	/** "Make this a mission" on a tool result. */
	seedFromTool(toolName: string, resultText: string): void {
		const excerpt = missionSeedExcerpt(resultText, 4000);

		this.beginDraft({
			criteria: draftCriteriaFromText(excerpt),
			goal: `Follow up on ${toolName || 'the tool'} output\n\nContext:\n${missionSeedExcerpt(excerpt, 600)}`,
			source: 'From a tool result'
		});
	}

	/** Loads one mission's detail (steps, children, tree usage). */
	async select(missionId: string): Promise<void> {
		if (!missionId) return;

		this.selectedId = missionId;
		this.busy = `mission:${missionId}`;

		try {
			const detail = readMissionDetail(await MissionsService.mission(missionId));

			// an unreadable detail leaves the list entry in place
			if (detail) this.details = { ...this.details, [missionId]: detail };
		} catch (error) {
			this.error = messageOf(error);
		} finally {
			if (this.busy === `mission:${missionId}`) this.busy = '';
		}
	}

	// -----------------------------------------------------------------
	// Owner override
	// -----------------------------------------------------------------

	/**
	 * Starts the draft's mission, then declares its DoD under the mission id.
	 * A DoD that cannot be declared is reported; the mission itself stays.
	 */
	async startDraft(): Promise<string> {
		const draft = this.draft;
		const goal = draft?.goal.trim() ?? '';

		if (!draft) return '';

		if (!goal) {
			this.error = 'A mission needs a goal.';

			return '';
		}

		this.busy = 'start';
		this.error = '';

		try {
			const result = readArgusAction(await MissionsService.start({ goal }));

			if (!result.ok || !result.missionId) {
				this.error = result.reason || 'The server did not create the mission.';

				return '';
			}

			const missionId = result.missionId;
			const criteria = draft.criteria.map((criterion) => criterion.trim()).filter(Boolean);

			this.draft = null;
			this.selectedId = missionId;

			if (criteria.length > 0) {
				try {
					const declared = asRecord(await MissionsService.dodDeclare(missionId, criteria));

					if (declared && asBoolean(declared.ok, true) === false) {
						this.error = `The mission started, but its DoD was refused: ${asString(declared.error, 'unknown reason')}`;
					}
				} catch (error) {
					this.error = `The mission started, but its DoD could not be declared: ${messageOf(error)}`;
				}
			}

			await this.refresh(true);
			await this.select(missionId);
			this.note = `Mission ${missionId} started.`;

			return missionId;
		} catch (error) {
			this.error = messageOf(error);

			return '';
		} finally {
			this.busy = '';
		}
	}

	/** Stops a mission on the server (its Stop button). */
	async stopMission(missionId: string, reason = 'stopped from the missions drawer'): Promise<void> {
		this.#stop.add(missionId);
		this.busy = `stop:${missionId}`;

		try {
			const result = readArgusAction(await MissionsService.abort(missionId, reason));

			if (!result.ok) this.error = result.reason || 'The server did not stop the mission.';
			else this.note = `Mission ${missionId} stopped.`;

			await this.refresh(true);
			await this.select(missionId);
		} catch (error) {
			this.error = messageOf(error);
		} finally {
			this.#stop.delete(missionId);
			this.busy = '';
		}
	}

	updateDraftCriterion(index: number, text: string): void {
		if (!this.draft) return;

		const criteria = [...this.draft.criteria];

		criteria[index] = text;
		this.draft = { ...this.draft, criteria };
	}

	updateDraftGoal(goal: string): void {
		if (this.draft) this.draft = { ...this.draft, goal };
	}
}

export const missionsStore = new MissionsStore();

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
 * The native worker runs each selected model. The drawer polls its persisted
 * progress while open and sends explicit pause, resume and stop commands.
 */

import { currentMissionContext } from '#lib/services/mission-context.ts';
import { MissionsService } from '#lib/services/missions.service.ts';
import type {
	BoardReview,
	DoDCriterion,
	DoDTask,
	Mission,
	MissionBackgroundTask,
	MissionDetail,
	MissionDraft,
	MissionDraftMode,
	MissionNode,
	MissionStatus,
	MissionSuggestion
} from '#lib/types/index.ts';
import {
	availableMissionSelection,
	moveMissionModel,
	readMissionModelPreference,
	saveMissionModelPreference
} from '#lib/utils/mission-models.ts';
import {
	asBoolean,
	asRecord,
	asString,
	buildMissionDiscoveryPrompt,
	buildMissionForest,
	continueBlockReason,
	draftCriteriaFromText,
	emptyMissionStatus,
	flattenMissionForest,
	isMissionTaskTerminal,
	isMissionTerminal,
	readAnyBoardReview,
	readArgusAction,
	readConsultResult,
	readDoDTasks,
	readMissionDetail,
	readMissionStatus,
	readMissionSuggestions,
	readMissionTask,
	readMissionTasks,
	readRoundtableReview,
	readTranscriptPrompts
} from '#lib/utils/missions.ts';

/** The most rounds one Continue press may run. */
export const MISSION_DRIVE_MAX_ROUNDS = 3;
/** The most mission steps one round asks the server for. */
export const MISSION_DRIVE_STEPS_PER_ROUND = 2;
/** The deepest sub-mission level the drawer draws (the server owns the real bound). */
export const MISSION_TREE_MAX_DEPTH = 6;
/** The most helper suggestions kept at once. */
export const MISSION_SUGGESTIONS_MAX = 3;

type DrawerView = 'missions' | 'board' | 'expand';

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
	availableModels = $state<string[]>([]);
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
	/** The member whose Expand tab is open (mission + model), or null. */
	expandedMember = $state<{ missionId: string; model: string } | null>(null);
	/** Missions paused by the native worker. */
	held = $state<Record<string, boolean>>({});
	/** Background tasks by mission id (task_list/task_result, polled with missions). */
	missionTasks = $state<Record<string, MissionBackgroundTask[]>>({});
	note = $state('');
	overrideTarget = $state<{ taskId: string; criterion: DoDCriterion } | null>(null);
	selectedId = $state('');
	status = $state<MissionStatus>(emptyMissionStatus());
	suggestions = $state<MissionSuggestion[]>([]);
	suggestionsBusy = $state(false);
	#polling = false;
	// not reactive on purpose: dedupe overlapping refreshes and avoid reactive read-write loops
	#refreshInFlight: Promise<void> | null = null;
	#statusInFlight = false;
	// not reactive on purpose: Pause/Stop must break the loop at once
	#stop = new Set<string>();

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

	/** Background tasks of the selected mission (empty when none are known). */
	get selectedTasks(): MissionBackgroundTask[] {
		return this.selectedId ? (this.missionTasks[this.selectedId] ?? []) : [];
	}

	addDraftCriterion(text = ''): void {
		if (this.draft) this.draft = { ...this.draft, criteria: [...this.draft.criteria, text] };
	}

	/**
	 * The HUD deep link: `?argus_mission=<id>&argus_member=<model>` opens that
	 * member's Expand tab. Returns true when a link was applied.
	 */
	applyDeepLink(search: string): boolean {
		const params = new URLSearchParams(search.startsWith('?') ? search.slice(1) : search);
		const missionId = params.get('argus_mission') ?? params.get('mission') ?? '';
		const model = params.get('argus_member') ?? params.get('member') ?? '';

		if (!missionId) return false;

		if (model) this.openMemberExpand(missionId, model);
		else {
			this.selectedId = missionId;
			this.drawerOpen = true;
			void this.select(missionId);
		}

		return true;
	}

	/** Opens the editable draft. Nothing starts until startDraft(). */
	beginDraft(seed: Partial<MissionDraft> & { goal?: string } = {}): void {
		this.error = '';
		this.draft = {
			contextSource: seed.contextSource ?? '',
			contextText: seed.contextText ?? '',
			criteria: seed.criteria ?? [],
			goal: seed.goal ?? '',
			mode: seed.mode ?? 'mission',
			models:
				seed.models ??
				availableMissionSelection(readMissionModelPreference(), this.availableModels),
			parentId: seed.parentId ?? '',
			source: seed.source ?? 'New mission',
			subjectKind: seed.subjectKind ?? '',
			subjectRef: seed.subjectRef ?? ''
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

	closeMemberExpand(): void {
		this.expandedMember = null;
		this.drawerView = 'missions';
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
			criteria: suggestion.criteria,
			goal: suggestion.goal,
			source: 'Helper suggestion'
		});
		this.dismissSuggestion(suggestion.id);
	}

	/** Schedule or resume the native worker. */
	async continueMission(missionId: string): Promise<void> {
		if (!missionId || this.driving[missionId]) return;

		this.driving = { ...this.driving, [missionId]: true };
		this.error = '';
		try {
			const answer = readArgusAction(await MissionsService.run(missionId));

			if (!answer.ok) this.error = answer.reason || 'The mission could not resume.';
			else this.held = { ...this.held, [missionId]: false };

			await Promise.all([this.refresh(true), this.select(missionId)]);
		} catch (error) {
			this.error = messageOf(error);
		} finally {
			this.driving = { ...this.driving, [missionId]: false };
		}
	}

	dismissSuggestion(id: string): void {
		this.suggestions = this.suggestions.filter((suggestion) => suggestion.id !== id);
	}

	dodFor(taskId: string): DoDTask | null {
		return this.dodTasks[taskId] ?? null;
	}

	// -----------------------------------------------------------------
	// Drafts: new missions, seeds from the chat, helper suggestions
	// -----------------------------------------------------------------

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
		const excerpt = tail.replace(/\r\n/g, '\n').trim();

		if (!excerpt.trim()) {
			this.error = 'There is nothing in the chat to find missions in yet.';

			return;
		}

		this.suggestionsBusy = true;
		this.suggestions = [];
		this.error = '';

		try {
			const payload = await MissionsService.suggest(buildMissionDiscoveryPrompt(excerpt));
			const rec = asRecord(payload);
			if (rec && asBoolean(rec.ok, true) === false) {
				const errMsg = asString(rec.error);
				const firstModel = Array.isArray(rec.models) ? asRecord(rec.models[0]) : null;
				const answers = firstModel && Array.isArray(firstModel.answers) ? firstModel.answers : [];
				const firstModelErr = answers.length > 0 ? asString(asRecord(answers[0])?.error) : '';
				this.error = errMsg || firstModelErr || 'Could not classify chat without a loaded model.';
				this.suggestions = this.fallbackSuggestions(excerpt);
				return;
			}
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
			const raw = await MissionsService.boardLast();
			const rec = asRecord(raw);
			if (rec && asBoolean(rec.ok, true) === false && !asString(rec.error)) {
				return;
			}
			const review = readAnyBoardReview(raw);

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
			const payload = await MissionsService.status();

			this.status = readMissionStatus(payload);
			const catalog = asRecord(payload)?.available_models;
			const models = asRecord(catalog)?.models ?? catalog;
			const previousModels = this.availableModels;

			this.availableModels = Array.isArray(models)
				? models.map((m) => asString(asRecord(m)?.id ?? m)).filter(Boolean)
				: [];

			if (this.draft && previousModels.length === 0 && this.availableModels.length > 0)
				this.draft = {
					...this.draft,
					models: availableMissionSelection(readMissionModelPreference(), this.availableModels)
				};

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

	/** Loads one task's log tail/artifacts (task_result) into the mission's list. */
	async loadTaskResult(taskId: string): Promise<void> {
		try {
			const payload = await MissionsService.taskResult(taskId);
			const task = readMissionTask(payload) ?? readMissionTasks(payload)[0] ?? null;

			if (!task) return;

			this.#mergeTask(task);
		} catch (error) {
			this.error = messageOf(error);
		}
	}

	/** Refreshes one mission's background tasks (task_list); failures stay quiet on poll. */
	async loadTasks(missionId = this.selectedId, quiet = false): Promise<void> {
		if (!missionId) return;

		try {
			const tasks = readMissionTasks(await MissionsService.taskList(missionId)).map((task) => ({
				...task,
				missionId: task.missionId || missionId
			}));

			this.missionTasks = { ...this.missionTasks, [missionId]: tasks };
		} catch (error) {
			if (!quiet) this.error = messageOf(error);
		}
	}

	/** Merges exact transcript prompts (argus_mission_transcript) into the detail cache. */
	async loadTranscript(missionId: string, model?: string, quiet = false): Promise<void> {
		try {
			const prompts = readTranscriptPrompts(await MissionsService.transcript(missionId, model));
			const detail = this.details[missionId];

			if (!detail?.roundTable || prompts.length === 0) return;

			const members = detail.roundTable.members.map((member) => {
				const found = prompts.find((entry) => entry.model === member.model);

				return found ? { ...member, prompt: found.prompt } : member;
			});

			this.details = {
				...this.details,
				[missionId]: { ...detail, roundTable: { ...detail.roundTable, members } }
			};
		} catch (error) {
			if (!quiet) this.error = messageOf(error);
		}
	}

	missionById(id: string): Mission | null {
		return this.details[id] ?? this.status.missions.find((mission) => mission.id === id) ?? null;
	}

	moveDraftModel(index: number, delta: -1 | 1): void {
		if (!this.draft) return;

		const models = moveMissionModel(this.draft.models, index, delta);

		this.draft = { ...this.draft, models };
		saveMissionModelPreference(models);
	}

	openDrawer(view: DrawerView = 'missions'): void {
		this.drawerView = view;
		this.drawerOpen = true;
	}

	// -----------------------------------------------------------------
	// The bounded driver
	// -----------------------------------------------------------------

	/** Opens the dedicated Expand tab for one member (drawer tab, not a route). */
	openMemberExpand(missionId: string, model: string): void {
		if (!missionId || !model) return;

		this.selectedId = missionId;
		this.expandedMember = { missionId, model };
		this.drawerView = 'expand';
		this.drawerOpen = true;
		void this.select(missionId);
		void this.loadTasks(missionId, true);
		void this.loadTranscript(missionId, model, true);
	}

	openOverride(taskId: string, criterion: DoDCriterion): void {
		this.overrideTarget = { criterion, taskId };
	}

	/** Pause the native worker. */
	async pause(missionId: string): Promise<void> {
		try {
			const result = readArgusAction(await MissionsService.pause(missionId));

			if (!result.ok) this.error = result.reason || 'Could not pause the mission.';
			else this.held = { ...this.held, [missionId]: true };

			await Promise.all([this.refresh(true), this.select(missionId)]);
		} catch (error) {
			this.error = messageOf(error);
		}
	}

	async poll(): Promise<void> {
		const taskActive = Object.values(this.missionTasks)
			.flat()
			.some((task) => !isMissionTaskTerminal(task.state));

		if (
			this.#polling ||
			this.#refreshInFlight ||
			(!taskActive &&
				!this.expandedMember &&
				!this.status.missions.some(
					(m) =>
						m.roundTable &&
						!isMissionTerminal(m.state) &&
						!m.roundTable.paused &&
						m.roundTable.phase !== 'blocked'
				))
		)
			return;

		this.#polling = true;
		try {
			await this.refresh(true);
			const id = this.selectedId;

			if (id) {
				const detail = readMissionDetail(await MissionsService.mission(id));

				if (detail) this.details = { ...this.details, [id]: detail };

				await this.loadTasks(id, true);

				if (this.expandedMember?.missionId === id)
					await this.loadTranscript(id, this.expandedMember.model, true);
			}
		} catch {
			// A later poll or manual refresh can recover.
		} finally {
			this.#polling = false;
		}
	}

	// -----------------------------------------------------------------
	// The Round Table board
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

	// -----------------------------------------------------------------
	// Helper-driven discovery
	// -----------------------------------------------------------------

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
		this.missionTasks = {};
		this.expandedMember = null;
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

	// -----------------------------------------------------------------
	// Round Table drafts: review / get help (no DoD required, no clipping)
	// -----------------------------------------------------------------

	/** Releases a hold and drives the next bounded round. */
	resume(missionId: string): void {
		this.held = { ...this.held, [missionId]: false };
		this.#stop.delete(missionId);
		void this.continueMission(missionId);
	}

	/** Runs a board review of a mission's declared DoD and shows the result. */
	async runBoard(taskId: string): Promise<void> {
		await this.select(taskId);
		this.drawerView = 'board';
	}

	/** "Make this a mission" on a message. */
	seedFromMessage(text: string, role: string): void {
		const excerpt = text.replace(/\r\n/g, '\n').trim();
		const goal = firstSentence(excerpt);

		this.beginDraft({
			criteria: draftCriteriaFromText(excerpt),
			goal: goal.length < excerpt.length ? `${goal}\n\nContext:\n${excerpt}` : goal,
			source: `From a ${role} message`
		});
	}

	/** "Make this a mission" on a tool result. */
	seedFromTool(toolName: string, resultText: string): void {
		const excerpt = resultText.replace(/\r\n/g, '\n').trim();

		this.beginDraft({
			criteria: draftCriteriaFromText(excerpt),
			goal: `Follow up on ${toolName || 'the tool'} output\n\nContext:\n${excerpt}`,
			source: 'From a tool result'
		});
	}

	/** "Review / get help" on the conversation tail: the tail seeds the ask. */
	seedRoundTableFromConversation(tail: string): void {
		this.beginDraft({
			contextSource: 'conversation',
			contextText: tail,
			criteria: [],
			goal: firstSentence(tail),
			mode: 'round_table',
			source: 'From this conversation',
			subjectKind: 'message'
		});
	}

	// -----------------------------------------------------------------
	// Owner override
	// -----------------------------------------------------------------

	/** "Review / get help" on a message: the full message seeds the ask. */
	seedRoundTableFromMessage(text: string, role: string): void {
		this.beginDraft({
			contextSource: 'message',
			contextText: text,
			criteria: [],
			goal: firstSentence(text),
			mode: 'round_table',
			source: `From a ${role} message`,
			subjectKind: 'message'
		});
	}

	/** "Review / get help" on a tool result: the full result seeds the ask. */
	seedRoundTableFromTool(toolName: string, resultText: string): void {
		this.beginDraft({
			contextSource: 'tool_result',
			contextText: resultText,
			criteria: [],
			goal: `Review the ${toolName || 'tool'} output and say what to do next`,
			mode: 'round_table',
			source: 'From a tool result',
			subjectKind: 'tool_result'
		});
	}

	// -----------------------------------------------------------------
	// Background tasks and the per-member Expand tab
	// -----------------------------------------------------------------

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

	/** Sends a task to a panel agent (task_send: assign/adopt), then refreshes. */
	async sendTask(taskId: string, message: string, targetModel?: string): Promise<void> {
		const trimmed = message.trim();

		if (!trimmed) {
			this.error = 'A message to the agent is empty.';

			return;
		}

		this.busy = `task-send:${taskId}`;

		try {
			await MissionsService.taskSend({
				message: trimmed,
				targetModel: targetModel || undefined,
				taskId
			});
			this.note = targetModel
				? `Task ${taskId} sent to ${targetModel}.`
				: `Task ${taskId} sent to the panel.`;
		} catch (error) {
			this.error = messageOf(error);
		} finally {
			this.busy = '';
		}

		const missionId = this.#missionOfTask(taskId);

		if (missionId) await this.loadTasks(missionId, true);
	}

	/** Switches the open draft between a mission and a Round Table ask. */
	setDraftMode(mode: MissionDraftMode): void {
		if (this.draft) this.draft = { ...this.draft, mode };
	}

	/**
	 * Starts the draft's mission, then declares its DoD under the mission id.
	 * A DoD that cannot be declared is reported; the mission itself stays.
	 */
	async startDraft(): Promise<string> {
		if (this.draft?.mode === 'round_table') return this.startRoundTableDraft();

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
			const criteria = draft.criteria.map((criterion) => criterion.trim()).filter(Boolean);

			if (!draft.models.length) {
				this.error = 'Select at least one model.';

				return '';
			}

			const context = await currentMissionContext();
			const result = readArgusAction(
				await MissionsService.missionStart({
					...context,
					criteria,
					goal,
					models: draft.models
				})
			);

			if (!result.ok || !result.missionId) {
				this.error = result.reason || 'The server did not create the mission.';

				return '';
			}

			const missionId = result.missionId;

			this.draft = null;
			this.selectedId = missionId;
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

	/**
	 * Starts a Round Table draft: argus_review when the user gave criteria,
	 * otherwise argus_consult. No definition of done is declared here.
	 */
	async startRoundTableDraft(): Promise<string> {
		const draft = this.draft;
		const question = draft?.goal.trim() ?? '';

		if (!draft) return '';

		if (!question) {
			this.error = 'A Round Table ask needs a question.';

			return '';
		}

		if (!draft.models.length) {
			this.error = 'Select at least one model.';

			return '';
		}

		this.busy = 'start';
		this.error = '';

		try {
			const criteria = draft.criteria.map((criterion) => criterion.trim()).filter(Boolean);

			let missionId = '';

			if (criteria.length > 0) {
				const payload = await MissionsService.review({
					criteria,
					models: draft.models,
					subject: {
						kind:
							draft.subjectKind === 'tool_result' ||
							draft.subjectKind === 'mission' ||
							draft.subjectKind === 'archive_ref'
								? draft.subjectKind
								: 'message',
						...(draft.subjectRef ? { ref: draft.subjectRef } : {}),
						text: draft.contextText || question
					}
				});
				const review = readAnyBoardReview(payload);

				if (review) this.board = review;

				missionId = review?.dodTaskId ?? readConsultResult(payload).missionId;
			} else {
				const payload = await MissionsService.consult({
					context: {
						source:
							draft.contextSource === 'tool_result' ||
							draft.contextSource === 'conversation' ||
							draft.contextSource === 'archive_query'
								? draft.contextSource
								: 'message',
						...(draft.contextText ? { text: draft.contextText } : {}),
						...(draft.subjectRef ? { query: draft.subjectRef } : {})
					},
					mode: 'answer',
					models: draft.models,
					question
				});
				const result = readConsultResult(payload);

				missionId = result.missionId;
				this.board = {
					criterionVerdicts: [],
					dodReason: '',
					dodState: '',
					dodTaskId: result.missionId,
					error: '',
					helperVerdict: '',
					meanAgreement: 0,
					members: result.members.map((member) => ({
						actor: member.actor,
						answer: member.response,
						backend: member.backend,
						elapsedMs: 0,
						error: member.error,
						name: member.model,
						ok: !member.error,
						preset: member.preset,
						prompt: member.prompt,
						reasoning: member.reasoning,
						tokens: member.tokens,
						toolActivity: member.toolActivity
					})),
					mode: 'roundtable',
					ok: true,
					selectedAnswer: result.synthesis,
					selectedMember: '',
					synthesis: result.synthesis,
					timestamp: 0,
					triggerReason: 'argus_consult'
				};
			}

			this.draft = null;
			this.drawerView = 'board';

			if (missionId) {
				this.selectedId = missionId;
				await Promise.all([
					this.refresh(true),
					this.select(missionId),
					this.loadTasks(missionId, true)
				]);
			}

			this.note = missionId
				? `Round Table answered (mission ${missionId}).`
				: 'Round Table answered.';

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

	/** Stops one background task (task_cancel), then refreshes its mission's tasks. */
	async stopTask(taskId: string, reason = 'stopped from the missions drawer'): Promise<void> {
		this.busy = `task-stop:${taskId}`;

		try {
			await MissionsService.taskCancel(taskId, reason);
			this.note = `Task ${taskId} stopped.`;
		} catch (error) {
			this.error = messageOf(error);
		} finally {
			this.busy = '';
		}

		const missionId = this.#missionOfTask(taskId);

		if (missionId) await this.loadTasks(missionId, true);
	}

	tasksFor(missionId: string): MissionBackgroundTask[] {
		return this.missionTasks[missionId] ?? [];
	}

	/** Tasks owned by one panel model (its Expand tab shows exactly these). */
	tasksForMember(missionId: string, model: string): MissionBackgroundTask[] {
		return this.tasksFor(missionId).filter((task) => task.owner === model);
	}

	toggleDraftModel(model: string): void {
		if (!this.draft || !this.availableModels.includes(model)) return;

		const models = this.draft.models.includes(model)
			? this.draft.models.filter((m) => m !== model)
			: [...this.draft.models, model];

		this.draft = { ...this.draft, models };
		saveMissionModelPreference(models);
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

	#mergeTask(task: MissionBackgroundTask): void {
		const missionId = task.missionId || this.selectedId;

		if (!missionId) return;

		const current = this.missionTasks[missionId] ?? [];
		const next = current.some((entry) => entry.id === task.id)
			? current.map((entry) => (entry.id === task.id ? { ...entry, ...task } : entry))
			: [...current, { ...task, missionId }];

		this.missionTasks = { ...this.missionTasks, [missionId]: next };
	}

	#missionOfTask(taskId: string): string {
		for (const [missionId, tasks] of Object.entries(this.missionTasks)) {
			if (tasks.some((task) => task.id === taskId)) return missionId;
		}

		return this.selectedId;
	}
}

export const missionsStore = new MissionsStore();

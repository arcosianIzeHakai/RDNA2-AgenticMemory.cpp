/**
 * Argus mission and Round Table board readers.
 *
 * The runtime's mission/board JSON is written by a server another lane owns
 * and may be partial, malformed or from a newer server than this UI. Every
 * reader here accepts `unknown` and returns a fully-defaulted shape: a bad
 * payload is an empty list or a default field, never a throw.
 */

import type {
	ArgusActionResult,
	ArgusConsultResult,
	BoardCriterionVerdict,
	BoardMemberTake,
	BoardReview,
	DoDCriterion,
	DoDTask,
	InvocationActor,
	Mission,
	MissionBackgroundTask,
	MissionBudgets,
	MissionDetail,
	MissionMember,
	MissionNode,
	MissionRoundTable,
	MissionState,
	MissionStatus,
	MissionStep,
	MissionSuggestion,
	MissionTaskState,
	MissionTreeUsage
} from '#lib/types/index.ts';

// ---------------------------------------------------------------------------
// Primitive readers
// ---------------------------------------------------------------------------

export function asRecord(value: unknown): Record<string, unknown> | null {
	return value !== null && typeof value === 'object' && !Array.isArray(value)
		? (value as Record<string, unknown>)
		: null;
}

export function asArray(value: unknown): unknown[] {
	return Array.isArray(value) ? value : [];
}

export function asString(value: unknown, fallback = ''): string {
	if (typeof value === 'string') return value;

	if (typeof value === 'number' || typeof value === 'boolean') return String(value);

	return fallback;
}

export function asNumber(value: unknown, fallback = 0): number {
	if (typeof value === 'number' && Number.isFinite(value)) return value;

	if (typeof value === 'string' && value.trim() !== '') {
		const parsed = Number(value);

		if (Number.isFinite(parsed)) return parsed;
	}

	return fallback;
}

export function asBoolean(value: unknown, fallback = false): boolean {
	return typeof value === 'boolean' ? value : fallback;
}

/** Clips text to a length, keeping it on a word boundary when one is close. */
export function clipMissionText(text: string, max = 240): string {
	if (text.length <= max) return text;

	return `${text.slice(0, max - 1).trimEnd()}…`;
}

// ---------------------------------------------------------------------------
// Missions
// ---------------------------------------------------------------------------

const MISSION_STATES: MissionState[] = [
	'planned',
	'running',
	'reviewing',
	'completed',
	'rejected',
	'aborted',
	'bounded'
];
const ACTORS: string[] = ['user', 'main_model', 'hud', 'trigger'];

/** The invocation actor (`user|main_model|hud|trigger`); '' when the server omits it. */
export function readInvocationActor(value: unknown): InvocationActor {
	const actor = asString(value).toLowerCase();

	return ACTORS.includes(actor) ? (actor as InvocationActor) : '';
}

/** One round-table member, fully defaulted (prompt/preset/actor included). */
export function readMissionMember(value: unknown): MissionMember {
	const m = asRecord(value) ?? {};

	return {
		actor: readInvocationActor(m.actor ?? m.invocation_actor),
		backend: asString(m.backend),
		error: asString(m.error),
		model: asString(m.model ?? m.name),
		preset: asString(m.preset ?? m.model_preset),
		prompt: asString(m.prompt ?? m.input),
		reasoning: asString(m.reasoning),
		response: asString(m.response ?? m.answer ?? m.final_answer),
		review: m.review ?? null,
		reviewReasoning: asString(m.review_reasoning),
		reviewToolActivity: asArray(m.review_tool_activity),
		status: asString(m.status),
		tokens: asNumber(
			m.tokens ??
				m.tokens_used ??
				asRecord(m.usage)?.total_tokens ??
				asRecord(m.usage)?.completion_tokens
		),
		toolActivity: asArray(m.tool_activity ?? m.tool_calls)
	};
}

const TASK_STATES: MissionTaskState[] = [
	'queued',
	'running',
	'blocked',
	'handoff_pending',
	'paused',
	'completed',
	'failed',
	'cancelled'
];

export function readMissionTaskState(value: unknown): MissionTaskState {
	const state = asString(value).toLowerCase();

	return (TASK_STATES as string[]).includes(state) ? (state as MissionTaskState) : 'unknown';
}

export function isMissionTaskTerminal(state: MissionTaskState): boolean {
	return state === 'completed' || state === 'failed' || state === 'cancelled';
}

export function missionTaskStateLabel(state: MissionTaskState): string {
	switch (state) {
		case 'queued':
			return 'Queued';
		case 'running':
			return 'Running';
		case 'blocked':
			return 'Blocked';
		case 'handoff_pending':
			return 'Waiting for a new owner';
		case 'paused':
			return 'Paused';
		case 'completed':
			return 'Done';
		case 'failed':
			return 'Failed';
		case 'cancelled':
			return 'Stopped';
		default:
			return 'Unknown';
	}
}

/**
 * Who must answer for this task right now. The no-orphan invariant names one
 * responsible agent at every instant; when the server names none, say so
 * plainly instead of inventing an owner.
 */
export function taskResponsibleLabel(task: MissionBackgroundTask): string {
	if (task.owner) {
		if (task.state === 'handoff_pending')
			return `${task.owner} handed off — waiting for the next panel model`;

		if (task.state === 'blocked') return `${task.owner} is notified and responsible`;

		return `Responsible: ${task.owner}`;
	}

	if (task.state === 'handoff_pending') return 'No owner yet — the next panel model adopts it';

	if (isMissionTaskTerminal(task.state)) return 'Finished — no owner needed';

	return 'No responsible agent named yet';
}

/** One background task (task_list / task_result entry), fully defaulted. */
export function readMissionTask(value: unknown): MissionBackgroundTask | null {
	const record = asRecord(value);

	if (!record) return null;

	const id = asString(record.task_id ?? record.id).trim();

	if (!id) return null;

	const command = asRecord(record.command) ?? {};
	const rawLogs = record.logs ?? record.log_tail ?? record.log;

	return {
		actor: readInvocationActor(record.actor ?? record.invocation_actor),
		artifacts: asArray(record.artifacts).map((entry) => asString(entry) || JSON.stringify(entry)),
		commandKind: asString(command.kind ?? record.command_kind),
		commandScript: asString(command.script ?? record.command_script),
		createdMs: asNumber(record.created_unix_ms ?? record.created_ms),
		cwd: asString(command.cwd ?? record.cwd),
		error: asString(record.error),
		id,
		logs:
			typeof rawLogs === 'string'
				? rawLogs
				: asArray(rawLogs)
						.map((entry) => asString(entry))
						.filter(Boolean)
						.join('\n'),
		missionId: asString(record.mission_id),
		onDone: asString(record.on_done),
		owner: asString(record.owner ?? record.responsible_agent ?? record.owner_model),
		state: readMissionTaskState(record.state ?? record.status),
		title: asString(record.title) || id,
		updatedMs: asNumber(record.updated_unix_ms ?? record.updated_ms)
	};
}

/** Every background task in a task_list / task_result / mission payload. */
export function readMissionTasks(payload: unknown): MissionBackgroundTask[] {
	const record = asRecord(payload);
	const nested = asRecord(record?.result);
	const source = Array.isArray(payload)
		? payload
		: asArray(record?.tasks ?? nested?.tasks ?? (record?.task_id || record?.id ? [payload] : []));
	const out: MissionBackgroundTask[] = [];
	const seen = new Set<string>();

	for (const entry of source) {
		const task = readMissionTask(entry);

		if (!task || seen.has(task.id)) continue;

		seen.add(task.id);
		out.push(task);
	}

	return out;
}

/** The argus_consult answer, fully defaulted (never throws). */
export function readConsultResult(payload: unknown): ArgusConsultResult {
	const record = asRecord(payload) ?? {};
	const result = asRecord(record.result) ?? record;

	return {
		members: asArray(result.members)
			.map(readMissionMember)
			.filter((member) => member.model),
		missionId: asString(result.mission_id),
		synthesis: asString(result.synthesis ?? result.selected_answer)
	};
}

/** Exact prompts from an argus_mission_transcript payload, by model name. */
export function readTranscriptPrompts(payload: unknown): Array<{ model: string; prompt: string }> {
	const record = asRecord(payload);

	if (!record) return [];

	const out: Array<{ model: string; prompt: string }> = [];
	const collect = (entries: unknown[]): void => {
		for (const entry of entries) {
			const member = readMissionMember(entry);

			if (member.model && member.prompt) out.push({ model: member.model, prompt: member.prompt });
		}
	};

	collect(asArray(record.members));

	if (out.length === 0) collect(asArray(record.transcripts));

	if (out.length === 0) {
		// a step-shaped transcript: input is the prompt that step ran with
		for (const entry of asArray(record.steps)) {
			const step = asRecord(entry);
			const prompt = asString(step?.input ?? step?.prompt);
			const model = asString(step?.model ?? step?.actor);

			if (model && prompt) out.push({ model, prompt });
		}
	}

	return out;
}

export function readMissionState(value: unknown): MissionState {
	const state = asString(value).toLowerCase();

	return (MISSION_STATES as string[]).includes(state) ? (state as MissionState) : 'unknown';
}

export function isMissionTerminal(state: MissionState): boolean {
	return (
		state === 'completed' || state === 'rejected' || state === 'aborted' || state === 'bounded'
	);
}

export function missionStateLabel(state: MissionState): string {
	switch (state) {
		case 'planned':
			return 'Planned';
		case 'running':
			return 'Running';
		case 'reviewing':
			return 'Reviewing';
		case 'completed':
			return 'Done';
		case 'rejected':
			return 'Rejected';
		case 'aborted':
			return 'Stopped';
		case 'bounded':
			return 'Out of budget';
		default:
			return 'Unknown';
	}
}

function readBudgets(value: unknown): MissionBudgets {
	const record = asRecord(value) ?? {};

	return {
		maxSteps: asNumber(record.max_steps),
		maxTokens: asNumber(record.max_tokens),
		maxWallMs: asNumber(record.max_wall_ms)
	};
}

function readMissionStep(value: unknown, index: number): MissionStep {
	const record = asRecord(value) ?? {};

	return {
		action: asString(record.action),
		actor: asString(record.actor),
		atMs: asNumber(record.at_unix_ms),
		error: asString(record.error),
		index: asNumber(record.index, index),
		ok: asBoolean(record.ok, true),
		tool: asString(record.tool)
	};
}

export function readMissionRoundTable(value: unknown): MissionRoundTable | null {
	const r = asRecord(value);

	if (!r || !Array.isArray(r.models)) return null;

	const live = asRecord(r.live);

	return {
		error: asString(r.error),
		live: live
			? {
					content: asString(live.content),
					reasoning: asString(live.reasoning),
					toolActivity: asArray(live.tool_activity)
				}
			: null,
		memberIndex: asNumber(r.member_index),
		members: asArray(r.members).map(readMissionMember),
		models: r.models.map((m) => asString(m)).filter(Boolean),
		paused: asBoolean(r.paused),
		phase: asString(r.phase),
		resumePhase: asString(r.resume_phase),
		reviewIndex: asNumber(r.review_index)
	};
}

/** One mission, or null when the entry carries no usable id. */
export function readMission(value: unknown): Mission | null {
	const record = asRecord(value);

	if (!record) return null;

	const id = asString(record.id).trim();

	if (!id) return null;

	const steps = asArray(record.steps).map(readMissionStep);

	return {
		actor: readInvocationActor(record.actor ?? record.invocation_actor),
		budgets: readBudgets(record.budgets),
		createdMs: asNumber(record.created_unix_ms),
		depth: Math.max(0, asNumber(record.depth)),
		finishedMs: asNumber(record.finished_unix_ms),
		goal: asString(record.goal),
		id,
		parentId: asString(record.parent_id),
		promoted: asBoolean(record.promoted),
		returned: asBoolean(record.returned),
		rootId: asString(record.root_id),
		roundTable: readMissionRoundTable(record.round_table),
		startedMs: asNumber(record.started_unix_ms),
		state: readMissionState(record.state),
		steps,
		stopReason: asString(record.stop_reason),
		tokensUsed: asNumber(record.tokens_used)
	};
}

/** The mission list of any status-shaped payload, skipping unreadable entries. */
export function readMissionList(payload: unknown): Mission[] {
	const record = asRecord(payload);
	const source = Array.isArray(payload)
		? payload
		: asArray(record?.missions ?? asRecord(record?.argus)?.missions);
	const out: Mission[] = [];
	const seen = new Set<string>();

	for (const entry of source) {
		const mission = readMission(entry);

		if (!mission || seen.has(mission.id)) continue;

		seen.add(mission.id);
		out.push(mission);
	}

	return out;
}

/** The argus status payload, fully defaulted. */
export function readMissionStatus(payload: unknown): MissionStatus {
	const record = asRecord(payload) ?? {};
	const counts = asRecord(record.counts) ?? {};
	const missions = readMissionList(payload);
	const activeIds = asArray(record.active_missions)
		.map((entry) => asString(entry))
		.filter((entry) => entry.length > 0);

	return {
		activeIds:
			activeIds.length > 0
				? activeIds
				: missions.filter((mission) => !isMissionTerminal(mission.state)).map((m) => m.id),
		counts: {
			activeMissions: asNumber(counts.active_missions, activeIds.length),
			governments: asNumber(counts.governments),
			missions: asNumber(counts.missions, missions.length),
			proposals: asNumber(counts.proposals)
		},
		lastError: asString(record.last_error ?? record.error),
		missions,
		open: asBoolean(record.open)
	};
}

export function emptyMissionStatus(): MissionStatus {
	return {
		activeIds: [],
		counts: { activeMissions: 0, governments: 0, missions: 0, proposals: 0 },
		lastError: '',
		missions: [],
		open: false
	};
}

function readTreeUsage(value: unknown): MissionTreeUsage | null {
	const record = asRecord(value);

	if (!record) return null;

	return {
		missions: asNumber(record.missions),
		steps: asNumber(record.steps),
		tokens: asNumber(record.tokens)
	};
}

/** A mission detail payload (status with a mission_id). */
export function readMissionDetail(payload: unknown): MissionDetail | null {
	const base = readMission(payload);

	if (!base) return null;

	const record = asRecord(payload) ?? {};
	const children = asArray(record.children)
		.map((entry) => readMission(entry))
		.filter((entry): entry is Mission => entry !== null);

	return {
		...base,
		children,
		receipts: asNumber(record.receipts),
		treeUsage: readTreeUsage(record.tree_usage)
	};
}

/**
 * Builds the mission tree from flat parent ids.
 *
 * Malformed data is expected (the server enforces the real bounds): duplicate
 * ids keep the first entry, an entry whose parent is missing stays a root so it
 * is never hidden, and a parent cycle is cut by making the node that would
 * close it a root. The walk is therefore always finite.
 */
export function buildMissionForest(missions: Mission[]): MissionNode[] {
	const byId = new Map<string, MissionNode>();

	for (const mission of missions) {
		if (byId.has(mission.id)) continue;

		byId.set(mission.id, { ...mission, children: [] });
	}

	const roots: MissionNode[] = [];
	const reaches = (startId: string, targetId: string): boolean => {
		let current = byId.get(startId);

		const visited = new Set<string>();

		while (current && !visited.has(current.id)) {
			if (current.id === targetId) return true;

			visited.add(current.id);
			current = current.parentId ? byId.get(current.parentId) : undefined;
		}

		return false;
	};

	for (const node of byId.values()) {
		const parent = node.parentId ? byId.get(node.parentId) : undefined;

		if (parent && parent.id !== node.id && !reaches(parent.id, node.id)) {
			parent.children.push(node);
		} else {
			roots.push(node);
		}
	}

	const sortNodes = (nodes: MissionNode[]): void => {
		nodes.sort((a, b) => b.createdMs - a.createdMs || a.id.localeCompare(b.id));

		for (const node of nodes) sortNodes(node.children);
	};

	sortNodes(roots);

	return roots;
}

/** Every mission of a forest, depth first, with its computed depth. */
export function flattenMissionForest(
	forest: MissionNode[],
	maxDepth = 32
): Array<{ mission: MissionNode; depth: number }> {
	const out: Array<{ mission: MissionNode; depth: number }> = [];
	const walk = (nodes: MissionNode[], depth: number): void => {
		if (depth > maxDepth) return;

		for (const node of nodes) {
			out.push({ depth, mission: node });
			walk(node.children, depth + 1);
		}
	};

	walk(forest, 0);

	return out;
}

/** Rounds (steps) used against the mission's hard bound. */
export function missionRounds(mission: Mission): {
	used: number;
	bound: number;
	remaining: number;
} {
	const used = mission.steps.length;
	const bound = mission.budgets.maxSteps;

	return { bound, remaining: bound > 0 ? Math.max(0, bound - used) : 0, used };
}

// ---------------------------------------------------------------------------
// Definition of done
// ---------------------------------------------------------------------------

const CRITERION_STATES = ['pending', 'verified', 'failed', 'waived'];

/** `verified|complete|pass`, `failed|incomplete|fail`, `waived`, `pending|reset`. */
export function readCriterionVerdict(value: unknown): string {
	const text = asString(value).toLowerCase();

	if (text === 'verified' || text === 'complete' || text === 'pass') return 'verified';

	if (text === 'failed' || text === 'incomplete' || text === 'fail') return 'failed';

	if (text === 'waived') return 'waived';

	if (text === 'pending' || text === 'reset' || text === '') return 'pending';

	return CRITERION_STATES.includes(text) ? text : 'unknown';
}

function readDoDCriterion(value: unknown, index: number): DoDCriterion | null {
	const record = asRecord(value);

	if (!record) return null;

	const id = asString(record.id, `criterion-${index + 1}`);

	return {
		id,
		reason: asString(record.verdict_reason ?? record.reason),
		required: asBoolean(record.required, true),
		source: asString(record.source),
		text: asString(record.text),
		updatedMs: asNumber(record.updated_ms),
		verdict: readCriterionVerdict(record.verdict),
		who: asString(record.who)
	};
}

function readDoDTask(value: unknown): DoDTask | null {
	const record = asRecord(value);

	if (!record) return null;

	const taskId = asString(record.task_id ?? record.id).trim();

	if (!taskId) return null;

	const criteria = asArray(record.criteria)
		.map((entry, index) => readDoDCriterion(entry, index))
		.filter((entry): entry is DoDCriterion => entry !== null);
	const progress = asRecord(record.progress) ?? {};
	const requiredCriteria = criteria.filter((criterion) => criterion.required);
	const satisfied = requiredCriteria.filter(
		(criterion) => criterion.verdict === 'verified' || criterion.verdict === 'waived'
	);
	const computedUnsatisfied = requiredCriteria
		.filter((criterion) => criterion.verdict !== 'verified' && criterion.verdict !== 'waived')
		.map((criterion) => criterion.id);
	const reportedUnsatisfied = asArray(progress.unsatisfied)
		.map((entry) => asString(entry))
		.filter((entry) => entry.length > 0);

	return {
		criteria,
		progress: {
			failed: asNumber(
				progress.failed,
				criteria.filter((criterion) => criterion.verdict === 'failed').length
			),
			pending: asNumber(
				progress.pending,
				criteria.filter((criterion) => criterion.verdict === 'pending').length
			),
			required: asNumber(progress.required, requiredCriteria.length),
			satisfied: asNumber(progress.satisfied, satisfied.length),
			unsatisfied: reportedUnsatisfied.length > 0 ? reportedUnsatisfied : computedUnsatisfied,
			verified: asNumber(
				progress.verified,
				criteria.filter((criterion) => criterion.verdict === 'verified').length
			),
			waived: asNumber(
				progress.waived,
				criteria.filter((criterion) => criterion.verdict === 'waived').length
			)
		},
		reason: asString(record.reason),
		taskId,
		verdict: asString(record.verdict, 'pending'),
		verifier: asString(record.verifier)
	};
}

/** Every DoD task in the definition-of-done answer. */
export function readDoDTasks(payload: unknown): DoDTask[] {
	const record = asRecord(payload);
	const gate = asRecord(record?.definition_of_done) ?? record;
	const source = asArray(gate?.tasks ?? record?.tasks);
	const out: DoDTask[] = [];

	for (const entry of source) {
		const task = readDoDTask(entry);

		if (task) out.push(task);
	}

	return out;
}

/** The DoD task of one task id (a mission id), or the only task when it is alone. */
export function findDoDTask(payload: unknown, taskId: string): DoDTask | null {
	const tasks = readDoDTasks(payload);
	const found = taskId ? tasks.find((task) => task.taskId === taskId) : undefined;

	if (found) return found;

	return tasks.length === 1 ? tasks[0] : null;
}

/**
 * Why the DoD gate blocks, or null when it does not.
 *
 * A mission with no declared DoD is not blocked: the gate only holds work
 * that declared criteria. The reason is the exact one the Continue button
 * shows, e.g. "2 of 4 criteria unverified".
 */
export function gateBlockReason(task: DoDTask | null): string | null {
	if (!task) return null;

	const required = task.progress.required;

	if (required <= 0) return null;

	const unsatisfied = Math.max(0, required - task.progress.satisfied);

	if (unsatisfied === 0) return null;

	return `${unsatisfied} of ${required} criteri${required === 1 ? 'on' : 'a'} unverified`;
}

/** Whether a criterion was judged by the board, a reviewer or the user. */
export function criterionJudgeLabel(criterion: DoDCriterion): string {
	switch (criterion.source) {
		case 'round_table':
			return criterion.who ? `Board · ${criterion.who}` : 'Board';
		case 'reviewer':
			return criterion.who ? `Reviewer · ${criterion.who}` : 'Reviewer';
		case 'owner_override':
			return criterion.who ? `You · ${criterion.who}` : 'You';
		default:
			return criterion.verdict === 'pending' ? 'Not judged' : criterion.who || 'Server';
	}
}

// ---------------------------------------------------------------------------
// Round Table board
// ---------------------------------------------------------------------------

function readMemberTake(value: unknown): BoardMemberTake | null {
	const record = asRecord(value);

	if (!record) return null;

	const name = asString(record.name ?? record.model).trim();

	if (!name) return null;

	return {
		actor: readInvocationActor(record.actor ?? record.invocation_actor),
		answer: asString(record.answer ?? record.final_answer),
		backend: asString(record.backend),
		elapsedMs: asNumber(record.elapsed_ms),
		error: asString(record.error),
		name,
		ok: asBoolean(record.ok),
		preset: asString(record.preset ?? record.model_preset),
		prompt: asString(record.prompt ?? record.input),
		reasoning: asString(record.reasoning),
		tokens: asNumber(record.tokens ?? record.tokens_used),
		toolActivity: asArray(record.tool_activity ?? record.tool_calls)
	};
}

function readCriterionVerdicts(value: unknown): BoardCriterionVerdict[] {
	return asArray(value)
		.map((entry) => {
			const record = asRecord(entry);

			if (!record) return null;

			const criterionId = asString(record.criterion_id ?? record.id);

			if (!criterionId) return null;

			return {
				criterionId,
				members: asArray(record.members)
					.map((member) => asString(member))
					.filter((member) => member.length > 0),
				reason: asString(record.reason),
				verdict: readCriterionVerdict(record.verdict)
			};
		})
		.filter((entry): entry is BoardCriterionVerdict => entry !== null);
}

/** The latest board review, from the /v1/runtime/board answer. */
export function readBoardReview(payload: unknown): BoardReview | null {
	const record = asRecord(payload);

	if (!record) return null;

	const members = asArray(record.results)
		.map(readMemberTake)
		.filter((entry): entry is BoardMemberTake => entry !== null);
	const selectedAnswer = asString(record.selected_answer);

	return {
		criterionVerdicts: readCriterionVerdicts(record.criterion_verdicts),
		dodReason: asString(record.dod_reason),
		dodState: asString(record.dod_state),
		dodTaskId: asString(record.dod_task_id),
		error: asString(record.error),
		helperVerdict: asString(record.helper_verdict),
		meanAgreement: asNumber(record.mean_agreement),
		members,
		mode: 'board',
		ok: asBoolean(record.ok),
		selectedAnswer,
		selectedMember: asString(record.selected_member),
		synthesis: selectedAnswer,
		timestamp: asNumber(record.timestamp),
		triggerReason: asString(record.trigger_reason)
	};
}

/** The latest review, from the multi-model /v1/runtime/roundtable answer. */
export function readRoundtableReview(payload: unknown): BoardReview | null {
	const record = asRecord(payload);

	if (!record) return null;

	const models = asArray(record.models);
	const members = models
		.map((entry) => {
			const model = asRecord(entry);

			if (!model) return null;

			const name = asString(model.model).trim();

			if (!name) return null;

			const answers = asArray(model.answers);
			const lastAnswer = answers
				.map((answer) => asRecord(answer))
				.filter((answer): answer is Record<string, unknown> => answer !== null)
				.at(-1);
			const failed = answers
				.map((answer) => asRecord(answer))
				.find((answer) => answer && asBoolean(answer.ok) === false);

			return {
				actor: readInvocationActor(model.actor ?? model.invocation_actor ?? lastAnswer?.actor),
				answer: asString(model.final_answer),
				backend: asString(lastAnswer?.backend ?? model.backend),
				elapsedMs: asNumber(model.elapsed_ms),
				error: asString(failed?.error),
				name,
				ok: asBoolean(model.ok),
				preset: asString(model.preset ?? model.model_preset ?? lastAnswer?.preset),
				prompt: asString(model.prompt ?? model.input ?? lastAnswer?.prompt ?? lastAnswer?.input),
				reasoning: asString(model.reasoning ?? lastAnswer?.reasoning),
				tokens: asNumber(model.tokens ?? lastAnswer?.tokens),
				toolActivity: asArray(model.tool_activity ?? lastAnswer?.tool_activity)
			};
		})
		.filter((entry): entry is BoardMemberTake => entry !== null);

	return {
		criterionVerdicts: [],
		dodReason: '',
		dodState: '',
		dodTaskId: '',
		error: asString(record.error),
		helperVerdict: '',
		meanAgreement: asNumber(record.selected_mean_agreement),
		members,
		mode: 'roundtable',
		ok: asBoolean(record.ok),
		selectedAnswer: asString(record.selected_answer),
		selectedMember: asString(record.winner),
		synthesis: asString(record.selected_answer),
		timestamp: 0,
		triggerReason: asString(record.mode)
	};
}

/** Either review shape, whichever the payload is. */
export function readAnyBoardReview(payload: unknown): BoardReview | null {
	const record = asRecord(payload);

	if (!record) return null;

	return record.models !== undefined ? readRoundtableReview(payload) : readBoardReview(payload);
}

export function emptyBoardReview(): BoardReview {
	return {
		criterionVerdicts: [],
		dodReason: '',
		dodState: '',
		dodTaskId: '',
		error: '',
		helperVerdict: '',
		meanAgreement: 0,
		members: [],
		mode: 'board',
		ok: false,
		selectedAnswer: '',
		selectedMember: '',
		synthesis: '',
		timestamp: 0,
		triggerReason: ''
	};
}

// ---------------------------------------------------------------------------
// Helper-driven mission discovery
// ---------------------------------------------------------------------------

/** The first balanced JSON value embedded in text (fenced or bare), or null. */
export function firstJsonInText(text: string): unknown | null {
	const trimmed = text.trim();
	const tryParse = (candidate: string): unknown | null => {
		try {
			return JSON.parse(candidate);
		} catch {
			return null;
		}
	};
	const whole = tryParse(trimmed);

	if (whole !== null) return whole;

	for (let start = 0; start < text.length; start++) {
		const opener = text[start];

		if (opener !== '{' && opener !== '[') continue;

		const closer = opener === '{' ? '}' : ']';

		let depth = 0;
		let inString = false;
		let escaped = false;

		for (let at = start; at < text.length; at++) {
			const char = text[at];

			if (inString) {
				if (escaped) escaped = false;
				else if (char === '\\') escaped = true;
				else if (char === '"') inString = false;

				continue;
			}

			if (char === '"') inString = true;
			else if (char === opener) depth++;
			else if (char === closer) {
				depth--;

				if (depth === 0) {
					const parsed = tryParse(text.slice(start, at + 1));

					if (parsed !== null) return parsed;

					break;
				}
			}
		}
	}

	return null;
}

/**
 * Candidate missions from the CPU helper's free text.
 *
 * The helper is a small model: it may wrap its JSON in prose or a fence, drop
 * fields, or return junk. Anything unreadable becomes no suggestion at all.
 */
export function readMissionSuggestions(text: string, limit = 3): MissionSuggestion[] {
	const parsed = firstJsonInText(text);
	const record = asRecord(parsed);
	const source = Array.isArray(parsed)
		? parsed
		: asArray(record?.missions ?? record?.candidates ?? record?.suggestions);
	const out: MissionSuggestion[] = [];

	for (const entry of source) {
		if (out.length >= limit) break;

		const item = asRecord(entry);
		const goal = asString(item ? (item.goal ?? item.title ?? item.mission) : entry).trim();

		if (!goal) continue;

		const criteria = asArray(item?.criteria ?? item?.definition_of_done)
			.map((criterion) =>
				asString(
					asRecord(criterion) ? (asRecord(criterion)?.text ?? asRecord(criterion)?.id) : criterion
				)
			)
			.map((criterion) => criterion.trim())
			.filter((criterion) => criterion.length > 0)
			.slice(0, 6);

		out.push({
			criteria,
			goal: clipMissionText(goal, 400),
			id: `suggest-${out.length + 1}`,
			rationale: clipMissionText(asString(item?.rationale ?? item?.reason ?? item?.why), 400)
		});
	}

	return out;
}

/**
 * A local fallback when the helper cannot answer: draft criteria from the
 * text itself (bullets first, then sentences). Never empty for non-empty text.
 */
export function draftCriteriaFromText(text: string, limit = 4): string[] {
	const bullets = text
		.split(/\r?\n/)
		.map((line) => line.trim())
		.filter((line) => /^(?:[-*+]|\d+[.)])\s+/.test(line))
		.map((line) => line.replace(/^(?:[-*+]|\d+[.)])\s+/, '').trim())
		.filter((line) => line.length >= 8 && line.length <= 240);
	const sentences = text
		.replace(/\s+/g, ' ')
		.split(/(?<=[.!?])\s+/)
		.map((sentence) => sentence.trim())
		.filter((sentence) => sentence.length >= 12 && sentence.length <= 240);
	const out: string[] = [];
	const seen = new Set<string>();

	for (const candidate of [...bullets, ...sentences]) {
		const key = candidate.toLowerCase();

		if (seen.has(key) || out.length >= limit) continue;

		// a sentence that merely joins kept bullets adds nothing
		if (out.some((kept) => key.includes(kept.toLowerCase()))) continue;

		seen.add(key);
		out.push(candidate);
	}

	if (out.length === 0 && text.trim()) {
		out.push('The goal is met and the result is checked');
	}

	return out;
}

// ---------------------------------------------------------------------------
// Actions and the Continue gate
// ---------------------------------------------------------------------------

/** A mutating argus answer (start/run/abort/...), fully defaulted. */
export function readArgusAction(payload: unknown): ArgusActionResult {
	const record = asRecord(payload) ?? {};
	const ok = asBoolean(record.ok, !record.error);

	return {
		missionId: asString(record.mission_id),
		ok,
		proposalId: asString(record.proposal_id),
		reason: asString(record.reason ?? record.error),
		refused: asBoolean(record.refused, !ok),
		state: asString(record.state)
	};
}

/**
 * Why Continue is unavailable, or null when it may run.
 *
 * The server's own bounds are the authority: the mission's step budget, the
 * DoD gate and the terminal state all stop the button before any request.
 */
export function continueBlockReason(
	mission: Mission,
	dod: DoDTask | null,
	options: { held?: boolean; driving?: boolean } = {}
): string | null {
	if (isMissionTerminal(mission.state)) {
		return `The mission is finished (${missionStateLabel(mission.state).toLowerCase()}).`;
	}

	if (options.driving) return 'A round is already running.';

	if (options.held) return 'The mission is paused.';

	const gate = gateBlockReason(dod);

	if (gate) return gate;

	const rounds = missionRounds(mission);

	if (rounds.bound > 0 && rounds.remaining <= 0) {
		return `The step budget is spent (${rounds.used} of ${rounds.bound}).`;
	}

	return null;
}

/** A compact excerpt of a message or tool result, for a mission seed. */
export function missionSeedExcerpt(text: string, max = 2000): string {
	const clean = text.replace(/\r\n/g, '\n').trim();

	return clean.length <= max ? clean : `${clean.slice(0, max - 1)}…`;
}

/**
 * The prompt "Find missions" sends to the CPU helper: classify the tail and
 * propose at most `limit` candidate missions, each with draft DoD criteria.
 */
export function buildMissionDiscoveryPrompt(tail: string, limit = 3): string {
	return [
		'You are the mission scout for a chat assistant. Read the conversation tail below and propose at most',
		`${limit} missions worth doing, each with draft definition-of-done criteria.`,
		'Reply with ONLY a compact JSON object:',
		'{"missions":[{"goal":"...","rationale":"...","criteria":["...","..."]}]}',
		'A mission is a bounded piece of work, not a restatement of the chat. If nothing is worth doing, reply {"missions":[]}.',
		'',
		'Conversation tail:',
		tail
	].join('\n');
}

/**
 * The prompt a Round Table review gets for a mission: the goal, the criteria
 * and the exact line format the board parses verdicts from.
 */
export function buildBoardReviewPrompt(mission: Mission, criteria: DoDCriterion[]): string {
	const lines = [
		`Review the mission "${mission.id}": ${mission.goal}`,
		'',
		'For every criterion below, judge the mission output against it and end your answer with one line per criterion:',
		'<criterion id> PASS or FAIL - one sentence why',
		''
	];

	for (const criterion of criteria) {
		lines.push(`- ${criterion.id}: ${criterion.text}`);
	}

	lines.push('', 'Mission steps:');

	for (const step of mission.steps.slice(-10)) {
		lines.push(
			`${step.index + 1}. [${step.tool || step.action || step.actor}] ${step.ok ? 'ok' : `error: ${step.error}`}`
		);
	}

	return lines.join('\n');
}

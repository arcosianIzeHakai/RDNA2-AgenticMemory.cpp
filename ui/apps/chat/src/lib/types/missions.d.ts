/**
 * Argus missions and the Round Table board (/v1/runtime argus, board and
 * definition-of-done ops).
 *
 * Every shape here is a *normalized* view: the server's JSON is read through
 * the tolerant readers in `#lib/utils/missions.ts`, so a field the server
 * omitted (or sent in an unexpected type) is a default here, never a crash.
 */

/** Mission lifecycle as the server names it; `unknown` covers a new server state. */
export type MissionState =
	| 'planned'
	| 'running'
	| 'reviewing'
	| 'completed'
	| 'rejected'
	| 'aborted'
	| 'bounded'
	| 'unknown';

/** A mission's step budget: the hard bound the server enforces. */
export interface MissionBudgets {
	maxSteps: number;
	maxWallMs: number;
	maxTokens: number;
}

/** One executed step of a mission's bounded loop. */
export interface MissionStep {
	index: number;
	actor: string;
	action: string;
	tool: string;
	ok: boolean;
	error: string;
	atMs: number;
}

/** A mission as the server lists it (GET/POST argus status). */
export interface Mission {
	/** who invoked this mission: user | main_model | hud | trigger ('' when unrecorded) */
	actor: InvocationActor;
	roundTable: MissionRoundTable | null;
	id: string;
	goal: string;
	state: MissionState;
	parentId: string;
	rootId: string;
	depth: number;
	budgets: MissionBudgets;
	steps: MissionStep[];
	tokensUsed: number;
	stopReason: string;
	createdMs: number;
	startedMs: number;
	finishedMs: number;
	returned: boolean;
	promoted: boolean;
}

/** Who invoked a mission or member run, as the server records it. */
export type InvocationActor = 'user' | 'main_model' | 'hud' | 'trigger' | '';

/** Where the Round Table seed text came from (argus_consult context source). */
export type ArgusContextSource = 'message' | 'tool_result' | 'conversation' | 'archive_query' | '';

/** What an argus_review subject is (argus_review subject kind). */
export type ArgusSubjectKind = 'message' | 'tool_result' | 'archive_ref' | 'mission' | '';

export interface MissionMember {
	model: string;
	/** launcher preset the member loaded at, empty when the server omits it */
	preset: string;
	backend: string;
	actor: InvocationActor;
	/** the exact prompt sent to this member, empty until the server records one */
	prompt: string;
	tokens: number;
	status: string;
	reasoning: string;
	response: string;
	toolActivity: unknown[];
	review: unknown;
	reviewReasoning: string;
	reviewToolActivity: unknown[];
	error: string;
}

/** Background-task lifecycle (frozen contract): queued → running → blocked|handoff_pending|paused → completed|failed|cancelled. */
export type MissionTaskState =
	| 'queued'
	| 'running'
	| 'blocked'
	| 'handoff_pending'
	| 'paused'
	| 'completed'
	| 'failed'
	| 'cancelled'
	| 'unknown';

/** One native background task of a mission (task_list / task_result). */
export interface MissionBackgroundTask {
	id: string;
	title: string;
	state: MissionTaskState;
	missionId: string;
	/** the one responsible agent (model name); empty means nobody owns it yet */
	owner: string;
	actor: InvocationActor;
	commandKind: string;
	commandScript: string;
	cwd: string;
	onDone: string;
	/** streamed log tail, as reported by task_result */
	logs: string;
	artifacts: string[];
	createdMs: number;
	updatedMs: number;
	error: string;
}

/** The argus_consult answer: synthesis plus every member's full take. */
export interface ArgusConsultResult {
	synthesis: string;
	members: MissionMember[];
	missionId: string;
}

export interface MissionRoundTable {
	resumePhase: string;
	live: { reasoning: string; content: string; toolActivity: unknown[] } | null;
	models: string[];
	phase: string;
	memberIndex: number;
	reviewIndex: number;
	members: MissionMember[];
	paused: boolean;
	error: string;
}

/** A mission plus its direct children: one node of the rendered tree. */
export interface MissionNode extends Mission {
	children: MissionNode[];
}

/** The tree usage the server derives for a mission's root. */
export interface MissionTreeUsage {
	missions: number;
	steps: number;
	tokens: number;
}

/** A mission detail (POST argus status with mission_id). */
export interface MissionDetail extends Mission {
	children: Mission[];
	treeUsage: MissionTreeUsage | null;
	receipts: number;
}

/** The argus status list. */
export interface MissionStatus {
	open: boolean;
	missions: Mission[];
	activeIds: string[];
	counts: {
		missions: number;
		activeMissions: number;
		proposals: number;
		governments: number;
	};
	lastError: string;
}

/** One criterion of a declared definition of done, with who judged it. */
export interface DoDCriterion {
	id: string;
	text: string;
	required: boolean;
	/** pending | verified | failed | waived | unknown */
	verdict: string;
	/** round_table | reviewer | owner_override, empty when never judged */
	source: string;
	/** the member/principal that judged it */
	who: string;
	reason: string;
	updatedMs: number;
}

/** The DoD task summary the gate returns for one task id. */
export interface DoDTask {
	taskId: string;
	criteria: DoDCriterion[];
	verdict: string;
	verifier: string;
	reason: string;
	progress: {
		required: number;
		satisfied: number;
		verified: number;
		failed: number;
		waived: number;
		pending: number;
		unsatisfied: string[];
	};
}

/** One criterion verdict from the Round Table review. */
export interface BoardCriterionVerdict {
	criterionId: string;
	verdict: string;
	members: string[];
	reason: string;
}

/** One board member's take on the review. */
export interface BoardMemberTake {
	name: string;
	backend: string;
	preset: string;
	actor: InvocationActor;
	prompt: string;
	reasoning: string;
	toolActivity: unknown[];
	tokens: number;
	ok: boolean;
	answer: string;
	error: string;
	elapsedMs: number;
}

/** The latest Round Table review, normalized from the board or roundtable op. */
export interface BoardReview {
	ok: boolean;
	/** board | roundtable */
	mode: string;
	triggerReason: string;
	timestamp: number;
	members: BoardMemberTake[];
	/** the synthesis: the selected answer, or the roundtable winner's answer */
	synthesis: string;
	selectedMember: string;
	selectedAnswer: string;
	meanAgreement: number;
	helperVerdict: string;
	dodTaskId: string;
	dodState: string;
	dodReason: string;
	criterionVerdicts: BoardCriterionVerdict[];
	error: string;
}

/** A mission the CPU helper proposes; the user confirms before anything starts. */
export interface MissionSuggestion {
	id: string;
	goal: string;
	rationale: string;
	criteria: string[];
}

/** The draft's mode: a driven mission, or a Round Table review / consult. */
export type MissionDraftMode = 'mission' | 'round_table';

/** The editable draft a mission (or Round Table ask) is created from. */
export interface MissionDraft {
	mode: MissionDraftMode;
	models: string[];
	goal: string;
	criteria: string[];
	parentId: string;
	/** where the draft came from, for the dialog's subtitle */
	source: string;
	/** seeded source for a Round Table ask (message/tool_result/conversation/archive_query) */
	contextSource: ArgusContextSource;
	/** the full seeded text for a Round Table ask, never clipped in the draft */
	contextText: string;
	subjectKind: ArgusSubjectKind;
	subjectRef: string;
}

/** One round of continued work: what the bounded driver did. */
export interface MissionDriveRound {
	round: number;
	ok: boolean;
	stopReason: string;
	terminal: boolean;
}

/** The answer of a mutating argus action. */
export interface ArgusActionResult {
	ok: boolean;
	refused: boolean;
	reason: string;
	missionId: string;
	proposalId: string;
	state: string;
}

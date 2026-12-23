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

export interface MissionMember {
	model: string;
	status: string;
	reasoning: string;
	response: string;
	toolActivity: unknown[];
	review: unknown;
	reviewReasoning: string;
	reviewToolActivity: unknown[];
	error: string;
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

/** The editable draft a mission is created from. */
export interface MissionDraft {
	models: string[];
	goal: string;
	criteria: string[];
	parentId: string;
	/** where the draft came from, for the dialog's subtitle */
	source: string;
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

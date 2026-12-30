/**
 * MissionsService - Argus missions, the Round Table board and the DoD gate.
 *
 * Every call is an op of the one runtime dispatcher (/v1/runtime):
 *   argus                - mission lifecycle (status, start, run, abort)
 *   board                - the Round Table review (run, last)
 *   definition-of-done   - declare, verify, check, status
 *   roundtable           - the CPU helper's classification for "Find missions"
 *   argus_consult / argus_review / argus_mission_start / argus_mission_transcript
 *   task_create / task_send / task_list / task_cancel / task_result
 *                        - the frozen-contract native tools. These are NOT
 *                          runtime ops (a bare op name is rejected as unknown);
 *                          they ride the `argus` op's native_tool entry:
 *                          {op:'native_tool', tool:<name>, args:{...}, actor}
 *                          (server-runtime-hub.cpp /v1/runtime/argus handler)
 *
 * The answers are raw: `#lib/utils/missions.ts` normalizes them, so a server
 * from another lane that changes a field cannot crash the drawer.
 */

import { RuntimeService } from '#lib/services/runtime.service.ts';

export interface MissionStartInput {
	goal: string;
	models: string[];
	criteria: string[];
	system_prompt?: string;
	workspace?: string;
	tools?: unknown[];
	request_options?: Record<string, unknown>;
	parentId?: string;
}

export interface MissionBoardInput {
	taskId: string;
	prompt: string;
	maxMembers?: number;
}

/** Frozen-contract argus_consult context selector. */
export interface ArgusConsultContext {
	source: 'message' | 'tool_result' | 'conversation' | 'archive_query';
	text?: string;
	query?: string;
}

/** Frozen-contract argus_consult call (native tool, synchronous). */
export interface ArgusConsultInput {
	question: string;
	context?: ArgusConsultContext;
	models?: string[];
	mode?: 'answer' | 'work';
}

/** Frozen-contract argus_review subject. */
export interface ArgusReviewSubject {
	kind: 'message' | 'tool_result' | 'archive_ref' | 'mission';
	ref?: string;
	text?: string;
}

/** Frozen-contract argus_review call (native tool, synchronous). */
export interface ArgusReviewInput {
	subject: ArgusReviewSubject;
	criteria?: string[];
	models?: string[];
}

/** Frozen-contract argus_mission_start call (native tool, async). */
export interface ArgusMissionStartInput {
	goal: string;
	models: string[];
	criteria?: string[];
	parentId?: string;
	system_prompt?: string;
	workspace?: string;
	tools?: unknown[];
	request_options?: Record<string, unknown>;
}

/** Frozen-contract task_create command. */
export interface MissionTaskCommand {
	kind: 'powershell' | 'python';
	script: string;
	cwd?: string;
}

/** Frozen-contract task_create call. */
export interface MissionTaskCreateInput {
	title: string;
	command?: MissionTaskCommand;
	missionId?: string;
	onDone?: 'report' | 'handoff_next';
}

/** Frozen-contract task_send call (assign/message a panel agent; adoption is journaled). */
export interface MissionTaskSendInput {
	taskId: string;
	targetModel?: string;
	message: string;
}

export interface MissionDoDVerifyInput {
	taskId: string;
	criterionId: string;
	verdict: 'verified' | 'failed' | 'waived';
	reason: string;
}

export class MissionsService {
	/** Stops a mission (the server's abort op). */
	static async abort(missionId: string, reason: string): Promise<unknown> {
		return RuntimeService.postOp('argus', {
			mission_id: missionId,
			op: 'abort',
			reason,
			role: 'manager'
		});
	}

	/** The last board decision this server process made. */
	static async boardLast(): Promise<unknown> {
		return RuntimeService.postOp('board', { action: 'last' });
	}

	/** A Round Table review of a mission's declared DoD. */
	static async boardRun(input: MissionBoardInput): Promise<unknown> {
		return RuntimeService.postOp('board', {
			action: 'run',
			dod_task_id: input.taskId,
			max_members: input.maxMembers ?? 3,
			prompt: input.prompt
		});
	}

	/** argus_consult: synchronous consult; members answer with tool access. */
	static async consult(input: ArgusConsultInput): Promise<unknown> {
		return MissionsService.nativeTool('argus_consult', {
			question: input.question,
			...(input.context ? { context: input.context } : {}),
			...(input.models ? { models: input.models } : {}),
			...(input.mode ? { mode: input.mode } : {})
		});
	}

	/** Whether the gate lets the task complete, and why not. */
	static async dodCheck(taskId: string): Promise<unknown> {
		return RuntimeService.postOp('definition-of-done', { action: 'check', task_id: taskId });
	}

	/** Declares the criteria of a mission's DoD (task id = mission id). */
	static async dodDeclare(taskId: string, criteria: string[]): Promise<unknown> {
		return RuntimeService.postOp('definition-of-done', {
			action: 'declare',
			criteria: criteria.map((text, index) => ({
				id: `criterion-${index + 1}`,
				required: true,
				text
			})),
			task_id: taskId
		});
	}

	/** Every declared DoD task. */
	static async dodStatus(): Promise<unknown> {
		return RuntimeService.op('definition-of-done');
	}

	/**
	 * An owner override, through the reviewer-authenticated verify action.
	 * The server keeps per-criterion verdicts board-owned; this records the
	 * evidence for the criterion and the resulting overall verdict.
	 */
	static async dodVerify(input: MissionDoDVerifyInput): Promise<unknown> {
		return RuntimeService.postOp('definition-of-done', {
			action: 'verify',
			evidence: [
				{
					criterion_id: input.criterionId,
					detail: input.reason,
					digest: `${input.criterionId}:${input.verdict}`,
					kind: 'review'
				}
			],
			reason: `Owner override (${input.verdict}): ${input.reason}`,
			task_id: input.taskId,
			verdict: input.verdict === 'failed' ? 'incomplete' : 'complete'
		});
	}

	/** One mission's detail, with its children and tree usage. */
	static async mission(missionId: string): Promise<unknown> {
		return RuntimeService.postOp('argus', { mission_id: missionId, op: 'status' });
	}

	/** argus_mission_start: async mission start by the native tool name. */
	static async missionStart(input: ArgusMissionStartInput): Promise<unknown> {
		return MissionsService.nativeTool('argus_mission_start', {
			goal: input.goal,
			models: input.models,
			...(input.criteria && input.criteria.length > 0 ? { criteria: input.criteria } : {}),
			...(input.parentId ? { parent_id: input.parentId } : {}),
			...(input.system_prompt ? { system_prompt: input.system_prompt } : {}),
			...(input.workspace ? { workspace: input.workspace } : {}),
			...(input.tools ? { tools: input.tools } : {}),
			...(input.request_options ? { request_options: input.request_options } : {})
		});
	}

	/**
	 * A frozen-contract native tool, dispatched through the `argus` op's
	 * native_tool entry — the only HTTP route to execute_argus_native_tool
	 * (the same envelope the server's own router delegation uses). The UI
	 * acts as the user, so the actor is `user`.
	 */
	static async nativeTool(name: string, args: Record<string, unknown> = {}): Promise<unknown> {
		return RuntimeService.postOp('argus', { actor: 'user', args, op: 'native_tool', tool: name });
	}

	static async pause(missionId: string): Promise<unknown> {
		return RuntimeService.postOp('argus', { mission_id: missionId, op: 'pause', role: 'manager' });
	}

	/** argus_review: synchronous review of a subject with optional criteria. */
	static async review(input: ArgusReviewInput): Promise<unknown> {
		return MissionsService.nativeTool('argus_review', {
			subject: input.subject,
			...(input.criteria && input.criteria.length > 0 ? { criteria: input.criteria } : {}),
			...(input.models ? { models: input.models } : {})
		});
	}

	// ---------------------------------------------------------------------
	// Frozen-contract native tools (via the argus op's native_tool entry)
	// ---------------------------------------------------------------------

	/** Schedule or resume the native mission worker. */
	static async run(missionId: string): Promise<unknown> {
		return RuntimeService.postOp('argus', {
			mission_id: missionId,
			op: 'run',
			role: 'manager'
		});
	}

	/**
	 * Creates a mission through the trusted manager role.
	 * @deprecated Canonical path is `missionStart` (native argus_mission_start,
	 * same core, full field parity). Kept as a compatibility alias only.
	 */
	static async start(input: MissionStartInput): Promise<unknown> {
		return RuntimeService.postOp('argus', {
			...(input.system_prompt ? { system_prompt: input.system_prompt } : {}),
			...(input.workspace ? { workspace: input.workspace } : {}),
			...(input.tools ? { tools: input.tools } : {}),
			...(input.request_options ? { request_options: input.request_options } : {}),
			criteria: input.criteria,
			goal: input.goal,
			models: input.models,
			op: 'start',
			role: 'manager'
		});
	}

	/** The argus status list (missions, active ids, counts). */
	static async status(): Promise<unknown> {
		return RuntimeService.op('argus');
	}

	/**
	 * Asks the active resident model to classify a conversation tail into mission
	 * suggestions (isolated delegated turn; never the retired cpu_helper seat).
	 * Suggestions are drafts only; nothing starts.
	 */
	static async suggest(prompt: string, options?: { maxRoles?: number }): Promise<unknown> {
		return RuntimeService.postOp('roundtable', {
			...(options?.maxRoles !== undefined ? { max_roles: options.maxRoles } : {}),
			models: ['resident'],
			prompt,
			roles: ['classifier']
		});
	}

	/** task_cancel: stop one background task. */
	static async taskCancel(taskId: string, reason: string): Promise<unknown> {
		return MissionsService.nativeTool('task_cancel', { reason, task_id: taskId });
	}

	/** task_create: a native-tool-worker background task. */
	static async taskCreate(input: MissionTaskCreateInput): Promise<unknown> {
		return MissionsService.nativeTool('task_create', {
			title: input.title,
			...(input.command ? { command: input.command } : {}),
			...(input.missionId ? { mission_id: input.missionId } : {}),
			...(input.onDone ? { on_done: input.onDone } : {})
		});
	}

	/** task_list: background tasks, optionally for one mission. */
	static async taskList(missionId?: string): Promise<unknown> {
		return MissionsService.nativeTool('task_list', missionId ? { mission_id: missionId } : {});
	}

	/** task_result: one task's status, log tail, artifacts and owner. */
	static async taskResult(taskId: string): Promise<unknown> {
		return MissionsService.nativeTool('task_result', { task_id: taskId });
	}

	/** task_send: assign/message a panel agent (adoption journaled server-side). */
	static async taskSend(input: MissionTaskSendInput): Promise<unknown> {
		return MissionsService.nativeTool('task_send', {
			message: input.message,
			task_id: input.taskId,
			...(input.targetModel ? { target_model: input.targetModel } : {})
		});
	}

	/** argus_mission_transcript: exact prompts/tool calls/responses and tokens. */
	static async transcript(missionId: string, model?: string): Promise<unknown> {
		return MissionsService.nativeTool('argus_mission_transcript', {
			mission_id: missionId,
			...(model ? { model } : {})
		});
	}
}

/**
 * MissionsService - Argus missions, the Round Table board and the DoD gate.
 *
 * Every call is an op of the one runtime dispatcher (/v1/runtime):
 *   argus                - mission lifecycle (status, start, run, abort)
 *   board                - the Round Table review (run, last)
 *   definition-of-done   - declare, verify, check, status
 *   roundtable           - the CPU helper's classification for "Find missions"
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

	/** Schedule or resume the native mission worker. */
	static async run(missionId: string): Promise<unknown> {
		return RuntimeService.postOp('argus', {
			mission_id: missionId,
			op: 'run',
			role: 'manager'
		});
	}

	static async pause(missionId: string): Promise<unknown> {
		return RuntimeService.postOp('argus', { op: 'pause', role: 'manager', mission_id: missionId });
	}

	/** Creates a mission through the trusted manager role. */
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
	 * The CPU helper's read of a conversation tail: one roundtable role over
	 * the `cpu_helper` model. The helper only suggests; nothing starts.
	 */
	static async suggest(prompt: string): Promise<unknown> {
		return RuntimeService.postOp('roundtable', {
			max_roles: 1,
			models: ['cpu_helper'],
			prompt,
			roles: ['classifier']
		});
	}
}

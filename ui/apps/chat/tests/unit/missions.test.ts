// The missions drawer's reading and driving logic: the mission tree from flat
// parent ids (duplicates, orphans, cycles), malformed server payloads, the DoD
// gate reason, helper suggestions, and the store's override and bounded-drive
// flows with the service stubbed.

import * as missionContext from '#lib/services/mission-context.ts';
import { MissionsService } from '#lib/services/missions.service.ts';
import { RuntimeService } from '#lib/services/runtime.service.ts';
import { missionsStore } from '#lib/stores/missions.svelte.ts';
import type { DoDTask, Mission } from '#lib/types/index.ts';
import {
	buildBoardReviewPrompt,
	buildMissionDiscoveryPrompt,
	buildMissionForest,
	continueBlockReason,
	draftCriteriaFromText,
	findDoDTask,
	firstJsonInText,
	flattenMissionForest,
	gateBlockReason,
	isMissionTaskTerminal,
	missionRounds,
	missionTaskStateLabel,
	readBoardReview,
	readConsultResult,
	readDoDTasks,
	readMissionDetail,
	readMissionStatus,
	readMissionSuggestions,
	readMissionTask,
	readMissionTasks,
	readRoundtableReview,
	taskResponsibleLabel
} from '#lib/utils/index.ts';
import {
	availableMissionSelection,
	missionPhaseLabel,
	moveMissionModel
} from '#lib/utils/mission-models.ts';
import { missionOutcomeText } from '#lib/utils/mission-outcome.ts';
import { readMissionRoundTable } from '#lib/utils/missions.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

function mission(overrides: Partial<Mission> & { id: string }): Mission {
	return {
		actor: '',
		budgets: { maxSteps: 12, maxTokens: 1000, maxWallMs: 1000 },
		createdMs: 0,
		depth: 0,
		finishedMs: 0,
		goal: '',
		parentId: '',
		promoted: false,
		returned: false,
		rootId: '',
		roundTable: null,
		startedMs: 0,
		state: 'running',
		steps: [],
		stopReason: '',
		tokensUsed: 0,
		...overrides
	};
}

describe('mission model activity', () => {
	it('shows terminal mission state ahead of stale workflow phases', () => {
		expect(missionPhaseLabel('blocked', 'aborted')).toBe('Stopped');
		expect(missionPhaseLabel('blocked', 'rejected')).toBe('Rejected');
		expect(missionPhaseLabel('plan', 'completed')).toBe('Done');
		expect(missionPhaseLabel('blocked', 'bounded')).toBe('Out of budget');
		expect(missionPhaseLabel('blocked', 'running')).toBe('Needs attention');
	});
	it('restores available models in saved order and moves only within bounds', () => {
		expect(availableMissionSelection(['b', 'missing', 'a', 'b'], ['a', 'b'])).toEqual(['b', 'a']);
		expect(availableMissionSelection([], ['a'])).toEqual([]);
		expect(availableMissionSelection(null, ['a'])).toEqual(['a']);
		expect(moveMissionModel(['b', 'a'], 1, -1)).toEqual(['a', 'b']);
		expect(moveMissionModel(['b', 'a'], 0, -1)).toEqual(['b', 'a']);
	});

	it('exports recorded outcomes without runtime configuration', () => {
		const table = readMissionRoundTable({
			error: 'Review failed',
			members: [{ model: 'a', response: 'Result', review: { verdicts: [] } }],
			models: ['a'],
			phase: 'blocked',
			resume_phase: 'rework',
			system_prompt: 'private persona'
		});
		const report = missionOutcomeText(
			mission({ goal: 'Inspect', id: 'm1', roundTable: table }),
			null
		);

		expect(table?.resumePhase).toBe('rework');
		expect(report).toContain('Result');
		expect(report).toContain('Review failed');
		expect(report).not.toContain('private persona');
	});
	it('exports each model’s work and review receipts with the acceptance gate', () => {
		const models = ['first', 'second', 'third', 'fourth'];
		const table = readMissionRoundTable({
			members: models.map((model) => ({
				model,
				reasoning: `${model} reasoning`,
				response: `${model} response`,
				review: { verdicts: [{ evidence: `${model} evidence`, id: 'c1' }] },
				review_reasoning: `${model} review reasoning`,
				review_tool_activity: [{ source_id: `${model} review receipt` }],
				status: 'complete',
				tool_activity: [
					{ call: { arguments: '{"api_key":"private-key"}' }, source_id: `${model} work receipt` }
				]
			})),
			models,
			phase: 'done',
			system_prompt: 'private persona'
		});
		const task: DoDTask = {
			criteria: [
				{
					id: 'c1',
					reason: 'Evidence checked',
					required: true,
					source: 'round_table',
					text: 'Inspect source',
					updatedMs: 0,
					verdict: 'verified',
					who: ''
				}
			],
			progress: {
				failed: 0,
				pending: 0,
				required: 1,
				satisfied: 1,
				unsatisfied: [],
				verified: 1,
				waived: 0
			},
			reason: '',
			taskId: 'm1',
			verdict: 'verified',
			verifier: ''
		};
		const report = missionOutcomeText(mission({ id: 'm1', roundTable: table }), task);

		for (const model of models) {
			for (const field of [
				'reasoning',
				'response',
				'work receipt',
				'evidence',
				'review reasoning',
				'review receipt'
			])
				expect(report).toContain(`${model} ${field}`);
		}
		expect(report).toContain('[verified] Inspect source');
		expect(report).toContain('Evidence checked');
		expect(report).not.toContain('private persona');
		expect(report).not.toContain('private-key');
	});
	it('maps chat sampling and reasoning options without overriding the selected model', () => {
		expect(
			missionContext.missionRequestOptions({
				custom: '{"seed":42}',
				enableThinking: true,
				model: 'chat-model',
				reasoningEffort: 'high',
				stream: true,
				systemMessage: 'persona',
				temperature: 0.3,
				thinkingBudgetTokens: 256
			})
		).toEqual({
			chat_template_kwargs: { enable_thinking: true },
			reasoning_effort: 'high',
			seed: 42,
			temperature: 0.3,
			thinking_budget_tokens: 256
		});
	});
	it('reads separate persisted model activity and review', () => {
		const table = readMissionRoundTable({
			member_index: 1,
			members: [
				{
					model: 'a',
					reasoning: 'thought',
					response: 'result',
					review: { evidence: ['receipt'] },
					tool_activity: [{ name: 'read' }]
				}
			],
			models: ['a', 'b'],
			paused: true,
			phase: 'review'
		});

		expect(table?.models).toEqual(['a', 'b']);
		expect(table?.members[0]).toMatchObject({
			model: 'a',
			reasoning: 'thought',
			response: 'result',
			review: { evidence: ['receipt'] },
			toolActivity: [{ name: 'read' }]
		});
		expect(table?.paused).toBe(true);
		expect(readMissionRoundTable(null)).toBeNull();
	});
});

describe('buildMissionForest', () => {
	it('nests children under their parent and keeps order stable', () => {
		const forest = buildMissionForest([
			mission({ createdMs: 1, id: 'root' }),
			mission({ createdMs: 3, id: 'child-b', parentId: 'root' }),
			mission({ createdMs: 2, id: 'child-a', parentId: 'root' }),
			mission({ createdMs: 4, id: 'grand', parentId: 'child-b' })
		]);

		expect(forest.map((node) => node.id)).toEqual(['root']);
		expect(forest[0].children.map((node) => node.id)).toEqual(['child-b', 'child-a']);
		expect(forest[0].children[0].children.map((node) => node.id)).toEqual(['grand']);
		// depth first: root, child-b, its child, then child-a
		expect(flattenMissionForest(forest).map((row) => row.depth)).toEqual([0, 1, 2, 1]);
	});

	it('keeps an orphan visible as a root', () => {
		const forest = buildMissionForest([
			mission({ id: 'orphan', parentId: 'missing' }),
			mission({ id: 'root' })
		]);

		expect(forest.map((node) => node.id).sort()).toEqual(['orphan', 'root']);
	});

	it('cuts a parent cycle instead of recursing forever', () => {
		const forest = buildMissionForest([
			mission({ id: 'a', parentId: 'b' }),
			mission({ id: 'b', parentId: 'a' })
		]);
		// one of the two becomes a root, the other its child
		const flat = flattenMissionForest(forest);

		expect(flat).toHaveLength(2);
		expect(new Set(flat.map((row) => row.mission.id))).toEqual(new Set(['a', 'b']));
	});

	it('treats a self-parent as a root', () => {
		expect(buildMissionForest([mission({ id: 'self', parentId: 'self' })])[0].id).toBe('self');
	});

	it('keeps the first of duplicate ids', () => {
		const forest = buildMissionForest([
			mission({ goal: 'first', id: 'dup' }),
			mission({ goal: 'second', id: 'dup' })
		]);

		expect(forest).toHaveLength(1);
		expect(forest[0].goal).toBe('first');
	});

	it('accepts an empty list', () => {
		expect(buildMissionForest([])).toEqual([]);
	});
});

describe('readMissionStatus', () => {
	it('reads missions and counts, skipping unreadable entries', () => {
		const status = readMissionStatus({
			active_missions: ['m1'],
			counts: { active_missions: 1, missions: 2, proposals: 4 },
			missions: [
				{ budgets: { max_steps: 8 }, id: 'm1', state: 'running' },
				42,
				'junk',
				{ goal: 'no id' },
				{ id: 'm2', state: 'weird-new-state' }
			],
			open: true
		});

		expect(status.missions.map((entry) => entry.id)).toEqual(['m1', 'm2']);
		expect(status.missions[0].budgets.maxSteps).toBe(8);
		expect(status.missions[1].state).toBe('unknown');
		expect(status.activeIds).toEqual(['m1']);
		expect(status.counts.missions).toBe(2);
		expect(status.open).toBe(true);
	});

	it('defaults everything from a malformed answer', () => {
		for (const payload of [null, undefined, 'nope', 7, [], { missions: 'nope' }]) {
			const status = readMissionStatus(payload);

			expect(status.missions).toEqual([]);
			expect(status.activeIds).toEqual([]);
			expect(status.lastError).toBe('');
		}
	});

	it('derives active ids when the server omits them', () => {
		const status = readMissionStatus({
			missions: [
				{ id: 'a', state: 'running' },
				{ id: 'b', state: 'completed' }
			]
		});

		expect(status.activeIds).toEqual(['a']);
	});
});

describe('readMissionDetail', () => {
	it('reads children and tree usage', () => {
		const detail = readMissionDetail({
			children: [{ id: 'child', state: 'planned' }, { nope: true }],
			id: 'root',
			receipts: 3,
			tree: { max_depth: 4 },
			tree_usage: { missions: 2, steps: 5, tokens: 90 }
		});

		expect(detail?.id).toBe('root');
		expect(detail?.children.map((child) => child.id)).toEqual(['child']);
		expect(detail?.treeUsage).toEqual({ missions: 2, steps: 5, tokens: 90 });
	});

	it('is null without an id', () => {
		expect(readMissionDetail({ goal: 'x' })).toBeNull();
	});
});

describe('definition of done reading', () => {
	const payload = {
		definition_of_done: {
			tasks: [
				{
					criteria: [
						{
							id: 'c1',
							required: true,
							source: 'round_table',
							text: 'builds',
							verdict: 'verified',
							who: 'verifier-1'
						},
						{ id: 'c2', required: true, text: 'tests', verdict: 'pending' },
						{
							id: 'c3',
							required: true,
							text: 'docs',
							verdict: 'failed',
							verdict_reason: 'missing'
						},
						{ id: 'c4', required: true, source: 'owner_override', text: 'lint', verdict: 'waived' },
						{ id: 'c5', required: false, text: 'nice', verdict: 'pending' }
					],
					task_id: 'mission-1',
					verdict: 'incomplete'
				},
				{ task_id: '' }
			]
		}
	};

	it('reads tasks and criteria with who judged them', () => {
		const tasks = readDoDTasks(payload);

		expect(tasks).toHaveLength(1);
		expect(tasks[0].criteria[0]).toMatchObject({
			source: 'round_table',
			verdict: 'verified',
			who: 'verifier-1'
		});
		expect(tasks[0].criteria[2].reason).toBe('missing');
	});

	it('computes progress when the server omits it', () => {
		const task = findDoDTask(payload, 'mission-1');

		expect(task?.progress.required).toBe(4);
		expect(task?.progress.satisfied).toBe(2);
		expect(task?.progress.unsatisfied).toEqual(['c2', 'c3']);
	});

	it('names the exact gate reason Continue shows', () => {
		expect(gateBlockReason(findDoDTask(payload, 'mission-1'))).toBe('2 of 4 criteria unverified');
		expect(gateBlockReason(null)).toBeNull();
	});

	it('reads nothing from junk', () => {
		expect(readDoDTasks('nope')).toEqual([]);
		expect(findDoDTask({ definition_of_done: { tasks: 'bad' } }, 'x')).toBeNull();
	});
});

describe('board review reading', () => {
	it('reads member takes, the synthesis and criterion verdicts', () => {
		const review = readBoardReview({
			criterion_verdicts: [
				{ criterion_id: 'c1', members: ['m1'], reason: 'ok', verdict: 'verified' }
			],
			dod_state: 'incomplete',
			dod_task_id: 'mission-1',
			mean_agreement: 0.5,
			ok: true,
			results: [
				{ answer: 'it builds', backend: 'board_model_host', name: 'm1', ok: true },
				{ error: 'load failed', name: 'm2', ok: false },
				{ nope: 1 }
			],
			selected_answer: 'synthesized',
			selected_member: 'm1'
		});

		expect(review?.members.map((member) => member.name)).toEqual(['m1', 'm2']);
		expect(review?.synthesis).toBe('synthesized');
		expect(review?.criterionVerdicts[0].criterionId).toBe('c1');
		expect(review?.dodTaskId).toBe('mission-1');
	});

	it('reads the multi-model roundtable shape', () => {
		const review = readRoundtableReview({
			models: [
				{ answers: [{ answer: 'a', role: 'planner' }], final_answer: 'final a', model: 'resident' },
				{}
			],
			ok: true,
			selected_answer: 'final a',
			winner: 'resident'
		});

		expect(review?.members.map((member) => member.name)).toEqual(['resident']);
		expect(review?.synthesis).toBe('final a');
	});

	it('is null for a non-object', () => {
		expect(readBoardReview('nope')).toBeNull();
		expect(readRoundtableReview(null)).toBeNull();
	});
});

describe('firstJsonInText / readMissionSuggestions', () => {
	it('finds a fenced object and ignores braces inside strings', () => {
		const text = 'Sure! ```json\n{"missions":[{"goal":"fix the } parser"}]}\n``` done';
		const parsed = firstJsonInText(text) as { missions: Array<{ goal: string }> };

		expect(parsed.missions[0].goal).toBe('fix the } parser');
	});

	it('reads candidates, skips junk, clips to the limit', () => {
		const suggestions = readMissionSuggestions(
			JSON.stringify({
				missions: [
					{ criteria: ['a', { text: 'b' }], goal: 'one', rationale: 'why' },
					{ criteria: ['x'] },
					{ goal: 'three' },
					{ goal: 'four' }
				]
			}),
			2
		);

		expect(suggestions.map((suggestion) => suggestion.goal)).toEqual(['one', 'three']);
		expect(suggestions[0].criteria).toEqual(['a', 'b']);
	});

	it('reads a bare array and nothing from prose without JSON', () => {
		expect(readMissionSuggestions('[{"goal":"bare"}]')[0].goal).toBe('bare');
		expect(readMissionSuggestions('no json here')).toEqual([]);
	});

	it('drafts criteria from bullets and sentences', () => {
		const criteria = draftCriteriaFromText('- the build passes\n- the tests pass');

		expect(criteria).toEqual(['the build passes', 'the tests pass']);
		expect(draftCriteriaFromText('')).toEqual([]);
	});
});

describe('prompt builders', () => {
	it('asks for compact JSON with a bounded number of missions', () => {
		const prompt = buildMissionDiscoveryPrompt('user: hello', 2);

		expect(prompt).toContain('at most\n2 missions');
		expect(prompt).toContain('{"missions"');
	});

	it('names the criteria ids the board must answer', () => {
		const prompt = buildBoardReviewPrompt(mission({ goal: 'build it', id: 'm1' }), [
			{
				id: 'c1',
				reason: '',
				required: true,
				source: '',
				text: 'builds',
				updatedMs: 0,
				verdict: 'pending',
				who: ''
			}
		]);

		expect(prompt).toContain('c1: builds');
		expect(prompt).toContain('PASS or FAIL');
	});
});

describe('round and gate limits', () => {
	it('counts rounds against the mission budget', () => {
		const rounds = missionRounds(
			mission({
				budgets: { maxSteps: 4, maxTokens: 1, maxWallMs: 1 },
				id: 'm1',
				steps: [
					{ action: '', actor: '', atMs: 0, error: '', index: 0, ok: true, tool: 'read_file' },
					{ action: '', actor: '', atMs: 0, error: '', index: 1, ok: true, tool: 'read_file' }
				]
			})
		);

		expect(rounds).toEqual({ bound: 4, remaining: 2, used: 2 });
	});

	it('blocks Continue on terminal, held, gate and budget, in that order', () => {
		const running = mission({ budgets: { maxSteps: 2, maxTokens: 1, maxWallMs: 1 }, id: 'm1' });
		const task = findDoDTask(
			{
				tasks: [
					{
						criteria: [
							{ id: 'a', required: true, verdict: 'verified' },
							{ id: 'b', required: true, verdict: 'pending' }
						],
						task_id: 'm1'
					}
				]
			},
			'm1'
		);

		expect(continueBlockReason(running, null)).toBeNull();
		expect(continueBlockReason(running, task)).toBe('1 of 2 criteria unverified');
		expect(continueBlockReason(running, null, { held: true })).toContain('paused');
		expect(continueBlockReason(mission({ id: 'done', state: 'completed' }), null)).toContain(
			'finished'
		);
		expect(
			continueBlockReason(
				mission({
					budgets: { maxSteps: 1, maxTokens: 1, maxWallMs: 1 },
					id: 'spent',
					steps: [
						running.steps[0] ?? {
							action: '',
							actor: '',
							atMs: 0,
							error: '',
							index: 0,
							ok: true,
							tool: ''
						}
					]
				}),
				null
			)
		).toContain('step budget is spent');
	});
});

describe('member prompt, preset and actor (frozen contract)', () => {
	it('reads the exact prompt, preset, actor and tokens per member', () => {
		const table = readMissionRoundTable({
			members: [
				{
					actor: 'hud',
					model: 'a',
					preset: 'balanced-16k',
					prompt: 'the exact prompt sent',
					response: 'done',
					tokens: 42
				}
			],
			models: ['a']
		});

		expect(table?.members[0]).toMatchObject({
			actor: 'hud',
			preset: 'balanced-16k',
			prompt: 'the exact prompt sent',
			tokens: 42
		});
	});

	it('defaults prompt/preset/actor from a member without them', () => {
		const table = readMissionRoundTable({ members: [{ model: 'a' }], models: ['a'] });

		expect(table?.members[0].prompt).toBe('');
		expect(table?.members[0].preset).toBe('');
		expect(table?.members[0].actor).toBe('');
	});

	it('reads a consult answer with every member prompt', () => {
		const result = readConsultResult({
			members: [
				{ model: 'a', prompt: 'p1', response: 'r1' },
				{ model: 'b', prompt: 'p2', response: 'r2' }
			],
			mission_id: 'm9',
			synthesis: 'agreed'
		});

		expect(result.missionId).toBe('m9');
		expect(result.synthesis).toBe('agreed');
		expect(result.members.map((member) => member.prompt)).toEqual(['p1', 'p2']);
		expect(readConsultResult('junk').members).toEqual([]);
	});
});

describe('background task readers', () => {
	it('reads every contract state and defaults unknown/missing fields', () => {
		for (const state of [
			'queued',
			'running',
			'blocked',
			'handoff_pending',
			'completed',
			'failed',
			'cancelled'
		]) {
			const task = readMissionTask({ id: 't1', state });

			expect(task?.state).toBe(state);
		}

		expect(readMissionTask({ id: 't1', state: 'weird' })?.state).toBe('unknown');
		expect(readMissionTask({ state: 'running' })).toBeNull();
		expect(readMissionTask('nope')).toBeNull();

		const bare = readMissionTask({ id: 't2' })!;

		expect(bare.owner).toBe('');
		expect(bare.logs).toBe('');
		expect(bare.artifacts).toEqual([]);
	});

	it('names the responsible owner for blocked and handoff states', () => {
		const blocked = readMissionTask({ id: 't1', owner: 'model-a', state: 'blocked' })!;
		const handoff = readMissionTask({ id: 't2', owner: 'model-a', state: 'handoff_pending' })!;
		const orphan = readMissionTask({ id: 't3', state: 'handoff_pending' })!;

		expect(taskResponsibleLabel(blocked)).toContain('model-a');
		expect(taskResponsibleLabel(blocked)).toContain('responsible');
		expect(taskResponsibleLabel(handoff)).toContain('model-a');
		expect(taskResponsibleLabel(orphan)).toContain('No owner yet');
		expect(missionTaskStateLabel('handoff_pending')).toBe('Waiting for a new owner');
		expect(isMissionTaskTerminal('completed')).toBe(true);
		expect(isMissionTaskTerminal('running')).toBe(false);
	});

	it('reads task_list shapes (bare, tasks key, nested result) tolerantly', () => {
		expect(readMissionTasks([{ state: 'running', task_id: 'a' }]).map((t) => t.id)).toEqual(['a']);
		expect(
			readMissionTasks({ tasks: [{ task_id: 'b' }, { task_id: 'b' }, 'junk'] }).map((t) => t.id)
		).toEqual(['b']);
		expect(readMissionTasks({ result: { tasks: [{ id: 'c' }] } }).map((t) => t.id)).toEqual(['c']);
		expect(readMissionTasks({ logs: ['one', 'two'], task_id: 'd' })[0].logs).toBe('one\ntwo');
		expect(readMissionTasks(null)).toEqual([]);
	});
});

describe('missionsStore', () => {
	beforeEach(() => {
		missionsStore.reset();
	});

	afterEach(() => {
		vi.restoreAllMocks();
		missionsStore.reset();
	});

	it('starts selected models with the current chat context and no invented criteria', async () => {
		missionsStore.availableModels = ['a', 'b'];
		missionsStore.beginDraft({ goal: 'Inspect the project' });
		missionsStore.toggleDraftModel('b');
		missionsStore.toggleDraftModel('a');
		missionsStore.toggleDraftModel('b');
		vi.spyOn(missionContext, 'currentMissionContext').mockResolvedValue({
			request_options: { temperature: 0.4 },
			system_prompt: 'Current persona',
			tools: [{ type: 'function' }],
			workspace: 'D:/work'
		});
		const start = vi
			.spyOn(MissionsService, 'missionStart')
			.mockResolvedValue({ mission_id: 'm1', ok: true });
		const run = vi.spyOn(MissionsService, 'run');

		vi.spyOn(MissionsService, 'status').mockResolvedValue({ missions: [] });
		vi.spyOn(MissionsService, 'mission').mockResolvedValue({ id: 'm1', state: 'running' });
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });
		expect(await missionsStore.startDraft()).toBe('m1');
		expect(start).toHaveBeenCalledWith({
			criteria: [],
			goal: 'Inspect the project',
			models: ['a'],
			request_options: { temperature: 0.4 },
			system_prompt: 'Current persona',
			tools: [{ type: 'function' }],
			workspace: 'D:/work'
		});
		expect(run).not.toHaveBeenCalled();
	});

	it('can schedule work while criteria remain pending', async () => {
		missionsStore.status = readMissionStatus({ missions: [{ id: 'm1', state: 'planned' }] });
		missionsStore.dodTasks = {
			m1: findDoDTask(
				{
					tasks: [
						{
							criteria: [{ id: 'c1', required: true, verdict: 'pending' }],
							task_id: 'm1'
						}
					]
				},
				'm1'
			)!
		};
		const run = vi.spyOn(MissionsService, 'run').mockResolvedValue({ ok: true });

		vi.spyOn(MissionsService, 'status').mockResolvedValue({ missions: [] });
		vi.spyOn(MissionsService, 'mission').mockResolvedValue({ id: 'm1', state: 'running' });
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });
		await missionsStore.continueMission('m1');
		expect(run).toHaveBeenCalledOnce();
	});

	it('starts with pending acceptance criteria without waiting for verification', async () => {
		missionsStore.availableModels = ['a'];
		missionsStore.beginDraft({
			criteria: ['Report the file count'],
			goal: 'Inspect',
			models: ['a']
		});
		missionsStore.dodTasks = {
			m1: findDoDTask(
				{
					tasks: [
						{
							criteria: [
								{ id: 'c1', required: true, text: 'Report the file count', verdict: 'pending' }
							],
							task_id: 'm1'
						}
					]
				},
				'm1'
			)!
		};
		vi.spyOn(missionContext, 'currentMissionContext').mockResolvedValue({});
		const start = vi
			.spyOn(MissionsService, 'missionStart')
			.mockResolvedValue({ mission_id: 'm1', ok: true });

		vi.spyOn(MissionsService, 'status').mockResolvedValue({ missions: [] });
		vi.spyOn(MissionsService, 'mission').mockResolvedValue({ id: 'm1', state: 'planned' });
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });
		expect(await missionsStore.startDraft()).toBe('m1');
		expect(start).toHaveBeenCalledWith({
			criteria: ['Report the file count'],
			goal: 'Inspect',
			models: ['a']
		});
	});

	it('records an override when the server accepts it', async () => {
		vi.spyOn(MissionsService, 'dodVerify').mockResolvedValue({ ok: true });
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({
			definition_of_done: {
				tasks: [{ criteria: [{ id: 'c1', verdict: 'verified' }], task_id: 'm1' }]
			}
		});

		missionsStore.openOverride('m1', {
			id: 'c1',
			reason: '',
			required: true,
			source: '',
			text: 'builds',
			updatedMs: 0,
			verdict: 'pending',
			who: ''
		});

		await expect(missionsStore.confirmOverride('verified', 'checked by hand')).resolves.toBe(true);
		expect(missionsStore.overrideTarget).toBeNull();
		expect(missionsStore.dodFor('m1')?.criteria[0].verdict).toBe('verified');
	});

	it('keeps the dialog open and shows the refusal', async () => {
		vi.spyOn(MissionsService, 'dodVerify').mockResolvedValue({
			error: 'review requires an authenticated reviewer principal',
			ok: false
		});

		missionsStore.openOverride('m1', {
			id: 'c1',
			reason: '',
			required: true,
			source: '',
			text: 'builds',
			updatedMs: 0,
			verdict: 'pending',
			who: ''
		});

		await expect(missionsStore.confirmOverride('verified', 'checked by hand')).resolves.toBe(false);
		expect(missionsStore.overrideTarget).not.toBeNull();
		expect(missionsStore.error).toContain('refused');
	});

	it('needs a reason and never throws on a failed op', async () => {
		vi.spyOn(MissionsService, 'dodVerify').mockRejectedValue(new Error('boom'));

		missionsStore.openOverride('m1', {
			id: 'c1',
			reason: '',
			required: true,
			source: '',
			text: 'builds',
			updatedMs: 0,
			verdict: 'pending',
			who: ''
		});

		await expect(missionsStore.confirmOverride('verified', '  ')).resolves.toBe(false);
		expect(missionsStore.error).toContain('reason');

		await expect(missionsStore.confirmOverride('verified', 'because')).resolves.toBe(false);
		expect(missionsStore.error).toBe('boom');
	});

	it('schedules the native worker once', async () => {
		const run = vi.spyOn(MissionsService, 'run').mockResolvedValue({ ok: true, steps: [] });

		vi.spyOn(MissionsService, 'mission').mockResolvedValue({
			budgets: { max_steps: 50 },
			id: 'm1',
			state: 'running',
			steps: []
		});
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });
		vi.spyOn(MissionsService, 'status').mockResolvedValue({ missions: [] });

		missionsStore.status = readMissionStatus({ missions: [{ id: 'm1', state: 'running' }] });

		await missionsStore.continueMission('m1');

		expect(run).toHaveBeenCalledTimes(1);
		expect(missionsStore.driving['m1']).toBe(false);
	});

	it('stops the drive when the mission turns terminal', async () => {
		const run = vi.spyOn(MissionsService, 'run').mockResolvedValue({ ok: true });

		vi.spyOn(MissionsService, 'mission').mockResolvedValue({ id: 'm1', state: 'completed' });
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });
		vi.spyOn(MissionsService, 'status').mockResolvedValue({ missions: [] });

		missionsStore.status = readMissionStatus({ missions: [{ id: 'm1', state: 'running' }] });

		await missionsStore.continueMission('m1');

		expect(run).toHaveBeenCalledTimes(1);
	});

	it('reads a malformed status without emptying the previous list', async () => {
		vi.spyOn(MissionsService, 'status').mockResolvedValue('not an object');
		vi.spyOn(MissionsService, 'dodStatus').mockRejectedValue(new Error('no dod'));

		await missionsStore.refresh();

		expect(missionsStore.status.missions).toEqual([]);
		expect(missionsStore.error).toBe('no dod');
	});

	it('seeds a Round Table draft from a message with the full text and no criteria', () => {
		const long = `Review this. ${'x '.repeat(3000)}`;

		missionsStore.availableModels = ['a'];

		missionsStore.seedRoundTableFromMessage(long, 'user');

		expect(missionsStore.draft?.mode).toBe('round_table');
		expect(missionsStore.draft?.contextSource).toBe('message');
		expect(missionsStore.draft?.contextText).toBe(long);
		expect(missionsStore.draft?.criteria).toEqual([]);
	});

	it('seeds a Round Table draft from a tool result and from the conversation tail', () => {
		missionsStore.availableModels = ['a'];

		missionsStore.seedRoundTableFromTool('read_file', 'tool output text');
		expect(missionsStore.draft?.mode).toBe('round_table');
		expect(missionsStore.draft?.contextSource).toBe('tool_result');
		expect(missionsStore.draft?.subjectKind).toBe('tool_result');
		expect(missionsStore.draft?.contextText).toBe('tool output text');

		missionsStore.seedRoundTableFromConversation('user: hello there\nassistant: hi');
		expect(missionsStore.draft?.contextSource).toBe('conversation');
	});

	it('starts a Round Table draft via argus_consult when no criteria are given', async () => {
		missionsStore.availableModels = ['a', 'b'];
		missionsStore.seedRoundTableFromMessage('Question text here', 'user');

		if (missionsStore.draft) missionsStore.draft = { ...missionsStore.draft, models: ['a', 'b'] };

		const consult = vi.spyOn(MissionsService, 'consult').mockResolvedValue({
			members: [{ model: 'a', prompt: 'p1', response: 'r1' }],
			mission_id: 'm-rt',
			synthesis: 'the answer'
		});

		vi.spyOn(MissionsService, 'status').mockResolvedValue({ missions: [] });
		vi.spyOn(MissionsService, 'mission').mockResolvedValue({ id: 'm-rt', state: 'running' });
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });
		vi.spyOn(MissionsService, 'taskList').mockResolvedValue({ tasks: [] });

		await expect(missionsStore.startDraft()).resolves.toBe('m-rt');

		expect(consult).toHaveBeenCalledWith({
			context: { source: 'message', text: 'Question text here' },
			mode: 'answer',
			models: ['a', 'b'],
			question: missionsStore.draft?.goal ?? expect.any(String)
		});
		expect(missionsStore.board?.synthesis).toBe('the answer');
		expect(missionsStore.board?.members[0].prompt).toBe('p1');
		expect(missionsStore.draft).toBeNull();
	});

	it('starts a Round Table draft via argus_review when criteria are given', async () => {
		missionsStore.availableModels = ['a'];
		missionsStore.seedRoundTableFromTool('search', 'found things');

		if (missionsStore.draft)
			missionsStore.draft = { ...missionsStore.draft, criteria: ['the output is correct'] };

		const review = vi.spyOn(MissionsService, 'review').mockResolvedValue({
			dod_task_id: 'm-rev',
			ok: true,
			results: [{ answer: 'checked', name: 'a', ok: true }],
			selected_answer: 'verified'
		});
		const consult = vi.spyOn(MissionsService, 'consult');

		vi.spyOn(MissionsService, 'status').mockResolvedValue({ missions: [] });
		vi.spyOn(MissionsService, 'mission').mockResolvedValue({ id: 'm-rev', state: 'running' });
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });
		vi.spyOn(MissionsService, 'taskList').mockResolvedValue({ tasks: [] });

		await missionsStore.startDraft();

		expect(review).toHaveBeenCalledWith({
			criteria: ['the output is correct'],
			models: ['a'],
			subject: { kind: 'tool_result', text: 'found things' }
		});
		expect(consult).not.toHaveBeenCalled();
		expect(missionsStore.board?.synthesis).toBe('verified');
	});

	it('polls tasks: loadTasks adopts server state incl. handoff_pending, sendTask reassigns', async () => {
		vi.spyOn(MissionsService, 'taskList')
			.mockResolvedValueOnce({
				tasks: [
					{ id: 't1', mission_id: 'm1', owner: 'model-a', state: 'handoff_pending', title: 'Work' }
				]
			})
			.mockResolvedValueOnce({
				tasks: [{ id: 't1', mission_id: 'm1', owner: 'model-b', state: 'running', title: 'Work' }]
			});
		const send = vi.spyOn(MissionsService, 'taskSend').mockResolvedValue({ ok: true });

		await missionsStore.loadTasks('m1');
		let task = missionsStore.tasksFor('m1')[0];

		expect(task.state).toBe('handoff_pending');
		expect(taskResponsibleLabel(task)).toContain('model-a');

		await missionsStore.sendTask('t1', 'please adopt this', 'model-b');

		expect(send).toHaveBeenCalledWith({
			message: 'please adopt this',
			targetModel: 'model-b',
			taskId: 't1'
		});
		task = missionsStore.tasksFor('m1')[0];
		expect(task.state).toBe('running');
		expect(task.owner).toBe('model-b');
	});

	it('stopTask cancels via task_cancel and refreshes', async () => {
		vi.spyOn(MissionsService, 'taskList').mockResolvedValue({
			tasks: [{ id: 't1', state: 'cancelled' }]
		});
		const cancel = vi.spyOn(MissionsService, 'taskCancel').mockResolvedValue({ ok: true });

		missionsStore.missionTasks = { m1: [readMissionTask({ id: 't1', state: 'running' })!] };
		missionsStore.selectedId = 'm1';

		await missionsStore.stopTask('t1');

		expect(cancel).toHaveBeenCalledWith('t1', 'stopped from the missions drawer');
		expect(missionsStore.tasksFor('m1')[0].state).toBe('cancelled');
	});

	it('opens the Expand tab and applies the HUD deep link', async () => {
		vi.spyOn(MissionsService, 'mission').mockResolvedValue({ id: 'm1', state: 'running' });
		vi.spyOn(MissionsService, 'taskList').mockResolvedValue({ tasks: [] });
		vi.spyOn(MissionsService, 'transcript').mockResolvedValue({ members: [] });

		missionsStore.openMemberExpand('m1', 'model-a');

		expect(missionsStore.expandedMember).toEqual({ missionId: 'm1', model: 'model-a' });
		expect(missionsStore.drawerView).toBe('expand');
		expect(missionsStore.drawerOpen).toBe(true);

		missionsStore.applyDeepLink('?argus_mission=m2&argus_member=model-b');

		expect(missionsStore.expandedMember).toEqual({ missionId: 'm2', model: 'model-b' });
		expect(missionsStore.selectedId).toBe('m2');
	});
});

// ---------------------------------------------------------------------------
// Server contract (verified against server-runtime-hub.cpp): native tools are
// NOT runtime ops. The only runtime route is `argus`
// (POST /v1/runtime/argus, handler op `native_tool` with {tool, args, actor}).
// A bare op name like `argus_consult` is rejected "unknown runtime op".
// ---------------------------------------------------------------------------

describe('native tool dispatch envelope', () => {
	it('dispatches argus_consult via the argus native_tool op', async () => {
		const post = vi.spyOn(RuntimeService, 'postOp').mockResolvedValue({ ok: true });

		await MissionsService.consult({ mode: 'answer', models: ['a'], question: 'q?' });

		expect(post).toHaveBeenCalledWith('argus', {
			actor: 'user',
			args: { mode: 'answer', models: ['a'], question: 'q?' },
			op: 'native_tool',
			tool: 'argus_consult'
		});
	});

	it('dispatches task_list and argus_mission_start via the argus native_tool op', async () => {
		const post = vi.spyOn(RuntimeService, 'postOp').mockResolvedValue({ ok: true });

		await MissionsService.taskList('m1');
		await MissionsService.missionStart({ criteria: ['c1'], goal: 'g', models: ['a'] });

		expect(post).toHaveBeenCalledWith('argus', {
			actor: 'user',
			args: { mission_id: 'm1' },
			op: 'native_tool',
			tool: 'task_list'
		});
		expect(post).toHaveBeenCalledWith('argus', {
			actor: 'user',
			args: { criteria: ['c1'], goal: 'g', models: ['a'] },
			op: 'native_tool',
			tool: 'argus_mission_start'
		});
	});

	it('reads the server task_store.to_json shape incl. paused state and log_tail', () => {
		// server-argus-native.cpp to_json: paused is a real emitted state.
		const task = readMissionTask({
			created_ms: 11,
			error: '',
			id: 't1',
			log_tail: 'tail',
			mission_id: 'm1',
			on_done: '',
			owner: 'model-a',
			state: 'paused',
			task_id: 't1',
			title: 'Work',
			updated_ms: 22
		});

		expect(task?.state).toBe('paused');
		expect(task?.owner).toBe('model-a');
		expect(task?.logs).toBe('tail');
		expect(task && missionTaskStateLabel(task.state)).toBe('Paused');
		expect(task && isMissionTaskTerminal(task.state)).toBe(false);
	});
});

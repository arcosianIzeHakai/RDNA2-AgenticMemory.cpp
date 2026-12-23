// The missions drawer's reading and driving logic: the mission tree from flat
// parent ids (duplicates, orphans, cycles), malformed server payloads, the DoD
// gate reason, helper suggestions, and the store's override and bounded-drive
// flows with the service stubbed.

import { MissionsService } from '#lib/services/missions.service.ts';
import { MISSION_DRIVE_MAX_ROUNDS, missionsStore } from '#lib/stores/missions.svelte.ts';
import type { Mission } from '#lib/types/index.ts';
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
	missionRounds,
	readBoardReview,
	readDoDTasks,
	readMissionDetail,
	readMissionStatus,
	readMissionSuggestions,
	readRoundtableReview
} from '#lib/utils/index.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

function mission(overrides: Partial<Mission> & { id: string }): Mission {
	return {
		budgets: { maxSteps: 12, maxTokens: 1000, maxWallMs: 1000 },
		createdMs: 0,
		depth: 0,
		finishedMs: 0,
		goal: '',
		parentId: '',
		promoted: false,
		returned: false,
		rootId: '',
		startedMs: 0,
		state: 'running',
		steps: [],
		stopReason: '',
		tokensUsed: 0,
		...overrides
	};
}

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

describe('missionsStore', () => {
	beforeEach(() => {
		missionsStore.reset();
	});

	afterEach(() => {
		vi.restoreAllMocks();
		missionsStore.reset();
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

	it('drives at most the bounded number of rounds', async () => {
		const run = vi.spyOn(MissionsService, 'run').mockResolvedValue({ ok: true, steps: [] });

		vi.spyOn(MissionsService, 'mission').mockResolvedValue({
			budgets: { max_steps: 50 },
			id: 'm1',
			state: 'running',
			steps: []
		});
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });

		missionsStore.status = readMissionStatus({ missions: [{ id: 'm1', state: 'running' }] });

		await missionsStore.continueMission('m1');

		expect(run).toHaveBeenCalledTimes(MISSION_DRIVE_MAX_ROUNDS);
		expect(missionsStore.driving['m1']).toBe(false);
	});

	it('stops the drive when the mission turns terminal', async () => {
		const run = vi.spyOn(MissionsService, 'run').mockResolvedValue({ ok: true });

		vi.spyOn(MissionsService, 'mission').mockResolvedValue({ id: 'm1', state: 'completed' });
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });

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
});

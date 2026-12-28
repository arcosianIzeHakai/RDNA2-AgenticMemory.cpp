import MissionCard from '#lib/components/app/chat/ChatMissions/MissionCard.svelte';
import MissionDraftDialog from '#lib/components/app/chat/ChatMissions/MissionDraftDialog.svelte';
import MissionMemberExpand from '#lib/components/app/chat/ChatMissions/MissionMemberExpand.svelte';
import MissionMembers from '#lib/components/app/chat/ChatMissions/MissionMembers.svelte';
import { MissionsService } from '#lib/services/missions.service.ts';
import { missionsStore } from '#lib/stores/missions.svelte.ts';
import { readMission, readMissionRoundTable, readMissionStatus } from '#lib/utils/missions.ts';
import { tick } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

vi.mock('#lib/services/mission-context.ts', () => ({
	currentMissionContext: async () => ({
		request_options: { reasoning_effort: 'high', temperature: 0.4 },
		system_prompt: 'Current persona',
		tools: [{ function: { name: 'read_file' }, type: 'function' }],
		workspace: 'D:/fixture'
	})
}));

const models = [
	'Ornith-1.5-9B-uncensored.Q8_0.gguf',
	'ZoomGain-9B-Q8_0.gguf',
	'Moon-Beam-2-8B-A1B-RP-Q8_0.gguf',
	'Qwen3.8-9B-Q8_0.gguf'
];

function table(phase: string, paused = false) {
	return readMissionRoundTable({
		error: phase === 'blocked' ? 'Criterion failed' : '',
		live: {
			content: 'Live response',
			reasoning: 'Live reasoning',
			tool_activity: [{ name: 'read_file' }]
		},
		member_index: 2,
		members: models.map((model, index) => ({
			actor: 'user',
			model,
			preset: 'balanced-16k',
			prompt: `Exact prompt for ${model}`,
			reasoning: `Reasoning ${index}`,
			response: `Response ${index}`,
			review:
				index === 0
					? { verdicts: [{ evidence: 'Missing receipt', id: 'c1', verdict: 'fail' }] }
					: null,
			status: index < 2 ? 'completed' : 'pending',
			tokens: 10,
			tool_activity: [{ name: 'read_file' }]
		})),
		models,
		paused,
		phase,
		resume_phase: phase === 'blocked' ? 'rework' : '',
		review_index: 1
	})!;
}

function button(text: string, root: ParentNode = document): HTMLButtonElement {
	const found = Array.from(root.querySelectorAll('button')).find(
		(b) => b.textContent?.trim() === text
	);

	if (!found) throw new Error(`Button not found: ${text}`);

	return found;
}

describe('Argus mission client', () => {
	beforeEach(() => {
		missionsStore.reset();
		missionsStore.availableModels = [...models];
	});
	afterEach(() => {
		vi.restoreAllMocks();
		missionsStore.reset();
	});

	it('selects four models in order and starts with the current chat context', async () => {
		const start = vi
			.spyOn(MissionsService, 'missionStart')
			.mockResolvedValue({ mission_id: 'm1', ok: true });

		vi.spyOn(MissionsService, 'status').mockResolvedValue({ missions: [] });
		vi.spyOn(MissionsService, 'mission').mockResolvedValue({ id: 'm1', state: 'planned' });
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });
		const run = vi.spyOn(MissionsService, 'run');

		missionsStore.beginDraft({ goal: 'Inspect the project', models: [] });
		render(MissionDraftDialog);
		await tick();
		expect(button('Start mission').disabled).toBe(true);
		expect(document.querySelector('input[aria-label="Search models"]')).toBeNull();
		await userEvent.click(button('Add models'));
		for (const model of models) {
			const label = Array.from(document.querySelectorAll('label')).find((l) =>
				l.textContent?.includes(model)
			);

			if (!label) throw new Error('Model missing from picker');

			await userEvent.click(label.querySelector('input')!);
		}
		await tick();
		expect(button('Start mission').disabled).toBe(false);
		await userEvent.click(button('Start mission'));
		await expect.poll(() => start.mock.calls.length).toBe(1);
		expect(start).toHaveBeenCalledWith({
			criteria: [],
			goal: 'Inspect the project',
			models,
			request_options: { reasoning_effort: 'high', temperature: 0.4 },
			system_prompt: 'Current persona',
			tools: [{ function: { name: 'read_file' }, type: 'function' }],
			workspace: 'D:/fixture'
		});
		expect(run).not.toHaveBeenCalled();
	});

	it('renders planning and working panels with separate evidence and review', async () => {
		const { container, rerender } = render(MissionMembers, {
			expanded: true,
			table: table('plan')
		});

		await tick();
		expect(container.textContent).toContain('Planning acceptance criteria');
		await rerender({ expanded: true, table: table('execute') });
		await tick();
		for (const model of models) expect(container.textContent).toContain(model);
		expect(container.textContent).toContain('Live reasoning');
		expect(container.textContent).toContain('Live response');
		expect(container.textContent).toContain('Missing receipt');
		const panels = Array.from(container.querySelectorAll('summary')).map((s) =>
			s.textContent?.trim()
		);

		for (const panel of ['Prompt', 'Reasoning', 'Tool activity', 'Response', 'Evidence', 'Review'])
			expect(panels.filter((p) => p === panel)).toHaveLength(4);
		await rerender({ expanded: true, table: table('review') });
		await tick();
		expect(container.textContent).toContain('Reviewing');
		const memberPanels = container.querySelectorAll('section > div > details');

		expect(memberPanels[1].textContent).toContain('Live reasoning');
		expect(memberPanels[1].textContent).toContain('Live response');
	});

	it('shows failed review as blocked and requests rework, then pauses and resumes', async () => {
		const raw = {
			goal: 'Inspect',
			id: 'm1',
			round_table: {
				error: 'Criterion failed',
				members: [],
				models,
				paused: false,
				phase: 'blocked',
				resume_phase: 'rework'
			},
			state: 'running'
		};
		const mission = readMission(raw)!;

		let current = raw;

		missionsStore.status = readMissionStatus({ missions: [raw] });
		vi.spyOn(MissionsService, 'status').mockImplementation(async () => ({ missions: [current] }));
		vi.spyOn(MissionsService, 'mission').mockImplementation(async () => current);
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });
		const run = vi.spyOn(MissionsService, 'run').mockImplementation(async () => {
			current = { ...raw, round_table: { ...raw.round_table, error: '', phase: 'execute' } };

			return { ok: true };
		});
		const pause = vi.spyOn(MissionsService, 'pause').mockImplementation(async () => {
			current = { ...current, round_table: { ...current.round_table, paused: true } };

			return { ok: true };
		});
		const { container, rerender } = render(MissionCard, {
			mission: { ...mission, children: [] },
			selected: true
		});

		await tick();
		expect(container.textContent).toContain('Blocked');
		expect(container.textContent).toContain('Criterion failed');
		await userEvent.click(button('Rework', container));
		await expect.poll(() => run.mock.calls.length).toBe(1);
		await rerender({ mission: { ...readMission(current)!, children: [] }, selected: true });
		await tick();
		await userEvent.click(button('Pause', container));
		await expect.poll(() => pause.mock.calls.length).toBe(1);
		await expect.poll(() => Boolean(missionsStore.details.m1?.roundTable?.paused)).toBe(true);
		await userEvent.click(button('Resume', container));
		await expect.poll(() => run.mock.calls.length).toBe(2);
	});

	it('offers the Round Table mode in the draft and asks via argus_consult', async () => {
		const consult = vi.spyOn(MissionsService, 'consult').mockResolvedValue({
			members: [{ model: models[0], prompt: 'exact sent prompt', response: 'member answer' }],
			mission_id: 'm-rt',
			synthesis: 'round table answer'
		});

		vi.spyOn(MissionsService, 'status').mockResolvedValue({ missions: [] });
		vi.spyOn(MissionsService, 'mission').mockResolvedValue({ id: 'm-rt', state: 'running' });
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });
		vi.spyOn(MissionsService, 'taskList').mockResolvedValue({ tasks: [] });
		missionsStore.seedRoundTableFromMessage('Please review this result.', 'user');
		render(MissionDraftDialog);
		await tick();
		expect(document.body.textContent).toContain('Review / get help with the Round Table');
		expect(document.body.textContent).toContain('Make this a mission');
		expect(document.body.textContent).toContain('No definition of done required');
		await userEvent.click(button('Ask the Round Table'));
		await expect.poll(() => consult.mock.calls.length).toBe(1);
		expect(consult.mock.calls[0][0]).toMatchObject({
			context: { source: 'message', text: 'Please review this result.' },
			mode: 'answer'
		});
		expect(missionsStore.board?.synthesis).toBe('round table answer');
		expect(missionsStore.draft).toBeNull();
	});

	it('switches a mission draft to Round Table mode', async () => {
		missionsStore.beginDraft({ goal: 'Inspect the project', models: [models[0]] });
		render(MissionDraftDialog);
		await tick();
		const roundTableRadio = Array.from(document.querySelectorAll('input[type="radio"]')).find(
			(input) => input.closest('label')?.textContent?.includes('Round Table')
		);

		if (!roundTableRadio) throw new Error('Round Table radio missing');

		await userEvent.click(roundTableRadio as HTMLInputElement);
		await tick();
		expect(missionsStore.draft?.mode).toBe('round_table');
		expect(document.body.textContent).toContain('Ask the Round Table');
	});

	it('renders the Expand tab with the exact prompt and the member tasks', async () => {
		const member = table('execute').members[0];
		const tasks = [
			{
				actor: 'main_model' as const,
				artifacts: [],
				commandKind: 'powershell',
				commandScript: 'Get-Content build.log',
				createdMs: 0,
				cwd: '',
				error: '',
				id: 'task-1',
				logs: 'tail line one\n',
				missionId: 'm1',
				onDone: 'report',
				owner: member.model,
				state: 'blocked' as const,
				title: 'Tail the build log',
				updatedMs: 0
			},
			{
				actor: 'user' as const,
				artifacts: [],
				commandKind: '',
				commandScript: '',
				createdMs: 0,
				cwd: '',
				error: '',
				id: 'task-2',
				logs: '',
				missionId: 'm1',
				onDone: '',
				owner: '',
				state: 'handoff_pending' as const,
				title: 'Waiting task',
				updatedMs: 0
			}
		];
		const { container } = render(MissionMemberExpand, {
			member,
			missionId: 'm1',
			model: member.model,
			tasks
		});

		await tick();
		expect(container.textContent).toContain('Exact prompt for ' + member.model);
		expect(container.textContent).toContain('Tail the build log');
		expect(container.textContent).toContain('tail line one');
		expect(container.textContent).toContain('Waiting for a new owner');
		expect(container.textContent).toContain('No owner yet');
		const stopButton = Array.from(container.querySelectorAll('button')).find(
			(b) => b.getAttribute('aria-label') === 'Stop task task-1'
		);

		expect(stopButton).toBeTruthy();
		const sendInput = container.querySelector(
			'input[aria-label="Message for the agent owning task task-1"]'
		);

		expect(sendInput).toBeTruthy();
	});
});

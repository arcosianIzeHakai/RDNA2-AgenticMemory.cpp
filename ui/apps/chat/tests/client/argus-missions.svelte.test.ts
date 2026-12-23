import MissionCard from '#lib/components/app/chat/ChatMissions/MissionCard.svelte';
import MissionDraftDialog from '#lib/components/app/chat/ChatMissions/MissionDraftDialog.svelte';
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
		system_prompt: 'Current persona',
		workspace: 'D:/fixture',
		tools: [{ type: 'function', function: { name: 'read_file' } }],
		request_options: { temperature: 0.4, reasoning_effort: 'high' }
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
		models, phase, paused, resume_phase: phase === 'blocked' ? 'rework' : '',
		error: phase === 'blocked' ? 'Criterion failed' : '',
		member_index: 2, review_index: 1,
		live: { reasoning: 'Live reasoning', content: 'Live response', tool_activity: [{ name: 'read_file' }] },
		members: models.map((model, index) => ({
			model, status: index < 2 ? 'completed' : 'pending',
			reasoning: `Reasoning ${index}`, response: `Response ${index}`,
			tool_activity: [{ name: 'read_file' }],
			review: index === 0 ? { verdicts: [{ id: 'c1', verdict: 'fail', evidence: 'Missing receipt' }] } : null
		}))
	})!;
}

function button(text: string, root: ParentNode = document): HTMLButtonElement {
	const found = Array.from(root.querySelectorAll('button')).find((b) => b.textContent?.trim() === text);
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
		const start = vi.spyOn(MissionsService, 'start').mockResolvedValue({ ok: true, mission_id: 'm1' });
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
			const label = Array.from(document.querySelectorAll('label')).find((l) => l.textContent?.includes(model));
			if (!label) throw new Error('Model missing from picker');
			await userEvent.click(label.querySelector('input')!);
		}
		await tick();
		expect(button('Start mission').disabled).toBe(false);
		await userEvent.click(button('Start mission'));
		await expect.poll(() => start.mock.calls.length).toBe(1);
		expect(start).toHaveBeenCalledWith({
			goal: 'Inspect the project', models, criteria: [],
			system_prompt: 'Current persona', workspace: 'D:/fixture',
			tools: [{ type: 'function', function: { name: 'read_file' } }],
			request_options: { temperature: 0.4, reasoning_effort: 'high' }
		});
		expect(run).not.toHaveBeenCalled();
	});

	it('renders planning and working panels with separate evidence and review', async () => {
		const { container, rerender } = render(MissionMembers, { table: table('plan'), expanded: true });
		await tick();
		expect(container.textContent).toContain('Planning acceptance criteria');
		await rerender({ table: table('execute'), expanded: true });
		await tick();
		for (const model of models) expect(container.textContent).toContain(model);
		expect(container.textContent).toContain('Live reasoning');
		expect(container.textContent).toContain('Live response');
		expect(container.textContent).toContain('Missing receipt');
		const panels = Array.from(container.querySelectorAll('summary')).map((s) => s.textContent?.trim());
		for (const panel of ['Reasoning', 'Tool activity', 'Response', 'Evidence', 'Review'])
			expect(panels.filter((p) => p === panel)).toHaveLength(4);
		await rerender({ table: table('review'), expanded: true });
		await tick();
		expect(container.textContent).toContain('Reviewing');
		const memberPanels = container.querySelectorAll('section > div > details');
		expect(memberPanels[1].textContent).toContain('Live reasoning');
		expect(memberPanels[1].textContent).toContain('Live response');
	});

	it('shows failed review as blocked and requests rework, then pauses and resumes', async () => {
		const raw = { id: 'm1', goal: 'Inspect', state: 'running', round_table: {
			models, phase: 'blocked', resume_phase: 'rework', error: 'Criterion failed', members: [], paused: false
		} };
		const mission = readMission(raw)!;
		let current = raw;
		missionsStore.status = readMissionStatus({ missions: [raw] });
		vi.spyOn(MissionsService, 'status').mockImplementation(async () => ({ missions: [current] }));
		vi.spyOn(MissionsService, 'mission').mockImplementation(async () => current);
		vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });
		const run = vi.spyOn(MissionsService, 'run').mockImplementation(async () => {
			current = { ...raw, round_table: { ...raw.round_table, phase: 'execute', error: '' } };
			return { ok: true };
		});
		const pause = vi.spyOn(MissionsService, 'pause').mockImplementation(async () => {
			current = { ...current, round_table: { ...current.round_table, paused: true } };
			return { ok: true };
		});
		const { container, rerender } = render(MissionCard, { mission: { ...mission, children: [] }, selected: true });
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
});

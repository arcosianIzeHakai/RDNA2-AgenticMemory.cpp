// The missions bubble, drawer and board against real DOM: empty states, a
// malformed mission payload, the DoD-gated Continue button and the error
// boundary. The service is stubbed, so no server is needed.

import ChatMissionsHarness from './components/ChatMissionsHarness.svelte';
import MissionBoundaryHarness from './components/MissionBoundaryHarness.svelte';
import { MissionsService } from '#lib/services/missions.service.ts';
import { missionsStore } from '#lib/stores/missions.svelte.ts';
import { readBoardReview, readDoDTasks, readMissionStatus } from '#lib/utils/index.ts';
import { tick } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

function stubService(statusPayload: unknown, dodPayload: unknown): void {
	vi.spyOn(MissionsService, 'status').mockResolvedValue(statusPayload);
	vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue(dodPayload);
	vi.spyOn(MissionsService, 'mission').mockResolvedValue({});
	vi.spyOn(MissionsService, 'run').mockResolvedValue({ ok: true });
}

async function openDrawer(): Promise<void> {
	document.querySelector<HTMLButtonElement>('button[aria-label="Missions"]')?.click();
	await tick();
	await tick();
}

describe('missions bubble and drawer', () => {
	beforeEach(() => {
		missionsStore.reset();
	});

	afterEach(() => {
		vi.restoreAllMocks();
		missionsStore.reset();
	});

	it('opens the drawer from the bubble and shows its empty state', async () => {
		stubService({ missions: [] }, { tasks: [] });
		render(ChatMissionsHarness);
		await tick();

		await openDrawer();

		expect(document.querySelector('[data-testid="missions-drawer"]')).not.toBeNull();
		expect(document.body.textContent).toContain('No missions yet');
	});

	it('renders a malformed mission payload without crashing', async () => {
		stubService(
			{
				missions: [
					42,
					'junk',
					{ goal: 'no id' },
					{ budgets: 'bad', goal: 'Ship the thing', id: 'm-1', state: 'running', steps: 'nope' },
					{ goal: 'duplicate', id: 'm-1' }
				]
			},
			{ definition_of_done: { tasks: 'bad' } }
		);
		render(ChatMissionsHarness);
		await tick();

		await openDrawer();

		expect(document.body.textContent).toContain('m-1');
		expect(document.body.textContent).toContain('Ship the thing');
		expect(document.body.textContent).not.toContain('hit an error');
	});

	it('disables Continue with the exact DoD reason', async () => {
		// A planned mission shows Continue (a running one shows Working…);
		// the declared DoD gate is what blocks it here.
		stubService(
			{ missions: [{ id: 'm-1', state: 'planned' }] },
			{
				tasks: [
					{
						criteria: [
							{ id: 'c1', required: true, verdict: 'verified' },
							{ id: 'c2', required: true, verdict: 'pending' },
							{ id: 'c3', required: true, verdict: 'pending' },
							{ id: 'c4', required: true, verdict: 'pending' }
						],
						task_id: 'm-1'
					}
				]
			}
		);
		render(ChatMissionsHarness);
		await tick();

		await openDrawer();
		// select the mission to show its checklist and actions
		document.querySelector<HTMLButtonElement>('[data-mission-id="m-1"] button')?.click();
		await tick();
		await tick();

		const continueButton = [...document.querySelectorAll('button')].find((button) =>
			/Continue|Resume/.test(button.textContent ?? '')
		);

		expect(continueButton?.disabled).toBe(true);
		expect(document.body.textContent).toContain('3 of 4 criteria unverified');
	});

	it('shows the board review on its tab', async () => {
		stubService({ missions: [] }, { tasks: [] });
		missionsStore.board = readBoardReview({
			criterion_verdicts: [{ criterion_id: 'c1', reason: 'the build passed', verdict: 'verified' }],
			ok: true,
			results: [{ answer: 'I checked the build', name: 'member-a', ok: true }],
			selected_answer: 'The mission is complete.'
		});
		render(ChatMissionsHarness);
		await tick();

		await openDrawer();

		// The Round Table tab by label: the first aria-pressed=false button in
		// the drawer is the header's workspace expand toggle, not this tab.
		[...document.querySelectorAll<HTMLButtonElement>('button')]
			.find((button) => button.textContent?.includes('Round Table'))
			?.click();
		await tick();

		expect(document.body.textContent).toContain('The mission is complete.');
		expect(document.body.textContent).toContain('member-a');
		expect(document.body.textContent).toContain('c1');
	});

	it('fetches status and DoD exactly once per drawer open without looping', async () => {
		const statusSpy = vi.spyOn(MissionsService, 'status').mockResolvedValue({ missions: [] });
		const dodSpy = vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });

		render(ChatMissionsHarness);
		await tick();

		await openDrawer();
		// Let multiple microtask/macrotask turns settle so any reactive $effect loop fires.
		await new Promise((resolve) => setTimeout(resolve, 60));
		await tick();

		expect(statusSpy).toHaveBeenCalledTimes(1);
		expect(dodSpy).toHaveBeenCalledTimes(1);
		expect(missionsStore.error).toBe('');
	});

	it('clears a prior unreachable error when Refresh succeeds', async () => {
		const statusSpy = vi
			.spyOn(MissionsService, 'status')
			.mockRejectedValueOnce(new Error('Server is not running or unreachable'))
			.mockResolvedValue({ missions: [] });
		const dodSpy = vi.spyOn(MissionsService, 'dodStatus').mockResolvedValue({ tasks: [] });

		render(ChatMissionsHarness);
		await tick();

		await openDrawer();
		await new Promise((resolve) => setTimeout(resolve, 30));
		await tick();

		expect(document.body.textContent).toContain('Server is not running or unreachable');

		const refreshButton = [...document.querySelectorAll('button')].find(
			(button) => button.textContent?.trim() === 'Refresh'
		);

		refreshButton?.click();
		await new Promise((resolve) => setTimeout(resolve, 60));
		await tick();

		expect(document.body.textContent).not.toContain('Server is not running or unreachable');
		expect(statusSpy).toHaveBeenCalledTimes(2);
		expect(dodSpy).toHaveBeenCalledTimes(2);
	});
});

describe('missions error boundary', () => {
	it('shows the failure and recovers on Try again', async () => {
		const screen = render(MissionBoundaryHarness, { explode: true });

		await tick();

		expect(document.body.textContent).toContain('hit an error');

		await screen.rerender({ explode: false });
		await tick();

		document.querySelector<HTMLButtonElement>('button')?.click();
		await tick();

		expect(document.body.textContent).toContain('boundary content');
	});
});

describe('mission status reader used by the drawer', () => {
	it('keeps a mission with a bad budget defaulted', () => {
		const status = readMissionStatus({ missions: [{ budgets: 3, id: 'x' }] });

		expect(status.missions[0].budgets.maxSteps).toBe(0);
		expect(readDoDTasks({ tasks: [{ task_id: 'x' }] })[0].taskId).toBe('x');
	});
});

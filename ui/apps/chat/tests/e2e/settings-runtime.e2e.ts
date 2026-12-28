// The runtime settings against a live llama-server: the Logs panel's tail and
// filters, and the Runtime section's index-driven cards.
//
// Like glassbox.e2e.ts, it expects the vite dev server on 8181 (its /v1 proxy
// pointing at the runtime server) rather than the static dist. The proxy
// defaults to :9931, so point it at the runtime's port:
//   llama-server -m <model>.gguf --port 9934 --host 127.0.0.1 -ngl 0 -c 8192
//   VITE_PUBLIC_SERVER_ORIGIN=http://127.0.0.1:9934 npx vite --port 8181
//   npx playwright test tests/e2e/settings-runtime.e2e.ts
// Screenshots go to $UI_E2E_SHOT_DIR when it is set, else to the test output.
import { expect, type Page, test } from '@playwright/test';

const SHOT_DIR = process.env.UI_E2E_SHOT_DIR ?? '';

async function shot(page: Page, testInfo: { outputPath: (name: string) => string }, name: string) {
	await page.screenshot({
		fullPage: true,
		path: SHOT_DIR ? `${SHOT_DIR}/${name}.png` : testInfo.outputPath(`${name}.png`)
	});
}

function logList(page: Page) {
	return page.locator('div.h-72');
}

test.describe('settings runtime panels', () => {
	// Each wait below budgets 15-30s and the checkpoint seeding retries for up
	// to a minute while a CPU turn runs; the config's default 30s would cut the
	// tests off before their own assertions do.
	test.setTimeout(180_000);

	test('the Logs panel tails, filters, pauses and clears the server ring', async ({
		page
	}, testInfo) => {
		await page.goto('/#/settings', { waitUntil: 'domcontentloaded' });
		await page.getByRole('button', { exact: true, name: 'Logs' }).click();

		// debug is the level the runtime's own dispatch lines have, so the tail
		// always has something to read, even after an earlier clear
		await page.locator('[data-slot="toggle-group-item"]').filter({ hasText: 'debug' }).click();
		await expect(logList(page).locator('> div').first()).toBeVisible({ timeout: 30000 });

		// a feature filter restarts the tail: every row it keeps is that feature
		await page.locator('[data-slot="toggle-group-item"]').filter({ hasText: 'server' }).click();
		await expect(logList(page).locator('> div').first()).toContainText('server', {
			timeout: 15000
		});

		// the level is a minimum: with error and no errors in the ring, the tail is empty
		await page.locator('[data-slot="toggle-group-item"]').filter({ hasText: 'error' }).click();
		await expect(logList(page).getByText('No log entries yet')).toBeVisible({ timeout: 15000 });

		await page.locator('[data-slot="toggle-group-item"]').filter({ hasText: 'debug' }).click();
		await expect(logList(page).locator('> div').first()).toBeVisible({ timeout: 15000 });

		// pause stops the tail, resume starts it again
		await page.getByRole('button', { exact: true, name: 'Pause' }).click();
		await expect(page.getByRole('button', { exact: true, name: 'Resume' })).toBeVisible();
		await page.getByRole('button', { exact: true, name: 'Resume' }).click();
		await expect(page.getByRole('button', { exact: true, name: 'Pause' })).toBeVisible();

		await shot(page, testInfo, 'settings-logs');

		// clear empties the ring and the panel: the seq read before it never comes back
		const before = await logList(page)
			.locator('> div')
			.first()
			.locator('span')
			.first()
			.textContent();

		await page.getByRole('button', { exact: true, name: 'Clear' }).click();
		await expect
			.poll(async () =>
				logList(page)
					.locator('> div')
					.evaluateAll((rows) => rows.map((row) => row.querySelector('span')?.textContent ?? ''))
			)
			.not.toContain(before?.trim());
	});

	test('the Runtime section renders the server index and its checkpoint rows', async ({
		page,
		request
	}, testInfo) => {
		// The seeding turn alone may run for minutes on CPU before its finally
		// reads the answer; keep the test alive past that request's own timeout.
		test.setTimeout(300_000);

		// Seed a checkpoint the way the runtime makes them: a live turn owns the
		// slot, and an explicit KV checkpoint of that slot lands at a batch
		// boundary, so it is retried while the turn runs.
		const turn = request.post('/v1/chat/completions', {
			data: {
				max_tokens: 512,
				messages: [{ content: 'Write a long, detailed essay about tide tables.', role: 'user' }],
				temperature: 0.7
			},
			timeout: 180000
		});

		let seeded = false;
		let seededBody = '';

		const deadline = Date.now() + 60000;

		try {
			while (Date.now() < deadline) {
				const answer = await request.post('/v1/runtime?op=workspace.checkpoint', {
					data: { action: 'kv-checkpoint', id_slot: 0 },
					timeout: 60000
				});

				seededBody = await answer.text();

				if (answer.ok() && JSON.parse(seededBody).ok === true) {
					seeded = true;

					break;
				}

				await new Promise((resolve) => setTimeout(resolve, 250));
			}

			expect(seeded, seededBody).toBeTruthy();

			await page.goto('/#/settings', { waitUntil: 'domcontentloaded' });

			// the advanced sections list while the switch in General is on
			await page.locator('#showAdvancedSettings').click();
			await page.getByRole('button', { exact: true, name: 'Runtime' }).click();

			// the index answered: its whole listing and the live cards are there
			await expect(page.getByText('All runtime ops')).toBeVisible({ timeout: 30000 });
			await expect(page.getByText('Telemetry', { exact: true })).toBeVisible();
			await expect(page.getByText('Features', { exact: true })).toBeVisible();

			// the checkpoints card lists the registry's rows with their actions
			await page.getByText('Checkpoints', { exact: true }).click();
			await expect(page.getByRole('button', { exact: true, name: 'Restore' }).first()).toBeVisible({
				timeout: 15000
			});

			await shot(page, testInfo, 'settings-runtime');
		} finally {
			const turnAnswer = await turn;

			expect(turnAnswer.ok(), await turnAnswer.text()).toBeTruthy();
		}
	});
});

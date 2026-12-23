// 1225 - the packaged production build against the live CPU runtime.
//
// The dist build is static (no dev proxy), so /v1 requests are relayed to the
// runtime in this spec. The spec seeds both panels from real runtime state:
// one completed chat response produces a signed response receipt (the activity
// panel), and an explicit KV checkpoint of a live slot fills the sessions
// panel. An explicit checkpoint is handled at a batch boundary, so it is
// retried while a chat turn keeps the slot alive (the runtime answers 409
// before the request is scheduled and during its first scheduling step).
//
// Run against a live CPU runtime and the built dist (playwright.glassbox.config.ts
// serves it on 8182):
//   llama-server -m <model>.gguf --port 9934 --host 127.0.0.1 -ngl 0 -c 8192
//   npx http-server ./dist -p 8182
//   npx playwright test --config=playwright.glassbox.config.ts
import { expect, type Page, test } from '@playwright/test';

const RUNTIME = process.env.GLASSBOX_RUNTIME ?? 'http://127.0.0.1:9934';
const SHOT_DIR = process.env.GLASSBOX_SHOT_DIR ?? '';

async function shot(page: Page, name: string) {
	if (!SHOT_DIR) return;

	await page.screenshot({ fullPage: true, path: `${SHOT_DIR}/${name}.png` });
}

test.describe('glassbox packaged build', () => {
	test.beforeEach(async ({ page }) => {
		// The packaged build has no dev proxy: relay the runtime endpoint, query and all.
		await page.route('**/v1/runtime*', async (route) => {
			const url = new URL(route.request().url());
			const response = await route.fetch({ url: RUNTIME + url.pathname + url.search });

			await route.fulfill({ response });
		});
	});

	test('the panels show the live runtime state', async ({ page, request }) => {
		// The seeding retries for up to 90s while a CPU turn runs and the panel
		// waits budget another 90s each; the main config's 30s default would cut
		// the test (and its request context) off first.
		test.setTimeout(300_000);

		// Seed the activity panel: one completed chat response produces a receipt.
		const completion = await request.post(RUNTIME + '/v1/chat/completions', {
			data: {
				max_tokens: 8,
				messages: [
					{ content: 'You are a concise assistant.', role: 'system' },
					{
						content: 'My tide table is in the shed log. Remember the Blue Harbor dock 12 entry.',
						role: 'user'
					},
					{ content: 'Noted: Blue Harbor, dock 12.', role: 'assistant' },
					{ content: 'What did I ask you to remember?', role: 'user' }
				],
				temperature: 0
			},
			timeout: 120000
		});

		expect(completion.ok(), await completion.text()).toBeTruthy();

		// Seed the sessions panel: an explicit KV checkpoint of the live slot.
		const turn = request.post(RUNTIME + '/v1/chat/completions', {
			data: {
				max_tokens: 64,
				messages: [
					{
						content: 'Write a long, detailed essay about the history of tide tables.',
						role: 'user'
					}
				],
				temperature: 0.7
			},
			timeout: 120000
		});

		try {
			let checkpointBody = '';
			let checkpointSeeded = false;

			const deadline = Date.now() + 90000;

			while (Date.now() < deadline) {
				const checkpoint = await request.post(RUNTIME + '/v1/runtime?op=workspace.checkpoint', {
					data: { action: 'kv-checkpoint', id_slot: 0 },
					timeout: 60000
				});

				checkpointBody = await checkpoint.text();

				if (checkpoint.ok()) {
					checkpointSeeded = JSON.parse(checkpointBody).ok === true;

					if (checkpointSeeded) break;
				}

				await new Promise((resolve) => setTimeout(resolve, 200));
			}
			expect(checkpointSeeded, checkpointBody).toBeTruthy();

			// Read the panels while the seeding turn still owns the slot, so the
			// sessions entry is live when the page fetches it.
			await page.goto('/#/glassbox', { waitUntil: 'domcontentloaded' });

			await expect(page.getByRole('heading', { name: 'KV & cache' })).toBeVisible({
				timeout: 90000
			});
			const kv = page.locator('section').filter({ hasText: 'KV & cache' });
			const sessions = page.locator('section').filter({ hasText: 'Sessions & conversations' });
			const activity = page.locator('section').filter({ hasText: 'Tool & agent activity' });

			// KV & cache: the live /v1/runtime/status payload.
			await expect(kv.getByText('Radix prefix nodes:')).toBeVisible({ timeout: 90000 });
			await expect(kv.getByText('loading…')).toHaveCount(0, { timeout: 90000 });

			// Sessions & conversations: the seeded checkpoint is listed.
			await expect(sessions.getByText('loading…')).toHaveCount(0, { timeout: 90000 });
			await expect(sessions.locator('ul li').first()).toBeVisible();

			// Tool & agent activity: the seeded completion's receipt.
			await expect(activity.getByText('loading…')).toHaveCount(0, { timeout: 90000 });
			await expect(activity.locator('ul li').first()).toBeVisible();

			await shot(page, 'packaged-kv');
			await shot(page, 'packaged-sessions');
			await shot(page, 'packaged-activity');
		} finally {
			const turnResponse = await turn;

			expect(turnResponse.ok(), await turnResponse.text()).toBeTruthy();
		}
	});
});

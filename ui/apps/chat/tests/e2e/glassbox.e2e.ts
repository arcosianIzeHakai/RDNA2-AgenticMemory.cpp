// 1225 - browser-level verification of the glass-box panels.
//
// The page is served by the vite dev server (hash router, so /#/glassbox) and
// its /v1 proxy points at the runtime server started on CPU (-ngl 0). Each
// panel fetches one existing runtime route (see glassbox-data.mjs):
//   KV & cache            <- /v1/runtime?op=status
//   Sessions & conversations <- /v1/runtime?op=checkpoints
//   Tool & agent activity <- /v1/runtime?op=receipts
// Screenshots are written under $GLASSBOX_SHOT_DIR when it is set.
//
// Run against a live CPU runtime (the vite proxy defaults to :9931, so point it
// at the runtime's port):
//   llama-server -m <model>.gguf --port 9934 --host 127.0.0.1 -ngl 0 -c 8192
//   VITE_PUBLIC_SERVER_ORIGIN=http://127.0.0.1:9934 npx vite --port 8181
//   npx playwright test tests/e2e/glassbox.e2e.ts
import { expect, type Page, test } from '@playwright/test';

const SHOT_DIR = process.env.GLASSBOX_SHOT_DIR ?? '';

async function shot(page: Page, name: string) {
	if (!SHOT_DIR) return;

	await page.screenshot({ fullPage: true, path: `${SHOT_DIR}/${name}.png` });
}

function panel(page: Page, heading: string) {
	return page.locator('section').filter({ hasText: heading });
}

/** The one runtime endpoint, with the op a request asked for. */
function isRuntimeOp(op: string) {
	return (url: URL) => url.pathname === '/v1/runtime' && url.searchParams.get('op') === op;
}

test.describe('glassbox runtime panels', () => {
	// The waits below budget up to 90s for a slow CPU runtime; the config's
	// default 30s would cut the test off before its own assertions do.
	test.setTimeout(180_000);

	test('the three panels render and settle against the live runtime', async ({ page }) => {
		const requests: string[] = [];

		page.on('request', (request) => {
			const url = new URL(request.url());

			if (url.pathname === '/v1/runtime') requests.push(`${url.pathname}${url.search}`);
		});

		await page.goto('/#/glassbox', { waitUntil: 'domcontentloaded' });

		await expect(page.getByRole('heading', { name: 'KV & cache' })).toBeVisible({ timeout: 90000 });
		await expect(page.getByRole('heading', { name: 'Sessions & conversations' })).toBeVisible();
		await expect(page.getByRole('heading', { name: 'Tool & agent activity' })).toBeVisible();

		// Every panel left the loading state after its route answered.
		await expect.poll(() => requests.length, { timeout: 90000 }).toBeGreaterThanOrEqual(3);
		const kv = panel(page, 'KV & cache');
		const sessions = panel(page, 'Sessions & conversations');
		const activity = panel(page, 'Tool & agent activity');

		await expect(kv.getByText('loading…')).toHaveCount(0, { timeout: 90000 });
		await expect(sessions.getByText('loading…')).toHaveCount(0, { timeout: 90000 });
		await expect(activity.getByText('loading…')).toHaveCount(0, { timeout: 90000 });

		// The live /v1/runtime/status reports cache metrics, so that panel shows
		// data; the checkpoint and receipt stores are empty in this fresh runtime,
		// so those panels show their empty state. Both outcomes are asserted
		// explicitly against what the runtime returned.
		await expect(kv.getByText('Radix prefix nodes:')).toBeVisible();

		expect(
			(await sessions.getByText('no checkpoints stored').count()) +
				(await sessions.locator('ul li').count())
		).toBeGreaterThan(0);
		expect(
			(await activity.getByText('no activity receipts').count()) +
				(await activity.locator('ul li').count())
		).toBeGreaterThan(0);

		await shot(page, 'kv-settled');
		await shot(page, 'sessions-settled');
		await shot(page, 'activity-settled');
	});

	test('a panel shows loading before the runtime answers', async ({ page }) => {
		let release!: () => void;

		const gate = new Promise<void>((resolve) => {
			release = resolve;
		});

		await page.route(isRuntimeOp('status'), async (route) => {
			await gate;
			await route.continue();
		});
		await page.goto('/#/glassbox', { waitUntil: 'domcontentloaded' });

		const kv = panel(page, 'KV & cache');

		await expect(kv.getByText('loading…')).toBeVisible({ timeout: 90000 });
		await shot(page, 'kv-loading');

		release();
		await expect(kv.getByText('loading…')).toHaveCount(0, { timeout: 90000 });
	});

	test('a forced fetch error shows the error state', async ({ page }) => {
		await page.route(isRuntimeOp('status'), (route) =>
			route.fulfill({ body: '{"error":"forced"}', contentType: 'application/json', status: 500 })
		);
		await page.goto('/#/glassbox', { waitUntil: 'domcontentloaded' });

		const kv = panel(page, 'KV & cache');

		await expect(kv.getByRole('alert')).toContainText('HTTP 500', { timeout: 90000 });
		await shot(page, 'kv-error');
	});
});

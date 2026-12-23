import { defineConfig, devices } from '@playwright/test';
export default defineConfig({
	expect: { timeout: 10000 },
	projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'], channel: 'chrome', launchOptions: { chromiumSandbox: true } } }],
	reporter: 'line',
	testDir: 'tests/e2e',
	testMatch: ['**/glassbox-packaged.e2e.ts'],
	timeout: 240000,
	use: { baseURL: 'http://localhost:8182' }
});

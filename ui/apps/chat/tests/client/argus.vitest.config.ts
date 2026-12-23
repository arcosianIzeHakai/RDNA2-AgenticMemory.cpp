import { playwright } from '@vitest/browser-playwright';
import { defineConfig } from 'vitest/config';
import { resolve } from 'node:path';

// Focused headless harness. An existing Chromium executable can be supplied
// when the installed Playwright browser revision differs from the project pin.
export default defineConfig({
	test: {
		projects: [{
			extends: resolve(process.cwd(), 'vite.config.ts'),
			test: {
				name: 'argus-client',
				include: ['tests/client/argus-missions.svelte.test.ts'],
				setupFiles: ['./vitest-setup-client.ts'],
				browser: {
					enabled: true,
					instances: [{ browser: 'chromium', headless: true }],
					provider: playwright({
						launchOptions: {
							executablePath: process.env.ARGUS_CHROMIUM_EXECUTABLE || undefined,
							args: ['--no-sandbox']
						}
					})
				}
			}
		}]
	}
});

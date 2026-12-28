import { playwright } from '@vitest/browser-playwright';
import { resolve } from 'node:path';
import { defineConfig } from 'vitest/config';

// Focused headless harness. An existing Chromium executable can be supplied
// when the installed Playwright browser revision differs from the project pin.
export default defineConfig({
	test: {
		projects: [{
			extends: resolve(process.cwd(), 'vite.config.ts'),
			test: {
				browser: {
					enabled: true,
					instances: [{ browser: 'chromium', headless: true }],
					provider: playwright({
						launchOptions: {
							args: ['--no-sandbox'],
							executablePath: process.env.ARGUS_CHROMIUM_EXECUTABLE || undefined
						}
					})
				},
				include: ['tests/client/argus-missions.svelte.test.ts'],
				name: 'argus-client',
				setupFiles: ['./vitest-setup-client.ts']
			}
		}]
	}
});

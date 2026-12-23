<script lang="ts">
	import { Badge } from '@ggml-org/llama-ui/ui/badge';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Checkbox } from '@ggml-org/llama-ui/ui/checkbox';
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { Textarea } from '@ggml-org/llama-ui/ui/textarea';
	import {
		Copy,
		FileJson,
		FolderSearch,
		Loader2,
		Server as ServerIcon,
		Sparkles
	} from '@lucide/svelte';
	import {
		createDirectoryHandleFileSystem,
		createFileListFileSystem,
		detectAgentConfigs,
		type DetectedMcpConfig,
		type DetectedSkill,
		type DetectionFileSystem,
		type McpDetectionResult,
		type NormalizedMcpConfig,
		type NormalizedMcpServer,
		planMcpImport,
		readMcpConfigText,
		serializeRuntimeMcpConfig,
		skillKey,
		toNativeServerRequest,
		toSettingsEntry,
		toSkillProposal
	} from '#lib/extensions/mcp/import/index.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import { RuntimeService } from '#lib/services/index.ts';
	import { SvelteSet } from 'svelte/reactivity';
	import { untrack } from 'svelte';

	interface Props {
		open: boolean;
		/** Which input the dialog shows first: a paste/file, or a folder scan. */
		mode?: 'detect' | 'import';
		onOpenChange?: (open: boolean) => void;
	}

	let { mode = 'import', onOpenChange, open = $bindable() }: Props = $props();

	const JSON_ACCEPT = '.json,application/json';

	let pasted = $state('');
	let parseError = $state('');
	let parsed = $state<NormalizedMcpConfig | null>(null);
	let parsedSource = $state('');

	let detection = $state<McpDetectionResult | null>(null);
	let detectionError = $state('');
	let detecting = $state(false);
	/** The folder names picked so far, in order. */
	let scannedFolders = $state<string[]>([]);
	/** The hidden folder input, the fallback where the File System Access API is absent. */
	let folderInput = $state<HTMLInputElement | null>(null);

	let nativeHostAvailable = $state(false);
	let importing = $state(false);
	let notes = $state<string[]>([]);
	let copyText = $state('');

	// Unticked by default: nothing is imported, let alone enabled, without a click.
	let selectedServerKeys = new SvelteSet<string>();
	let selectedSkillKeys = new SvelteSet<string>();

	const allServers = $derived.by(() => {
		const rows: { key: string; server: NormalizedMcpServer }[] = [];

		if (parsed) {
			for (const server of parsed.servers) {
				rows.push({ key: `${parsedSource}:${server.name}`, server });
			}
		}

		for (const config of detection?.configs ?? []) {
			for (const server of config.servers) {
				rows.push({ key: `${config.path}:${server.name}`, server });
			}
		}

		return rows;
	});

	const allSkills = $derived(detection?.skills ?? []);
	const selectedServers = $derived(
		allServers.filter((row) => selectedServerKeys.has(row.key)).map((row) => row.server)
	);
	const selectedSkills = $derived(
		allSkills.filter((skill) => selectedSkillKeys.has(skillKey(skill)))
	);
	const selectionCount = $derived(selectedServers.length + selectedSkills.length);

	// One line per config file: its path, and what was read from it.
	const configGroups = $derived.by(() => {
		const groups: { label: string; path: string; servers: NormalizedMcpServer[] }[] = [];

		if (parsed) {
			groups.push({
				label: parsedSource || 'Pasted JSON',
				path: parsedSource,
				servers: parsed.servers
			});
		}

		for (const config of detection?.configs ?? []) {
			groups.push({ label: config.label, path: config.path, servers: config.servers });
		}

		return groups;
	});

	$effect(() => {
		if (!open) return;

		untrack(() => {
			void loadNativeAvailability();
		});
	});

	function messageOf(error: unknown): string {
		return error instanceof Error ? error.message : String(error);
	}

	async function loadNativeAvailability(): Promise<void> {
		try {
			const status = (await RuntimeService.op('mcp')) as { native_host?: unknown } | null;

			nativeHostAvailable = status?.native_host !== undefined;
		} catch {
			// An older runtime without the op: local servers stay copy-only.
			nativeHostAvailable = false;
		}
	}

	function keyOfServer(server: NormalizedMcpServer, source: string): string {
		return `${source}:${server.name}`;
	}

	function toggleServer(key: string, checked: boolean): void {
		if (checked) selectedServerKeys.add(key);
		else selectedServerKeys.delete(key);
	}

	function toggleSkill(skill: DetectedSkill, checked: boolean): void {
		const key = skillKey(skill);

		if (checked) selectedSkillKeys.add(key);
		else selectedSkillKeys.delete(key);
	}

	function reset(): void {
		pasted = '';
		parseError = '';
		parsed = null;
		parsedSource = '';
		detection = null;
		detectionError = '';
		scannedFolders = [];
		notes = [];
		copyText = '';
		selectedServerKeys.clear();
		selectedSkillKeys.clear();
	}

	function handleOpenChange(value: boolean): void {
		if (!value) reset();

		open = value;
		onOpenChange?.(value);
	}

	function readText(text: string, source: string): void {
		parseError = '';
		notes = [];
		try {
			parsed = readMcpConfigText(text);
			parsedSource = source;
			// A new document drops the ticks of the old one: they name servers
			// that may no longer exist.
			selectedServerKeys.clear();
		} catch (error) {
			parsed = null;
			parsedSource = '';
			parseError = messageOf(error);
		}
	}

	function parsePasted(): void {
		readText(pasted, '');
	}

	async function handleFile(event: Event): Promise<void> {
		const input = event.currentTarget as HTMLInputElement;
		const file = input.files?.[0];

		if (!file) return;

		try {
			readText(await file.text(), file.name);
		} catch (error) {
			parseError = messageOf(error);
		} finally {
			input.value = '';
		}
	}

	/** First copy of each item wins, keyed by `key`. */
	function uniqueBy<T>(items: T[], key: (item: T) => string): T[] {
		const seen = new Set<string>();

		return items.filter((item) => {
			const id = key(item);

			if (seen.has(id)) return false;

			seen.add(id);

			return true;
		});
	}

	/** Scans one picked folder and adds what it finds to the offer. */
	async function scanFolder(fs: DetectionFileSystem, folderName: string): Promise<void> {
		detecting = true;
		detectionError = '';
		notes = [];
		try {
			const found = await detectAgentConfigs(fs, [
				{
					label: folderName,
					path: '',
					scopes: ['user', 'workspace', 'package']
				}
			]);

			if (!scannedFolders.includes(folderName)) {
				scannedFolders = [...scannedFolders, folderName];
			}

			// Each pick adds to the last: home first, then the workspace, say.
			const previous = detection;

			detection = {
				configs: uniqueBy([...(previous?.configs ?? []), ...found.configs], (c) => c.path),
				problems: uniqueBy([...(previous?.problems ?? []), ...found.problems], (p) => p.path),
				scanned: [...(previous?.scanned ?? []), ...found.scanned],
				skills: uniqueBy([...(previous?.skills ?? []), ...found.skills], (s) => s.path)
			};
			// Nothing found stays nothing ticked.
			selectedSkillKeys.clear();
		} catch (error) {
			detectionError = messageOf(error);
		} finally {
			detecting = false;
		}
	}

	async function detectFolder(): Promise<void> {
		if (!window.showDirectoryPicker) {
			// Brave and some embedded webviews hide the File System Access API;
			// the plain folder input still lists the picked folder's files.
			if (folderInput) folderInput.click();
			else
				detectionError =
					'This browser cannot pick a folder. Paste a config or choose a JSON file instead.';

			return;
		}

		try {
			const handle = await window.showDirectoryPicker();

			await scanFolder(createDirectoryHandleFileSystem(handle), handle.name);
		} catch (error) {
			if (error instanceof DOMException && error.name === 'AbortError') return;

			detectionError = messageOf(error);
		}
	}

	/** The folder input's answer: the same scan over the picked files. */
	async function scanFolderInput(event: Event): Promise<void> {
		const input = event.currentTarget as HTMLInputElement;

		try {
			const files = [...(input.files ?? [])];

			if (files.length === 0) return;

			const { fs, rootName } = createFileListFileSystem(files);

			await scanFolder(fs, rootName || 'folder');
		} finally {
			input.value = '';
		}
	}

	async function importSelected(): Promise<void> {
		if (selectionCount === 0) return;

		importing = true;
		notes = [];
		copyText = '';
		const plan = planMcpImport(selectedServers, mcpStore.getServers(), { nativeHostAvailable });

		for (const server of plan.remote) {
			mcpStore.addServer(toSettingsEntry(server, true));
			notes.push(`Added ${server.name} and enabled it.`);
		}

		// Local servers stay copyable when the runtime cannot host them.
		const copyable = [...plan.runtimeOnly];

		for (const server of plan.native) {
			try {
				const added = (await RuntimeService.postOp('mcp', toNativeServerRequest(server))) as {
					ok?: boolean;
					error?: string;
				} | null;

				if (added?.ok === false) throw new Error(added.error || 'the runtime refused the server');

				const started = (await RuntimeService.postOp('mcp', {
					action: 'native_start',
					server: server.name
				})) as { ok?: boolean; error?: string } | null;

				if (started?.ok === false) throw new Error(started.error || 'it did not start');

				notes.push(`Added ${server.name} to llama-server's MCP host and started it.`);
			} catch (error) {
				copyable.push(server);
				notes.push(`Could not add ${server.name}: ${messageOf(error)}`);
			}
		}

		for (const server of plan.runtimeOnly) {
			notes.push(
				`${server.name} is a local server and this runtime cannot host it here; its JSON is below to copy into --mcp-servers-config.`
			);
		}

		for (const skill of selectedSkills) {
			try {
				const answer = (await RuntimeService.postOp('skills.author', {
					action: 'propose',
					...toSkillProposal(skill)
				})) as { ok?: boolean; error?: string; id?: string } | null;

				if (answer?.ok !== true) throw new Error(answer?.error || 'the runtime refused the skill');

				notes.push(`Queued skill ${skill.name} for review (${answer.id}).`);
			} catch (error) {
				notes.push(`Could not queue skill ${skill.name}: ${messageOf(error)}`);
			}
		}

		for (const skip of plan.skipped) {
			notes.push(`Skipped ${skip.name}: ${skip.reason}.`);
		}

		if (copyable.length > 0) {
			copyText = serializeRuntimeMcpConfig(copyable);
		}

		// Imported rows are gone from the offer; the notes say what happened.
		selectedServerKeys.clear();
		selectedSkillKeys.clear();
		importing = false;
	}

	async function copyToClipboard(): Promise<void> {
		try {
			await navigator.clipboard.writeText(copyText);
			notes = [...notes, 'Copied to the clipboard.'];
		} catch (error) {
			notes = [...notes, `Could not copy: ${messageOf(error)}`];
		}
	}

	function countFrom(config: DetectedMcpConfig): number {
		return config.servers.length;
	}
</script>

<Dialog.Root onOpenChange={handleOpenChange} {open}>
	<Dialog.Content class="max-w-3xl! p-4">
		<Dialog.Header>
			<Dialog.Title class="select-none">Import MCP servers and skills</Dialog.Title>

			<Dialog.Description class="text-muted-foreground">
				Reads Cursor, Claude Desktop, VS Code, opencode and Codex configs, and skill folders.
				Nothing is added or enabled until you tick it.
			</Dialog.Description>
		</Dialog.Header>

		<div class="flex max-h-[70dvh] flex-col gap-5 overflow-y-auto py-2 pr-1">
			<!-- Import: paste or file -->
			<section class={['space-y-2', mode === 'detect' && 'order-2']}>
				<h3 class="text-label">From a file or pasted JSON</h3>

				<Textarea
					bind:value={pasted}
					class="min-h-24 font-mono text-caption"
					placeholder={'{\n  "mcpServers": {\n    "filesystem": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem"] }\n  }\n}'}
				/>

				<div class="flex flex-wrap items-center gap-2">
					<Button disabled={!pasted.trim()} onclick={parsePasted} size="sm" variant="secondary">
						Read pasted JSON
					</Button>

					<label class="cursor-pointer">
						<span class="sr-only">Choose a JSON file</span>

						<input accept={JSON_ACCEPT} class="hidden" onchange={handleFile} type="file" />

						<span
							class="inline-flex h-7 items-center gap-1.5 rounded-md border border-input bg-background px-2.5 text-caption font-medium hover:bg-accent"
						>
							<FileJson class="size-icon-sm" />
							Choose JSON file
						</span>
					</label>
				</div>

				{#if parseError}
					<p
						class="rounded-md border border-destructive/40 bg-destructive/10 px-2.5 py-2 text-caption text-destructive"
					>
						{parseError}
					</p>
				{/if}
			</section>

			<!-- Detect: a folder the user picks -->
			<section
				class={[
					'space-y-2 border-t border-divider pt-4',
					mode === 'detect' && 'order-1 border-t-0 pt-0'
				]}
			>
				<h3 class="text-label">Detect on this computer</h3>

				<p class="text-caption text-muted-foreground">
					Scans a folder you pick for Claude Desktop, opencode, Codex, workspace <code
						class="font-mono">.mcp.json</code
					> configs and skill folders. The scan stays in the browser: nothing is sent anywhere, and nothing
					is enabled.
				</p>

				<div class="flex flex-wrap items-center gap-2">
					<Button
						disabled={detecting}
						onclick={() => void detectFolder()}
						size="sm"
						variant="outline"
					>
						{#if detecting}
							<Loader2 class="size-icon-sm animate-spin" />
						{:else}
							<FolderSearch class="size-icon-sm" />
						{/if}
						Choose folder to scan
					</Button>

					{#if scannedFolders.length > 0}
						<span class="text-caption text-muted-foreground"
							>Scanned {scannedFolders.join(', ')}</span
						>
					{/if}
				</div>

				<!-- The fallback where the File System Access API is hidden: the same scan over the picked folder's files. -->
				<input
					bind:this={folderInput}
					class="hidden"
					multiple
					onchange={(event) => void scanFolderInput(event)}
					type="file"
					webkitdirectory
				/>

				{#if detectionError}
					<p
						class="rounded-md border border-destructive/40 bg-destructive/10 px-2.5 py-2 text-caption text-destructive"
					>
						{detectionError}
					</p>
				{/if}

				{#if detection}
					{#if detection.configs.length === 0 && detection.skills.length === 0 && detection.problems.length === 0}
						<p class="text-caption text-muted-foreground">
							Nothing found under {scannedFolders.join(', ') || 'the picked folder'}. Pick the
							folder that holds your agent configs (your home folder, or the workspace).
						</p>
					{/if}

					{#each detection.configs as config (config.path)}
						<div class="rounded-md border border-divider px-2.5 py-2">
							<div class="flex items-center gap-2 text-caption">
								<Badge class="h-5 px-1.5 text-caption-sm" variant="secondary">{config.label}</Badge>

								<span class="truncate font-mono text-muted-foreground" title={config.path}
									>{config.path}</span
								>

								<span class="ml-auto shrink-0 text-muted-foreground"
									>{countFrom(config)} server{countFrom(config) === 1 ? '' : 's'}</span
								>
							</div>
						</div>
					{/each}

					{#each detection.problems as problem (problem.path)}
						<p
							class="rounded-md border border-amber-500/40 bg-amber-500/10 px-2.5 py-2 text-caption"
						>
							{problem.path}: {problem.message}
						</p>
					{/each}
				{/if}
			</section>

			<!-- Offer: everything found, one tick each -->
			{#if configGroups.length > 0 || allSkills.length > 0}
				<section class="space-y-3 border-t border-divider pt-4">
					<h3 class="text-label">Found</h3>

					{#each configGroups as group (group.path + group.label)}
						{#if group.servers.length > 0}
							<div class="space-y-1">
								<p class="text-caption text-muted-foreground">
									{group.label}{#if group.path}<span class="font-mono"> - {group.path}</span>{/if}
								</p>

								{#each group.servers as server (server.name)}
									{@const key = keyOfServer(server, group.path || parsedSource)}
									{@const local = !server.url}
									<label
										class="flex cursor-pointer items-start gap-2.5 rounded-md px-2 py-1.5 hover:bg-muted/40"
									>
										<Checkbox
											checked={selectedServerKeys.has(key)}
											class="mt-0.5"
											onCheckedChange={(checked: boolean | 'indeterminate') =>
												toggleServer(key, checked === true)}
										/>

										<span class="min-w-0 flex-1 space-y-0.5">
											<span class="flex flex-wrap items-center gap-1.5">
												<span class="truncate text-body-sm font-medium">{server.name}</span>

												{#if local}
													<Badge class="h-5 gap-1 px-1.5 text-caption-sm" variant="outline">
														<ServerIcon class="size-icon-xs" />
														Local command
													</Badge>
												{:else}
													<Badge class="h-5 px-1.5 text-caption-sm" variant="secondary">
														Remote URL
													</Badge>
												{/if}

												{#if server.sourceEnabled === false}
													<Badge class="h-5 px-1.5 text-caption-sm" variant="outline"
														>Off in source</Badge
													>
												{/if}
											</span>

											<span class="block truncate font-mono text-caption text-muted-foreground"
												>{[server.command, ...server.args].filter(Boolean).join(' ') ||
													server.url}</span
											>

											{#if local && Object.keys(server.env).length > 0}
												<span class="block text-caption text-amber-600 dark:text-amber-400">
													Keeps {Object.keys(server.env).length} environment value{Object.keys(
														server.env
													).length === 1
														? ''
														: 's'} in the JSON; llama-server's MCP host does not pass them.
												</span>
											{/if}
										</span>
									</label>
								{/each}
							</div>
						{/if}
					{/each}

					{#if allSkills.length > 0}
						<div class="space-y-1">
							<p class="text-caption text-muted-foreground">Skills</p>

							{#each allSkills as skill (skillKey(skill))}
								<label
									class="flex cursor-pointer items-start gap-2.5 rounded-md px-2 py-1.5 hover:bg-muted/40"
								>
									<Checkbox
										checked={selectedSkillKeys.has(skillKey(skill))}
										class="mt-0.5"
										onCheckedChange={(checked: boolean | 'indeterminate') =>
											toggleSkill(skill, checked === true)}
									/>

									<span class="min-w-0 flex-1 space-y-0.5">
										<span class="flex flex-wrap items-center gap-1.5">
											<span class="truncate text-body-sm font-medium">{skill.name}</span>

											<Badge class="h-5 gap-1 px-1.5 text-caption-sm" variant="outline">
												<Sparkles class="size-icon-xs" />
												Skill
											</Badge>
										</span>

										{#if skill.summary}
											<span class="block truncate text-caption text-muted-foreground"
												>{skill.summary}</span
											>
										{/if}

										<span class="block truncate font-mono text-caption-sm text-muted-foreground"
											>{skill.path}</span
										>
									</span>
								</label>
							{/each}
						</div>
					{/if}

					<p class="text-caption text-muted-foreground">
						Ticked remote servers are added and enabled; ticked local servers are added to
						llama-server's MCP host when it offers one. Ticked skills are queued for review in the
						skill authoring flow.
					</p>
				</section>
			{/if}

			{#if notes.length > 0}
				<section class="space-y-2 border-t border-divider pt-4">
					<h3 class="text-label">Result</h3>

					<ul class="space-y-1">
						{#each notes as note, index (index)}
							<li class="text-caption text-muted-foreground">{note}</li>
						{/each}
					</ul>

					{#if copyText}
						<div class="space-y-1">
							<pre
								class="max-h-40 overflow-auto rounded-md border border-divider bg-muted/30 p-2 font-mono text-caption">{copyText}</pre>

							<Button onclick={() => void copyToClipboard()} size="sm" variant="outline">
								<Copy class="size-icon-sm" />
								Copy mcpServers JSON
							</Button>
						</div>
					{/if}
				</section>
			{/if}
		</div>

		<Dialog.Footer>
			<Button onclick={() => handleOpenChange(false)} size="sm" variant="outline">Close</Button>

			<Button
				disabled={selectionCount === 0 || importing}
				onclick={() => void importSelected()}
				size="sm"
			>
				{#if importing}
					<Loader2 class="size-icon-sm animate-spin" />
				{/if}
				Import {selectionCount > 0 ? `${selectionCount} selected` : 'selected'}
			</Button>
		</Dialog.Footer>
	</Dialog.Content>
</Dialog.Root>

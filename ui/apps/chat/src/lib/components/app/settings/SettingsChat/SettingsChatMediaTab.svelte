<script lang="ts">
	import MediaJob from './MediaJob.svelte';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { FolderSearch, Pencil, Plus, Trash2, Upload } from '@lucide/svelte';
	import { ICON_CLASS_SM } from '#lib/constants/index.ts';
	import { RuntimeService } from '#lib/services/index.ts';
	import { mediaDefaultsStore } from '#lib/stores/media-defaults.svelte.ts';
	import {
		MEDIA_CAPABILITY_LABELS,
		MEDIA_INTERP_KEYS,
		type MediaAction,
		type MediaFamilySchema,
		mediaInterpDefaults,
		mediaInterpPackagedFromDefaults,
		mediaOptions,
		type MediaProfile,
		mediaProfileCapabilities,
		mediaProfilesForCapability,
		mediaReceipt,
		mediaRecord,
		mediaRequest,
		mediaValidateActionFields
	} from '#lib/utils/media-generation.mjs';
	import { onMount } from 'svelte';

	let status = $state<Record<string, unknown>>({});
	let selectedActionId = $state('create_image');
	let selected = $state('');
	let prompt = $state('');
	let seed = $state('');
	let fields = $state<Record<string, string>>({});
	let jobId = $state('');
	let lastJobId = $state('');
	let error = $state('');
	let serviceError = $state('');
	let successNote = $state('');
	let loading = $state(true);
	let submitting = $state(false);
	let uploadingField = $state('');
	let lastRequest: {
		action: MediaAction;
		profile: string;
		prompt: string;
		values: Record<string, string | number>;
	} | null = null;
	let refreshing = false;

	// Profile setup / scan state
	let scanDir = $state('');
	let scanning = $state(false);
	let scanError = $state('');
	let discovered = $state<MediaProfile[]>([]);
	let scannedFilesCount = $state<number | null>(null);
	let editorOpen = $state(false);
	let editingOriginalId = $state('');
	let editorId = $state('');
	let editorFamily = $state('flux2');
	let editorBackend = $state<'cpu' | 'hip'>('hip');
	let editorPaths = $state<Record<string, string>>({});
	let editorDefaults = $state<Record<string, string>>({});
	let editorInterpPackaged = $state(true);
	let editorPlacement = $state<Record<string, string>>({});
	let editorBusy = $state(false);
	let editorError = $state('');

	const PLACEMENT_BOOL_KEYS = ['disable_prefetch', 'enable_mmap', 'auto_fit'] as const;
	const INTERP_MODES: Array<[string, string]> = [
		['slerp', 'Smooth blend (SLERP)'],
		['lerp', 'Linear blend'],
		['cog', 'Coherent blend (CoG)'],
		['block_flow', 'Block motion'],
		['dis_flow', 'Dense motion (DIS)'],
		['fsr3_of', 'FSR3 optical flow'],
		['rife_hip', 'RIFE AI interpolation']
	];
	const INTERP_MODE_HINTS: Record<string, string> = {
		slerp: 'Smoothest and cheapest — a good default.',
		lerp: 'Simple linear blend between frames.',
		cog: 'Keeps motion coherent at scene changes.',
		block_flow: 'Fast block matching — good for simple motion.',
		dis_flow: 'Dense optical flow — better edges, slower.',
		fsr3_of: 'AMD FSR3 flow — high quality, nothing to set up.',
		rife_hip: 'AI interpolation — best quality, uses packed RIFE weights.'
	};
	const editorInterpEnabled = $derived(editorDefaults.latent_interp_2x === 'true');
	const editorInterpMode = $derived(editorDefaults.latent_interp_mode || 'slerp');
	const editorInterpIsMotion = $derived(
		['block_flow', 'dis_flow', 'fsr3_of', 'rife_hip'].includes(editorInterpMode)
	);
	const editorInterpAlphaWord = $derived.by(() => {
		const v = Number(editorDefaults.latent_interp_alpha ?? '0.7');

		return v < 0.34 ? 'mostly motion' : v <= 0.8 ? 'balanced' : 'mostly latent blend';
	});
	const statusQueueLength = $derived(Number(status.queue_length ?? 0));
	const serviceBusy = $derived(Boolean(status.active_job_id) || statusQueueLength > 0);

	const profiles = $derived(mediaDefaultsStore.profiles);
	const schemas = $derived(mediaDefaultsStore.schemas);
	const actions = $derived(mediaDefaultsStore.actions);
	const activeSchema = $derived<MediaFamilySchema | undefined>(
		schemas.find((s) => s.family === editorFamily) ?? schemas[0]
	);
	const activeAction = $derived<MediaAction | undefined>(
		actions.find((a) => a.id === selectedActionId) ?? actions[0]
	);
	const compatibleProfiles = $derived(
		activeAction ? mediaProfilesForCapability(profiles, activeAction.capability) : []
	);
	const profile = $derived(compatibleProfiles.find((p) => p.id === selected));
	const imageRefs = $derived(mediaDefaultsStore.references.filter((r) => r.kind === 'image'));
	const audioRefs = $derived(mediaDefaultsStore.references.filter((r) => r.kind === 'audio'));

	const FIELD_LABELS: Record<string, string> = {
		audio_encoder_path: 'Audio encoder (.safetensors)',
		audio_vae_path: 'Audio VAE (.safetensors)',
		diffusion_path: 'Diffusion model (.gguf)',
		embeddings_connectors_path: 'Embeddings connectors (.safetensors)',
		encoder_path: 'Text encoder (.gguf)',
		model_path: 'Model file (.gguf)',
		vae_path: 'VAE (.safetensors)'
	};

	const OPTION_LABELS: Record<string, string> = {
		duration_seconds: 'Duration (seconds)',
		fps: 'FPS',
		guidance: 'Guidance',
		height: 'Height',
		instruct: 'Style instruction (optional)',
		language: 'Language',
		negative_prompt: 'Negative prompt',
		ref_audio: 'Driving audio WAV',
		reference_image: 'Reference image',
		sampler: 'Sampler',
		scheduler: 'Scheduler',
		speaker: 'Speaker / voice',
		steps: 'Steps',
		video_frames: 'Frames',
		width: 'Width'
	};

	function profileLabel(p: MediaProfile): string {
		const caps = mediaProfileCapabilities(p)
			.map((c) => MEDIA_CAPABILITY_LABELS[c] ?? c)
			.join(', ');

		return `${p.id} · ${caps || p.kind}`;
	}

	function syncSelectedProfile() {
		if (!activeAction) return;

		const matches = mediaProfilesForCapability(profiles, activeAction.capability, true);

		if (matches.some((p) => p.id === selected)) return;

		const def = mediaDefaultsStore.get(activeAction.capability);

		selected = def && matches.some((p) => p.id === def) ? def : (matches[0]?.id ?? '');
	}

	async function refresh() {
		if (refreshing) return;

		refreshing = true;
		try {
			const [, state] = await Promise.all([
				mediaDefaultsStore.refresh(),
				RuntimeService.postOp('media.status'),
				mediaDefaultsStore.refreshReferences().catch(() => [])
			]);
			const s = mediaRecord(state);

			if (mediaDefaultsStore.error || s.ok !== true) {
				throw new Error(
					String(mediaDefaultsStore.error || s.error || 'Media service unavailable.')
				);
			}

			status = s;

			if (!scanDir && mediaDefaultsStore.modelRoots.length > 0) {
				scanDir = mediaDefaultsStore.modelRoots[0];
			}

			syncSelectedProfile();
			serviceError = '';
		} catch (e) {
			serviceError = e instanceof Error ? e.message : String(e);
		} finally {
			loading = false;
			refreshing = false;
		}
	}

	onMount(() => {
		void refresh();
		const timer = setInterval(() => {
			if (document.visibilityState === 'visible') void refresh();
		}, 5000);

		return () => clearInterval(timer);
	});

	function defaultBackendForSchema(schema?: MediaFamilySchema): 'cpu' | 'hip' {
		if (!schema) return 'hip';
		return schema.family === 'kokoro_tts' || schema.kind === 'stt' ? 'cpu' : 'hip';
	}

	function formatPlacementSummary(raw: unknown): string {
		const pl = mediaRecord(raw);
		const parts: string[] = [];
		if (typeof pl.params_backend === 'string' && pl.params_backend.trim()) {
			parts.push(
				pl.params_backend.includes('disk') ? 'Disk offload' : pl.params_backend.trim()
			);
		}
		if (pl.segmented_compute === 'on') parts.push('Segmented');
		if (typeof pl.max_vram_bytes === 'number' && pl.max_vram_bytes > 0) {
			parts.push(`VRAM ${(pl.max_vram_bytes / 1073741824).toFixed(pl.max_vram_bytes % 1073741824 === 0 ? 0 : 1)} GiB`);
		}
		if (typeof pl.max_ram_bytes === 'number' && pl.max_ram_bytes > 0) {
			parts.push(`RAM ${(pl.max_ram_bytes / 1073741824).toFixed(pl.max_ram_bytes % 1073741824 === 0 ? 0 : 1)} GiB`);
		}
		if (pl.enable_mmap === true) parts.push('mmap');
		if (pl.disable_prefetch === true) parts.push('no-prefetch');
		if (pl.auto_fit === true) parts.push('auto-fit');
		return parts.join(' · ');
	}

	function openAddEditor(family = 'flux2') {
		editingOriginalId = '';
		editorId = '';
		editorFamily = family;
		const schema = schemas.find((s) => s.family === family);
		editorBackend = defaultBackendForSchema(schema);

		editorPaths = {};
		const defs: Record<string, string> = {};

		if (schema?.defaults) {
			for (const [k, v] of Object.entries(schema.defaults)) defs[k] = String(v);
		}

		editorDefaults = defs;
		editorInterpPackaged = mediaInterpPackagedFromDefaults(defs);
		const placement: Record<string, string> = {};

		if (schema?.placement) {
			for (const [k, v] of Object.entries(schema.placement)) {
				if ((k === 'max_vram_bytes' || k === 'max_ram_bytes') && typeof v === 'number') {
					placement[k === 'max_vram_bytes' ? 'max_vram_gib' : 'max_ram_gib'] = String(
						Math.round((v / 1073741824) * 100) / 100
					);
				} else {
					placement[k] = String(v);
				}
			}
		}

		editorPlacement = placement;
		editorError = '';
		editorOpen = true;
	}

	function openEditEditor(p: MediaProfile) {
		editingOriginalId = p.id;
		editorId = p.id;
		editorFamily =
			typeof p.family === 'string' && p.family
				? p.family
				: p.kind === 'stt'
					? 'crisperwhisper'
					: p.kind === 'audio'
						? 'stable_audio'
						: p.kind === 'speech'
							? 'qwen3_tts'
							: mediaProfileCapabilities(p).includes('video_audio_conditioned')
								? 'wan_s2v'
								: mediaProfileCapabilities(p).includes('video_audio_joint')
									? 'ltx2'
									: p.kind === 'video'
										? 'wan_ti2v'
										: 'flux2';
		editorBackend =
			p.backend === 'cpu' || p.backend === 'hip'
				? p.backend
				: editorFamily === 'kokoro_tts' || p.kind === 'stt'
					? 'cpu'
					: 'hip';
		const paths: Record<string, string> = {};

		for (const k of Object.keys(FIELD_LABELS)) {
			if (typeof p[k] === 'string' && p[k]) paths[k] = String(p[k]);
		}
		editorPaths = paths;
		const defs: Record<string, string> = {};
		const rawDef = mediaRecord(p.defaults);

		for (const [k, v] of Object.entries(rawDef)) defs[k] = String(v);
		editorDefaults = defs;
		editorInterpPackaged = mediaInterpPackagedFromDefaults(defs);
		const placement: Record<string, string> = {};
		const rawPlacement = mediaRecord(p.placement);

		for (const [k, v] of Object.entries(rawPlacement)) {
			if ((k === 'max_vram_bytes' || k === 'max_ram_bytes') && typeof v === 'number') {
				placement[k === 'max_vram_bytes' ? 'max_vram_gib' : 'max_ram_gib'] = String(
					Math.round((v / 1073741824) * 100) / 100
				);
			} else if (v !== undefined && v !== null) {
				placement[k] = String(v);
			}
		}
		editorPlacement = placement;
		editorError = '';
		editorOpen = true;
	}

	async function saveProfile() {
		if (!activeSchema || editorBusy) return;

		editorBusy = true;
		editorError = '';
		try {
			const effectiveBackend: 'cpu' | 'hip' =
				activeSchema.kind === 'stt'
					? 'cpu'
					: activeSchema.kind === 'audio' || activeSchema.kind === 'speech'
						? editorBackend
						: 'hip';
			const payload: Record<string, unknown> = {
				architecture: effectiveBackend === 'cpu' ? 'cpu' : 'gfx1030',
				backend: effectiveBackend,
				capabilities: activeSchema.capabilities,
				device: 0,
				family: activeSchema.family,
				id: editorId.trim(),
				kind: activeSchema.kind,
				weight_format: activeSchema.family === 'ltx2' ? 'auto' : 'q8'
			};
			const placement: Record<string, unknown> = {};
			const paramsBackend = (editorPlacement.params_backend ?? '').trim();

			if (paramsBackend) placement.params_backend = paramsBackend;

			const segmented = (editorPlacement.segmented_compute ?? '').trim();

			if (segmented === 'auto' || segmented === 'on' || segmented === 'off')
				placement.segmented_compute = segmented;

			for (const gibKey of ['max_vram_gib', 'max_ram_gib'] as const) {
				const raw = (editorPlacement[gibKey] ?? '').trim();

				if (!raw) continue;

				const gib = Number(raw);

				if (!Number.isFinite(gib) || gib < 0)
					throw new Error(`Invalid ${gibKey.replace('_gib', '')} value.`);

				placement[gibKey === 'max_vram_gib' ? 'max_vram_bytes' : 'max_ram_bytes'] = Math.round(
					gib * 1073741824
				);
			}
			for (const key of PLACEMENT_BOOL_KEYS) {
				const value = (editorPlacement[key] ?? '').trim();

				if (value === 'true' || value === 'false') placement[key] = value === 'true';
			}

			if (Object.keys(placement).length > 0) payload.placement = placement;

			if (activeSchema.task) payload.task = activeSchema.task;

			for (const key of activeSchema.required_fields) {
				payload[key] = (editorPaths[key] ?? '').trim();
			}
			const parsedDefs: Record<string, string | number> = {};

			for (const [k, v] of Object.entries(editorDefaults)) {
				if (MEDIA_INTERP_KEYS.includes(k)) continue;
				const trimmed = v.trim();

				if (!trimmed) continue;

				if (
					['sampler', 'scheduler', 'speaker', 'language', 'instruct', 'negative_prompt'].includes(k)
				) {
					parsedDefs[k] = trimmed;
				} else {
					const num = Number(trimmed);

					if (Number.isFinite(num)) parsedDefs[k] = num;
				}
			}

			// Interp defaults have typed persistence (bool/numbers/string) and
			// packaged weights persist as "" so the server fallback governs.
			if ('latent_interp_2x' in editorDefaults) {
				Object.assign(parsedDefs, mediaInterpDefaults(editorDefaults, editorInterpPackaged));
			}

			if (Object.keys(parsedDefs).length > 0) payload.defaults = parsedDefs;

			if (activeSchema.kind === 'image' || activeSchema.kind === 'video') {
				payload.cache = { conditioning_cache_size: 0, mode: 'disabled' };
			}

			if (editingOriginalId) {
				await mediaDefaultsStore.updateProfile(editingOriginalId, payload);
				successNote = `Updated profile "${payload.id}".`;
			} else {
				await mediaDefaultsStore.addProfile(payload);
				successNote = `Added profile "${payload.id}".`;
			}

			editorOpen = false;
			syncSelectedProfile();
		} catch (e) {
			editorError = e instanceof Error ? e.message : String(e);
		} finally {
			editorBusy = false;
		}
	}

	async function deleteProfile(id: string) {
		error = '';
		successNote = '';
		try {
			await mediaDefaultsStore.removeProfile(id);
			successNote = `Removed profile "${id}".`;
			syncSelectedProfile();
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		}
	}

	async function scanMyModelsFolder() {
		if (mediaDefaultsStore.modelRoots.length > 0) {
			scanDir = mediaDefaultsStore.modelRoots[0];
		}

		await runScan();
	}

	async function runScan() {
		if (scanning) return;

		scanning = true;
		scanError = '';
		discovered = [];
		scannedFilesCount = null;
		try {
			const res = await mediaDefaultsStore.scanModels(scanDir);

			discovered = res.discovered;
			scannedFilesCount = res.files.length;
		} catch (e) {
			scanError = e instanceof Error ? e.message : String(e);
		} finally {
			scanning = false;
		}
	}

	async function addDiscovered(cand: MediaProfile) {
		scanError = '';
		successNote = '';
		try {
			const clean: Record<string, unknown> = { ...cand };

			delete clean.already_configured;
			delete clean.label;
			await mediaDefaultsStore.addProfile(clean);
			discovered = discovered.map((d) =>
				d.id === cand.id ? { ...d, already_configured: true } : d
			);
			successNote = `Added "${cand.id}".`;
			syncSelectedProfile();
		} catch (e) {
			scanError = e instanceof Error ? e.message : String(e);
		}
	}

	async function addAllDiscovered() {
		for (const cand of discovered.filter((d) => !d.already_configured)) {
			await addDiscovered(cand);
		}
	}

	async function onUploadRef(fieldKey: string, kind: 'image' | 'audio', ev: Event) {
		const input = ev.currentTarget as HTMLInputElement;
		const file = input.files?.[0];

		input.value = '';

		if (!file) return;

		uploadingField = fieldKey;
		error = '';
		try {
			const ref = await mediaDefaultsStore.uploadReference(file, kind);

			fields = { ...fields, [fieldKey]: ref.path };
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		} finally {
			uploadingField = '';
		}
	}

	async function onProfileChange() {
		if (!profile || profile.valid === false || !activeAction) return;

		try {
			await mediaDefaultsStore.setDefault(activeAction.capability, profile.id);
			error = '';
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		}
	}

	async function submit(replaySeed?: number, variation = false) {
		const reuse = replaySeed !== undefined || variation;
		const source = reuse
			? lastRequest
			: activeAction
				? { action: activeAction, profile: selected, prompt, values: {} }
				: null;

		if (!source || submitting || !source.action) return;

		const chosen = profiles.find((p) => p.id === source.profile);

		if (!chosen || chosen.valid === false || status.recovery_required === true) return;

		if (!reuse) {
			const vErr = mediaValidateActionFields(source.action, source.prompt, fields);

			if (vErr) {
				error = vErr;

				return;
			}
		}

		try {
			let chosenSeed: number | undefined;

			if (replaySeed !== undefined) chosenSeed = replaySeed;
			else if (!variation && seed.trim()) {
				chosenSeed = Number(seed);

				if (!Number.isSafeInteger(chosenSeed) || chosenSeed < 0) {
					throw new Error('Enter a nonnegative integer seed or leave it blank.');
				}
			}

			if (chosenSeed === undefined) {
				const random = new Uint32Array(1);

				crypto.getRandomValues(random);
				chosenSeed = random[0] & 0x7fffffff;
			}

			const values = reuse ? source.values : mediaOptions(fields, chosen.kind);
			const params = mediaRequest(source.profile, source.prompt, {
				replay: replaySeed !== undefined,
				seed: chosenSeed,
				values
			});

			// Explicit action + capability routing — never bypasses S2V or LTX checks!
			params.action = source.action.id;
			params.capability = source.action.capability;
			submitting = true;
			const answer = await RuntimeService.postOp(source.action.op, params);
			const id = mediaReceipt(answer);

			if (!id) throw new Error(String(mediaRecord(answer).error || 'Generation was refused.'));

			lastRequest = {
				action: source.action,
				profile: source.profile,
				prompt: source.prompt,
				values
			};
			jobId = id;
			lastJobId = id;
			error = '';
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		} finally {
			submitting = false;
		}
	}
</script>

<div class="space-y-5">
	<div class="flex items-start justify-between gap-3">
		<p class="text-body-sm text-muted-foreground">
			Configure media model profiles, scan local model folders, upload reference images/audio, and
			run direct generation through <code>/v1/runtime</code>.
		</p>

		<Button disabled={loading} onclick={() => void refresh()} size="sm" variant="outline"
			>Refresh</Button
		>
	</div>

	{#if error || serviceError}
		<p class="text-caption text-destructive" role="alert">{error || serviceError}</p>
	{/if}

	{#if successNote}
		<p class="text-caption text-emerald-600 dark:text-emerald-400" role="status">{successNote}</p>
	{/if}

	{#if loading}
		<p class="text-body-sm text-muted-foreground" role="status">Reading media settings…</p>
	{:else}
		<!-- Service & package-owned worker status -->
		<div class="space-y-2 rounded-md border border-divider p-3">
			<h3 class="text-label">Service status</h3>

			<p class="text-caption text-muted-foreground">
				{status.active_job_id
					? 'Generation active (profile editing paused)'
					: 'No active generation'}
				{#if statusQueueLength > 0}
					· {statusQueueLength} queued job{statusQueueLength === 1 ? '' : 's'}
				{/if}
			</p>

			{#if mediaDefaultsStore.workerInfo}
				{@const wi = mediaDefaultsStore.workerInfo}
				<div class="space-y-0.5 text-caption text-muted-foreground">
					<p>Config: <code>{wi.config_path}</code></p>

					<p>
						Media worker: <code>{wi.worker_path}</code>
						({wi.worker_exists ? 'found' : 'missing'}) · Audio worker:
						<code>{wi.audio_worker_path}</code>
						({wi.audio_worker_exists ? 'found' : 'missing'})
					</p>

					<p>Output root: <code>{wi.output_root}</code> (server-owned)</p>

					{#if wi.model_catalog_path}
						<p>Model catalog: <code>{wi.model_catalog_path}</code> (server-owned)</p>
					{/if}
				</div>
			{/if}

			{#if mediaDefaultsStore.policy}
				{@const policy = mediaDefaultsStore.policy}
				<div
					class="space-y-0.5 text-caption text-muted-foreground"
					data-testid="media-resource-policy"
				>
					<p>
						Queue: {statusQueueLength} waiting · {#if policy.queue.max_jobs > 0}max {policy.queue
								.max_jobs}{:else}no depth limit{/if} · {policy.queue.max_concurrent}
						job{policy.queue.max_concurrent === 1 ? '' : 's'} active at once
					</p>

					<p>
						{#if policy.retention.max_jobs === 0 && policy.retention.max_age_hours <= 0 && policy.retention.max_total_bytes <= 0}
							Retention: all jobs kept (no automatic pruning)
						{:else}
							Retention: {#if policy.retention.max_jobs > 0}keep {policy.retention.max_jobs} job{policy
									.retention.max_jobs === 1
									? ''
									: 's'}{:else}no job-count cap{/if}

							{#if policy.retention.max_age_hours > 0}
								· max age {policy.retention.max_age_hours} h{/if}

							{#if policy.retention.max_total_bytes > 0}
								· max {(policy.retention.max_total_bytes / 1073741824).toFixed(2)} GiB{/if}
						{/if}
					</p>

					{#if policy.limits.max_output_bytes_per_job > 0}
						<p>
							Per-job output limit: {(policy.limits.max_output_bytes_per_job / 1073741824).toFixed(
								2
							)} GiB
						</p>
					{/if}

					{#if policy.limits.min_free_disk_bytes > 0}
						<p>
							Minimum free disk reserve: {(policy.limits.min_free_disk_bytes / 1073741824).toFixed(
								2
							)} GiB
						</p>
					{/if}
				</div>
			{/if}

			{#if status.recovery_required === true}
				<p class="text-caption text-destructive" role="alert">
					Agent restoration requires recovery. Media generation is paused until the runtime
					recovers.
				</p>
			{/if}
		</div>

		<!-- Model folder discovery -->
		<div class="space-y-3 rounded-md border border-divider p-3" data-testid="media-model-scan">
			<div class="flex flex-wrap items-center justify-between gap-2">
				<h3 class="text-label">Discover model bundles</h3>

				<Button onclick={() => openAddEditor()} size="sm" variant="outline">
					<Plus class={ICON_CLASS_SM} />
					Add profile manually
				</Button>
			</div>

			<div class="flex flex-wrap gap-2">
				<input
					bind:value={scanDir}
					aria-label="Model folder to scan"
					class="min-w-0 flex-1 rounded-md border border-divider bg-background px-2 py-1.5 text-caption"
					placeholder="Folder containing .gguf / .safetensors model files (e.g. D:\models)"
					type="text"
				/>

				<Button disabled={scanning} onclick={() => void runScan()} size="sm" variant="outline">
					<FolderSearch class={ICON_CLASS_SM} />
					{scanning ? 'Scanning…' : 'Scan folder'}
				</Button>
			</div>

			{#if scanError}
				<p class="text-caption text-destructive" role="alert">{scanError}</p>
			{/if}

			{#if scannedFilesCount !== null}
				<p class="text-caption text-muted-foreground">
					Scanned {scannedFilesCount} model file(s), found {discovered.length} bundle(s).
				</p>
			{/if}

			{#if discovered.length > 0}
				<div class="space-y-2">
					{#if discovered.some((d) => !d.already_configured)}
						<Button onclick={() => void addAllDiscovered()} size="sm" variant="outline">
							Add all discovered ({discovered.filter((d) => !d.already_configured).length})
						</Button>
					{/if}

					{#each discovered as cand (cand.id)}
						<div
							class="flex items-start justify-between gap-3 rounded-md border border-divider px-3 py-2 text-caption"
						>
							<div class="min-w-0 flex-1">
								<p class="truncate font-medium">{cand.id}</p>

								<p class="break-words text-muted-foreground">
									{cand.label ?? cand.family} · {(cand.capabilities ?? [])
										.map((c) => MEDIA_CAPABILITY_LABELS[c] ?? c)
										.join(', ')}
								</p>
							</div>

							<Button
								class="shrink-0"
								disabled={cand.already_configured === true || serviceBusy}
								onclick={() => void addDiscovered(cand)}
								size="sm"
								variant="outline"
							>
								{cand.already_configured ? 'Added' : 'Add profile'}
							</Button>
						</div>
					{/each}
				</div>
			{/if}
		</div>

		<!-- Profile editor (add/edit) -->
		{#if editorOpen && activeSchema}
			<div
				class="space-y-3 rounded-md border border-divider bg-muted/20 p-3"
				data-testid="media-profile-editor"
			>
				<h3 class="text-label">
					{editingOriginalId ? `Edit profile: ${editingOriginalId}` : 'Add media profile'}
				</h3>

				{#if editorError}
					<p class="text-caption text-destructive" role="alert">{editorError}</p>
				{/if}

				<div class="grid gap-2 sm:grid-cols-2">
					<label class="block space-y-1 text-caption">
						<span>Profile ID</span>

						<input
							bind:value={editorId}
							class="w-full rounded-md border border-divider bg-background px-2 py-1.5"
							placeholder="flux2-klein-9b"
							type="text"
						/>
					</label>

					<label class="block space-y-1 text-caption">
						<span>Model family</span>

						<select
							bind:value={editorFamily}
							class="w-full rounded-md border border-divider bg-background px-2 py-1.5"
							onchange={() => {
								const next = schemas.find((s) => s.family === editorFamily);
								if (!editingOriginalId) editorBackend = defaultBackendForSchema(next);

								if (next?.defaults && !editingOriginalId) {
									const defs: Record<string, string> = {};

									for (const [k, v] of Object.entries(next.defaults)) defs[k] = String(v);
									editorDefaults = defs;
									editorInterpPackaged = mediaInterpPackagedFromDefaults(defs);
								}

								if (next && !editingOriginalId) {
									const placement: Record<string, string> = {};

									for (const [k, v] of Object.entries(next.placement ?? {})) {
										if (
											(k === 'max_vram_bytes' || k === 'max_ram_bytes') &&
											typeof v === 'number'
										) {
											placement[k === 'max_vram_bytes' ? 'max_vram_gib' : 'max_ram_gib'] = String(
												Math.round((v / 1073741824) * 100) / 100
											);
										} else {
											placement[k] = String(v);
										}
									}
									editorPlacement = placement;
								}
							}}
						>
							{#each schemas as s (s.family)}
								<option value={s.family}>{s.label}</option>
							{/each}
						</select>
					</label>
				</div>

				<p class="text-caption text-muted-foreground">
					Capability: {activeSchema.capabilities
						.map((c) => MEDIA_CAPABILITY_LABELS[c] ?? c)
						.join(', ')}
				</p>

				{#if activeSchema.kind === 'audio' || activeSchema.kind === 'speech' || activeSchema.kind === 'stt'}
					<label class="block space-y-1 text-caption">
						<span>Compute backend</span>

						<select
							bind:value={editorBackend}
							class="w-full rounded-md border border-divider bg-background px-2 py-1.5"
							disabled={activeSchema.kind === 'stt'}
						>
							<option value="cpu">CPU (recommended — never parks the GPU)</option>
							{#if activeSchema.kind !== 'stt'}
								<option value="hip">HIP gfx1030 (GPU)</option>
							{/if}
						</select>
					</label>
				{/if}

				<div class="space-y-2">
					{#each activeSchema.required_fields as rk (rk)}
						<label class="block space-y-1 text-caption">
							<span>{FIELD_LABELS[rk] ?? rk} <span class="text-destructive">*</span></span>

							<input
								bind:value={editorPaths[rk]}
								class="w-full rounded-md border border-divider bg-background px-2 py-1.5 font-mono text-caption"
								placeholder="D:\...\model.gguf"
								type="text"
							/>
						</label>
					{/each}
				</div>

				<details class="text-caption">
					<summary class="cursor-pointer text-muted-foreground"
						>Placement &amp; resource controls</summary
					>

					<div class="mt-2 grid gap-2 sm:grid-cols-2" data-testid="media-placement-fields">
						<label class="block space-y-0.5">
							<span>Params backend (e.g. diffusion=disk,te=disk)</span>

							<input
								bind:value={editorPlacement.params_backend}
								class="w-full rounded-md border border-divider bg-background px-2 py-1 font-mono"
								placeholder="auto-fit"
								type="text"
							/>
						</label>

						<label class="block space-y-0.5">
							<span>Segmented compute</span>

							<select
								bind:value={editorPlacement.segmented_compute}
								class="w-full rounded-md border border-divider bg-background px-2 py-1"
							>
								<option value="">default (auto)</option>

								<option value="auto">auto</option>

								<option value="on">on</option>

								<option value="off">off</option>
							</select>
						</label>

						<label class="block space-y-0.5">
							<span>Max VRAM (GiB, blank = worker default)</span>

							<input
								bind:value={editorPlacement.max_vram_gib}
								class="w-full rounded-md border border-divider bg-background px-2 py-1"
								inputmode="decimal"
								placeholder="15"
								type="text"
							/>
						</label>

						<label class="block space-y-0.5">
							<span>Max system RAM (GiB, blank = worker default; 0 = unlimited)</span>

							<input
								bind:value={editorPlacement.max_ram_gib}
								class="w-full rounded-md border border-divider bg-background px-2 py-1"
								inputmode="decimal"
								placeholder="6"
								type="text"
							/>
						</label>

						{#each PLACEMENT_BOOL_KEYS as bk (bk)}
							<label class="block space-y-0.5">
								<span>{bk.replaceAll('_', ' ')}</span>

								<select
									bind:value={editorPlacement[bk]}
									class="w-full rounded-md border border-divider bg-background px-2 py-1"
								>
									<option value="">default</option>

									<option value="true">true</option>

									<option value="false">false</option>
								</select>
							</label>
						{/each}
					</div>

					<p class="mt-1 text-caption text-muted-foreground">
						Limits are passed to the media worker with the profile; the runtime clamps VRAM/RAM
						budgets and validates them server-side.
					</p>
				</details>

				{#if activeSchema.kind === 'video'}
					<details class="text-caption" data-testid="interp-settings-section">
						<summary class="cursor-pointer text-muted-foreground"
							>Motion interpolation defaults</summary
						>

						<div class="mt-2 space-y-2">
							<label class="flex cursor-pointer items-center gap-2">
								<input
									checked={editorInterpEnabled}
									data-testid="interp-settings-toggle"
									onchange={(e) => {
										editorDefaults.latent_interp_2x = (e.currentTarget as HTMLInputElement).checked
											? 'true'
											: 'false';
									}}
									type="checkbox"
								/>
								<span
									>Motion interpolation 2× <span class="text-muted-foreground"
										>(double frame rate)</span
									></span
								>
							</label>

							{#if editorInterpEnabled}
								<div class="grid gap-2 sm:grid-cols-3">
									<label class="block space-y-0.5">
										<span>Mode</span>

										<select
											aria-label="Motion interpolation mode"
											bind:value={editorDefaults.latent_interp_mode}
											class="w-full rounded-md border border-divider bg-background px-2 py-1 text-caption"
											data-testid="interp-settings-mode"
										>
											{#each INTERP_MODES as [value, label] (value)}
												<option {value}>{label}</option>
											{/each}
										</select>
										<p class="text-muted-foreground">{INTERP_MODE_HINTS[editorInterpMode]}</p>
									</label>

									<label class="block space-y-0.5">
										<span
											>Blend: {editorDefaults.latent_interp_alpha ?? '0.7'} — {editorInterpAlphaWord}
											<span class="text-muted-foreground">(0 = pure motion, 1 = latent)</span></span
										>

										<input
											aria-label="Motion interpolation blend"
											class="w-full"
											data-testid="interp-settings-alpha"
											max="1"
											min="0"
											oninput={(e) => {
												editorDefaults.latent_interp_alpha = (
													e.currentTarget as HTMLInputElement
												).value;
											}}
											step="0.05"
											type="range"
											value={editorDefaults.latent_interp_alpha ?? '0.7'}
										/>
									</label>

									{#if editorInterpIsMotion}
										<label class="block space-y-0.5">
											<span>Flow scale</span>

											<select
												aria-label="Motion interpolation flow scale"
												bind:value={editorDefaults.interp_flow_scale}
												class="w-full rounded-md border border-divider bg-background px-2 py-1 text-caption"
												data-testid="interp-settings-flow-scale"
											>
												<option value="0.25">0.25 (fastest)</option>
												<option value="0.5">0.5</option>
												<option value="1">1.0 (full resolution)</option>
											</select>
										</label>
									{/if}
								</div>

								{#if editorInterpMode === 'rife_hip'}
									<div class="space-y-2">
										<label class="flex cursor-pointer items-center gap-2">
											<input
												bind:checked={editorInterpPackaged}
												data-testid="interp-settings-rife-packaged"
												onchange={() => {
													if (editorInterpPackaged) editorDefaults.interp_rife_weights = '';
												}}
												type="checkbox"
											/>
											<span
												>Use packaged RIFE weights <span class="text-muted-foreground"
													>(shipped with the runtime — recommended)</span
												></span
											>
										</label>

										{#if !editorInterpPackaged}
											<label class="block space-y-0.5">
												<span>RIFE weights (.packed) <span class="text-destructive">*</span></span>

												<input
													bind:value={editorDefaults.interp_rife_weights}
													class="w-full rounded-md border border-divider bg-background px-2 py-1 font-mono text-caption"
													data-testid="interp-settings-rife-weights"
													placeholder="Absolute path on the server, e.g. D:\weights\rife-4.25.packed"
													type="text"
												/>
												<span class="text-muted-foreground"
													>Packed by tools/pack_rife_weights.py; required for a custom weights file.</span
												>
											</label>
										{/if}
									</div>
								{/if}
							{/if}
						</div>
					</details>
				{/if}

				<details class="text-caption">
					<summary class="cursor-pointer text-muted-foreground">Profile defaults</summary>

					<div class="mt-2 grid gap-2 sm:grid-cols-3">
						{#each Object.keys(activeSchema.defaults ?? {}).filter((dk) => !MEDIA_INTERP_KEYS.includes(dk)) as dk (dk)}
							<label class="block space-y-0.5">
								<span>{OPTION_LABELS[dk] ?? dk}</span>

								<input
									bind:value={editorDefaults[dk]}
									class="w-full rounded-md border border-divider bg-background px-2 py-1"
									type="text"
								/>
							</label>
						{/each}
					</div>
				</details>

				<div class="flex gap-2">
					<Button
						disabled={editorBusy || !editorId.trim()}
						onclick={() => void saveProfile()}
						size="sm"
					>
						{editorBusy ? 'Saving…' : editingOriginalId ? 'Save changes' : 'Add profile'}
					</Button>

					<Button
						disabled={editorBusy}
						onclick={() => {
							editorOpen = false;
						}}
						size="sm"
						variant="outline"
					>
						Cancel
					</Button>
				</div>
			</div>
		{/if}

		<!-- Configured profiles list -->
		{#if profiles.length > 0}
			<div class="space-y-2 rounded-md border border-divider p-3">
				<h3 class="text-label">Configured profiles ({profiles.length})</h3>

				{#each profiles as p (p.id)}
					<div
						class="flex items-start justify-between gap-3 rounded-md border border-divider px-3 py-2 text-caption"
					>
						<div class="min-w-0 flex-1 space-y-0.5">
							<p class="truncate font-medium">{profileLabel(p)}</p>

							{#if p.valid === false}
								<p class="text-destructive">{String(p.error ?? 'Invalid profile.')}</p>
							{:else}
								<p class="text-muted-foreground">
									{String(p.family ?? p.kind)} · {p.backend === 'cpu'
										? 'CPU'
										: `${String(p.backend ?? 'hip').toUpperCase()} ${String(p.architecture ?? '')}`.trim()}
								</p>

								{#if p.placement && typeof p.placement === 'object'}
									{@const summary = formatPlacementSummary(p.placement)}
									{#if summary}
										<p class="break-words text-muted-foreground">{summary}</p>
									{/if}
								{/if}
							{/if}
						</div>

						<div class="flex shrink-0 gap-1">
							<Button
								aria-label="Edit {p.id}"
								disabled={serviceBusy}
								onclick={() => openEditEditor(p)}
								size="sm"
								variant="ghost"
							>
								<Pencil class={ICON_CLASS_SM} />
							</Button>

							<Button
								aria-label="Remove {p.id}"
								disabled={serviceBusy}
								onclick={() => void deleteProfile(p.id)}
								size="sm"
								variant="ghost"
							>
								<Trash2 class={ICON_CLASS_SM} />
							</Button>
						</div>
					</div>
				{/each}
			</div>
		{:else}
			<div class="flex flex-wrap items-center gap-2 rounded-md border border-divider p-3">
				<p class="min-w-0 flex-1 text-body-sm text-muted-foreground">
					No media profiles are configured yet. Scan your models folder or click <strong
						>Add profile manually</strong
					>.
				</p>

				<Button disabled={scanning} onclick={() => void scanMyModelsFolder()} size="sm">
					<FolderSearch class={ICON_CLASS_SM} />
					{scanning ? 'Scanning…' : 'Scan my models folder'}
				</Button>

				<Button onclick={() => openAddEditor()} size="sm" variant="outline">
					<Plus class={ICON_CLASS_SM} />
					Add profile manually
				</Button>
			</div>
		{/if}

		<!-- Action-explicit direct generation tester -->
		{#if profiles.length > 0 && activeAction}
			<div class="space-y-3 rounded-md border border-divider p-3">
				<h3 class="text-label">Run direct generation</h3>

				<div class="grid gap-2 sm:grid-cols-2">
					<label class="block space-y-1 text-label">
						<span>Action</span>

						<select
							bind:value={selectedActionId}
							class="w-full rounded-md border border-divider bg-background p-2"
							onchange={() => syncSelectedProfile()}
						>
							{#each actions as act (act.id)}
								<option value={act.id}>{act.label}</option>
							{/each}
						</select>
					</label>

					<label class="block space-y-1 text-label">
						<span>Profile</span>

						<select
							bind:value={selected}
							class="w-full rounded-md border border-divider bg-background p-2"
							onchange={() => void onProfileChange()}
						>
							{#if compatibleProfiles.length === 0}
								<option value="">No compatible profile</option>
							{:else}
								{#each compatibleProfiles as p (p.id)}
									<option disabled={p.valid === false} value={p.id}>{profileLabel(p)}</option>
								{/each}
							{/if}
						</select>
					</label>
				</div>

				<label class="block space-y-1 text-label">
					<span>Prompt</span>

					<textarea
						bind:value={prompt}
						class="min-h-24 w-full rounded-md border border-divider bg-background p-2"
					></textarea>
				</label>

				<!-- Reference file upload/picker for actions supporting reference_image / ref_audio -->
				{#each ['reference_image', 'ref_audio'].filter((k) => activeAction.required_fields.includes(k) || activeAction.optional_fields.includes(k)) as refKey (refKey)}
					{@const refKind = refKey === 'ref_audio' ? 'audio' : 'image'}
					{@const refPool = refKind === 'audio' ? audioRefs : imageRefs}
					<div class="space-y-1 text-caption">
						<span>
							{OPTION_LABELS[refKey] ?? refKey}
							{#if activeAction.required_fields.includes(refKey)}<span class="text-destructive">
									*</span
								>{/if}
						</span>

						<div class="flex flex-wrap gap-2">
							<label
								class="inline-flex cursor-pointer items-center gap-1 rounded-md border border-divider px-2.5 py-1 hover:bg-muted"
							>
								<Upload class={ICON_CLASS_SM} />

								<span
									>{uploadingField === refKey
										? 'Uploading…'
										: `Upload ${refKind === 'audio' ? 'WAV' : 'image'}`}</span
								>

								<input
									accept={refKind === 'audio' ? '.wav,audio/wav' : 'image/*'}
									class="hidden"
									onchange={(e) => void onUploadRef(refKey, refKind, e)}
									type="file"
								/>
							</label>

							{#if refPool.length > 0}
								<select
									aria-label="Choose uploaded {refKind}"
									class="min-w-0 flex-1 rounded-md border border-divider bg-background px-2 py-1"
									onchange={(e) => {
										fields = { ...fields, [refKey]: (e.currentTarget as HTMLSelectElement).value };
									}}
									value={fields[refKey] ?? ''}
								>
									<option value="">Choose uploaded {refKind}…</option>

									{#each refPool as item (item.path)}
										<option value={item.path}>{item.filename}</option>
									{/each}
								</select>
							{/if}
						</div>

						<input
							bind:value={fields[refKey]}
							class="w-full rounded-md border border-divider bg-background px-2 py-1 font-mono text-caption"
							placeholder="Uploaded path or approved server path"
							type="text"
						/>
					</div>
				{/each}

				<label class="block space-y-1 text-label">
					<span>Seed (optional)</span>

					<input
						bind:value={seed}
						class="w-full rounded-md border border-divider bg-background p-2"
						inputmode="numeric"
						type="text"
					/>
				</label>

				<details class="space-y-2">
					<summary class="cursor-pointer text-label">Generation options</summary>

					<p class="text-caption text-muted-foreground">
						Leave fields blank to use the profile defaults.
					</p>

					<div class="grid gap-2 sm:grid-cols-3">
						{#each activeAction.optional_fields.filter((k) => !['reference_image', 'ref_audio', 'seed', ...MEDIA_INTERP_KEYS].includes(k)) as key (key)}
							<label class="block space-y-1 text-caption">
								<span>{OPTION_LABELS[key] ?? key}</span>

								<input
									bind:value={fields[key]}
									class="w-full rounded-md border border-divider bg-background p-1.5"
									type="text"
								/>
							</label>
						{/each}
					</div>
				</details>

				<Button
					disabled={submitting ||
						!prompt.trim() ||
						!profile ||
						profile.valid === false ||
						status.recovery_required === true}
					onclick={() => void submit()}
				>
					{activeAction.label}
				</Button>
			</div>
		{/if}
	{/if}

	{#if Object.keys(mediaRecord(status.jobs)).length}
		<details class="space-y-2">
			<summary class="cursor-pointer text-label"
				>Generation jobs ({Object.keys(mediaRecord(status.jobs)).length})</summary
			>

			<div class="flex flex-wrap gap-2">
				{#each Object.entries(mediaRecord(status.jobs)) as [id, item] (id)}
					<Button
						onclick={() => {
							jobId = id;
						}}
						size="sm"
						variant="outline"
					>
						{id.slice(0, 8)} · {String(
							mediaRecord(item).capability ?? mediaRecord(item).kind ?? ''
						)} · {String(mediaRecord(item).state ?? 'unknown')}
					</Button>
				{/each}
			</div>
		</details>
	{/if}

	{#if jobId}
		{#key jobId}
			<MediaJob
				{jobId}
				onReplay={jobId === lastJobId ? (s) => void submit(s) : undefined}
				onVariation={jobId === lastJobId ? () => void submit(undefined, true) : undefined}
			/>
		{/key}
	{/if}
</div>

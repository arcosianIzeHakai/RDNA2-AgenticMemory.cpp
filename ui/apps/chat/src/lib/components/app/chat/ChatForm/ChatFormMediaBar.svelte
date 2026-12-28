<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { AudioLines, Clapperboard, Film, Image, Music, Settings, Upload, X } from '@lucide/svelte';
	import { ICON_CLASS_SM, SETTINGS_SECTION_SLUGS } from '#lib/constants/index.ts';
	import { uiStore } from '#lib/stores/index.ts';
	import { mediaDefaultsStore } from '#lib/stores/media-defaults.svelte.ts';
	import { type MediaAction,mediaProfilesForCapability } from '#lib/utils/media-generation.mjs';
	import { onMount } from 'svelte';

	interface Props {
		action: MediaAction;
		profileId: string;
		fields: Record<string, string>;
		seed: string;
		error: string;
		submitting: boolean;
		onProfileChange: (profileId: string) => void;
		onFieldChange: (key: string, value: string) => void;
		onSeedChange: (value: string) => void;
		onSetDefault: () => void;
		onCancel: () => void;
	}

	let {
		action,
		error,
		fields,
		onCancel,
		onFieldChange,
		onProfileChange,
		onSeedChange,
		onSetDefault,
		profileId,
		seed,
		submitting
	}: Props = $props();

	let uploadingKey = $state('');
	let uploadError = $state('');

	const FIELD_LABELS: Record<string, string> = {
		duration_seconds: 'Duration (s)',
		fps: 'FPS',
		guidance: 'Guidance',
		height: 'Height',
		instruct: 'Style instruction',
		interp_flow_scale: 'Flow scale',
		interp_rife_weights: 'RIFE weights (.packed)',
		language: 'Language',
		latent_interp_2x: 'Motion interpolation 2×',
		latent_interp_alpha: 'Blend',
		latent_interp_mode: 'Motion mode',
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

	const matchingProfiles = $derived(
		mediaProfilesForCapability(mediaDefaultsStore.profiles, action.capability)
	);
	const validProfiles = $derived(matchingProfiles.filter((p) => p.valid !== false));
	const requiredExtra = $derived(action.required_fields.filter((k) => k !== 'prompt'));
	const optionalFields = $derived(
		action.optional_fields.filter((k) => k !== 'seed' && !requiredExtra.includes(k))
	);
	const isCurrentDefault = $derived(
		Boolean(profileId) && mediaDefaultsStore.get(action.capability) === profileId
	);
	const imageRefs = $derived(mediaDefaultsStore.references.filter((r) => r.kind === 'image'));
	const audioRefs = $derived(mediaDefaultsStore.references.filter((r) => r.kind === 'audio'));
	const INTERP_KEYS = ['latent_interp_2x', 'latent_interp_alpha', 'latent_interp_mode', 'interp_flow_scale', 'interp_rife_weights'];
	const genericOptionalFields = $derived(optionalFields.filter((k) => !INTERP_KEYS.includes(k)));
	const isVideoAction = $derived(
		action.capability === 'video' ||
		action.capability === 'video_audio_conditioned' ||
		action.capability === 'video_audio_joint'
	);
	const interpEnabled = $derived(fields.latent_interp_2x === 'true');
	const interpMode = $derived(fields.latent_interp_mode || 'slerp');
	const interpIsMotion = $derived(['block_flow', 'dis_flow', 'fsr3_of', 'rife_hip'].includes(interpMode));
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
	const interpAlphaWord = $derived.by(() => {
		const v = Number(fields.latent_interp_alpha ?? '0.7');
		return v < 0.34 ? 'mostly motion' : v <= 0.8 ? 'balanced' : 'mostly latent blend';
	});
	const interpPackaged = $derived(fields.interp_rife_weights_packaged !== 'false');

	onMount(() => {
		void mediaDefaultsStore.refreshReferences().catch(() => []);
	});

	async function handleUpload(key: string, kind: 'image' | 'audio', ev: Event) {
		const input = ev.currentTarget as HTMLInputElement;
		const file = input.files?.[0];

		input.value = '';

		if (!file) return;

		uploadingKey = key;
		uploadError = '';
		try {
			const ref = await mediaDefaultsStore.uploadReference(file, kind);

			onFieldChange(key, ref.path);
		} catch (e) {
			uploadError = e instanceof Error ? e.message : String(e);
		} finally {
			uploadingKey = '';
		}
	}

	function openMediaSettings() {
		uiStore.openSettingsSection(SETTINGS_SECTION_SLUGS.MEDIA);
	}
</script>

<div
	class="mx-3 mt-2 mb-1 space-y-2 rounded-xl border border-divider bg-muted/40 px-3 py-2 text-body-sm"
	data-action-id={action.id}
	data-testid="media-composer-bar"
>
	<div class="flex flex-wrap items-center gap-2">
		<span class="inline-flex items-center gap-1.5 rounded-full bg-background px-2.5 py-0.5 text-label">
			{#if action.capability === 'image'}
				<Image class={ICON_CLASS_SM} />
			{:else if action.capability === 'video'}
				<Clapperboard class={ICON_CLASS_SM} />
			{:else if action.capability === 'video_audio_conditioned' || action.capability === 'video_audio_joint'}
				<Film class={ICON_CLASS_SM} />
			{:else if action.capability === 'audio'}
				<Music class={ICON_CLASS_SM} />
			{:else}
				<AudioLines class={ICON_CLASS_SM} />
			{/if}

			<span>{action.label}</span>

			{#if interpEnabled}
				<span class="rounded-full bg-muted px-2 py-0.5 text-label text-muted-foreground">2× · {interpMode} · blend {fields.latent_interp_alpha ?? '0.7'}</span>
			{/if}
		</span>

		{#if validProfiles.length > 0}
			<select
				aria-label="Media profile"
				class="max-w-56 rounded-md border border-divider bg-background px-2 py-0.5 text-caption"
				disabled={submitting}
				onchange={(e) => onProfileChange((e.currentTarget as HTMLSelectElement).value)}
				value={profileId}
			>
				{#each matchingProfiles as prof (prof.id)}
					<option disabled={prof.valid === false} value={prof.id}>
						{prof.id}{prof.valid === false ? ' (invalid)' : ''}
					</option>
				{/each}
			</select>

			{#if !isCurrentDefault && profileId}
				<Button
					disabled={submitting}
					onclick={onSetDefault}
					size="sm"
					type="button"
					variant="ghost"
				>
					Set default
				</Button>
			{/if}
		{:else}
			<span class="text-caption text-destructive">
				No profile for {action.label.toLowerCase()}.
			</span>

			<Button
				onclick={openMediaSettings}
				size="sm"
				type="button"
				variant="outline"
			>
				<Settings class={ICON_CLASS_SM} />
				Set up a model
			</Button>
		{/if}

		<span class="ml-auto text-caption text-muted-foreground">Direct · no LLM</span>

		<Button
			aria-label="Cancel media mode"
			class="size-6 p-0"
			disabled={submitting}
			onclick={onCancel}
			size="sm"
			type="button"
			variant="ghost"
		>
			<X class={ICON_CLASS_SM} />
		</Button>
	</div>

	{#if requiredExtra.length > 0}
		<div class="grid gap-2 sm:grid-cols-2">
			{#each requiredExtra as key (key)}
				{@const refKind = key === 'ref_audio' ? 'audio' : 'image'}
				{@const refPool = refKind === 'audio' ? audioRefs : imageRefs}
				<div class="space-y-1 text-caption">
					<span>{FIELD_LABELS[key] ?? key} <span class="text-destructive">*</span></span>

					<div class="flex flex-wrap gap-1.5">
						<label class="inline-flex cursor-pointer items-center gap-1 rounded-md border border-divider bg-background px-2 py-1 hover:bg-muted">
							<Upload class={ICON_CLASS_SM} />

							<span>{uploadingKey === key ? 'Uploading…' : `Upload ${refKind === 'audio' ? 'WAV' : 'image'}`}</span>

							<input
								accept={refKind === 'audio' ? '.wav,audio/wav' : 'image/*'}
								class="hidden"
								disabled={submitting}
								onchange={(e) => void handleUpload(key, refKind, e)}
								type="file"
							/>
						</label>

						{#if refPool.length > 0}
							<select
								aria-label="Pick uploaded {refKind}"
								class="min-w-0 flex-1 rounded-md border border-divider bg-background px-1.5 py-1 text-caption"
								disabled={submitting}
								onchange={(e) => onFieldChange(key, (e.currentTarget as HTMLSelectElement).value)}
								value={fields[key] ?? ''}
							>
								<option value="">Uploaded…</option>

								{#each refPool as item (item.path)}
									<option value={item.path}>{item.filename}</option>
								{/each}
							</select>
						{/if}
					</div>

					{#if fields[key]}
						<p class="truncate font-mono text-caption text-muted-foreground" title={fields[key]}>
							{fields[key].split(/[\\/]/).pop()}
						</p>
					{/if}
				</div>
			{/each}
		</div>
	{/if}

	<details class="text-caption">
		<summary class="cursor-pointer text-muted-foreground">Options</summary>

		<div class="mt-2 grid gap-2 sm:grid-cols-3">
			<label class="block space-y-0.5">
				<span>Seed (optional)</span>

				<input
					class="w-full rounded-md border border-divider bg-background px-2 py-1 text-caption"
					disabled={submitting}
					inputmode="numeric"
					oninput={(e) => onSeedChange((e.currentTarget as HTMLInputElement).value)}
					type="text"
					value={seed}
				/>
			</label>

			{#each genericOptionalFields as key (key)}
				{#if key === 'reference_image' || key === 'ref_audio'}
					{@const refKind = key === 'ref_audio' ? 'audio' : 'image'}
					{@const refPool = refKind === 'audio' ? audioRefs : imageRefs}
					<div class="space-y-1">
						<span>{FIELD_LABELS[key] ?? key}</span>

						<div class="flex gap-1">
							<label class="inline-flex cursor-pointer items-center gap-1 rounded-md border border-divider bg-background px-2 py-1 hover:bg-muted">
								<Upload class={ICON_CLASS_SM} />

								<span>{uploadingKey === key ? '…' : 'Upload'}</span>

								<input
									accept={refKind === 'audio' ? '.wav,audio/wav' : 'image/*'}
									class="hidden"
									disabled={submitting}
									onchange={(e) => void handleUpload(key, refKind, e)}
									type="file"
								/>
							</label>

							{#if refPool.length > 0}
								<select
									class="min-w-0 flex-1 rounded-md border border-divider bg-background px-1.5 py-1 text-caption"
									onchange={(e) => onFieldChange(key, (e.currentTarget as HTMLSelectElement).value)}
									value={fields[key] ?? ''}
								>
									<option value="">None</option>

									{#each refPool as item (item.path)}
										<option value={item.path}>{item.filename}</option>
									{/each}
								</select>
							{/if}
						</div>
					</div>
				{:else}
					<label class="block space-y-0.5">
						<span>{FIELD_LABELS[key] ?? key}</span>

						<input
							class="w-full rounded-md border border-divider bg-background px-2 py-1 text-caption"
							disabled={submitting}
							oninput={(e) => onFieldChange(key, (e.currentTarget as HTMLInputElement).value)}
							type="text"
							value={fields[key] ?? ''}
						/>
					</label>
				{/if}
			{/each}
		</div>

		{#if isVideoAction}
			<div class="mt-3 space-y-2 border-t border-divider pt-2">
				<label class="flex cursor-pointer items-center gap-2">
					<input
						checked={interpEnabled}
						data-testid="interp-toggle"
						disabled={submitting}
						onchange={(e) => onFieldChange('latent_interp_2x', (e.currentTarget as HTMLInputElement).checked ? 'true' : 'false')}
						type="checkbox"
					/>
					<span>Motion interpolation 2× <span class="text-muted-foreground">(double frame rate)</span></span>
				</label>

				{#if interpEnabled}
					<div class="grid gap-2 sm:grid-cols-3">
						<label class="block space-y-0.5">
							<span>Mode</span>

							<select
								class="w-full rounded-md border border-divider bg-background px-2 py-1 text-caption"
								data-testid="interp-mode"
								disabled={submitting}
								onchange={(e) => onFieldChange('latent_interp_mode', (e.currentTarget as HTMLSelectElement).value)}
								value={interpMode}
							>
								{#each INTERP_MODES as [value, label] (value)}
									<option {value}>{label}</option>
								{/each}
							</select>
							<p class="text-muted-foreground">{INTERP_MODE_HINTS[interpMode]}</p>
						</label>

						<label class="block space-y-0.5">
							<span>Blend: {fields.latent_interp_alpha ?? '0.7'} — {interpAlphaWord} <span class="text-muted-foreground">(0 = pure motion, 1 = latent)</span></span>

							<input
								class="w-full"
								data-testid="interp-alpha"
								disabled={submitting}
								max="1"
								min="0"
								oninput={(e) => onFieldChange('latent_interp_alpha', (e.currentTarget as HTMLInputElement).value)}
								step="0.05"
								type="range"
								value={fields.latent_interp_alpha ?? '0.7'}
							/>
						</label>

						{#if interpIsMotion}
							<label class="block space-y-0.5">
								<span>Flow scale</span>

								<select
									class="w-full rounded-md border border-divider bg-background px-2 py-1 text-caption"
									data-testid="interp-flow-scale"
									disabled={submitting}
									onchange={(e) => onFieldChange('interp_flow_scale', (e.currentTarget as HTMLSelectElement).value)}
									value={fields.interp_flow_scale || '0.5'}
								>
									<option value="0.25">0.25 (fastest)</option>
									<option value="0.5">0.5</option>
									<option value="1">1.0 (full resolution)</option>
								</select>
							</label>
						{/if}
					</div>

					{#if interpMode === 'rife_hip'}
						<div class="space-y-2">
							<label class="flex cursor-pointer items-center gap-2">
								<input
									checked={interpPackaged}
									data-testid="interp-rife-packaged"
									disabled={submitting}
									onchange={(e) => onFieldChange('interp_rife_weights_packaged', (e.currentTarget as HTMLInputElement).checked ? 'true' : 'false')}
									type="checkbox"
								/>
								<span>Use packaged RIFE weights <span class="text-muted-foreground">(shipped with the runtime — recommended)</span></span>
							</label>

							{#if !interpPackaged}
								<label class="block space-y-0.5">
									<span>RIFE weights (.packed) <span class="text-destructive">*</span></span>

									<input
										class="w-full rounded-md border border-divider bg-background px-2 py-1 font-mono text-caption"
										data-testid="interp-rife-weights"
										disabled={submitting}
										oninput={(e) => onFieldChange('interp_rife_weights', (e.currentTarget as HTMLInputElement).value)}
										placeholder="Absolute path on the server, e.g. D:\weights\rife-4.25.packed"
										type="text"
										value={fields.interp_rife_weights ?? ''}
									/>
									<span class="text-muted-foreground">Packed by tools/pack_rife_weights.py; required for a custom weights file.</span>
								</label>
							{/if}
						</div>
					{/if}
				{/if}
			</div>
		{/if}
	</details>

	{#if error || uploadError}
		<p class="text-caption text-destructive" role="alert">{error || uploadError}</p>
	{/if}
</div>

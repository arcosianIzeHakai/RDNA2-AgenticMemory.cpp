<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { AudioLines, Clapperboard, Film, Image, Music, Settings, Upload, X } from '@lucide/svelte';
	import { onMount } from 'svelte';
	import { ICON_CLASS_SM, SETTINGS_SECTION_SLUGS } from '#lib/constants/index.ts';
	import { uiStore } from '#lib/stores/index.ts';
	import { mediaDefaultsStore } from '#lib/stores/media-defaults.svelte.ts';
	import { mediaProfilesForCapability, type MediaAction } from '#lib/utils/media-generation.mjs';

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
		reference_image: 'Reference image',
		ref_audio: 'Driving audio WAV',
		width: 'Width',
		height: 'Height',
		steps: 'Steps',
		guidance: 'Guidance',
		sampler: 'Sampler',
		scheduler: 'Scheduler',
		video_frames: 'Frames',
		fps: 'FPS',
		duration_seconds: 'Duration (s)',
		speaker: 'Speaker / voice',
		language: 'Language',
		instruct: 'Style instruction',
		negative_prompt: 'Negative prompt'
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
	data-testid="media-composer-bar"
	data-action-id={action.id}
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
		</span>

		{#if validProfiles.length > 0}
			<select
				aria-label="Media profile"
				class="max-w-56 rounded-md border border-divider bg-background px-2 py-0.5 text-caption"
				disabled={submitting}
				value={profileId}
				onchange={(e) => onProfileChange((e.currentTarget as HTMLSelectElement).value)}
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
								type="file"
								onchange={(e) => void handleUpload(key, refKind, e)}
							/>
						</label>
						{#if refPool.length > 0}
							<select
								aria-label="Pick uploaded {refKind}"
								class="min-w-0 flex-1 rounded-md border border-divider bg-background px-1.5 py-1 text-caption"
								disabled={submitting}
								value={fields[key] ?? ''}
								onchange={(e) => onFieldChange(key, (e.currentTarget as HTMLSelectElement).value)}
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
					type="text"
					value={seed}
					oninput={(e) => onSeedChange((e.currentTarget as HTMLInputElement).value)}
				/>
			</label>
			{#each optionalFields as key (key)}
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
									type="file"
									onchange={(e) => void handleUpload(key, refKind, e)}
								/>
							</label>
							{#if refPool.length > 0}
								<select
									class="min-w-0 flex-1 rounded-md border border-divider bg-background px-1.5 py-1 text-caption"
									value={fields[key] ?? ''}
									onchange={(e) => onFieldChange(key, (e.currentTarget as HTMLSelectElement).value)}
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
							type="text"
							value={fields[key] ?? ''}
							oninput={(e) => onFieldChange(key, (e.currentTarget as HTMLInputElement).value)}
						/>
					</label>
				{/if}
			{/each}
		</div>
	</details>

	{#if error || uploadError}
		<p class="text-caption text-destructive" role="alert">{error || uploadError}</p>
	{/if}
</div>

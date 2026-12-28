<script lang="ts">
	import { PresetsService } from '#lib/services/presets.service.ts';
	import { modelsStore } from '#lib/stores/index.ts';
	import {
		buildPresetPayload,
		defaultPresetDraft,
		PRESET_CACHE_TYPES,
		PRESET_DRAFT_MODEL_TYPES,
		PRESET_FLASH_ATTN,
		PRESET_LAZY_MODES,
		PRESET_LOAD_MODES,
		PRESET_SPEC_TYPES,
		PRESET_TOOL_CHOICES,
		presetToDraft,
		validatePresetDraft,
		type PresetDraft,
		type StoredPreset
	} from '#lib/utils/preset-editor.ts';
	import { onMount } from 'svelte';

	interface Props {
		class?: string;
	}

	let { class: className }: Props = $props();

	let presets = $state<StoredPreset[]>([]);
	let loading = $state(true);
	let loadError = $state('');
	let storeAvailable = $state(true);
	let editingId = $state<string | null>(null);
	let draft = $state<PresetDraft>(defaultPresetDraft());
	let fieldErrors = $state<Record<string, string>>({});
	let saveError = $state('');
	let busy = $state(false);
	let confirmDeleteId = $state<string | null>(null);
	let confirmRestoreId = $state<string | null>(null);
	let editingSource = $state('');

	type StringFieldKey = {
		[K in keyof PresetDraft]: PresetDraft[K] extends string ? K : never;
	}[keyof PresetDraft];

	const inputClass =
		'w-full rounded-md border border-divider bg-background px-2 py-1.5 text-body-sm';
	const labelClass = 'flex flex-col gap-1 text-body-sm';
	const hintClass = 'text-caption text-muted-foreground';

	async function load(): Promise<void> {
		loading = true;
		loadError = '';
		try {
			const result = await PresetsService.list();
			presets = result.presets;
			storeAvailable = result.store_available;
		} catch (error) {
			loadError =
				error instanceof Error
					? error.message
					: 'The preset list could not be loaded from this server.';
		} finally {
			loading = false;
		}
	}

	function startNew(): void {
		draft = defaultPresetDraft();
		fieldErrors = {};
		saveError = '';
		editingId = 'new';
	}

	function startEdit(preset: StoredPreset): void {
		draft = presetToDraft(preset);
		fieldErrors = {};
		saveError = '';
		editingId = preset.model_id;
		editingSource = preset.source ?? '';
	}

	function cancelEdit(): void {
		editingId = null;
		editingSource = '';
		fieldErrors = {};
		saveError = '';
	}

	async function save(): Promise<void> {
		const native = Number(draft.native_context_length) || 0;
		const errors = validatePresetDraft(draft, native);
		fieldErrors = errors;
		if (Object.keys(errors).length > 0) return;
		busy = true;
		saveError = '';
		try {
			const payload = buildPresetPayload(draft);
			if (editingId === 'new') {
				await PresetsService.create(payload);
			} else {
				await PresetsService.update(payload);
			}
			editingId = null;
			editingSource = '';
			await load();
			// Pick the saved preset up in the model selector list as well.
			void modelsStore.fetch().catch(() => undefined);
		} catch (error) {
			saveError =
				error instanceof Error ? error.message : 'The preset could not be saved.';
		} finally {
			busy = false;
		}
	}

	async function remove(preset: StoredPreset): Promise<void> {
		busy = true;
		saveError = '';
		try {
			await PresetsService.remove(preset.model_id);
			confirmDeleteId = null;
			confirmRestoreId = null;
			await load();
			void modelsStore.fetch().catch(() => undefined);
		} catch (error) {
			saveError =
				error instanceof Error ? error.message : 'The preset could not be deleted.';
		} finally {
			busy = false;
		}
	}

	onMount(() => {
		void load();
	});
</script>

{#snippet fieldError(key: string)}
	{#if fieldErrors[key]}
		<p class="text-caption text-fg-danger">{fieldErrors[key]}</p>
	{/if}
{/snippet}

{#snippet textField(label: string, key: StringFieldKey, hint?: string)}
	<label class={labelClass}>
		<span>{label}</span>
		<input bind:value={draft[key]} class={inputClass} />
		{#if hint}<span class={hintClass}>{hint}</span>{/if}
		{@render fieldError(key)}
	</label>
{/snippet}

<section aria-label="Model presets" class={['border-t border-divider pt-4', className]}>
	<div class="flex flex-wrap items-center gap-2">
		<div class="min-w-0 flex-1">
			<h2 class="text-body-sm font-medium">Model presets</h2>
			<p class="text-body-sm text-muted-foreground">
				Custom launch presets saved on this PC. They appear in the RDNA2 launcher and
				the model picker; built-in presets are read-only.
			</p>
		</div>
		<button
			aria-label="Create a new custom preset"
			class="rounded-md border border-divider px-3 py-1.5 text-body-sm font-medium"
			disabled={busy || editingId !== null}
			onclick={startNew}
			type="button"
		>
			New preset
		</button>
	</div>

	{#if !storeAvailable && !loadError}
		<p class="mt-2 text-body-sm text-muted-foreground">
			The preset store is not available on this server instance. Launch through the
			RDNA2 launcher to enable saving custom presets.
		</p>
	{/if}

	{#if loadError}
		<p class="mt-2 text-body-sm text-fg-danger" role="alert">{loadError}</p>
	{:else if loading}
		<p class="mt-2 text-body-sm text-muted-foreground">Loading presets…</p>
	{:else}
		<ul class="mt-3 flex flex-col gap-1" aria-label="Preset list">
			{#each presets as preset (preset.model_id)}
				<li class="flex flex-wrap items-center gap-2 rounded-md border border-divider px-3 py-2">
					<span class="min-w-0 flex-1 truncate text-body-sm" title={preset.model_id}>
						{preset.alias ?? preset.model_id}
					</span>
					{#if preset.source === 'custom-override'}
						<span class="rounded bg-muted px-1.5 py-0.5 text-caption">Custom override</span>
					{:else if preset.custom}
						<span class="rounded bg-muted px-1.5 py-0.5 text-caption">Custom</span>
					{:else}
						<span class="rounded bg-muted px-1.5 py-0.5 text-caption">Built-in</span>
					{/if}
					{#if preset.vision}<span class="text-caption text-muted-foreground">Vision</span>{/if}
					{#if preset.custom}
						<button
							aria-label={`Edit preset ${preset.model_id}`}
							class="rounded-md border border-divider px-2 py-1 text-caption font-medium"
							disabled={busy || editingId !== null}
							onclick={() => startEdit(preset)}
							type="button"
						>
							Edit
						</button>
						{#if preset.source === 'custom-override'}
							{#if confirmRestoreId === preset.model_id}
								<span class="text-caption">Restore the built-in preset?</span>
								<button
									aria-label={`Confirm restoring built-in preset ${preset.model_id}`}
									class="rounded-md border border-divider px-2 py-1 text-caption font-medium"
									disabled={busy}
									onclick={() => void remove(preset)}
									type="button"
								>
									Confirm restore
								</button>
								<button
									aria-label="Cancel restoring built-in preset"
									class="rounded-md border border-divider px-2 py-1 text-caption"
									disabled={busy}
									onclick={() => (confirmRestoreId = null)}
									type="button"
								>
									Cancel
								</button>
							{:else}
								<button
									aria-label={`Restore built-in preset ${preset.model_id}`}
									class="rounded-md border border-divider px-2 py-1 text-caption font-medium"
									disabled={busy || editingId !== null}
									onclick={() => (confirmRestoreId = preset.model_id)}
									type="button"
								>
									Restore
								</button>
							{/if}
						{/if}
						{#if confirmDeleteId === preset.model_id}
							<span class="text-caption">Delete this preset?</span>
							<button
								aria-label={`Confirm deleting preset ${preset.model_id}`}
								class="rounded-md border border-divider px-2 py-1 text-caption font-medium text-fg-danger"
								disabled={busy}
								onclick={() => void remove(preset)}
								type="button"
							>
								Confirm delete
							</button>
							<button
								aria-label="Cancel deleting preset"
								class="rounded-md border border-divider px-2 py-1 text-caption"
								disabled={busy}
								onclick={() => (confirmDeleteId = null)}
								type="button"
							>
								Cancel
							</button>
						{:else}
							<button
								aria-label={`Delete preset ${preset.model_id}`}
								class="rounded-md border border-divider px-2 py-1 text-caption font-medium text-fg-danger"
								disabled={busy || editingId !== null}
								onclick={() => (confirmDeleteId = preset.model_id)}
								type="button"
							>
								Delete
							</button>
						{/if}
					{/if}
				</li>
			{/each}
		</ul>
	{/if}

	{#if editingId !== null}
		<form
			aria-label={editingId === 'new' ? 'New custom preset' : `Edit preset ${editingId}`}
			class="mt-4 flex flex-col gap-4 rounded-md border border-divider p-3"
			onsubmit={(event) => {
				event.preventDefault();
				void save();
			}}
		>
			<h3 class="text-body-sm font-medium">
				{editingId === 'new' ? 'New custom preset' : `Edit preset: ${editingId}`}
			</h3>
			{#if editingSource === 'custom-override'}
				<p class="text-body-sm text-muted-foreground">
					This custom preset overrides the built-in profile with the same file name.
					Use Restore in the list to bring back the built-in preset.
				</p>
			{/if}

			<fieldset class="flex flex-col gap-3">
				<legend class="text-body-sm font-medium">Files</legend>
				{@render textField('Model file path (.gguf)', 'model', 'Full path on this PC. The file name becomes the preset ID.')}
				{@render fieldError('model')}
				{@render textField('Native context length', 'native_context_length', 'From the model card. The server also reads it from the GGUF header.')}
				{@render textField('Vision projector path (optional)', 'projector', 'Matching mmproj file for vision models.')}
				<label class="flex items-center gap-2 text-body-sm">
					<input bind:checked={draft.vision} type="checkbox" />
					Vision model (uses the projector, unless vision is embedded)
				</label>
				{@render fieldError('vision')}
				{@render textField('PLE companion path (optional)', 'ple', 'Needs lazy mode On (Checkpointing).')}
			</fieldset>

			<fieldset class="flex flex-col gap-3">
				<legend class="text-body-sm font-medium">Sampling</legend>
				{@render textField('Temperature', 'temperature', '0 (deterministic) to 2. Default 0.4.')}
				{@render textField('Top P', 'top_p', 'Nucleus share, 0 to 1. Default 0.95.')}
				{@render textField('Top K', 'top_k', 'Most-likely tokens kept. 0 = off. Default 20.')}
				{@render textField('Min P', 'min_p', 'Share of the best token kept. 0 to 1.')}
				{@render textField('Repeat penalty', 'repeat_penalty', '1 = off. 0 to 2.')}
				{@render textField('Presence penalty', 'presence_penalty', '-2 to 2.')}
				{@render textField('Frequency penalty', 'frequency_penalty', '-2 to 2.')}
				{@render textField('Max output tokens', 'max_tokens', '0 = no preset limit.')}
				<label class="flex items-center gap-2 text-body-sm">
					<input bind:checked={draft.parallel_tool_calls} type="checkbox" />
					Allow parallel tool calls
				</label>
				<label class={labelClass}>
					<span>Tool choice</span>
					<select bind:value={draft.tool_choice} class={inputClass}>
						{#each PRESET_TOOL_CHOICES as choice}<option value={choice}>{choice}</option>{/each}
					</select>
				</label>
				{@render textField('Reasoning effort (optional)', 'reasoning_effort', 'Blank = omit.')}
				{@render textField('Chat template kwargs JSON (optional)', 'chat_template_kwargs', 'Blank = omit, e.g. {"enable_thinking":true}.')}
			</fieldset>

			<fieldset class="flex flex-col gap-3">
				<legend class="text-body-sm font-medium">Template</legend>
				{@render textField('Chat template file (optional)', 'template', 'Blank uses the template embedded in the GGUF.')}
				<label class="flex items-center gap-2 text-body-sm">
					<input bind:checked={draft.preserve_historical_reasoning} type="checkbox" />
					Preserve historical reasoning in the template (reviewed templates only)
				</label>
			</fieldset>

			<fieldset class="flex flex-col gap-3">
				<legend class="text-body-sm font-medium">Context and cache</legend>
				{@render textField('Context length', 'c', 'Prompt + reply window. Cannot exceed the native context.')}
				<label class={labelClass}>
					<span>KV cache type K</span>
					<select bind:value={draft.cacheTypeK} class={inputClass}>
						{#each PRESET_CACHE_TYPES as choice}<option value={choice}>{choice}</option>{/each}
					</select>
					{@render fieldError('cacheTypeK')}
				</label>
				<label class={labelClass}>
					<span>KV cache type V</span>
					<select bind:value={draft.cacheTypeV} class={inputClass}>
						{#each PRESET_CACHE_TYPES as choice}<option value={choice}>{choice}</option>{/each}
					</select>
					{@render fieldError('cacheTypeV')}
				</label>
				<label class={labelClass}>
					<span>Unified KV cache</span>
					<select bind:value={draft.kvUnified} class={inputClass}>
						<option value="false">False</option>
						<option value="true">True</option>
					</select>
				</label>
				{@render textField('Exact KV tail tokens (optional)', 'kvTailTokens', 'Newest tokens kept exact. Blank = default.')}
				<label class={labelClass}>
					<span>Flash attention</span>
					<select bind:value={draft.flashAttn} class={inputClass}>
						{#each PRESET_FLASH_ATTN as choice}<option value={choice}>{choice}</option>{/each}
					</select>
				</label>
				<label class={labelClass}>
					<span>Load mode</span>
					<select bind:value={draft.loadMode} class={inputClass}>
						{#each PRESET_LOAD_MODES as choice}<option value={choice}>{choice}</option>{/each}
					</select>
				</label>
				{@render textField('Device (optional)', 'device', 'Blank = any, e.g. ROCm0.')}
				{@render textField('RoPE freq base (optional)', 'ropeFreqBase', 'Blank = model default.')}
				{@render textField('RoPE freq scale (optional)', 'ropeFreqScale', 'Blank = model default.')}
			</fieldset>

			<fieldset class="flex flex-col gap-3">
				<legend class="text-body-sm font-medium">Performance</legend>
				{@render textField('CPU threads', 'threads', 'Prompt processing threads.')}
				{@render textField('CPU threads (batch)', 'threadsBatch', 'Generation batch threads.')}
				{@render textField('Batch size', 'b', 'Tokens per batch.')}
				{@render textField('Micro-batch size', 'ub', 'Tokens per micro-batch.')}
				{@render textField('GPU layers', 'nGpuLayers', '99 = all layers, 0 = CPU only.')}
				{@render textField('Image tokens max (optional)', 'imageMaxTokens', 'Vision models. Blank = default.')}
				{@render textField('Parallel slots', 'np', '1 = single slot (default). More slots use more memory.')}
			</fieldset>

			<fieldset class="flex flex-col gap-3">
				<legend class="text-body-sm font-medium">Speculative decoding</legend>
				<label class={labelClass}>
					<span>Speculative type</span>
					<select bind:value={draft.specType} class={inputClass}>
						{#each PRESET_SPEC_TYPES as choice}<option value={choice}>{choice}</option>{/each}
					</select>
					<span class={hintClass}>Draft tokens guess ahead, then verify. None is the safe default.</span>
					{@render fieldError('specType')}
				</label>
				{#if PRESET_DRAFT_MODEL_TYPES.has(draft.specType)}
					{@render textField('Draft model file', 'draft', 'GGUF draft model for this speculative type.')}
				{/if}
				{@render textField('Draft tokens per step (optional)', 'specDraftNMax', 'Blank = server default.')}
				{@render textField('Draft tokens min (optional)', 'specDraftNMin', 'Blank = server default.')}
				{@render textField('Draft micro-batch (optional)', 'specDraftNUbatch', '0 = inherit target. Blank = server default.')}
				{@render textField('Draft GPU layers (optional)', 'specDraftNgl', 'auto, all, or a layer count. Blank = server default.')}
				{@render textField('Draft CPU threads (optional)', 'specDraftThreads', 'Blank = server default.')}
				{@render textField('Draft batch threads (optional)', 'specDraftThreadsBatch', 'Blank = server default.')}
				<label class={labelClass}>
					<span>Draft KV cache type K (optional)</span>
					<select bind:value={draft.specDraftTypeK} class={inputClass}>
						<option value="">(server default)</option>
						{#each PRESET_CACHE_TYPES as choice}<option value={choice}>{choice}</option>{/each}
					</select>
				</label>
				<label class={labelClass}>
					<span>Draft KV cache type V (optional)</span>
					<select bind:value={draft.specDraftTypeV} class={inputClass}>
						<option value="">(server default)</option>
						{#each PRESET_CACHE_TYPES as choice}<option value={choice}>{choice}</option>{/each}
					</select>
				</label>
				{@render textField('Draft min probability (optional)', 'specDraftPMin', 'Blank = server default.')}
				{@render textField('Draft split probability (optional)', 'specDraftPSplit', 'Blank = server default.')}
				<label class={labelClass}>
					<span>Draft sampling (optional)</span>
					<select bind:value={draft.specDraftSampling} class={inputClass}>
						<option value="">(server default)</option>
						<option value="greedy">greedy</option>
						<option value="probabilistic">probabilistic</option>
					</select>
				</label>
				<label class={labelClass}>
					<span>Draft backend sampling (optional)</span>
					<select bind:value={draft.specDraftBackendSampling} class={inputClass}>
						<option value="">(server default)</option>
						<option value="true">True</option>
						<option value="false">False</option>
					</select>
				</label>
				{@render textField('Draft device (optional)', 'specDraftDevice', 'Comma-separated list, e.g. ROCm0 or none. Blank = follows main device.')}
				{@render textField('Ngram min tokens (optional)', 'specNgramModNMin', '0 to 1024. Blank = server default.')}
				{@render textField('Ngram max tokens (optional)', 'specNgramModNMax', '0 to 1024. Blank = server default.')}
				{@render textField('Ngram match length (optional)', 'specNgramModNMatch', '1 to 1024. Blank = server default.')}
				{@render textField('Grammar-forced max (optional)', 'specGrammarForcedNMax', '1 to 1024. Blank = server default.')}
			</fieldset>

			<fieldset class="flex flex-col gap-3">
				<legend class="text-body-sm font-medium">Checkpointing</legend>
				{@render textField('Context checkpoints', 'ctxCheckpoints', 'Saved KV checkpoints for rewinding.')}
				{@render textField('Checkpoint min step', 'checkpointMinStep', 'Minimum tokens between checkpoints.')}
				{@render textField('Predict tokens', 'nPredict', '-1 = until stop or context end.')}
				<label class={labelClass}>
					<span>Lazy mode</span>
					<select bind:value={draft.lazyMode} class={inputClass}>
						{#each PRESET_LAZY_MODES as choice}<option value={choice}>{choice || '(off)'}</option>{/each}
					</select>
					<span class={hintClass}>Defers loading parts of the model. Required for PLE companions.</span>
					{@render fieldError('lazyMode')}
				</label>
			</fieldset>

			{#if saveError}
				<p class="text-body-sm text-fg-danger" role="alert">{saveError}</p>
			{/if}
			<div class="flex gap-2">
				<button
					aria-label="Save preset"
					class="rounded-md border border-divider px-3 py-1.5 text-body-sm font-medium"
					disabled={busy}
					type="submit"
				>
					{busy ? 'Saving…' : 'Save preset'}
				</button>
				<button
					aria-label="Cancel editing preset"
					class="rounded-md border border-divider px-3 py-1.5 text-body-sm"
					disabled={busy}
					onclick={cancelEdit}
					type="button"
				>
					Cancel
				</button>
			</div>
		</form>
	{/if}
</section>

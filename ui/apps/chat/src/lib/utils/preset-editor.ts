/**
 * Custom preset editor helpers.
 *
 * Mirrors the launcher validator (Test-Rdna2CustomPreset in
 * RDNA2.Launcher.ps1) and the server validator (server-presets.cpp):
 * ranges below are the exact sets this fork's llama-server parses
 * (common/arg.cpp cache/load-mode/flash-attn values, common/speculative.cpp
 * spec-type names). The server re-validates everything; these checks are
 * for inline form feedback.
 */

export interface PresetDraft {
	// Files
	model: string;
	projector: string;
	ple: string;
	template: string;
	draft: string;
	vision: boolean;
	preserve_historical_reasoning: boolean;
	native_context_length: string;
	// Sampling (request)
	temperature: string;
	top_p: string;
	top_k: string;
	min_p: string;
	repeat_penalty: string;
	presence_penalty: string;
	frequency_penalty: string;
	max_tokens: string;
	parallel_tool_calls: boolean;
	tool_choice: string;
	reasoning_effort: string;
	chat_template_kwargs: string;
	// Context & cache (ini)
	c: string;
	cacheTypeK: string;
	cacheTypeV: string;
	kvUnified: string;
	kvTailTokens: string;
	flashAttn: string;
	loadMode: string;
	device: string;
	ropeFreqBase: string;
	ropeFreqScale: string;
	// Performance (ini)
	threads: string;
	threadsBatch: string;
	b: string;
	ub: string;
	nGpuLayers: string;
	imageMaxTokens: string;
	np: string;
	// Speculative (ini)
	specType: string;
	specDraftNMax: string;
	specDraftNMin: string;
	specDraftNUbatch: string;
	specDraftNgl: string;
	specDraftThreads: string;
	specDraftThreadsBatch: string;
	specDraftTypeK: string;
	specDraftTypeV: string;
	specDraftPMin: string;
	specDraftPSplit: string;
	specDraftSampling: string;
	specDraftBackendSampling: string;
	specDraftDevice: string;
	specNgramModNMin: string;
	specNgramModNMax: string;
	specNgramModNMatch: string;
	specGrammarForcedNMax: string;
	// Checkpointing (ini)
	ctxCheckpoints: string;
	checkpointMinStep: string;
	nPredict: string;
	lazyMode: string;
}

export const PRESET_CACHE_TYPES = [
	'q8_0',
	'f16',
	'bf16',
	'f32',
	'q4_0',
	'q4_1',
	'q5_0',
	'q5_1',
	'q6_0',
	'q6_1',
	'q3_0',
	'q3_1',
	'q2_0',
	'q2_1',
	'f8_e4m3',
	'iq4_nl',
	'kvarn2',
	'kvarn3',
	'kvarn4',
	'kvarn5',
	'kvarn6',
	'kvarn8'
] as const;

export const PRESET_LOAD_MODES = ['dio', 'mmap', 'auto', 'none', 'mlock', 'mmap+mlock'] as const;

export const PRESET_FLASH_ATTN = ['on', 'off', 'auto'] as const;

export const PRESET_SPEC_TYPES = [
	'none',
	'draft-simple',
	'draft-eagle3',
	'draft-mtp',
	'draft-dflash',
	'draft-dspark',
	'draft-dflash2',
	'draft-lilicorr',
	'ngram-simple',
	'ngram-map-k',
	'ngram-map-k4v',
	'ngram-mod',
	'ngram-cache',
	'grammar-forced',
	'archive-suffix',
	'replay-memo',
	'sssd',
	'bitplane',
	'jacobi',
	'goose',
	'knapspec'
] as const;

export const PRESET_DRAFT_MODEL_TYPES = new Set([
	'draft-simple',
	'draft-eagle3',
	'draft-mtp',
	'draft-dflash',
	'draft-dspark',
	'draft-dflash2',
	'draft-lilicorr'
]);

export const PRESET_TOOL_CHOICES = ['auto', 'none', 'required'] as const;

export const PRESET_LAZY_MODES = ['', 'on', 'auto', 'off'] as const;

export function defaultPresetDraft(): PresetDraft {
	return {
		model: '',
		projector: '',
		ple: '',
		template: '',
		draft: '',
		vision: false,
		preserve_historical_reasoning: false,
		native_context_length: '',
		temperature: '0.4',
		top_p: '0.95',
		top_k: '20',
		min_p: '0',
		repeat_penalty: '1',
		presence_penalty: '0',
		frequency_penalty: '0',
		max_tokens: '32768',
		parallel_tool_calls: false,
		tool_choice: 'auto',
		reasoning_effort: '',
		chat_template_kwargs: '',
		c: '262144',
		cacheTypeK: 'q8_0',
		cacheTypeV: 'q8_0',
		kvUnified: 'false',
		kvTailTokens: '',
		flashAttn: 'on',
		loadMode: 'dio',
		device: '',
		ropeFreqBase: '',
		ropeFreqScale: '',
		threads: '8',
		threadsBatch: '8',
		b: '512',
		ub: '512',
		nGpuLayers: '99',
		imageMaxTokens: '',
		np: '1',
		specType: 'none',
		specDraftNMax: '',
		specDraftNMin: '',
		specDraftNUbatch: '',
		specDraftNgl: '',
		specDraftThreads: '',
		specDraftThreadsBatch: '',
		specDraftTypeK: '',
		specDraftTypeV: '',
		specDraftPMin: '',
		specDraftPSplit: '',
		specDraftSampling: '',
		specDraftBackendSampling: '',
		specDraftDevice: '',
		specNgramModNMin: '',
		specNgramModNMax: '',
		specNgramModNMatch: '',
		specGrammarForcedNMax: '',
		ctxCheckpoints: '32',
		checkpointMinStep: '8192',
		nPredict: '-1',
		lazyMode: ''
	};
}

function basenameOf(path: string): string {
	const parts = path.split(/[\\/]/);
	return parts[parts.length - 1] ?? '';
}

function parseIntStrict(text: string): number | null {
	if (!/^-?\d+$/.test(text.trim())) return null;
	return Number(text.trim());
}

function parseFloatStrict(text: string): number | null {
	const value = Number(text);
	return text.trim() !== '' && Number.isFinite(value) ? value : null;
}

/**
 * Validate a draft with the same ranges the server enforces. Returns a
 * field-keyed error map (empty when valid). `nativeContext` (when > 0)
 * additionally bounds the context length; the server always re-checks
 * against the GGUF header it can read.
 */
export function validatePresetDraft(draft: PresetDraft, nativeContext = 0): Record<string, string> {
	const errors: Record<string, string> = {};
	const checkInt = (key: keyof PresetDraft, lo: number, hi: number) => {
		const value = parseIntStrict(String(draft[key]));
		if (value === null || value < lo || value > hi) {
			errors[key] = `Must be a whole number between ${lo} and ${hi}.`;
		}
		return value;
	};
	const checkFloat = (key: keyof PresetDraft, lo: number, hi: number) => {
		const value = parseFloatStrict(String(draft[key]));
		if (value === null || value < lo || value > hi) {
			errors[key] = `Must be a number between ${lo} and ${hi}.`;
		}
		return value;
	};
	const checkOptionalInt = (key: keyof PresetDraft, lo: number) => {
		if (String(draft[key]).trim() !== '') checkInt(key, lo, Number.MAX_SAFE_INTEGER);
	};

	if (!draft.model.trim()) errors.model = 'Choose the model GGUF file path.';
	else if (!/\.gguf$/i.test(draft.model.trim())) errors.model = 'Model file must be a .gguf file.';

	const temperature = parseFloatStrict(draft.temperature);
	if (temperature === null || temperature < 0) {
		errors.temperature = 'Must be a finite number of 0 or more.';
	}
	// Sampler domains (common/sampling.cpp): penalties throw only on
	// non-finite values (repeat also <= 0); top_p/min_p out of range merely
	// disable sampling, so finite is the engine-true bound.
	const finiteCap = Number.MAX_VALUE;
	checkFloat('top_p', -finiteCap, finiteCap);
	checkInt('top_k', 0, Number.MAX_SAFE_INTEGER);
	checkFloat('min_p', -finiteCap, finiteCap);
	const repeatPenalty = checkFloat('repeat_penalty', 0, finiteCap);
	if (repeatPenalty !== null && repeatPenalty <= 0) {
		errors.repeat_penalty = 'Must be finite and greater than 0.';
	}
	checkFloat('presence_penalty', -finiteCap, finiteCap);
	checkFloat('frequency_penalty', -finiteCap, finiteCap);
	checkInt('max_tokens', 0, Number.MAX_SAFE_INTEGER);
	if (!(PRESET_TOOL_CHOICES as readonly string[]).includes(draft.tool_choice)) {
		errors.tool_choice = 'Choose Auto, None or Required.';
	}
	if (draft.reasoning_effort.trim().length > 32) {
		errors.reasoning_effort = 'Too long (max 32 characters).';
	}
	if (draft.chat_template_kwargs.trim()) {
		try {
			const parsed: unknown = JSON.parse(draft.chat_template_kwargs);
			if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
				errors.chat_template_kwargs = 'Must be a JSON object.';
			}
		} catch {
			errors.chat_template_kwargs = 'Must be valid JSON.';
		}
	}

	const context = checkInt('c', 1, 750000);
	if (context !== null && nativeContext > 0 && context > nativeContext) {
		errors.c = `Cannot exceed the native context (${nativeContext}).`;
	}
	if (!(PRESET_CACHE_TYPES as readonly string[]).includes(draft.cacheTypeK)) {
		errors.cacheTypeK = 'Pick a server-supported cache type.';
	}
	if (!(PRESET_CACHE_TYPES as readonly string[]).includes(draft.cacheTypeV)) {
		errors.cacheTypeV = 'Pick a server-supported cache type.';
	}
	if (draft.kvUnified !== 'true' && draft.kvUnified !== 'false') {
		errors.kvUnified = 'Pick True or False.';
	}
	checkOptionalInt('kvTailTokens', 0);
	if (!(PRESET_FLASH_ATTN as readonly string[]).includes(draft.flashAttn)) {
		errors.flashAttn = 'Pick On, Off or Auto.';
	}
	if (!(PRESET_LOAD_MODES as readonly string[]).includes(draft.loadMode)) {
		errors.loadMode = 'Pick a server-supported load mode.';
	}
	if (draft.ropeFreqBase.trim() && parseFloatStrict(draft.ropeFreqBase) === null) {
		errors.ropeFreqBase = 'Must be a number.';
	}
	if (draft.ropeFreqScale.trim() && parseFloatStrict(draft.ropeFreqScale) === null) {
		errors.ropeFreqScale = 'Must be a number.';
	}

	checkInt('threads', 1, Number.MAX_SAFE_INTEGER);
	checkInt('threadsBatch', 1, Number.MAX_SAFE_INTEGER);
	checkInt('b', 1, Number.MAX_SAFE_INTEGER);
	checkInt('ub', 1, Number.MAX_SAFE_INTEGER);
	checkInt('nGpuLayers', 0, Number.MAX_SAFE_INTEGER);
	checkOptionalInt('imageMaxTokens', 0);
	checkInt('np', 1, Number.MAX_SAFE_INTEGER);

	if (!(PRESET_SPEC_TYPES as readonly string[]).includes(draft.specType)) {
		errors.specType = 'Pick a server-supported speculative type.';
	}
	if (PRESET_DRAFT_MODEL_TYPES.has(draft.specType) && !draft.draft.trim()) {
		errors.draft = 'This speculative type needs a draft model file.';
	}
	checkOptionalInt('specDraftNMax', 0);
	// Draft sub-keys mirror the server argument handlers in common/arg.cpp.
	if (draft.specDraftNMin.trim() && parseIntStrict(draft.specDraftNMin) === null) {
		errors.specDraftNMin = 'Must be a whole number.';
	}
	checkOptionalInt('specDraftNUbatch', 0);
	if (
		draft.specDraftNgl.trim() &&
		draft.specDraftNgl.trim() !== 'auto' &&
		draft.specDraftNgl.trim() !== 'all' &&
		parseIntStrict(draft.specDraftNgl) === null
	) {
		errors.specDraftNgl = 'Must be auto, all, or a whole number.';
	}
	if (draft.specDraftThreads.trim() && parseIntStrict(draft.specDraftThreads) === null) {
		errors.specDraftThreads = 'Must be a whole number.';
	}
	if (draft.specDraftThreadsBatch.trim() && parseIntStrict(draft.specDraftThreadsBatch) === null) {
		errors.specDraftThreadsBatch = 'Must be a whole number.';
	}
	if (
		draft.specDraftTypeK.trim() &&
		!(PRESET_CACHE_TYPES as readonly string[]).includes(draft.specDraftTypeK.trim())
	) {
		errors.specDraftTypeK = 'Pick a server-supported cache type.';
	}
	if (
		draft.specDraftTypeV.trim() &&
		!(PRESET_CACHE_TYPES as readonly string[]).includes(draft.specDraftTypeV.trim())
	) {
		errors.specDraftTypeV = 'Pick a server-supported cache type.';
	}
	if (draft.specDraftPMin.trim() && parseFloatStrict(draft.specDraftPMin) === null) {
		errors.specDraftPMin = 'Must be a finite number.';
	}
	if (draft.specDraftPSplit.trim() && parseFloatStrict(draft.specDraftPSplit) === null) {
		errors.specDraftPSplit = 'Must be a finite number.';
	}
	if (
		draft.specDraftSampling.trim() &&
		!['greedy', 'probabilistic'].includes(draft.specDraftSampling.trim())
	) {
		errors.specDraftSampling = 'Pick greedy or probabilistic.';
	}
	if (
		draft.specDraftBackendSampling.trim() &&
		!['true', 'false'].includes(draft.specDraftBackendSampling.trim())
	) {
		errors.specDraftBackendSampling = 'Pick True or False.';
	}
	if (
		draft.specDraftDevice.trim() &&
		!/^[A-Za-z0-9_,.\-]+$/.test(draft.specDraftDevice.trim())
	) {
		errors.specDraftDevice = 'Must be a comma-separated device list.';
	}
	if (draft.specNgramModNMin.trim()) {
		const v = parseIntStrict(draft.specNgramModNMin);
		if (v === null || v < 0 || v > 1024) errors.specNgramModNMin = 'Must be between 0 and 1024.';
	}
	if (draft.specNgramModNMax.trim()) {
		const v = parseIntStrict(draft.specNgramModNMax);
		if (v === null || v < 0 || v > 1024) errors.specNgramModNMax = 'Must be between 0 and 1024.';
	}
	if (draft.specNgramModNMatch.trim()) {
		const v = parseIntStrict(draft.specNgramModNMatch);
		if (v === null || v < 1 || v > 1024) errors.specNgramModNMatch = 'Must be between 1 and 1024.';
	}
	if (draft.specGrammarForcedNMax.trim()) {
		const v = parseIntStrict(draft.specGrammarForcedNMax);
		if (v === null || v < 1 || v > 1024) errors.specGrammarForcedNMax = 'Must be between 1 and 1024.';
	}

	checkInt('ctxCheckpoints', 0, Number.MAX_SAFE_INTEGER);
	checkInt('checkpointMinStep', 1, Number.MAX_SAFE_INTEGER);
	checkInt('nPredict', -1, Number.MAX_SAFE_INTEGER);
	if (!(PRESET_LAZY_MODES as readonly string[]).includes(draft.lazyMode)) {
		errors.lazyMode = 'Pick blank, On, Auto or Off.';
	}
	if (draft.ple.trim() && draft.lazyMode !== 'on') {
		errors.lazyMode = 'A PLE companion requires Lazy mode On.';
	}
	if (draft.projector.trim() && !draft.vision) {
		errors.vision = 'A projector needs Vision on.';
	}
	if (draft.native_context_length.trim()) {
		checkInt('native_context_length', 1, Number.MAX_SAFE_INTEGER);
	}
	return errors;
}

export interface PresetPayload {
	preset: Record<string, unknown>;
	paths: Record<string, string>;
}

/** Build the POST/PUT body for /rdna2/presets from a valid draft. */
export function buildPresetPayload(draft: PresetDraft): PresetPayload {
	const fileName = basenameOf(draft.model.trim());
	const num = (text: string) => Number(text);
	const ini: Record<string, string> = {
		'spec-type': draft.specType,
		model: `@MODEL_ROOT@/${fileName}`,
		c: draft.c.trim(),
		b: draft.b.trim(),
		ub: draft.ub.trim(),
		'cache-type-k': draft.cacheTypeK,
		'cache-type-v': draft.cacheTypeV,
		'ctx-checkpoints': draft.ctxCheckpoints.trim(),
		'flash-attn': draft.flashAttn,
		'load-mode': draft.loadMode,
		'n-gpu-layers': draft.nGpuLayers.trim(),
		np: draft.np.trim() || '1',
		temp: draft.temperature.trim(),
		threads: draft.threads.trim(),
		'threads-batch': draft.threadsBatch.trim(),
		'checkpoint-min-step': draft.checkpointMinStep.trim(),
		jinja: 'true',
		'kv-unified': draft.kvUnified,
		'n-predict': draft.nPredict.trim()
	};
	const optionalIni: Record<string, string> = {
		'kv-tail-tokens': draft.kvTailTokens.trim(),
		'image-max-tokens': draft.imageMaxTokens.trim(),
		device: draft.device.trim(),
		'rope-freq-base': draft.ropeFreqBase.trim(),
		'rope-freq-scale': draft.ropeFreqScale.trim(),
		'spec-draft-n-max': draft.specDraftNMax.trim(),
		'spec-draft-n-min': draft.specDraftNMin.trim(),
		'spec-draft-n-ubatch': draft.specDraftNUbatch.trim(),
		'spec-draft-ngl': draft.specDraftNgl.trim(),
		'spec-draft-threads': draft.specDraftThreads.trim(),
		'spec-draft-threads-batch': draft.specDraftThreadsBatch.trim(),
		'spec-draft-type-k': draft.specDraftTypeK.trim(),
		'spec-draft-type-v': draft.specDraftTypeV.trim(),
		'spec-draft-p-min': draft.specDraftPMin.trim(),
		'spec-draft-p-split': draft.specDraftPSplit.trim(),
		'spec-draft-sampling': draft.specDraftSampling.trim(),
		'spec-draft-backend-sampling': draft.specDraftBackendSampling.trim(),
		'spec-draft-device': draft.specDraftDevice.trim(),
		'spec-ngram-mod-n-min': draft.specNgramModNMin.trim(),
		'spec-ngram-mod-n-max': draft.specNgramModNMax.trim(),
		'spec-ngram-mod-n-match': draft.specNgramModNMatch.trim(),
		'spec-grammar-forced-n-max': draft.specGrammarForcedNMax.trim(),
		'lazy-mode': draft.lazyMode.trim()
	};
	for (const [key, value] of Object.entries(optionalIni)) {
		if (value) ini[key] = value;
	}
	if (draft.projector.trim()) ini.mmproj = `@PROJECTOR_ROOT@/${basenameOf(draft.projector.trim())}`;
	if (draft.ple.trim()) ini.ple = `@MODEL_ROOT@/${basenameOf(draft.ple.trim())}`;
	if (draft.draft.trim()) ini['spec-draft-model'] = `@DRAFT_ROOT@/${basenameOf(draft.draft.trim())}`;
	if (draft.template.trim()) {
		ini['chat-template-file'] = `@TEMPLATE_ROOT@/${basenameOf(draft.template.trim())}`;
	}

	const request: Record<string, unknown> = {
		max_tokens: num(draft.max_tokens),
		temperature: num(draft.temperature),
		top_p: num(draft.top_p),
		top_k: num(draft.top_k),
		min_p: num(draft.min_p),
		repeat_penalty: num(draft.repeat_penalty),
		presence_penalty: num(draft.presence_penalty),
		frequency_penalty: num(draft.frequency_penalty),
		parallel_tool_calls: draft.parallel_tool_calls,
		tool_choice: draft.tool_choice
	};
	if (draft.reasoning_effort.trim()) request.reasoning_effort = draft.reasoning_effort.trim();
	if (draft.chat_template_kwargs.trim()) {
		request.chat_template_kwargs = JSON.parse(draft.chat_template_kwargs) as unknown;
	}

	const native = parseIntStrict(draft.native_context_length);
	const preset: Record<string, unknown> = {
		model_id: fileName,
		alias: fileName,
		vision: draft.vision || draft.projector.trim() !== '',
		custom: true,
		native_context_length: native !== null && native > 0 ? native : 0,
		ini,
		request
	};
	if (draft.preserve_historical_reasoning) preset.preserve_historical_reasoning = true;

	return {
		preset,
		paths: {
			model: draft.model.trim(),
			projector: draft.projector.trim(),
			template: draft.template.trim(),
			ple: draft.ple.trim(),
			draft: draft.draft.trim()
		}
	};
}

/** A preset object as returned by GET /rdna2/presets. */
export interface StoredPreset {
	model_id: string;
	alias?: string;
	vision?: boolean;
	custom?: boolean;
	source?: string;
	native_context_length?: number;
	gguf_architecture?: string;
	ini?: Record<string, string>;
	request?: Record<string, unknown>;
	paths?: Record<string, string>;
	[key: string]: unknown;
}

/** Convert a stored preset (custom) into an editable draft. */
export function presetToDraft(preset: StoredPreset): PresetDraft {
	const draft = defaultPresetDraft();
	const ini = preset.ini ?? {};
	const request = preset.request ?? {};
	const paths = preset.paths ?? {};
	const iniText = (key: string, fallback: string) => {
		const value = ini[key];
		return value === undefined || value === '' ? fallback : String(value);
	};
	const reqText = (key: string, fallback: string) => {
		const value = request[key];
		return value === undefined || value === null ? fallback : String(value);
	};
	draft.model = paths.model ?? '';
	draft.projector = paths.projector ?? '';
	draft.ple = paths.ple ?? '';
	draft.template = paths.template ?? '';
	draft.draft = paths.draft ?? '';
	draft.vision = preset.vision === true;
	draft.preserve_historical_reasoning = preset.preserve_historical_reasoning === true;
	draft.native_context_length =
		preset.native_context_length && preset.native_context_length > 0
			? String(preset.native_context_length)
			: '';
	draft.temperature = reqText('temperature', iniText('temp', '0.4'));
	draft.top_p = reqText('top_p', '0.95');
	draft.top_k = reqText('top_k', '20');
	draft.min_p = reqText('min_p', '0');
	draft.repeat_penalty = reqText('repeat_penalty', '1');
	draft.presence_penalty = reqText('presence_penalty', '0');
	draft.frequency_penalty = reqText('frequency_penalty', '0');
	draft.max_tokens = reqText('max_tokens', '32768');
	draft.parallel_tool_calls = request.parallel_tool_calls === true;
	draft.tool_choice = reqText('tool_choice', 'auto');
	draft.reasoning_effort = reqText('reasoning_effort', '');
	draft.chat_template_kwargs =
		request.chat_template_kwargs === undefined
			? ''
			: JSON.stringify(request.chat_template_kwargs);
	draft.c = iniText('c', '262144');
	draft.cacheTypeK = iniText('cache-type-k', 'q8_0');
	draft.cacheTypeV = iniText('cache-type-v', 'q8_0');
	draft.kvUnified = iniText('kv-unified', 'false');
	draft.kvTailTokens = iniText('kv-tail-tokens', '');
	draft.flashAttn = iniText('flash-attn', 'on');
	draft.loadMode = iniText('load-mode', 'dio');
	draft.device = iniText('device', '');
	draft.ropeFreqBase = iniText('rope-freq-base', '');
	draft.ropeFreqScale = iniText('rope-freq-scale', '');
	draft.threads = iniText('threads', '8');
	draft.threadsBatch = iniText('threads-batch', '8');
	draft.b = iniText('b', '512');
	draft.ub = iniText('ub', '512');
	draft.nGpuLayers = iniText('n-gpu-layers', '99');
	draft.imageMaxTokens = iniText('image-max-tokens', '');
	draft.specType = iniText('spec-type', 'none');
	draft.specDraftNMax = iniText('spec-draft-n-max', '');
	draft.specDraftNMin = iniText('spec-draft-n-min', '');
	draft.specDraftNUbatch = iniText('spec-draft-n-ubatch', '');
	draft.specDraftNgl = iniText('spec-draft-ngl', '');
	draft.specDraftThreads = iniText('spec-draft-threads', '');
	draft.specDraftThreadsBatch = iniText('spec-draft-threads-batch', '');
	draft.specDraftTypeK = iniText('spec-draft-type-k', '');
	draft.specDraftTypeV = iniText('spec-draft-type-v', '');
	draft.specDraftPMin = iniText('spec-draft-p-min', '');
	draft.specDraftPSplit = iniText('spec-draft-p-split', '');
	draft.specDraftSampling = iniText('spec-draft-sampling', '');
	draft.specDraftBackendSampling = iniText('spec-draft-backend-sampling', '');
	draft.specDraftDevice = iniText('spec-draft-device', '');
	draft.specNgramModNMin = iniText('spec-ngram-mod-n-min', '');
	draft.specNgramModNMax = iniText('spec-ngram-mod-n-max', '');
	draft.specNgramModNMatch = iniText('spec-ngram-mod-n-match', '');
	draft.specGrammarForcedNMax = iniText('spec-grammar-forced-n-max', '');
	draft.np = iniText('np', '1');
	draft.ctxCheckpoints = iniText('ctx-checkpoints', '32');
	draft.checkpointMinStep = iniText('checkpoint-min-step', '8192');
	draft.nPredict = iniText('n-predict', '-1');
	draft.lazyMode = iniText('lazy-mode', '');
	return draft;
}

import {
	buildPresetPayload,
	defaultPresetDraft,
	presetToDraft,
	validatePresetDraft,
	type PresetDraft
} from '../../src/lib/utils/preset-editor';
import { describe, expect, it } from 'vitest';

function validDraft(overrides: Partial<PresetDraft> = {}): PresetDraft {
	return {
		...defaultPresetDraft(),
		model: 'D:\\models\\Qwen3-0.6B-Q8_0.gguf',
		native_context_length: '32768',
		c: '32768',
		...overrides
	};
}

describe('preset editor validation', () => {
	it('accepts the default draft for a real-shaped model path', () => {
		expect(validatePresetDraft(validDraft())).toEqual({});
	});

	it.each([
		['temperature', '-0.5'],
		['repeat_penalty', '0'],
		['top_k', '-1'],
		['max_tokens', '-1'],
		['threads', '0'],
		['threadsBatch', '0'],
		['b', '0'],
		['ub', '-1'],
		['nGpuLayers', '-1'],
		['np', '0'],
		['ctxCheckpoints', '-1'],
		['checkpointMinStep', '0'],
		['nPredict', '-2'],
		['c', '0']
	])('rejects %s out of range', (key, value) => {
		const errors = validatePresetDraft(validDraft({ [key]: value } as Partial<PresetDraft>));
		expect(errors[key as keyof PresetDraft]).toBeTruthy();
	});

	it('accepts engine-true unlocked ranges', () => {
		expect(
			validatePresetDraft(
				validDraft({
					temperature: '2.5',
					top_p: '1.5',
					min_p: '-0.5',
					repeat_penalty: '3.5',
					presence_penalty: '3.5',
					frequency_penalty: '-3.5',
					nGpuLayers: '1500',
					np: '4'
				})
			)
		).toEqual({});
	});

	it('bounds context by the native length when known', () => {
		const errors = validatePresetDraft(validDraft({ c: '40000' }), 32768);
		expect(errors.c).toBeTruthy();
	});

	it('rejects unknown enum values', () => {
		expect(validatePresetDraft(validDraft({ cacheTypeK: 'bogus' })).cacheTypeK).toBeTruthy();
		expect(validatePresetDraft(validDraft({ loadMode: 'bogus' })).loadMode).toBeTruthy();
		expect(validatePresetDraft(validDraft({ flashAttn: 'sometimes' })).flashAttn).toBeTruthy();
		expect(validatePresetDraft(validDraft({ specType: 'bogus' })).specType).toBeTruthy();
		expect(validatePresetDraft(validDraft({ tool_choice: 'bogus' })).tool_choice).toBeTruthy();
	});

	it('requires a draft model for draft-model speculative types', () => {
		expect(validatePresetDraft(validDraft({ specType: 'draft-mtp' })).draft).toBeTruthy();
		expect(
			validatePresetDraft(validDraft({ specType: 'draft-mtp', draft: 'D:\\models\\draft.gguf' }))
		).toEqual({});
	});

	it('requires lazy mode on for a PLE companion', () => {
		const errors = validatePresetDraft(validDraft({ ple: 'D:\\models\\ple.gguf' }));
		expect(errors.lazyMode).toBeTruthy();
	});

	it('rejects malformed chat template kwargs JSON', () => {
		const errors = validatePresetDraft(validDraft({ chat_template_kwargs: '[1,2]' }));
		expect(errors.chat_template_kwargs).toBeTruthy();
	});
});

describe('preset payload building', () => {
	it('builds the server store shape with typed request values', () => {
		const payload = buildPresetPayload(validDraft());
		expect(payload.preset.model_id).toBe('Qwen3-0.6B-Q8_0.gguf');
		expect(payload.preset.custom).toBe(true);
		const ini = payload.preset.ini as Record<string, string>;
		expect(ini.model).toBe('@MODEL_ROOT@/Qwen3-0.6B-Q8_0.gguf');
		expect(ini.temp).toBe('0.4');
		expect(ini.np).toBe('1');
		expect(ini['spec-type']).toBe('none');
		const request = payload.preset.request as Record<string, unknown>;
		expect(request.temperature).toBe(0.4);
		expect(request.max_tokens).toBe(32768);
		expect(request.parallel_tool_calls).toBe(false);
		expect(payload.paths.model).toBe('D:\\models\\Qwen3-0.6B-Q8_0.gguf');
	});

	it('omits blank optional ini fields and adds placeholders when set', () => {
		const payload = buildPresetPayload(
			validDraft({
				projector: 'D:\\models\\mmproj.gguf',
				draft: 'D:\\models\\draft.gguf',
				specType: 'draft-mtp',
				reasoning_effort: 'high',
				chat_template_kwargs: '{"enable_thinking":true}'
			})
		);
		const ini = payload.preset.ini as Record<string, string>;
		expect(ini.mmproj).toBe('@PROJECTOR_ROOT@/mmproj.gguf');
		expect(ini['spec-draft-model']).toBe('@DRAFT_ROOT@/draft.gguf');
		expect(ini['kv-tail-tokens']).toBeUndefined();
		expect(ini.device).toBeUndefined();
		const request = payload.preset.request as Record<string, unknown>;
		expect(request.reasoning_effort).toBe('high');
		expect(request.chat_template_kwargs).toEqual({ enable_thinking: true });
		expect(payload.preset.vision).toBe(true);
	});

	it('round-trips a stored preset back into an editable draft', () => {
		const payload = buildPresetPayload(validDraft({ temperature: '0.9', threads: '4' }));
		const draft = presetToDraft({
			...(payload.preset as Record<string, unknown>),
			paths: payload.paths
		} as never);
		expect(draft.temperature).toBe('0.9');
		expect(draft.threads).toBe('4');
		expect(draft.model).toBe('D:\\models\\Qwen3-0.6B-Q8_0.gguf');
		expect(validatePresetDraft(draft, 32768)).toEqual({});
	});
});

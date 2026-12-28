// classifyServerToolResult: server `/tools` results disagree on shape. The
// computer-use ops always carry `ok` plus an `error` string, so presence of
// the key is not failure; explicit failure markers are. Failures must never
// collapse into success, and structured successes must not be dropped.

import { describe, expect, it } from 'vitest';

import { classifyServerToolResult } from '#lib/services/tools.service.ts';

describe('classifyServerToolResult', () => {
	it('keeps a structured computer-use success (empty error string) whole', () => {
		const result = { ok: true, error: '', cache_hit: true, png_bytes: 12, width: 4 };
		const classified = classifyServerToolResult(result);
		expect(classified.isError).toBe(false);
		expect(JSON.parse(classified.content)).toEqual(result);
	});

	it('treats ok:true success via a fallback source as success, leftover error included', () => {
		// glance: the UIA source failed, the DOM source answered; the result
		// still carries the earlier source's failure text in `error`.
		const classified = classifyServerToolResult({
			ok: true,
			error: 'uia: unavailable',
			source: 'dom',
			text: 'hi'
		});
		expect(classified.isError).toBe(false);
		expect(JSON.parse(classified.content)).toMatchObject({ source: 'dom' });
	});

	it('reports ok:false as a structured failure, never a success', () => {
		const classified = classifyServerToolResult({ ok: false, error: 'capture failed' });
		expect(classified.isError).toBe(true);
		expect(JSON.parse(classified.content)).toMatchObject({ ok: false });
	});

	it('reports ok:false with an empty error string as failure', () => {
		expect(classifyServerToolResult({ ok: false, error: '' }).isError).toBe(true);
	});

	it('reports an explicit isError marker as failure', () => {
		expect(classifyServerToolResult({ isError: true, error: 'boom' }).isError).toBe(true);
	});

	it('reports a bare non-empty error as failure with just its text', () => {
		expect(classifyServerToolResult({ error: 'no such file' })).toEqual({
			content: 'no such file',
			isError: true
		});
	});

	it('treats a null error field as no error', () => {
		const classified = classifyServerToolResult({ error: null, data: 1 });
		expect(classified.isError).toBe(false);
	});

	it('keeps the plain-text success shape', () => {
		expect(classifyServerToolResult({ plain_text_response: 'hello' })).toEqual({
			content: 'hello',
			isError: false
		});
	});
});

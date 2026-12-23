import {
	findRuntimeOp,
	flattenRuntimeValue,
	hasRuntimeLogs,
	hasRuntimeOp,
	normalizeRuntimeOps,
	readCheckpointSummaries,
	readCpuModels,
	readLibrarySearch,
	readRuntimeLogsResponse,
	runtimeLogsToText
} from '#lib/utils/index.ts';
import { describe, expect, it } from 'vitest';

describe('normalizeRuntimeOps', () => {
	it('reads bare names and described entries, sorted by name', () => {
		const ops = normalizeRuntimeOps({
			ops: [
				'runtime.telemetry',
				{
					args: ['after', 'limit'],
					description: 'The log tail',
					methods: ['GET'],
					op: 'runtime.logs'
				}
			]
		});

		expect(ops.map((op) => op.name)).toEqual(['runtime.logs', 'runtime.telemetry']);
		expect(ops[0]).toMatchObject({
			args: ['after', 'limit'],
			description: 'The log tail',
			methods: ['GET']
		});
	});

	it('infers a method from a suffixed bare name', () => {
		expect(normalizeRuntimeOps({ ops: ['runtime.features.post'] })[0].methods).toEqual(['POST']);
	});

	it('reads a map of op name to details', () => {
		expect(normalizeRuntimeOps({ ops: { 'runtime.status': { description: 'Status' } } })).toEqual([
			{ args: [], description: 'Status', methods: [], name: 'runtime.status', path: '' }
		]);
	});

	it('reads the available_ops of an error answer', () => {
		expect(normalizeRuntimeOps({ available_ops: ['runtime.status'] })).toHaveLength(1);
	});

	it('leaves an answer without ops empty', () => {
		expect(normalizeRuntimeOps(null)).toEqual([]);
		expect(normalizeRuntimeOps({})).toEqual([]);
		expect(normalizeRuntimeOps({ ops: 'nope' })).toEqual([]);
	});
});

describe('bare index names', () => {
	// the shape the server really sends: base names with their methods and args
	const ops = normalizeRuntimeOps({
		ops: [
			{
				args: ['profile_id', 'conversation_id', 'branch_id'],
				methods: ['GET', 'POST'],
				op: 'checkpoints',
				summary: 'runtime op checkpoints'
			},
			{
				args: ['profile_id', 'conversation_id', 'branch_id'],
				methods: ['GET', 'POST'],
				op: 'features',
				summary: 'runtime op features'
			},
			{
				args: ['feature', 'level', 'after', 'limit'],
				methods: ['GET', 'DELETE'],
				op: 'logs',
				summary: 'runtime op logs'
			}
		]
	});

	it('matches a runtime.-prefixed lookup against the server’s bare names', () => {
		expect(ops.map((op) => op.name)).toEqual(['checkpoints', 'features', 'logs']);
		expect(hasRuntimeOp(ops, 'runtime.checkpoints')).toBe(true);
		expect(hasRuntimeOp(ops, 'checkpoints')).toBe(true);
		expect(hasRuntimeOp(ops, 'runtime.telemetry')).toBe(false);
	});

	it('finds the op of a resource for a method', () => {
		expect(findRuntimeOp(ops, 'runtime.checkpoints', 'GET')?.name).toBe('checkpoints');
		expect(findRuntimeOp(ops, 'checkpoints', 'POST')?.name).toBe('checkpoints');
		expect(findRuntimeOp(ops, 'runtime.features', 'POST')?.name).toBe('features');
		expect(findRuntimeOp(ops, 'runtime.telemetry')).toBeUndefined();
	});

	it('finds the logs op and its documented args', () => {
		expect(hasRuntimeLogs(ops)).toBe(true);
		expect(findRuntimeOp(ops, 'logs', 'GET')?.args).toEqual(['feature', 'level', 'after', 'limit']);
	});

	it('prefers the asked method over a mutating variant when names carry no methods', () => {
		const variants = normalizeRuntimeOps({ ops: ['checkpoints.delete', 'checkpoints.get'] });

		expect(findRuntimeOp(variants, 'checkpoints', 'GET')?.name).toBe('checkpoints.get');
	});
});

describe('hasRuntimeOp / hasRuntimeLogs', () => {
	const ops = normalizeRuntimeOps({ ops: ['runtime.logs', 'runtime.checkpoints.get'] });

	it('matches an op by name or by its method variants', () => {
		expect(hasRuntimeOp(ops, 'runtime.checkpoints')).toBe(true);
		expect(hasRuntimeOp(ops, 'runtime.features')).toBe(false);
	});

	it('finds the logs op under any of its names', () => {
		expect(hasRuntimeLogs(ops)).toBe(true);
		expect(hasRuntimeLogs(normalizeRuntimeOps({ ops: ['runtime.logs.get'] }))).toBe(true);
		expect(hasRuntimeLogs(normalizeRuntimeOps({ ops: ['runtime.status'] }))).toBe(false);
	});
});

describe('readRuntimeLogsResponse', () => {
	it('keeps well-formed entries and the page cursor', () => {
		const page = readRuntimeLogsResponse({
			dropped: 3,
			entries: [
				{ feature: 'kv', level: 'warn', seq: 7, text: 'evicted', ts_ms: 1000 },
				{ feature: 'kv', text: 'no seq' }
			],
			next_seq: 7
		});

		expect(page).toEqual({
			dropped: 3,
			entries: [{ feature: 'kv', level: 'warn', seq: 7, text: 'evicted', ts_ms: 1000 }],
			next_seq: 7
		});
	});

	it('defaults a missing level and timestamp', () => {
		const page = readRuntimeLogsResponse({ entries: [{ seq: 1, text: 'x' }] });

		expect(page.entries[0]).toEqual({ feature: '', level: 'info', seq: 1, text: 'x', ts_ms: 0 });
		expect(page.dropped).toBeUndefined();
		expect(page.next_seq).toBeUndefined();
	});

	it('reads nothing from a malformed answer', () => {
		expect(readRuntimeLogsResponse('nope')).toEqual({
			dropped: undefined,
			entries: [],
			next_seq: undefined
		});
	});
});

describe('runtimeLogsToText', () => {
	it('writes a header with the filters and one line per entry', () => {
		const text = runtimeLogsToText(
			[{ feature: 'kv', level: 'warn', seq: 7, text: 'evicted', ts_ms: 0 }],
			{ features: ['kv'], level: 'info' }
		);
		const lines = text.split('\n');

		expect(lines).toHaveLength(4);
		expect(lines[1]).toContain('# level >= info - features: kv');
		expect(lines[3]).toBe('[7] 1970-01-01T00:00:00.000Z WARN  kv evicted');
	});

	it('says all when no feature is selected', () => {
		expect(runtimeLogsToText([], { features: [], level: 'debug' })).toContain('features: all');
	});

	it('keeps one record per entry when the text holds newlines', () => {
		const lines = runtimeLogsToText(
			[{ feature: 'kv', level: 'info', seq: 1, text: 'first\nsecond\n', ts_ms: 0 }],
			{ features: [], level: 'info' }
		).split('\n');

		expect(lines[3]).toBe('[1] 1970-01-01T00:00:00.000Z INFO  kv first');
		expect(lines[4]).toBe('    second');
	});
});

describe('flattenRuntimeValue', () => {
	it('flattens nested objects and arrays to dotted rows, keys sorted', () => {
		expect(flattenRuntimeValue({ tags: ['a', 'b'], vram: { used: 123 } })).toEqual([
			{ key: 'tags[0]', value: 'a' },
			{ key: 'tags[1]', value: 'b' },
			{ key: 'vram.used', value: '123' }
		]);
	});

	it('shows nulls, booleans and the root primitive', () => {
		expect(flattenRuntimeValue(null)).toEqual([{ key: 'value', value: 'null' }]);
		expect(flattenRuntimeValue({ ok: true })).toEqual([{ key: 'ok', value: 'true' }]);
	});

	it('bounds a long text', () => {
		const [row] = flattenRuntimeValue({ text: 'x'.repeat(600) });

		expect(row.value).toHaveLength(501);
		expect(row.value.endsWith('…')).toBe(true);
	});

	it('de-duplicates colliding dotted keys', () => {
		expect(flattenRuntimeValue({ a: { b: 1 }, 'a.b': 2 })).toEqual([
			{ key: 'a.b', value: '1' },
			{ key: 'a.b#2', value: '2' }
		]);
	});
});

describe('readCheckpointSummaries', () => {
	it('reads the rows it shows and skips rows without an id', () => {
		const rows = readCheckpointSummaries({
			checkpoints: [
				{
					available: true,
					conversation_id: 'conv',
					created_at_unix_ms: 5,
					id: 'ckpt-1',
					kind: 'kv',
					label: 'before edit',
					size_bytes: 1024
				},
				{ label: 'no id' }
			]
		});

		expect(rows).toEqual([
			{
				available: true,
				conversationId: 'conv',
				corrupt: false,
				createdAtMs: 5,
				id: 'ckpt-1',
				kind: 'kv',
				label: 'before edit',
				sizeBytes: 1024
			}
		]);
	});
});

describe('readCpuModels', () => {
	it('reads the slot list shape, in embed, rank, reason order', () => {
		const snapshot = readCpuModels({
			available_models: [{ bytes: 100, path: '/models/bge.gguf' }, { path: '/models/jina.gguf' }],
			models: [
				{
					device: 'CPU',
					error: '',
					id: 'qwen',
					loaded: false,
					n_ctx: 3072,
					path: '/models/qwen.gguf',
					slot: 'reason',
					uses_igpu: false
				},
				{
					device: 'CPU',
					error: 'missing file',
					id: 'bge',
					loaded: true,
					n_ctx: 1024,
					path: '/models/bge.gguf',
					slot: 'embed',
					uses_igpu: false
				}
			]
		});

		expect(snapshot.slots.map((entry) => entry.slot)).toEqual(['embed', 'rank', 'reason']);
		expect(snapshot.slots[0]).toEqual({
			device: 'CPU',
			error: 'missing file',
			id: 'bge',
			loaded: true,
			nCtx: 1024,
			path: '/models/bge.gguf',
			slot: 'embed',
			usesIgpu: false
		});
		// a slot the server did not list is still there, empty
		expect(snapshot.slots[1]).toMatchObject({ id: '', loaded: false, slot: 'rank' });
		expect(snapshot.slots[2]).toMatchObject({ id: 'qwen', nCtx: 3072, slot: 'reason' });
		expect(snapshot.available).toEqual([
			{ bytes: 100, path: '/models/bge.gguf' },
			{ bytes: undefined, path: '/models/jina.gguf' }
		]);
	});

	it('reads the named worker shape the cpu.models status uses', () => {
		const snapshot = readCpuModels({
			embedding: {
				context: 1024,
				device: 'CPU',
				last_error: '',
				loaded: true,
				model: 'bge-small',
				path: 'D:/models/bge.gguf'
			},
			reranker: { loaded: false, model: 'jina', path: 'D:/models/jina.gguf' },
			small_reasoning: { context: 3072, loaded: true, model: 'qwen', path: 'D:/models/qwen.gguf' }
		});

		expect(snapshot.slots).toEqual([
			{
				device: 'CPU',
				error: '',
				id: 'bge-small',
				loaded: true,
				nCtx: 1024,
				path: 'D:/models/bge.gguf',
				slot: 'embed',
				usesIgpu: false
			},
			{
				device: 'CPU',
				error: '',
				id: 'jina',
				loaded: false,
				nCtx: undefined,
				path: 'D:/models/jina.gguf',
				slot: 'rank',
				usesIgpu: false
			},
			{
				device: 'CPU',
				error: '',
				id: 'qwen',
				loaded: true,
				nCtx: 3072,
				path: 'D:/models/qwen.gguf',
				slot: 'reason',
				usesIgpu: false
			}
		]);
		// no available_models: the picker has nothing to offer
		expect(snapshot.available).toEqual([]);
	});

	it('reads a map of slot to status and the iGPU flag', () => {
		const snapshot = readCpuModels({
			available_models: ['/models/only.gguf'],
			slots: { embed: { loaded: true, uses_igpu: true } }
		});

		expect(snapshot.slots[0]).toMatchObject({ loaded: true, slot: 'embed', usesIgpu: true });
		expect(snapshot.available).toEqual([{ bytes: undefined, path: '/models/only.gguf' }]);
	});

	it('reads nothing from a malformed answer but keeps the three slots', () => {
		const snapshot = readCpuModels('nope');

		expect(snapshot.available).toEqual([]);
		expect(snapshot.slots.map((entry) => entry.slot)).toEqual(['embed', 'rank', 'reason']);
		expect(snapshot.slots.every((entry) => !entry.loaded)).toBe(true);
	});
});

describe('readLibrarySearch', () => {
	it('reads the memory answer, the embedding model and the ranked sources', () => {
		const parsed = readLibrarySearch({
			cpu_only_vectors: 0,
			dmem: { answer: 'The valve limit is 4.2 bar.', fast_hits: 3, path: 'fast' },
			embedding_model: 'bge-small-en-v1.5',
			results: [
				{
					file_path: 'docs/valve.md',
					score: 0.75,
					snippet: 'valve V482 has a 4.2 bar limit',
					start_line: 12
				},
				{ file_path: '', snippet: 'dropped: no path' },
				{ file_path: 'notes.md', score: 0.1 }
			]
		});

		expect(parsed.memoryAnswer).toBe('The valve limit is 4.2 bar.');
		expect(parsed.embeddingModel).toBe('bge-small-en-v1.5');
		expect(parsed.path).toBe('fast');
		expect(parsed.vectors).toBe(0);
		expect(parsed.fastHits).toBe(3);
		expect(parsed.hits).toEqual([
			{
				filePath: 'docs/valve.md',
				score: 0.75,
				snippet: 'valve V482 has a 4.2 bar limit',
				startLine: 12
			},
			{ filePath: 'notes.md', score: 0.1, snippet: '', startLine: 0 }
		]);
	});

	it('reads an empty answer as empty', () => {
		expect(readLibrarySearch(undefined)).toEqual({
			embeddingModel: '',
			fastHits: 0,
			hits: [],
			memoryAnswer: '',
			path: '',
			vectors: 0
		});
		expect(readLibrarySearch({ results: 'nope' }).hits).toEqual([]);
	});
});

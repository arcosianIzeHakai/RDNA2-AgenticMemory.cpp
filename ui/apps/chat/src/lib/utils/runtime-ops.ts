/**
 * Reading the runtime control surface's answers: the op index at /v1/runtime and
 * the values its ops return. The server may list an op as a bare name or describe
 * it, and may be an older one with no index at all, so everything here is
 * defensive and nothing throws on a shape it does not know.
 */

import type {
	ApiRuntimeFeature,
	ApiRuntimeLogEntry,
	ApiRuntimeLogsResponse,
	ApiWhiflashConversation,
	CpuModelFile,
	CpuModelSlot,
	CpuModelsSnapshot,
	CpuModelStatus,
	RuntimeCheckpointSummary,
	RuntimeOp,
	RuntimeValueRow
} from '#lib/types/index.ts';

/** The namespace an op name may carry: the server accepts it with or without it. */
const RUNTIME_PREFIX = 'runtime.';
/** The method suffixes the index may put on an op name. */
const MUTATING_SUFFIXES = new Set(['delete', 'patch', 'post', 'put']);
/** How deep an answer is flattened, how many rows it may make, how long a text may be. */
const FLATTEN_LIMIT = { DEPTH: 8, ROWS: 400, TEXT: 500 } as const;
const KNOWN_METHODS = ['GET', 'POST', 'PUT', 'PATCH', 'DELETE'];

function asRecord(value: unknown): Record<string, unknown> | null {
	return value !== null && typeof value === 'object' && !Array.isArray(value)
		? (value as Record<string, unknown>)
		: null;
}

function asString(value: unknown): string {
	return typeof value === 'string' ? value.trim() : '';
}

function asNumber(value: unknown): number | undefined {
	return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

/** A list of names: bare strings, or objects that name themselves. */
function stringList(value: unknown): string[] {
	if (typeof value === 'string') return value.trim() ? [value.trim()] : [];

	const list: unknown[] = Array.isArray(value) ? value : [];
	const names: string[] = [];

	for (const item of list) {
		if (typeof item === 'string') {
			if (item.trim()) names.push(item.trim());
		} else {
			const record = asRecord(item);
			const name = asString(record?.arg ?? record?.key ?? record?.name);

			if (name) names.push(name);
		}
	}

	return names;
}

/** The methods an op accepts; a bare name carries its method as a suffix. */
function methodsOf(name: string, value: unknown): string[] {
	const methods = stringList(value).map((method) => method.toUpperCase());

	if (methods.length > 0) return methods;

	const suffix = name.slice(name.lastIndexOf('.') + 1).toUpperCase();

	return KNOWN_METHODS.includes(suffix) ? [suffix] : [];
}

/** One index entry normalized, or null when it names no op. */
function opFrom(value: unknown): RuntimeOp | null {
	if (typeof value === 'string') {
		const name = value.trim();

		return name
			? { args: [], description: '', methods: methodsOf(name, undefined), name, path: '' }
			: null;
	}

	const record = asRecord(value);

	if (!record) return null;

	const name = asString(record.id ?? record.name ?? record.op ?? record.path);

	if (!name) return null;

	return {
		args: stringList(record.args ?? record.arguments ?? record.parameters ?? record.params),
		description: asString(record.description ?? record.help ?? record.summary),
		methods: methodsOf(name, record.method ?? record.methods ?? record.verbs),
		name,
		path: asString(record.path)
	};
}

/**
 * The ops an index answer lists: `{ops: [...]}`, `{available_ops: [...]}`, a map
 * of op name to its details, or a bare array. Duplicates keep their first entry.
 */
export function normalizeRuntimeOps(value: unknown): RuntimeOp[] {
	const record = asRecord(value);
	const listed = Array.isArray(value) ? value : (record?.available_ops ?? record?.ops);
	const asMap = asRecord(listed);
	const items: unknown[] = Array.isArray(listed) ? listed : [];

	if (asMap) {
		for (const [name, detail] of Object.entries(asMap)) {
			const described = asRecord(detail);

			items.push(described ? { ...described, name } : name);
		}
	}

	const seen = new Set<string>();
	const ops: RuntimeOp[] = [];

	for (const item of items) {
		const op = opFrom(item);

		if (!op || seen.has(op.name)) continue;

		seen.add(op.name);
		ops.push(op);
	}

	return ops.sort((a, b) => a.name.localeCompare(b.name));
}

/** An op name without its optional `runtime.` namespace: `runtime.logs.get` -> `logs.get`. */
export function canonicalRuntimeOpName(name: string): string {
	const trimmed = name.trim();

	return trimmed.startsWith(RUNTIME_PREFIX) ? trimmed.slice(RUNTIME_PREFIX.length) : trimmed;
}

/** The last segment of an op name, the method or action it ends with. */
function lastSegment(name: string): string {
	const canonical = canonicalRuntimeOpName(name);

	return canonical.slice(canonical.lastIndexOf('.') + 1).toLowerCase();
}

/** True when two names are the same resource or one is the other's method variant. */
function matchesRuntimeName(opName: string, wanted: string): boolean {
	const op = canonicalRuntimeOpName(opName);
	const name = canonicalRuntimeOpName(wanted);

	return op === name || op.startsWith(`${name}.`) || name.startsWith(`${op}.`);
}

/** Whether an op accepts a method: it says so, or it names none and is no known mutation. */
function acceptsMethod(op: RuntimeOp, method?: string): boolean {
	if (!method) return true;

	if (op.methods.length > 0) return op.methods.includes(method);

	return method !== 'GET' || !MUTATING_SUFFIXES.has(lastSegment(op.name));
}

/**
 * True when the index lists an op by name. The server emits bare names
 * (`checkpoints`) and accepts the `runtime.` prefix too, so both sides are
 * compared without it, and a method variant (`checkpoints.get`) matches its base.
 */
export function hasRuntimeOp(ops: RuntimeOp[], name: string): boolean {
	return ops.some((op) => matchesRuntimeName(op.name, name));
}

/**
 * The op the index lists for a resource, e.g. `checkpoints` or `runtime.checkpoints`
 * (both read the same): the exact name first, then the variant of the method asked
 * for, then any other that accepts it. An op that names no methods counts as
 * accepting any but a known mutating suffix for a GET.
 */
export function findRuntimeOp(
	ops: RuntimeOp[],
	name: string,
	method?: string
): RuntimeOp | undefined {
	const wanted = canonicalRuntimeOpName(name);
	const matches = ops.filter(
		(op) => matchesRuntimeName(op.name, name) && acceptsMethod(op, method)
	);
	const rank = (op: RuntimeOp): number => {
		const canonical = canonicalRuntimeOpName(op.name);

		if (canonical === wanted) return op.methods.length === 0 ? 1 : 0;

		if (method && lastSegment(op.name) === method.toLowerCase()) return 2;

		if (method && op.methods.includes(method)) return 3;

		return 4;
	};

	return [...matches].sort((a, b) => rank(a) - rank(b) || a.name.localeCompare(b.name))[0];
}

/** True when the logs op is on offer, bare or prefixed. */
export function hasRuntimeLogs(ops: RuntimeOp[]): boolean {
	return ops.some((op) => matchesRuntimeName(op.name, 'logs'));
}

/**
 * The error of a runtime answer that says `ok: false` - some ops report a
 * refusal with HTTP 200 - or null when the answer did not refuse.
 */
export function runtimeAnswerError(value: unknown): string | null {
	const record = asRecord(value);

	if (!record || record.ok !== false) return null;

	return asString(record.error) || 'The runtime op was refused.';
}

/** A logs answer as the panel reads it; a malformed entry is left out rather than shown wrong. */
export function readRuntimeLogsResponse(value: unknown): ApiRuntimeLogsResponse {
	const record = asRecord(value);
	const list: unknown[] = Array.isArray(record?.entries) ? record.entries : [];
	const entries: ApiRuntimeLogEntry[] = [];

	for (const item of list) {
		const entry = asRecord(item);
		const seq = asNumber(entry?.seq);

		if (!entry || seq === undefined) continue;

		entries.push({
			feature: asString(entry.feature),
			level: asString(entry.level) || 'info',
			seq,
			text: typeof entry.text === 'string' ? entry.text : '',
			ts_ms: asNumber(entry.ts_ms) ?? 0
		});
	}

	return {
		dropped: asNumber(record?.dropped),
		entries,
		next_seq: asNumber(record?.next_seq)
	};
}

/**
 * One log entry as the export writes it. The ring keeps the raw log callback
 * text, which usually ends in a newline and can hold more: the lines after the
 * first are indented under the entry's prefix, so each entry stays one record.
 */
export function formatRuntimeLogLine(entry: ApiRuntimeLogEntry): string {
	const time = new Date(entry.ts_ms).toISOString();
	const text = entry.text.trimEnd().replace(/\r\n/g, '\n').replace(/\n/g, '\n    ');

	return `[${entry.seq}] ${time} ${entry.level.toUpperCase().padEnd(5)} ${entry.feature} ${text}`;
}

/** The visible log as a text file: a header with the filters, then one line per entry. */
export function runtimeLogsToText(
	entries: ApiRuntimeLogEntry[],
	filter: { features: string[]; level: string }
): string {
	const header = [
		`# RDNA2 runtime logs - ${new Date().toISOString()}`,
		`# level >= ${filter.level} - features: ${filter.features.length > 0 ? filter.features.join(', ') : 'all'}`,
		`# ${entries.length} entries`
	];

	return [...header, ...entries.map(formatRuntimeLogLine)].join('\n');
}

/** The colour a level reads in: errors in the danger colour, warnings amber, the rest muted. */
export function runtimeLogLevelClass(level: string): string {
	switch (level.toLowerCase()) {
		case 'error':
			return 'text-destructive';
		case 'warn':
			return 'text-amber-600 dark:text-amber-400';
		case 'info':
			return 'text-foreground';
		case 'debug':
			return 'text-muted-foreground';
		default:
			return 'text-muted-foreground/70';
	}
}

/**
 * Flattens an answer into dotted key/value rows for a read-only list: objects by
 * key, arrays by index, primitives as text. Bounded in depth, rows and text
 * length, so a huge telemetry answer cannot stall the settings dialog. A dotted
 * path that collides with a literal key is suffixed (`a.b#2`), so a keyed list
 * never sees a duplicate.
 */
export function flattenRuntimeValue(value: unknown): RuntimeValueRow[] {
	const rows: RuntimeValueRow[] = [];
	const used = new Set<string>();
	const push = (key: string, text: string): void => {
		const base = key || 'value';

		let unique = base;
		let counter = 2;

		while (used.has(unique)) unique = `${base}#${counter++}`;

		used.add(unique);
		rows.push({ key: unique, value: text });
	};
	const walk = (current: unknown, path: string, depth: number): void => {
		if (rows.length >= FLATTEN_LIMIT.ROWS) return;

		if (current === null) {
			push(path, 'null');

			return;
		}

		if (typeof current === 'string') {
			push(
				path,
				current.length > FLATTEN_LIMIT.TEXT ? `${current.slice(0, FLATTEN_LIMIT.TEXT)}…` : current
			);

			return;
		}

		if (typeof current === 'number' || typeof current === 'boolean') {
			push(path, String(current));

			return;
		}

		if (depth >= FLATTEN_LIMIT.DEPTH) return;

		if (Array.isArray(current)) {
			const items: unknown[] = current;

			items.slice(0, 50).forEach((item, index) => walk(item, `${path}[${index}]`, depth + 1));

			return;
		}

		const record = asRecord(current);

		if (!record) return;

		for (const key of Object.keys(record).sort()) {
			walk(record[key], path ? `${path}.${key}` : key, depth + 1);
		}
	};

	walk(value, '', 0);

	return rows;
}

/** The feature switches of a features answer. */
/** The measured cost per architecture, as one "arch: note" line each; plain strings pass through. */
function readFeatureCost(value: unknown): string | undefined {
	const text = asString(value).trim();

	if (text) return text;

	const record = asRecord(value);

	if (!record) return undefined;

	const lines = Object.entries(record)
		.map(([architecture, note]) => `${architecture}: ${asString(note).trim()}`)
		.filter((line) => !line.endsWith(':'));

	return lines.length > 0 ? lines.join('\n') : undefined;
}

export function readRuntimeFeatures(value: unknown): ApiRuntimeFeature[] {
	const record = asRecord(value);
	const list: unknown[] = Array.isArray(record?.features) ? record.features : [];
	const features: ApiRuntimeFeature[] = [];

	for (const item of list) {
		const row = asRecord(item);
		const name = asString(row?.name);

		if (!row || !name) continue;

		features.push({
			config: asRecord(row.config) ?? undefined,
			cost: readFeatureCost(row.cost),
			description: asString(row.description) || undefined,
			enabled: row.enabled === true,
			name
		});
	}

	return features;
}

/** The checkpoints a checkpoints answer lists, in the fields the panel shows. */
export function readCheckpointSummaries(value: unknown): RuntimeCheckpointSummary[] {
	const record = asRecord(value);
	const list: unknown[] = Array.isArray(record?.checkpoints) ? record.checkpoints : [];
	const checkpoints: RuntimeCheckpointSummary[] = [];

	for (const item of list) {
		const row = asRecord(item);
		const id = asString(row?.id);

		if (!row || !id) continue;

		checkpoints.push({
			available: row.available === true,
			conversationId: asString(row.conversation_id),
			corrupt: row.corrupt === true,
			createdAtMs: asNumber(row.created_at_unix_ms) ?? 0,
			id,
			kind: asString(row.kind),
			label: asString(row.label),
			sizeBytes: asNumber(row.size_bytes) ?? 0
		});
	}

	return checkpoints;
}

/** The three CPU helper workers, in the order the panel shows them. */
const CPU_SLOTS: CpuModelSlot[] = ['embed', 'rank', 'reason'];

/** The slot a cpu.models entry names, by its short name or the worker's long one. */
function cpuSlotOf(value: unknown): CpuModelSlot | null {
	const name = asString(value).toLowerCase();

	if (name === 'embed' || name === 'embedding' || name === 'embeddings') return 'embed';

	if (name === 'rank' || name === 'ranking' || name === 'rerank' || name === 'reranker')
		return 'rank';

	if (
		name === 'generate' ||
		name === 'reason' ||
		name === 'reasoning' ||
		name === 'small_reasoning'
	)
		return 'reason';

	return null;
}

/** One CPU helper worker as the panel shows it; unknown fields read as empty. */
function readCpuModelStatus(slot: CpuModelSlot, row: Record<string, unknown>): CpuModelStatus {
	return {
		device: asString(row.device) || 'CPU',
		error: asString(row.error ?? row.last_error),
		id: asString(row.id ?? row.model ?? row.name),
		loaded: row.loaded === true,
		nCtx: asNumber(row.n_ctx ?? row.nCtx ?? row.context),
		path: asString(row.path),
		slot,
		usesIgpu: row.uses_igpu === true || row.usesIgpu === true
	};
}

/** The model files a cpu.models answer offers: objects with a path, or bare paths. */
function readCpuModelFiles(value: unknown): CpuModelFile[] {
	const list: unknown[] = Array.isArray(value) ? value : [];
	const files: CpuModelFile[] = [];
	const seen = new Set<string>();

	for (const item of list) {
		const row = asRecord(item);
		const path =
			typeof item === 'string' ? item.trim() : asString(row?.path ?? row?.file ?? row?.name);

		if (!path || seen.has(path)) continue;

		seen.add(path);
		files.push({ bytes: asNumber(row?.bytes ?? row?.size), path });
	}

	return files;
}

/**
 * The cpu.models answer as the panel reads it: the three CPU helper workers and
 * the model files on offer. The server may list the workers under their long
 * names (`embedding`, `reranker`, `small_reasoning`), as a list keyed by `slot`,
 * or as a map of slot to status, so every shape is read and the result always
 * has the three slots in order, a missing one left empty. available_models is
 * optional: an older server lists no files.
 */
export function readCpuModels(value: unknown): CpuModelsSnapshot {
	const record = asRecord(value);
	const found = new Map<CpuModelSlot, CpuModelStatus>();
	const add = (hint: unknown, entry: unknown): void => {
		const row = asRecord(entry);

		if (!row) return;

		const slot = cpuSlotOf(row.slot) ?? cpuSlotOf(hint) ?? cpuSlotOf(row.name) ?? cpuSlotOf(row.id);

		if (slot && !found.has(slot)) found.set(slot, readCpuModelStatus(slot, row));
	};
	const listed = record?.models ?? record?.slots ?? record?.workers;

	if (Array.isArray(value)) {
		for (const item of value) add(undefined, item);
	} else if (Array.isArray(listed)) {
		for (const item of listed) add(undefined, item);
	} else if (asRecord(listed)) {
		for (const [key, item] of Object.entries(asRecord(listed) ?? {})) add(key, item);
	}

	if (record) {
		for (const [key, item] of Object.entries(record)) {
			if (key === 'available_models' || key === 'models' || key === 'slots' || key === 'workers')
				continue;

			add(key, item);
		}
	}

	return {
		available: readCpuModelFiles(record?.available_models),
		slots: CPU_SLOTS.map((slot) => found.get(slot) ?? readCpuModelStatus(slot, {}))
	};
}

/** One ranked source a library search returned. */
export interface LibrarySearchHit {
	filePath: string;
	score: number;
	snippet: string;
	startLine: number;
}

/** The index.search answer as the Library reads it. */
export interface LibrarySearchResult {
	embeddingModel: string;
	fastHits: number;
	hits: LibrarySearchHit[];
	memoryAnswer: string;
	/** Which memory path answered: "fast" (a source excerpt) or "deliberate". */
	path: string;
	/** How many source vectors the workspace index holds (0 = lexical only). */
	vectors: number;
}

/** The index.search answer: the memory-intelligence answer and the ranked sources. */
export function readLibrarySearch(value: unknown): LibrarySearchResult {
	const record = asRecord(value);
	const hits: LibrarySearchHit[] = [];

	for (const item of Array.isArray(record?.results) ? record.results : []) {
		const row = asRecord(item);
		const filePath = asString(row?.file_path);

		if (!filePath) continue;

		hits.push({
			filePath,
			score: asNumber(row?.score) ?? 0,
			snippet: asString(row?.snippet),
			startLine: asNumber(row?.start_line) ?? 0
		});
	}

	const dmem = asRecord(record?.dmem);

	return {
		embeddingModel: asString(record?.embedding_model),
		fastHits: asNumber(dmem?.fast_hits) ?? 0,
		hits,
		memoryAnswer: asString(dmem?.answer),
		path: asString(dmem?.path),
		vectors: asNumber(record?.cpu_only_vectors) ?? 0
	};
}

/** The conversations a whiflash answer lists, with their routing state. */
export function readWhiflashConversations(value: unknown): ApiWhiflashConversation[] {
	const record = asRecord(value);
	const list: unknown[] = Array.isArray(record?.conversations) ? record.conversations : [];
	const conversations: ApiWhiflashConversation[] = [];

	for (const item of list) {
		const row = asRecord(item);
		const id = asString(row?.conversation_id);

		if (!row || !id) continue;

		conversations.push({
			ar_score: asNumber(row.ar_score),
			conversation_id: id,
			diffusion_score: asNumber(row.diffusion_score),
			paradigm: asString(row.paradigm) || undefined,
			reason: asString(row.reason) || undefined,
			switched: row.switched === true
		});
	}

	return conversations;
}

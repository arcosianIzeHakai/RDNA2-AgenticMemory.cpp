/**
 * The runtime control surface (/v1/runtime): the server's bounded log ring and
 * the ops its index lists. The server may be an older one that answers with
 * fewer fields - or none - so every answer is normalized before the UI sees it.
 */

/** One entry of the server's bounded runtime log ring. */
export interface ApiRuntimeLogEntry {
	/** The subsystem that wrote it: ssd, kv, kvarn, spec, moe, ... */
	feature: string;
	level: string;
	/** Its place in the ring: a tail reads on from the newest seq it has. */
	seq: number;
	text: string;
	/** Epoch milliseconds. */
	ts_ms: number;
}

/** A page of the runtime log tail. */
export interface ApiRuntimeLogsResponse {
	/** Entries the ring dropped before they could be read. */
	dropped?: number;
	entries: ApiRuntimeLogEntry[];
	/** The cursor to read on from; the last entry's seq when there were entries. */
	next_seq?: number;
}

/** What the runtime index says about one op. */
export interface RuntimeOp {
	/** The arguments the op documents, by name. */
	args: string[];
	description: string;
	/** The HTTP methods the op accepts, e.g. ['GET', 'POST']. */
	methods: string[];
	name: string;
	/** The resource path the op stands for, when the index names it. */
	path: string;
}

/** One runtime feature, as the features op lists it. */
export interface ApiRuntimeFeature {
	config?: Record<string, unknown>;
	/**
	 * Measured tok/s cost per model architecture (e.g. `{ qwen35: 'prefill ~538 vs ~1,672 tok/s' }`),
	 * flattened to one line per architecture; the "?" tooltip shows only this. Empty when unmeasured.
	 */
	cost?: string;
	description?: string;
	enabled: boolean;
	name: string;
}

/** One saved KV checkpoint, as the checkpoints op lists it, in the fields the UI shows. */
export interface RuntimeCheckpointSummary {
	available: boolean;
	conversationId: string;
	corrupt: boolean;
	createdAtMs: number;
	id: string;
	kind: string;
	label: string;
	sizeBytes: number;
}

/** A conversation's WhiFlash routing state, as the whiflash op lists it. */
export interface ApiWhiflashConversation {
	ar_score?: number;
	conversation_id: string;
	diffusion_score?: number;
	paradigm?: string;
	reason?: string;
	switched?: boolean;
}

/** One model file the cpu.models op offers for a CPU helper worker. */
export interface CpuModelFile {
	/** The file's size in bytes, when the server reports it. */
	bytes?: number;
	path: string;
}

/** The CPU helper worker a status entry describes: embedding, reranking or small reasoning. */
export type CpuModelSlot = 'embed' | 'rank' | 'reason';

/** One CPU helper worker's state, as the cpu.models op reports it. */
export interface CpuModelStatus {
	/** The device the worker runs on: the CPU, never the GPU or the iGPU. */
	device: string;
	error: string;
	id: string;
	loaded: boolean;
	/** The context the loaded worker was created with. */
	nCtx?: number;
	path: string;
	slot: CpuModelSlot;
	/** Whether the server reports the worker on the iGPU; it never should. */
	usesIgpu: boolean;
}

/** The cpu.models answer: the three CPU helper workers and the model files on offer. */
export interface CpuModelsSnapshot {
	available: CpuModelFile[];
	/** Always the three slots, in embed, rank, reason order, even when one is missing. */
	slots: CpuModelStatus[];
}

/** One key/value row a runtime answer is shown as. */
export interface RuntimeValueRow {
	key: string;
	value: string;
}

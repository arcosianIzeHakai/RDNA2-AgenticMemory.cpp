/**
 * The runtime log surface: what the server's log ring can filter by and how the
 * Logs settings tab reads it. The names are the server's contract
 * (tools/server/server-log-service.h); an unknown one is refused with a 400.
 */

/** The features the server tags log entries with. */
export const RUNTIME_LOG_FEATURES = [
	'ssd',
	'kv',
	'kvarn',
	'spec',
	'moe',
	'computer-use',
	'storage',
	'server',
	'hip',
	'model',
	'media'
] as const;

/** The levels the server understands, lowest first: a level filter is a minimum. */
export const RUNTIME_LOG_LEVELS = ['trace', 'debug', 'info', 'warn', 'error'] as const;

/** How the Logs settings tab reads the ring. */
export const RUNTIME_LOG_TAIL = {
	/** Entries asked for per poll; the server clamps the limit to 1..2000. */
	LIMIT: 500,
	/** The newest entries kept on screen before the oldest are let go. */
	MAX_ENTRIES: 5000,
	/** How often the tail polls while it is open and not paused. */
	POLL_MS: 1000,
	/** How long an absent endpoint is left alone before it is tried again. */
	RETRY_UNAVAILABLE_MS: 5000
} as const;

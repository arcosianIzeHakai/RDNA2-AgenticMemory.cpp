/**
 * runtimeLogsStore - the live tail of the server's runtime log ring
 *
 * Reads the logs op of /v1/runtime once a second while the Logs settings tab is
 * open, after the newest seq it has, and keeps what came back. The filters are
 * the panel's: changing one restarts the tail from the beginning. An older
 * server without the endpoint leaves the tail unavailable, quietly, and it is
 * tried again every few seconds.
 */

import { RUNTIME_LOG_FEATURES, RUNTIME_LOG_TAIL } from '#lib/constants/runtime-logs.constants.ts';
import { RuntimeService } from '#lib/services/runtime.service.ts';
import type { ApiRuntimeLogEntry, ApiRuntimeLogsResponse } from '#lib/types/index.ts';
import { ApiError } from '#lib/utils/index.ts';

class RuntimeLogsStore {
	/** null until the endpoint has answered once, false when the server has no log ring. */
	available = $state<boolean | null>(null);
	/** Entries the ring dropped before they could be read. */
	dropped = $state(0);
	/** Append-only from the UI's side: a page replaces the array, no entry is ever mutated. */
	entries = $state.raw<ApiRuntimeLogEntry[]>([]);
	error = $state<string | null>(null);
	features = $state<string[]>([]);
	level = $state('info');
	paused = $state(false);
	private generation = 0;
	private inFlight = false;
	private nextSeq = 0;
	private timer: ReturnType<typeof setInterval> | null = null;
	private unavailableAt = 0;
	private watchers = 0;

	get isUnavailable(): boolean {
		return this.available === false;
	}

	/** Empties the panel and the server's ring; a page already on its way is discarded. */
	async clear(): Promise<void> {
		this.generation++;

		try {
			await RuntimeService.clearLogs();
			this.entries = [];
			this.dropped = 0;
			this.error = null;
		} catch (error: unknown) {
			this.fail(error);
		}
	}

	pause(): void {
		this.paused = true;
	}

	/** Reads the next page, unless a read is still in flight or the tail is paused. */
	async poll(): Promise<void> {
		if (this.inFlight || this.paused) return;

		if (
			this.available === false &&
			Date.now() - this.unavailableAt < RUNTIME_LOG_TAIL.RETRY_UNAVAILABLE_MS
		) {
			return;
		}

		this.inFlight = true;

		const generation = this.generation;

		try {
			const page = await RuntimeService.logs({
				after: this.nextSeq,
				features: this.features,
				level: this.level,
				limit: RUNTIME_LOG_TAIL.LIMIT
			});

			// the filters changed or the panel cleared while this page was on its way
			if (generation !== this.generation || this.paused) return;

			this.applyPage(page);
		} catch (error: unknown) {
			if (generation === this.generation) this.fail(error);
		} finally {
			this.inFlight = false;
		}
	}

	async resume(): Promise<void> {
		this.paused = false;
		await this.poll();
	}

	/** Tries an absent endpoint again, now. */
	async retry(): Promise<void> {
		this.available = null;
		this.error = null;
		await this.poll();
	}

	/** Takes the features to filter by, in the server's own order. */
	async setFeatures(features: string[]): Promise<void> {
		this.features = RUNTIME_LOG_FEATURES.filter((feature) => features.includes(feature));
		await this.restart();
	}

	async setLevel(level: string): Promise<void> {
		if (level === this.level) return;

		this.level = level;
		await this.restart();
	}

	/** Switches between every feature and none, which the server reads as all. */
	async toggleAll(): Promise<void> {
		this.features =
			this.features.length === RUNTIME_LOG_FEATURES.length ? [] : [...RUNTIME_LOG_FEATURES];
		await this.restart();
	}

	/** Starts the tail; call it from an $effect and hand the effect the returned cleanup. */
	watch(): () => void {
		this.watchers++;
		void this.poll();
		this.timer ??= setInterval(() => void this.poll(), RUNTIME_LOG_TAIL.POLL_MS);

		let stopped = false;

		return () => {
			if (stopped) return;

			stopped = true;
			this.watchers--;

			if (this.watchers <= 0) this.stop();
		};
	}

	private append(entries: ApiRuntimeLogEntry[]): void {
		const last = this.entries[this.entries.length - 1]?.seq ?? 0;
		const fresh = entries.filter((entry) => entry.seq > last);

		if (fresh.length === 0) return;

		const merged = [...this.entries, ...fresh];

		this.entries =
			merged.length > RUNTIME_LOG_TAIL.MAX_ENTRIES
				? merged.slice(-RUNTIME_LOG_TAIL.MAX_ENTRIES)
				: merged;
	}

	/**
	 * A page as the tail reads it. A page that goes backwards - a lower next_seq
	 * than the cursor, an entry at or before the newest kept one, a lower dropped
	 * count - means the server restarted and its seq counter with it, so the tail
	 * starts over rather than waiting forever after a seq that will never return.
	 */
	private applyPage(page: ApiRuntimeLogsResponse): void {
		const last = this.entries[this.entries.length - 1]?.seq ?? 0;
		const restarted =
			(page.next_seq !== undefined && page.next_seq < this.nextSeq) ||
			page.entries.some((entry) => entry.seq <= last) ||
			(page.dropped !== undefined && page.dropped < this.dropped);

		if (restarted) {
			this.resetCursor();

			return;
		}

		this.available = true;
		this.error = null;

		if (page.dropped !== undefined) this.dropped = page.dropped;

		this.append(page.entries);
		// the cursor never goes backwards, even when the server reports nothing new
		this.nextSeq = Math.max(this.nextSeq, page.next_seq ?? this.nextSeq);
	}

	private fail(error: unknown): void {
		// an older server has no runtime endpoint at all: that is a state, not an error
		if (error instanceof ApiError && (error.status === 404 || error.status === 405)) {
			this.available = false;
			this.unavailableAt = Date.now();

			return;
		}

		this.error = error instanceof Error ? error.message : String(error);
	}

	/** Drops the tail and the cursor, and makes pages already on their way stale. */
	private resetCursor(): void {
		this.generation++;
		this.entries = [];
		this.dropped = 0;
		this.nextSeq = 0;
	}

	private async restart(): Promise<void> {
		this.resetCursor();
		this.error = null;
		this.available = null;
		await this.poll();
	}

	private stop(): void {
		if (this.timer) clearInterval(this.timer);

		this.timer = null;
	}
}

export const runtimeLogsStore = new RuntimeLogsStore();

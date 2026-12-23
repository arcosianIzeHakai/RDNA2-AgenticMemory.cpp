<script lang="ts">
	// Judge or override one DoD criterion. The server authenticates the
	// reviewer, so a refusal is shown here and the dialog stays open.
	import { DialogConfirmation } from '#lib/components/app/index.ts';
	import { missionsStore } from '#lib/stores/index.ts';
	import { untrack } from 'svelte';

	let verdict = $state<'verified' | 'failed' | 'waived'>('verified');
	let reason = $state('');

	const target = $derived(missionsStore.overrideTarget);

	// A new criterion starts from what the server last said about it.
	$effect(() => {
		const current = target?.criterion;

		if (!current) return;

		untrack(() => {
			verdict =
				current.verdict === 'failed'
					? 'failed'
					: current.verdict === 'waived'
						? 'waived'
						: 'verified';
			reason = '';
		});
	});
</script>

<DialogConfirmation
	cancelText="Cancel"
	confirmText="Record verdict"
	description={target ? `${target.criterion.id}: ${target.criterion.text}` : ''}
	onCancel={() => missionsStore.closeOverride()}
	onConfirm={() => void missionsStore.confirmOverride(verdict, reason)}
	open={target !== null}
	title="Approve or override"
>
	{#if target}
		<div class="flex flex-col gap-3 py-2">
			<div class="rounded-md border border-border/60 px-2 py-1.5 text-body-sm">
				<p>{target.criterion.text || target.criterion.id}</p>

				<p class="text-caption text-muted-foreground">
					Server verdict: {target.criterion.verdict}
					{target.criterion.source ? `· ${target.criterion.source}` : ''}
				</p>
			</div>

			<label class="flex flex-col gap-1">
				<span class="text-caption font-medium text-muted-foreground">Verdict</span>

				<select
					bind:value={verdict}
					class="rounded-md border border-border bg-background px-2 py-1.5 text-body-sm"
				>
					<option value="verified">Verified - the criterion is met</option>

					<option value="failed">Failed - the criterion is not met</option>

					<option value="waived">Waived - accepted as not applicable</option>
				</select>
			</label>

			<label class="flex flex-col gap-1">
				<span class="text-caption font-medium text-muted-foreground">Reason</span>

				<textarea
					bind:value={reason}
					class="min-h-16 w-full rounded-md border border-border bg-background px-2 py-1.5 text-body-sm"
					placeholder="Why is this the right verdict?"
				></textarea>
			</label>

			{#if missionsStore.error}
				<p
					class="rounded-md border border-destructive/40 bg-destructive/5 px-2 py-1.5 text-caption text-destructive"
				>
					{missionsStore.error}
				</p>
			{/if}
		</div>
	{/if}
</DialogConfirmation>

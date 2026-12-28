<script lang="ts">
	import type { DoDTask, Mission } from '#lib/types/index.ts';
	import { missionOutcomeText } from '#lib/utils/mission-outcome.ts';
	let { mission, task }: { mission: Mission; task: DoDTask | null } = $props();
	let message = $state('');
	let manual = $state(false);
	const report = $derived(missionOutcomeText(mission, task));
	async function copy(): Promise<void> {
		try {
			await navigator.clipboard.writeText(report);
			message = 'Outcome copied.';
			manual = false;
		} catch {
			message = 'Select the report below to copy it.';
			manual = true;
		}
	}
	function download(): void {
		const url = URL.createObjectURL(new Blob([report], { type: 'text/markdown;charset=utf-8' }));
		const link = document.createElement('a');

		link.href = url;
		link.download = `mission-${mission.id.replace(/[^a-zA-Z0-9_-]/g, '_')}.md`;
		link.click();
		setTimeout(() => URL.revokeObjectURL(url), 1000);
	}
</script>

<div class="mt-2">
	<div class="flex flex-wrap gap-1.5">
		<button class="rounded-md border border-border px-2.5 py-1 text-caption hover:bg-muted" onclick={() => void copy()} type="button">Copy outcome</button>

		<button class="rounded-md border border-border px-2.5 py-1 text-caption hover:bg-muted" onclick={download} type="button">Export outcome</button>
	</div>

	{#if message}<p class="mt-1 text-caption text-muted-foreground" role="status">{message}</p>{/if}

	{#if manual}<textarea aria-label="Mission outcome" class="mt-1 w-full rounded-md border border-border p-2 text-caption" readonly value={report}></textarea>{/if}
</div>

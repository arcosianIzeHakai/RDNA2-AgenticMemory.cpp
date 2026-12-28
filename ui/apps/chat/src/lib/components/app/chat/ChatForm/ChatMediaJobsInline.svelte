<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { X } from '@lucide/svelte';
	import MediaJob from '#lib/components/app/settings/SettingsChat/MediaJob.svelte';
	import { ICON_CLASS_SM } from '#lib/constants/index.ts';
	import { RuntimeService } from '#lib/services/index.ts';
	import {
		type DirectMediaChatJob,
		mediaChatJobsStore	} from '#lib/stores/media-chat-jobs.svelte.ts';
	import { mediaReceipt, mediaRecord, mediaRequest } from '#lib/utils/media-generation.mjs';
	import { untrack } from 'svelte';

	let { convId }: { convId: string | undefined } = $props();

	const entries = $derived(mediaChatJobsStore.forConversation(convId));
	let replayErrors = $state<Record<string, string>>({});

	$effect(() => {
		const id = convId;

		untrack(() => {
			if (id) {
				void mediaChatJobsStore.attachDraftToConversation(id).then(() => mediaChatJobsStore.sync(id, true));
			} else {
				void mediaChatJobsStore.sync(undefined);
			}
		});
	});

	async function rerun(entry: DirectMediaChatJob, replaySeed?: number) {
		replayErrors = { ...replayErrors, [entry.jobId]: '' };
		try {
			let chosenSeed = replaySeed;

			if (chosenSeed === undefined) {
				const buf = new Uint32Array(1);

				crypto.getRandomValues(buf);
				chosenSeed = buf[0] & 0x7fffffff;
			}

			const params = mediaRequest(entry.profileId, entry.prompt, {
				replay: replaySeed !== undefined,
				seed: chosenSeed,
				values: entry.values
			});

			params.action = entry.actionId;
			params.capability = entry.capability;
			params.conversation_id = convId || mediaChatJobsStore.draftId;
			const answer = await RuntimeService.postOp(entry.op, params);
			const nextId = mediaReceipt(answer);

			if (!nextId) throw new Error(String(mediaRecord(answer).error || 'Generation was refused.'));

			mediaChatJobsStore.add({
				actionId: entry.actionId,
				actionLabel: entry.actionLabel,
				capability: entry.capability,
				convKey: convId || mediaChatJobsStore.draftId,
				jobId: nextId,
				op: entry.op,
				profileId: entry.profileId,
				prompt: entry.prompt,
				seed: chosenSeed,
				values: entry.values
			});
		} catch (e) {
			replayErrors = {
				...replayErrors,
				[entry.jobId]: e instanceof Error ? e.message : String(e)
			};
		}
	}
</script>

{#if entries.length > 0}
	<div class="mx-auto flex w-full max-w-3xl flex-col gap-3 py-3" data-testid="direct-media-jobs">
		{#each entries as entry (entry.jobId)}
			<div class="space-y-2 rounded-xl border border-divider bg-background/80 p-3">
				<div class="flex items-start justify-between gap-2">
					<div class="min-w-0 space-y-0.5">
						<p class="text-caption text-muted-foreground">
							{entry.actionLabel} · <span class="font-mono">{entry.profileId}</span>
						</p>

						<p class="break-words text-body-sm">{entry.prompt}</p>
					</div>

					<Button
						aria-label="Dismiss media card"
						class="size-6 shrink-0 p-0"
						onclick={() => mediaChatJobsStore.remove(entry.jobId)}
						size="sm"
						type="button"
						variant="ghost"
					>
						<X class={ICON_CLASS_SM} />
					</Button>
				</div>

				{#if replayErrors[entry.jobId]}
					<p class="text-caption text-destructive" role="alert">{replayErrors[entry.jobId]}</p>
				{/if}

				<MediaJob
					jobId={entry.jobId}
					onReplay={(s) => void rerun(entry, s)}
					onVariation={() => void rerun(entry)}
				/>
			</div>
		{/each}
	</div>
{/if}

<script lang="ts">
	import { buttonVariants } from '@ggml-org/llama-ui/ui/button';
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import { cn } from '@ggml-org/llama-ui/utils';
	import { AudioLines, Clapperboard, FileAudio, Film, Folder, Image, MessageSquare, Music, Paperclip, Plus } from '@lucide/svelte';
	import {
		ChatFormActionAddMcpServersSubmenu,
		ChatFormActionAddToolsRow
	} from '#lib/components/app/chat/index.ts';
	import {
		ATTACHMENT_MENU_TEXT,
		attachmentTooltipText,
		ICON_CLASS_DEFAULT
	} from '#lib/constants/index.ts';
	import { getChatFormActionsContext } from '#lib/contexts/index.ts';
	import { AttachmentAction, ToolSource } from '#lib/enums/index.ts';
	import { useAttachmentMenu } from '#lib/hooks/use-attachment-menu.svelte.ts';
	import { useToolsPanel } from '#lib/hooks/use-tools-panel.svelte.ts';
	import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
	import { toolsStore } from '#lib/stores/index.ts';
	import { mediaDefaultsStore } from '#lib/stores/media-defaults.svelte.ts';
	import type { MediaAction } from '#lib/utils/media-generation.mjs';

	interface Props {
		class?: string;
	}

	let { class: className = '' }: Props = $props();

	const chatFormActions = getChatFormActionsContext();
	const toolsPanel = useToolsPanel();
	const computerOn = $derived(
		!!toolsPanel.computerGroup && toolsPanel.isGroupChecked(toolsPanel.computerGroup)
	);
	const mcpServersEnabled = $derived(
		agentMode.enabled && toolsStore.isSourceEnabled(ToolSource.MCP)
	);

	// Hide optional specialized video+audio actions only when no matching profile exists.
	const menuMediaActions = $derived<MediaAction[]>(
		mediaDefaultsStore.actions.filter((a) => {
			if (a.capability === 'stt') return false;
			if (a.capability === 'video_audio_conditioned' || a.capability === 'video_audio_joint') {
				return a.available;
			}

			return true;
		})
	);

	let dropdownOpen = $state(false);
	let suppressCloseAutoFocus = false;

	const attachmentMenu = useAttachmentMenu(
		() => ({
			hasAudioModality: chatFormActions.hasAudioModality,
			hasVideoModality: chatFormActions.hasVideoModality,
			hasVisionModality: chatFormActions.hasVisionModality
		}),
		() => ({
			onFileUpload: chatFormActions.onFileUpload,
			onSystemPromptClick: chatFormActions.onSystemPromptClick
		}),
		() => {
			dropdownOpen = false;
		}
	);
</script>

<div class="flex items-center gap-1 {className}">
	<DropdownMenu.Root
		bind:open={dropdownOpen}
		onOpenChange={(open) => {
			if (!open) return;

			chatFormActions.onAddMenuOpen?.();
			toolsPanel.handleOpen();
			void mediaDefaultsStore.refresh();
		}}
	>
		<Tooltip.Root ignoreNonKeyboardFocus>
			<Tooltip.Trigger>
				{#snippet child({ props })}
					<DropdownMenu.Trigger
						{...props}
						class={cn(
							buttonVariants({ variant: 'ghost' }),
							'file-upload-button matte-key size-8 [--button-shadow:var(--elevation-key)] cursor-pointer rounded-full bg-background p-0 dark:bg-muted-foreground/15'
						)}
						disabled={chatFormActions.disabled}
					>
						<span class="sr-only"
							>{attachmentTooltipText(agentMode.enabled, mcpServersEnabled)}</span
						>

						<Plus class={ICON_CLASS_DEFAULT} />
					</DropdownMenu.Trigger>
				{/snippet}
			</Tooltip.Trigger>

			<Tooltip.Content>
				<p>{attachmentTooltipText(agentMode.enabled, mcpServersEnabled)}</p>
			</Tooltip.Content>
		</Tooltip.Root>

		<DropdownMenu.Content
			align="start"
			class="w-60"
			onCloseAutoFocus={(e) => {
				if (suppressCloseAutoFocus) {
					suppressCloseAutoFocus = false;
					e.preventDefault();
				}
			}}
		>
			<DropdownMenu.Item
				class="flex cursor-pointer items-center gap-2"
				onclick={() => attachmentMenu.callbacks[AttachmentAction.FILE_UPLOAD]()}
			>
				<Paperclip class={ICON_CLASS_DEFAULT} />

				<span class="flex min-w-0 items-center gap-2">
					<span>{ATTACHMENT_MENU_TEXT.ADD_FILES}</span>

					{#if attachmentMenu.supportedModalities.length > 0}
						<span class="flex items-center gap-0.75 text-muted-foreground">
							{#each attachmentMenu.supportedModalities as modality (modality.label)}
								<Tooltip.Root>
									<Tooltip.Trigger>
										<modality.icon class="size-2.75" />
									</Tooltip.Trigger>

									<Tooltip.Content>
										<p>{modality.label}</p>
									</Tooltip.Content>
								</Tooltip.Root>
							{/each}
						</span>
					{/if}
				</span>
			</DropdownMenu.Item>

			<DropdownMenu.Item
				class="flex cursor-pointer items-center gap-2"
				onclick={() => {
					suppressCloseAutoFocus = true;
					chatFormActions.onSystemPromptClick?.();
				}}
			>
				<MessageSquare class={ICON_CLASS_DEFAULT} />

				<span>{ATTACHMENT_MENU_TEXT.SYSTEM_MESSAGE}</span>
			</DropdownMenu.Item>

			{#if chatFormActions.onTranscribeAudioFile}
				<DropdownMenu.Item
					class="flex cursor-pointer items-center gap-2"
					data-voice-action="transcribe_file"
					onclick={() => {
						suppressCloseAutoFocus = true;
						dropdownOpen = false;
						chatFormActions.onTranscribeAudioFile?.();
					}}
				>
					<FileAudio class={ICON_CLASS_DEFAULT} />

					<span>Transcribe audio file</span>
				</DropdownMenu.Item>
			{/if}

			{#if computerOn && chatFormActions.onWorkingDirectoryClick}
				<DropdownMenu.Item
					class="flex cursor-pointer items-center gap-2"
					onclick={() => {
						suppressCloseAutoFocus = true;
						chatFormActions.onWorkingDirectoryClick?.();
					}}
				>
					<Folder class={ICON_CLASS_DEFAULT} />

					<span class="truncate">{chatFormActions.workingDirectoryLabel}</span>
				</DropdownMenu.Item>
			{/if}

			{#if chatFormActions.onCreateMedia && menuMediaActions.length > 0}
				<DropdownMenu.Separator />

				<DropdownMenu.Label class="px-2 py-1 text-caption text-muted-foreground">
					Create (direct)
				</DropdownMenu.Label>

				{#each menuMediaActions as action (action.id)}
					<DropdownMenu.Item
						class="flex cursor-pointer items-center gap-2"
						data-media-action={action.id}
						onclick={() => {
							suppressCloseAutoFocus = true;
							chatFormActions.onCreateMedia?.(action);
						}}
					>
						{#if action.capability === 'image'}
							<Image class={ICON_CLASS_DEFAULT} />
						{:else if action.capability === 'video'}
							<Clapperboard class={ICON_CLASS_DEFAULT} />
						{:else if action.capability === 'video_audio_conditioned' || action.capability === 'video_audio_joint'}
							<Film class={ICON_CLASS_DEFAULT} />
						{:else if action.capability === 'audio'}
							<Music class={ICON_CLASS_DEFAULT} />
						{:else}
							<AudioLines class={ICON_CLASS_DEFAULT} />
						{/if}

						<span class="flex-1 truncate">{action.label}</span>

						{#if !action.available}
							<span class="text-caption text-muted-foreground">No profile</span>
						{/if}
					</DropdownMenu.Item>
				{/each}

				<DropdownMenu.Separator />
			{/if}

			{#if mcpServersEnabled}
				<ChatFormActionAddMcpServersSubmenu />
			{/if}

			{#if agentMode.enabled}
				<ChatFormActionAddToolsRow
					onTools={() => {
						suppressCloseAutoFocus = true;
						chatFormActions.onToolsClick?.();
					}}
				/>
			{/if}
		</DropdownMenu.Content>
	</DropdownMenu.Root>
</div>

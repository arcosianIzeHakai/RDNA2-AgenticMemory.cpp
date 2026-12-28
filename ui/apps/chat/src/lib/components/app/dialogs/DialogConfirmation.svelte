<script lang="ts">
	import * as AlertDialog from '@ggml-org/llama-ui/ui/alert-dialog';
	import { KeyboardKey } from '#lib/enums/index.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		open: boolean;
		title: string;
		description: string;
		confirmText?: string;
		confirmDisabled?: boolean;
		cancelText?: string;
		variant?: 'default' | 'destructive';
		onConfirm: () => void;
		onCancel: () => void;
		onKeydown?: (event: KeyboardEvent) => void;
		children?: Snippet;
	}

	let {
		cancelText = 'Cancel',
		children,
		confirmDisabled = false,
		confirmText = 'Confirm',
		description,
		onCancel,
		onConfirm,
		onKeydown,
		open = $bindable(),
		title,
		variant = 'default'
	}: Props = $props();

	function handleKeydown(event: KeyboardEvent) {
		if (event.target instanceof HTMLTextAreaElement || event.target instanceof HTMLInputElement ||
			event.target instanceof HTMLButtonElement) return;

		if (event.key === KeyboardKey.ENTER) {
			event.preventDefault();

			if (!confirmDisabled) onConfirm();
		}

		onKeydown?.(event);
	}

	function handleOpenChange(newOpen: boolean) {
		if (!newOpen) {
			onCancel();
		}
	}
</script>

<AlertDialog.Root onOpenChange={handleOpenChange} {open}>
	<AlertDialog.Content onkeydown={handleKeydown}>
		<AlertDialog.Header>
			<AlertDialog.Title>{title}</AlertDialog.Title>

			<AlertDialog.Description>
				{description}
			</AlertDialog.Description>
		</AlertDialog.Header>

		{#if children}
			{@render children()}
		{/if}

		<AlertDialog.Footer>
			<AlertDialog.Cancel onclick={onCancel}>{cancelText}</AlertDialog.Cancel>

			<AlertDialog.Action disabled={confirmDisabled} onclick={onConfirm} {variant}>
				{confirmText}
			</AlertDialog.Action>
		</AlertDialog.Footer>
	</AlertDialog.Content>
</AlertDialog.Root>

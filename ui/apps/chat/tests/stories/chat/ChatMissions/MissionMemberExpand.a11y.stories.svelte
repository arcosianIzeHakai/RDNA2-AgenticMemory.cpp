<script lang="ts" module>
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import MissionMemberExpand from '#lib/components/app/chat/ChatMissions/MissionMemberExpand.svelte';
	import type { MissionBackgroundTask, MissionMember } from '#lib/types/index.ts';
	import { expect } from 'storybook/test';

	const { Story } = defineMeta({
		component: MissionMemberExpand,
		parameters: {
			layout: 'padded'
		},
		tags: ['!dev'],
		title: 'Llama Chat/Chat/ChatMissions/MissionMemberExpand/Accessibility'
	});

	const member: MissionMember = {
		actor: 'user',
		backend: '',
		error: '',
		model: 'Qwen3.8-9B-Q8_0.gguf',
		preset: 'balanced-16k',
		prompt: 'Exact prompt the server sent to this member.',
		reasoning: '',
		response: 'Final answer.',
		review: null,
		reviewReasoning: '',
		reviewToolActivity: [],
		status: 'completed',
		tokens: 0,
		toolActivity: []
	};

	const tasks: MissionBackgroundTask[] = [
		{
			actor: 'user',
			artifacts: [],
			commandKind: '',
			commandScript: '',
			createdMs: 0,
			cwd: '',
			error: '',
			id: 'task-1',
			logs: 'working\n',
			missionId: 'mission-1',
			onDone: '',
			owner: member.model,
			state: 'running',
			title: 'Tail the build log',
			updatedMs: 0
		}
	];
</script>

<Story
	args={{ member, missionId: 'mission-1', model: member.model, tasks }}
	name="ExpandTabControls"
	play={async ({ canvas }) => {
		await expect(canvas.getByText('Exact prompt the server sent to this member.')).toBeVisible();
		await expect(canvas.getByRole('button', { name: 'Back to mission' })).toBeVisible();
		await expect(canvas.getByRole('button', { name: 'Stop task task-1' })).toBeVisible();
		await expect(
			canvas.getByRole('button', { name: 'Send to agent for task task-1' })
		).toBeVisible();
		await expect(canvas.getByLabelText('Message for the agent owning task task-1')).toBeVisible();
	}}
/>

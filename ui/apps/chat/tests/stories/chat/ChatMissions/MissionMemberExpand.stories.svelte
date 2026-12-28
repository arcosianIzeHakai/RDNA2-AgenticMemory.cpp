<script lang="ts" module>
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import MissionMemberExpand from '#lib/components/app/chat/ChatMissions/MissionMemberExpand.svelte';
	import type { MissionBackgroundTask, MissionMember } from '#lib/types/index.ts';

	const { Story } = defineMeta({
		component: MissionMemberExpand,
		parameters: {
			layout: 'padded'
		},
		title: 'Llama Chat/Chat/ChatMissions/MissionMemberExpand'
	});

	const member: MissionMember = {
		actor: 'user',
		backend: 'board_model_host',
		error: '',
		model: 'Qwen3.8-9B-Q8_0.gguf',
		preset: 'balanced-16k',
		prompt:
			'You are a Round Table member invoked by the user.\nReview the seeded tool result and answer with evidence.',
		reasoning: 'The result shows two failing checks; both need a re-read.',
		response: 'The build passes; the lint check still fails on the generated file.',
		review: { verdicts: [{ evidence: 'log line 42', id: 'c1', verdict: 'verified' }] },
		reviewReasoning: 'The evidence names the exact failing command.',
		reviewToolActivity: [{ name: 'read_file' }],
		status: 'completed',
		tokens: 8123,
		toolActivity: [
			{ name: 'read_file', result: '42 lines read' },
			{ name: 'search', result: '3 hits' }
		]
	};

	const tasks: MissionBackgroundTask[] = [
		{
			actor: 'user',
			artifacts: [],
			commandKind: 'powershell',
			commandScript: 'Get-Content build.log -Tail 20',
			createdMs: 0,
			cwd: '',
			error: '',
			id: 'task-1',
			logs: 'starting\nreading build.log\n',
			missionId: 'mission-1',
			onDone: 'report',
			owner: 'Qwen3.8-9B-Q8_0.gguf',
			state: 'blocked',
			title: 'Tail the build log',
			updatedMs: 0
		},
		{
			actor: 'main_model',
			artifacts: ['report.md'],
			commandKind: 'python',
			commandScript: 'python summarize.py',
			createdMs: 0,
			cwd: '',
			error: '',
			id: 'task-2',
			logs: 'handed off after unload\n',
			missionId: 'mission-1',
			onDone: 'handoff_next',
			owner: '',
			state: 'handoff_pending',
			title: 'Summarize the run',
			updatedMs: 0
		}
	];
</script>

<Story
	args={{ member, missionId: 'mission-1', model: member.model, tasks }}
	name="BlockedAndHandoff"
/>

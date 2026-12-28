<script lang="ts" module>
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import MissionTaskPanel from '#lib/components/app/chat/ChatMissions/MissionTaskPanel.svelte';
	import type { MissionBackgroundTask } from '#lib/types/index.ts';
	import StateGallery from '$llama-ui-stories/helpers/StateGallery.svelte';
	import StateGalleryItem from '$llama-ui-stories/helpers/StateGalleryItem.svelte';

	const { Story } = defineMeta({
		component: MissionTaskPanel,
		parameters: {
			layout: 'padded'
		},
		title: 'Llama Chat/Chat/ChatMissions/MissionTaskPanel'
	});

	const task = (overrides: Partial<MissionBackgroundTask>): MissionBackgroundTask => ({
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
		state: 'running',
		title: 'Tail the build log',
		updatedMs: 0,
		...overrides
	});
</script>

<Story asChild name="States">
	<StateGallery columns={1}>
		<StateGalleryItem label="Running, owned">
			<MissionTaskPanel missionId="mission-1" tasks={[task({ id: 't1' })]} />
		</StateGalleryItem>

		<StateGalleryItem label="Blocked, owner notified">
			<MissionTaskPanel missionId="mission-1" tasks={[task({ id: 't2', state: 'blocked' })]} />
		</StateGalleryItem>

		<StateGalleryItem label="Handoff pending, no owner yet">
			<MissionTaskPanel
				missionId="mission-1"
				tasks={[task({ id: 't3', owner: '', state: 'handoff_pending' })]}
			/>
		</StateGalleryItem>

		<StateGalleryItem label="No tasks">
			<MissionTaskPanel missionId="mission-1" tasks={[]} />
		</StateGalleryItem>
	</StateGallery>
</Story>

<script lang="ts">
	// Round Table: the board. A round table with three seats around it.
	interface Props {
		class?: string;
	}

	let { class: className = '' }: Props = $props();
</script>

<svg
	aria-hidden="true"
	class={className}
	fill="none"
	stroke="currentColor"
	stroke-linecap="round"
	stroke-width="1.4"
	viewBox="0 0 24 24"
	xmlns="http://www.w3.org/2000/svg"
>
	<ellipse cx="12" cy="13.4" rx="7.6" ry="4.6" />

	<ellipse cx="12" cy="13" rx="4.4" ry="2.4" stroke-dasharray="1.5 1.8" />

	<path d="M6.6 10.7 12 6.4l5.4 4.3" />
	<!-- three seats -->
	<circle cx="12" cy="4.9" r="1.7" />

	<circle cx="4.7" cy="16.2" r="1.7" />

	<circle cx="19.3" cy="16.2" r="1.7" />
</svg>

<script lang="ts">
	// Argus: the many-eyed watch. A radar ring with a central eye and a ring of
	// smaller eyes, so the worker reads as "watching every plane at once".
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
	<circle cx="12" cy="12" r="9.2" />

	<circle cx="12" cy="12" r="5.6" stroke-dasharray="1.5 2" />

	<path d="M12 2.8v2.4M12 18.8v2.4M2.8 12h2.4M18.8 12h2.4" />

	<path d="m12 12 6.4-6.4" stroke-dasharray="1 1.8" />

	<!-- the central eye -->
	<ellipse cx="12" cy="12" rx="3.3" ry="2.1" />

	<circle cx="12" cy="12" fill="currentColor" r="0.95" stroke="none" />

	<!-- the other eyes -->
	<ellipse cx="7.1" cy="7.1" rx="1.25" ry="0.8" />

	<circle cx="7.1" cy="7.1" fill="currentColor" r="0.35" stroke="none" />

	<ellipse cx="16.9" cy="7.1" rx="1.25" ry="0.8" />

	<circle cx="16.9" cy="7.1" fill="currentColor" r="0.35" stroke="none" />

	<ellipse cx="16.9" cy="16.9" rx="1.25" ry="0.8" />

	<circle cx="16.9" cy="16.9" fill="currentColor" r="0.35" stroke="none" />

	<ellipse cx="7.1" cy="16.9" rx="1.25" ry="0.8" />

	<circle cx="7.1" cy="16.9" fill="currentColor" r="0.35" stroke="none" />
</svg>

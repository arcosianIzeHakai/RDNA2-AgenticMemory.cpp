<script lang="ts">
	import { cacheHitPercent, colorLevelValueTextClass, toolCatalogParts, toolCatalogTotal } from './context-gauge';
	import { CONTEXT_PART } from '#lib/constants/index.ts';
	import ContextGaugeBreakdown from './ContextGaugeBreakdown.svelte';
	import ContextGaugeDetails from './ContextGaugeDetails.svelte';
	import ContextGaugeLoadModel from './ContextGaugeLoadModel.svelte';
	import { gaugePopupClose } from './gauge-popup.svelte';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { FoldVertical, Loader2 } from '@lucide/svelte';
	import { useContextBreakdown } from '#lib/hooks/use-context-breakdown.svelte.ts';
	import { useContextGauge } from '#lib/hooks/use-context-gauge.svelte.ts';
	import { agenticStore, chatStore, conversationsStore, deviceStore } from '#lib/stores/index.ts';
	import { formatParameters } from '#lib/utils/formatters.ts';

	interface Props {
		/** The drawer brings its own title, so the panel drops the inline one there. */
		inDrawer?: boolean;
		/** The basics alone: how much is used of how much, its bar, and the average speeds. */
		basic?: boolean;
	}

	let { basic = false, inDrawer = false }: Props = $props();

	const gauge = useContextGauge();
	const breakdown = useContextBreakdown();

	// Setup & rules: the fixed cost of opening the window (system prompt and tool catalogs),
	// read off the same counted parts the breakdown bars show, plus this turn's cache hit rate
	const catalogParts = $derived(toolCatalogParts(breakdown.parts));
	const catalogTotal = $derived(toolCatalogTotal(breakdown.parts));
	const systemPart = $derived(breakdown.parts.find((part) => part.key === CONTEXT_PART.SYSTEM_PROMPT));
	const cacheHit = $derived(cacheHitPercent(gauge.currentCache, gauge.currentFresh));

	// The gauge hook wraps a processing state instance that only follows the
	// live stream while its own monitoring flag is set, so the panel instance
	// starts monitoring like the dial does.
	$effect(() => {
		gauge.startMonitoring();
	});

	const showProgressBar = $derived(
		gauge.contextTotal !== null &&
			gauge.contextTotal > 0 &&
			(gauge.activeModelId !== null || gauge.isActiveModelLoaded)
	);

	// a phone's drawer: a button a thumb finds
	const isTouchSized = $derived(inDrawer || deviceStore.isMobile);
	const showCompactButton = $derived(chatStore.canCompact(conversationsStore.activeMessages));

	const activeConvId = $derived(conversationsStore.activeConversation?.id ?? null);

	// A summary in flight keeps the panel open for the numbers, so the action
	// reports the run instead of inviting a second one.
	const isCompacting = $derived(activeConvId !== null && chatStore.isCompacting(activeConvId));

	const isCompactDisabled = $derived.by(() => {
		if (!activeConvId) return true;

		return chatStore.isChatLoading(activeConvId) || agenticStore.isRunning(activeConvId);
	});

	function handleCompact() {
		gaugePopupClose();
		chatStore.compactConversation();
	}
</script>

{#snippet usage()}
	<span class="font-mono text-muted-foreground">
		{formatParameters(gauge.contextUsed)}
		/ {gauge.contextTotal !== null ? formatParameters(gauge.contextTotal) : '-'}
	</span>
{/snippet}

{#snippet compactAction()}
	{#if showCompactButton}
		<Button
			class="w-full gap-1.5"
			disabled={isCompactDisabled}
			onclick={handleCompact}
			size={isTouchSized ? 'lg' : 'sm'}
			variant="secondary"
		>
			{#if isCompacting}
				<Loader2 class="size-icon-md animate-spin" />
				Compacting...
			{:else}
				<FoldVertical class="size-icon-md" />
				Compact conversation
			{/if}
		</Button>
	{/if}
{/snippet}

{#snippet partRow(label: string, tokens: number, percent: number | null, estimated: boolean)}
	<div class="flex items-center gap-2">
		<span class="min-w-0 flex-1 truncate text-muted-foreground">{label}</span>

		<span class="font-mono text-muted-foreground">
			{estimated ? '~' : ''}{formatParameters(tokens)}
		</span>

		<span class="w-12 text-right font-mono font-medium">
			{percent === null ? '' : `${percent.toFixed(1)}%`}
		</span>
	</div>
{/snippet}

{#snippet setupRules()}
	<div class="flex flex-col gap-2 border-t border-divider pt-3 text-caption max-md:text-body-sm">
		<h3 class="text-label-sm uppercase tracking-wide text-muted-foreground/70">Setup &amp; rules</h3>

		{#if systemPart}
			{@render partRow('System & instructions', systemPart.tokens, systemPart.percent, systemPart.estimated)}
		{/if}

		{#if catalogParts.length > 0}
			<div class="flex items-center gap-2">
				<span class="min-w-0 flex-1 truncate text-muted-foreground">Tool catalog total</span>

				<span class="font-mono font-medium">{formatParameters(catalogTotal)} tok</span>
			</div>

			{#each catalogParts as part (part.key)}
				{@render partRow(part.label, part.tokens, part.percent, part.estimated)}
			{/each}
		{/if}

		{#if cacheHit !== null}
			<div class="flex items-center gap-2">
				<span class="min-w-0 flex-1 truncate text-muted-foreground">KV cache hit</span>

				<span class="font-mono font-medium">{cacheHit.toFixed(1)}% this turn</span>
			</div>
		{/if}

		<p class="text-muted-foreground">
			Tool results and media count within Messages; server template overhead is not reported by the server.
		</p>
	</div>
{/snippet}

{#snippet body()}
	{#if gauge.activeModelId !== null && !gauge.isActiveModelLoaded}
		<ContextGaugeLoadModel
			isLoading={gauge.isActiveModelLoading}
			modelId={gauge.activeModelId}
			onLoad={gauge.loadModel}
		/>
	{:else if showProgressBar}
		<div class="flex justify-between text-caption text-muted-foreground max-md:text-body-sm">
			<span>
				<span class={colorLevelValueTextClass(gauge.colorLevel)}>{gauge.contextPercent}%</span>
				used
			</span>

			<span>
				<span class={colorLevelValueTextClass(gauge.colorLevel)}>
					{formatParameters(gauge.contextAvailable ?? 0)}
				</span>
				remaining
			</span>
		</div>

		<ContextGaugeBreakdown parts={breakdown.parts} used={breakdown.used} />

		{@render setupRules()}
	{:else}
		<div class="text-caption text-muted-foreground max-md:text-body-sm">
			No context info available
		</div>
	{/if}

	{#if gauge.hasAnyUsage}
		<ContextGaugeDetails
			averageDecodeSpeed={gauge.averageTokensPerSecond}
			averagePrefillSpeed={gauge.averagePrefillTokensPerSecond}
			cumulativeCacheTotal={gauge.cumulativeCacheTotal}
			cumulativeOutput={gauge.cumulativeOutput}
			cumulativeRead={gauge.cumulativeRead}
			currentCache={gauge.currentCache}
			currentFresh={gauge.currentFresh}
			currentOutput={gauge.currentOutput}
			currentRead={gauge.currentRead}
			kvTotal={gauge.kvTotal}
			speedsOnly={basic}
			transientDetails={gauge.transientDetails}
		/>
	{/if}
{/snippet}

<!-- the shell's padding is the panel's only margin, as in the form's other panels, rather than the
     two stacking; a drawer brings its own frame and so asks the panel for a wider one -->
<div class={['flex flex-col gap-3', inDrawer && 'px-4 pb-4 max-md:gap-4']}>
	{#if inDrawer}
		{@render usage()}
	{:else}
		<div class="flex items-center gap-2">
			<span class="font-medium">Context</span>

			<span class="text-muted-foreground">·</span>

			{@render usage()}
		</div>
	{/if}

	{@render body()}

	<!-- apart from the numbers above: the button compacts now -->
	{#if showCompactButton}
		<div class="mt-2 flex flex-col">
			{@render compactAction()}
		</div>
	{/if}
</div>

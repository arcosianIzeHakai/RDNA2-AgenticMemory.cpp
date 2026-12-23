/* Conversation compaction constants */
import { CONVERSATION_ID_SEPARATOR } from './stream.constants';

const SUMMARY_PLACEHOLDER = '{{SUMMARY}}';

export const COMPACTION = {
	// Output cap of a summary automatic compaction requests.
	AUTO_SUMMARY_MAX_TOKENS: 8192,
	// Keep the compacted working set below this share so a long task can continue
	// through repeated safe-boundary compactions without approaching the limit again.
	AUTO_TARGET_RATIO: 0.4,
	// Automatic context preparation runs before a model call once the exact
	// rendered prompt reaches this share of the model's context.
	AUTO_TRIGGER_RATIO: 0.85,
	// Characters a token takes on average, to size text no request has measured yet.
	CHARS_PER_TOKEN: 4,
	// What a run reports when a response ran into the end of the model's context.
	CONTEXT_END_ERROR: 'The response ran into the end of the model context',
	CONTEXT_TEMPLATE: `This conversation was compacted. Summary of the earlier exchange:\n\n${SUMMARY_PLACEHOLDER}`,
	// Share of the model's context an agentic run may leave filled before the run is
	// compacted on its own. A setting, this is where its default lives.
	DEFAULT_BUDGET_PERCENT: 80,
	// Steps a compaction keeps as written: a user message, or an assistant
	// message with its tool results.
	DEFAULT_PRESERVED_STEPS: 10,
	// The files, searches, commands and tools are recorded in code and follow the summary, so
	// the prompt asks for what they meant rather than for the list.
	DEFAULT_PROMPT: `Summarize this conversation so it can continue seamlessly in a fresh context, for the assistant that will resume it. If it opens with an earlier summary, carry over everything in it that still holds. Use these sections, leaving out any that would be empty:

## Goal
## Constraints and preferences
## Progress
### Done
### In progress
### Blocked
## Key decisions
## Next steps
## Critical context

The files read and modified, the searches and the commands run are listed after the summary on their own: do not list them, but say what was learned from the files that matter and what changed in them. Be brief and concrete. Return ONLY the summary.`,
	// Why the model stops once its output limit cut the answer.
	FINISH_CUT: 'length',
	MAX_BUDGET_PERCENT: 100,
	MIN_BUDGET_PERCENT: 1,
	// Steps a compaction keeps as written after the context overflowed a run: their sizes were
	// guessed too low, so all but the latest are summarized.
	OVERFLOW_KEPT_STEPS: 1,
	// Share of the model's context the steps a compaction keeps as written may take: a step
	// past it is summarized too, however few steps there are.
	RETAINED_CONTEXT_PERCENT: 20,
	// Server stream sessions are matched by exact id or by the id::* prefix,
	// so a prefixed identity keeps the summary stream inside the visibility
	// kick and byte-offset resume machinery while the reload probe for the
	// bare conversation id can never reattach it as a chat turn.
	STREAM_ID_PREFIX: `compact${CONVERSATION_ID_SEPARATOR}`,
	SUMMARY_PLACEHOLDER,
	// What a run reports when the output limit cut a tool call before it finished.
	TOOL_CALL_CUT_ERROR:
		'The response reached its output limit in the middle of a tool call, so the call did not run. Raise Max tokens in Settings and try again.'
} as const;

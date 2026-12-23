# Argus and Round Table missions

Argus and Round Table share one mission workflow in Chat. Open **Missions**, select **New mission**, and enter the goal. Use **Add models** to search the runtime catalog. Select the four models you want, then use the arrows to set their execution order. The picker remembers the selection for this browser origin. Start is available once the goal and at least one model are set.

You can add acceptance criteria under **Definition of done**. When left empty, the first model plans criteria from the goal. The goal itself is not treated as a verified criterion. A pending criterion does not prevent work from starting.

## How work runs

Starting captures the active chat's system prompt, working directory, selected tool definitions and resolved generation options. The native runtime executes the whole mission with each selected model in order. Each selected model then reviews the recorded results against the criteria. Completion requires the definition of done to pass. A failed or pending review can leave the mission needing attention.

The runtime owns the background work and checkpoints. Use **Pause** to stop progress, **Resume** to continue, or **Retry** or **Rework** when a blocked mission offers that action. Rework retains prior work and review evidence for the next attempt. **Stop** ends the mission.

## Reading results

Select a mission and open **Round Table** to inspect the selected models. Each model has separate sections for reasoning, tool activity, response, evidence and review. The drawer shows the current phase and progress. **Expand workspace** gives the panels more room. **Copy outcome** and **Export outcome** produce a local Markdown report of recorded results and reviews.

Mission selection and captured request settings do not change model files, server presets or global chat settings. The runtime must support the selected model and tool execution path. A tool definition alone does not establish that a client-only tool can run in the native worker.

## Validation status

The UI and native workflow have targeted automated checks. Live execution depends on the installed runtime, available models, tools and resources. A complete live run with the selected four models remains a separate validation step. Review the recorded evidence and gate results before treating any particular mission as complete.

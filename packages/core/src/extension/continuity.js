export const CONTINUITY_PROMPT = "Continue the user's current task until it is complete or requires user input. Context compaction is a checkpoint, not task completion. Preserve the user's objective, constraints, completed work and remaining steps across compaction. Do not repeat completed actions or invent new authorization."

// Structured sections keep the kernel's transcript deltas; returning systemPrompt would force a full replacement.
export function registerTaskContinuity(kernel) {
  kernel.on('before_agent_start', event => {
    // A run without tools only writes a reply: no task to carry on.
    if (!kernel.getActiveTools().length) return
    event.systemPromptOptions.sections.continuity = CONTINUITY_PROMPT
  })
}

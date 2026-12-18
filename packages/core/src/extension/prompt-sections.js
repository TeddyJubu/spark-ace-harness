// The SparkACEHarness prompt reaches the kernel through --system-prompt, which replaces
// The kernel's coding-agent preamble together with its rules. Keep the guidelines the
// active tools declare themselves, so overriding the identity drops no tool rule.
export function registerToolGuidelines(kernel) {
  kernel.on('before_agent_start', event => {
    const options = event.systemPromptOptions
    const declared = options.selectedTools.filter(name => !options.hiddenTools.includes(name))
    const rules = [...new Set([...declared.flatMap(name => options.toolGuidelines[name] || []), ...options.promptGuidelines].map(rule => rule.trim()).filter(Boolean))]
    if (rules.length) options.sections.tool_guidelines = rules.map(rule => `- ${rule}`).join('\n')
    else delete options.sections.tool_guidelines
  })
}

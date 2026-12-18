/** Maximum Unicode code points per document, regardless of where inference runs. */
export function privacyTextLimit(pipeline) {
  return pipeline === 'model_only' ? 2000 : 10000
}

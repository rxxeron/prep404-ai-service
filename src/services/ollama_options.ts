/**
 * Ollama `keep_alive` for chat requests. Reads OLLAMA_KEEP_ALIVE and defaults
 * to -1 (keep the model resident indefinitely, avoiding cold-load latency on
 * Lab PCs). Numeric values are sent as numbers (seconds, or -1 / 0); duration
 * strings such as "30m" or "24h" are passed through unchanged.
 */
export function ollamaKeepAlive(): number | string {
  const raw = (process.env.OLLAMA_KEEP_ALIVE ?? '').trim();
  if (!raw) return -1;
  if (/^-?\d+$/.test(raw)) return Number.parseInt(raw, 10);
  if (/^\d+(?:\.\d+)?(?:ms|s|m|h)$/.test(raw)) return raw;
  return -1;
}

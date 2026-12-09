/**
 * Contact-detail redaction applied to learner-provided text before it is
 * stored in moderation queues or sent to any LLM (local Ollama fleet or cloud
 * fallback). Covers email addresses and Bangladeshi mobile numbers
 * (01XXXXXXXXX, +8801XXXXXXXXX, 8801..., with spaces/dashes/brackets).
 */
const EMAIL_RE = /[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}/g;
const BD_PHONE_RE = /(?:\+?880|0)?1[3-9](?:[\s()-]*\d){8}/g;

export function redactContactInfo(value: string): string {
  if (!value) return value;
  return value
    .replace(EMAIL_RE, '[email redacted]')
    .replace(BD_PHONE_RE, '[phone redacted]');
}

/**
 * Recursively redact every string inside a JSON-like value (e.g. a
 * client-supplied question context object). Depth-limited so hostile payloads
 * cannot cause deep recursion; anything deeper is dropped.
 */
export function redactContactInfoDeep<T>(value: T, depth = 0): T {
  if (depth > 6) return undefined as unknown as T;
  if (typeof value === 'string') return redactContactInfo(value) as unknown as T;
  if (Array.isArray(value)) return value.map((item) => redactContactInfoDeep(item, depth + 1)) as unknown as T;
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
      out[key] = redactContactInfoDeep(item, depth + 1);
    }
    return out as T;
  }
  return value;
}

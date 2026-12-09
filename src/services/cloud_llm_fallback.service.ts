export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface CloudStreamOptions {
  temperature?: number;
  maxTokens?: number;
  timeoutMs?: number;
}

export interface CloudStreamResult {
  provider: 'gemini' | 'groq' | 'openai';
  model: string;
  fullText: string;
}

export function hasCloudFallbackConfigured(): boolean {
  return Boolean(
    (process.env.GEMINI_API_KEY || '').trim() ||
    (process.env.GROQ_API_KEY || '').trim() ||
    (process.env.OPENAI_API_KEY || '').trim(),
  );
}

async function streamGemini(
  messages: ChatMessage[],
  opts: CloudStreamOptions,
  onToken: (token: string) => void,
): Promise<CloudStreamResult | null> {
  const apiKey = (process.env.GEMINI_API_KEY || '').trim();
  if (!apiKey) return null;

  const model = (process.env.GEMINI_MODEL || 'gemini-2.5-flash').trim();
  const systemParts = messages
    .filter((m) => m.role === 'system')
    .map((m) => ({ text: m.content }));
  const contents = messages
    .filter((m) => m.role !== 'system')
    .map((m) => ({
      role: m.role === 'assistant' ? 'model' : 'user',
      parts: [{ text: m.content }],
    }));

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), opts.timeoutMs ?? 45_000);

  try {
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:streamGenerateContent?alt=sse&key=${encodeURIComponent(apiKey)}`;
    const body: Record<string, unknown> = {
      contents,
      generationConfig: {
        temperature: opts.temperature ?? 0.65,
        maxOutputTokens: opts.maxTokens ?? 900,
      },
    };
    if (systemParts.length > 0) {
      body.systemInstruction = { parts: systemParts };
    }

    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    clearTimeout(timer);

    if (!res.ok || !res.body) return null;

    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let fullText = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data:')) continue;
        const payload = trimmed.slice(5).trim();
        if (!payload || payload === '[DONE]') continue;
        try {
          const parsed = JSON.parse(payload) as {
            candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
          };
          const parts = parsed.candidates?.[0]?.content?.parts || [];
          for (const p of parts) {
            if (typeof p.text === 'string' && p.text.length > 0) {
              fullText += p.text;
              onToken(p.text);
            }
          }
        } catch {
          // Ignore partial/malformed SSE lines
        }
      }
    }

    if (!fullText.trim()) return null;
    return { provider: 'gemini', model, fullText };
  } catch {
    clearTimeout(timer);
    return null;
  }
}

async function streamOpenAiCompatible(
  provider: 'groq' | 'openai',
  baseUrl: string,
  apiKey: string,
  model: string,
  messages: ChatMessage[],
  opts: CloudStreamOptions,
  onToken: (token: string) => void,
): Promise<CloudStreamResult | null> {
  if (!apiKey) return null;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), opts.timeoutMs ?? 45_000);

  try {
    const res = await fetch(`${baseUrl.replace(/\/+$/, '')}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model,
        messages,
        stream: true,
        temperature: opts.temperature ?? 0.65,
        max_tokens: opts.maxTokens ?? 900,
      }),
      signal: controller.signal,
    });
    clearTimeout(timer);

    if (!res.ok || !res.body) return null;

    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let fullText = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data:')) continue;
        const payload = trimmed.slice(5).trim();
        if (!payload || payload === '[DONE]') continue;
        try {
          const parsed = JSON.parse(payload) as {
            choices?: Array<{ delta?: { content?: string } }>;
          };
          const token = parsed.choices?.[0]?.delta?.content;
          if (typeof token === 'string' && token.length > 0) {
            fullText += token;
            onToken(token);
          }
        } catch {
          // Ignore partial SSE lines
        }
      }
    }

    if (!fullText.trim()) return null;
    return { provider, model, fullText };
  } catch {
    clearTimeout(timer);
    return null;
  }
}

/**
 * Multi-provider cloud LLM streaming fallback:
 *   1. Gemini (`GEMINI_API_KEY`, default `gemini-2.5-flash`)
 *   2. Groq (`GROQ_API_KEY`, default `llama-3.3-70b-versatile`)
 *   3. OpenAI-compatible (`OPENAI_API_KEY`, default `gpt-4o-mini`)
 *
 * Returns null if no provider is configured or all fail.
 */
export async function streamCloudCompletion(
  messages: ChatMessage[],
  opts: CloudStreamOptions,
  onToken: (token: string) => void,
): Promise<CloudStreamResult | null> {
  const geminiRes = await streamGemini(messages, opts, onToken);
  if (geminiRes) return geminiRes;

  const groqKey = (process.env.GROQ_API_KEY || '').trim();
  if (groqKey) {
    const groqModel = (process.env.GROQ_MODEL || 'llama-3.3-70b-versatile').trim();
    const groqRes = await streamOpenAiCompatible(
      'groq',
      'https://api.groq.com/openai/v1',
      groqKey,
      groqModel,
      messages,
      opts,
      onToken,
    );
    if (groqRes) return groqRes;
  }

  const openaiKey = (process.env.OPENAI_API_KEY || '').trim();
  if (openaiKey) {
    const openaiBase = (process.env.OPENAI_BASE_URL || 'https://api.openai.com/v1').trim();
    const openaiModel = (process.env.OPENAI_MODEL || 'gpt-4o-mini').trim();
    const openaiRes = await streamOpenAiCompatible(
      'openai',
      openaiBase,
      openaiKey,
      openaiModel,
      messages,
      opts,
      onToken,
    );
    if (openaiRes) return openaiRes;
  }

  return null;
}

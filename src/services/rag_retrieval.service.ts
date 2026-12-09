import { Pool } from 'pg';
import { AiFleetBalancerService } from './ai_fleet_balancer.service';

export interface RagChunkMatch {
  id: string;
  bookTitle: string;
  collection: string;
  pageNumber: number | null;
  content: string;
  score: number;
  retrievalMode: 'hybrid' | 'fts';
}

function toVectorLiteral(vec: number[]): string {
  return `[${vec.map((v) => Number(v).toFixed(6)).join(',')}]`;
}

async function computeQueryEmbedding(query: string, db: Pool): Promise<number[] | null> {
  const trimmed = query.trim().slice(0, 1000);
  if (!trimmed) return null;

  // 1. Try Gemini text-embedding-004 (768-dim) if GEMINI_API_KEY is configured
  const geminiKey = (process.env.GEMINI_API_KEY || '').trim();
  if (geminiKey) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 2500);
    try {
      const url = `https://generativelanguage.googleapis.com/v1beta/models/text-embedding-004:embedContent?key=${encodeURIComponent(geminiKey)}`;
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: 'models/text-embedding-004',
          content: { parts: [{ text: trimmed }] },
        }),
        signal: controller.signal,
      });
      clearTimeout(timer);
      if (res.ok) {
        const data = (await res.json()) as { embedding?: { values?: number[] } };
        const values = data.embedding?.values;
        if (Array.isArray(values) && values.length === 768) return values;
      }
    } catch {
      clearTimeout(timer);
    }
  }

  // 2. Try Ollama nomic-embed-text (768-dim) on an online Lab PC node
  try {
    const balancer = AiFleetBalancerService.getInstance(db);
    const snap = balancer.getStatusSnapshot();
    const embedNode =
      snap.onlineNodes.find((n) =>
        n.availableModels.some((m) => m.toLowerCase().includes('nomic-embed-text')),
      ) || snap.onlineNodes[0];

    if (embedNode) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 2500);
      try {
        const res = await fetch(`${embedNode.baseUrl}/api/embeddings`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: process.env.OLLAMA_EMBED_MODEL || 'nomic-embed-text',
            prompt: trimmed,
          }),
          signal: controller.signal,
        });
        clearTimeout(timer);
        if (res.ok) {
          const data = (await res.json()) as { embedding?: number[] };
          if (Array.isArray(data.embedding) && data.embedding.length === 768) {
            return data.embedding;
          }
        }
      } catch {
        clearTimeout(timer);
      }
    }
  } catch {
    // Fail open to FTS-only
  }

  return null;
}

/**
 * Hybrid pgvector + PostgreSQL Full-Text Search retrieval of top curriculum chunks.
 * Automatically falls back to FTS-only if embeddings or pgvector are unavailable,
 * and fails open (returns []) if `public.rag_chunks` has not been migrated yet.
 */
export async function retrieveRagContext(
  db: Pool,
  query: string,
  opts: { limit?: number; collection?: string } = {},
): Promise<RagChunkMatch[]> {
  const cleanQuery = query.trim();
  if (cleanQuery.length < 3) return [];
  const limit = Math.max(1, Math.min(opts.limit ?? 3, 6));

  try {
    const embedding = await computeQueryEmbedding(cleanQuery, db);

    if (embedding) {
      const vecLiteral = toVectorLiteral(embedding);
      const hybridRes = await db.query(
        `WITH vec AS (
           SELECT id, book_title, collection, page_number, content,
                  (1 - (embedding <=> $1::vector)) AS vec_score
           FROM public.rag_chunks
           WHERE embedding IS NOT NULL
             AND ($3::text IS NULL OR collection = $3::text)
           ORDER BY embedding <=> $1::vector
           LIMIT 12
         ),
         fts AS (
           SELECT id, book_title, collection, page_number, content,
                  ts_rank_cd(search_tsv, websearch_to_tsquery('simple', $2)) AS fts_score
           FROM public.rag_chunks
           WHERE search_tsv @@ websearch_to_tsquery('simple', $2)
             AND ($3::text IS NULL OR collection = $3::text)
           ORDER BY fts_score DESC
           LIMIT 12
         )
         SELECT COALESCE(vec.id, fts.id) AS id,
                COALESCE(vec.book_title, fts.book_title) AS book_title,
                COALESCE(vec.collection, fts.collection) AS collection,
                COALESCE(vec.page_number, fts.page_number) AS page_number,
                COALESCE(vec.content, fts.content) AS content,
                (COALESCE(vec.vec_score, 0) * 0.7 + LEAST(COALESCE(fts.fts_score, 0), 1.0) * 0.3) AS score
         FROM vec
         FULL OUTER JOIN fts ON vec.id = fts.id
         ORDER BY score DESC
         LIMIT $4`,
        [vecLiteral, cleanQuery, opts.collection || null, limit],
      );

      if (hybridRes.rows.length > 0) {
        return hybridRes.rows.map((r: any) => ({
          id: String(r.id),
          bookTitle: String(r.book_title || 'Prep404 Curriculum'),
          collection: String(r.collection || 'general'),
          pageNumber: r.page_number != null ? Number(r.page_number) : null,
          content: String(r.content || '').slice(0, 900),
          score: Number(r.score) || 0,
          retrievalMode: 'hybrid',
        }));
      }
    }

    // Safe FTS-only fallback when embeddings are unavailable or not yet populated
    const ftsRes = await db.query(
      `SELECT id, book_title, collection, page_number, content,
              ts_rank_cd(search_tsv, websearch_to_tsquery('simple', $1)) AS score
       FROM public.rag_chunks
       WHERE search_tsv @@ websearch_to_tsquery('simple', $1)
         AND ($2::text IS NULL OR collection = $2::text)
       ORDER BY score DESC
       LIMIT $3`,
      [cleanQuery, opts.collection || null, limit],
    );

    return ftsRes.rows.map((r: any) => ({
      id: String(r.id),
      bookTitle: String(r.book_title || 'Prep404 Curriculum'),
      collection: String(r.collection || 'general'),
      pageNumber: r.page_number != null ? Number(r.page_number) : null,
      content: String(r.content || '').slice(0, 900),
      score: Number(r.score) || 0,
      retrievalMode: 'fts',
    }));
  } catch {
    // Fail-open: never break chat if rag_chunks table or vector extension isn't present yet
    return [];
  }
}

export function formatRagContextBlock(chunks: RagChunkMatch[]): string {
  if (chunks.length === 0) return '';
  const formatted = chunks
    .map((c, idx) => {
      const pageLabel = c.pageNumber != null ? `, p.${c.pageNumber}` : '';
      return `[${idx + 1}] (${c.bookTitle}${pageLabel}): ${c.content.replace(/\s+/g, ' ').trim()}`;
    })
    .join('\n');
  return `\nRELEVANT CURRICULUM EXCERPTS (ground your explanation in these verified textbook/question-bank excerpts when applicable):\n${formatted}`;
}

import { FastifyInstance, FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { Pool } from 'pg';
import { z } from 'zod';
import { resolveCandidateIdentity } from '../services/learner_identity.service';
import { requireStaffRole, StaffJwtPayload } from '../middleware/rbac.middleware';
import { sendInternalError } from '../services/http_errors';

/**
 * Human mentoring: when the AI tutor isn't enough, a learner asks a human mentor.
 *
 * Learner: create a request (optionally tied to a question + what they tried + hints seen),
 *          follow up, read replies, rate the help.
 * Mentor (staff setter / moderator / super_admin): queue, claim, reply, close.
 *
 * Contact details are blocked in learner text and redacted in mentor text, so
 * conversations stay inside the app (minors are on the platform).
 */

const CONTACT_RE = /[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?:\+?880|0)?1[3-9](?:[\s()-]*\d){8}/g;
export const hasContact = (text: string): boolean => new RegExp(CONTACT_RE.source).test(text);
export const redactContact = (text: string): string => text.replace(CONTACT_RE, '[contact removed]');

const MENTOR_ROLES = ['setter', 'moderator', 'super_admin'] as const;
const OPEN_LIMIT = 3;

const noContact = (field: string) => (v: string) => !hasContact(v) || `${field}: please don't share phone numbers or emails. Mentors reply here in the app.`;

export const CreateRequestSchema = z.object({
  subject: z.string().trim().min(3).max(80),
  message: z.string().trim().min(10).max(2000),
  questionId: z.string().uuid().optional(),
  myAttempt: z.string().trim().max(1000).optional(),
  hintsSeen: z.number().int().min(0).max(3).optional(),
  language: z.enum(['bn', 'en']).default('bn'),
}).superRefine((v, ctx) => {
  for (const [k, text] of [['message', v.message], ['subject', v.subject], ['myAttempt', v.myAttempt ?? '']] as const) {
    const r = noContact(k)(text);
    if (r !== true) ctx.addIssue({ code: z.ZodIssueCode.custom, message: r, path: [k] });
  }
});

const MessageSchema = z.object({ body: z.string().trim().min(1).max(2000) });
const RateSchema = z.object({ rating: z.number().int().min(1).max(5), comment: z.string().trim().max(300).optional() });

async function learnerId(req: FastifyRequest, reply: FastifyReply): Promise<string | null> {
  const who = await resolveCandidateIdentity(req);
  if (!who.userId) {
    await reply.status(who.statusCode ?? 401).send({ error: who.error ?? 'Sign in to ask a mentor.' });
    return null;
  }
  return who.userId;
}

const REQUEST_COLUMNS = `r.id, r.subject, r.status, r.question_id AS "questionId", r.language,
  r.claimed_by_name AS "mentorName", r.learner_rating AS "rating",
  r.created_at AS "createdAt", r.updated_at AS "updatedAt", r.answered_at AS "answeredAt"`;

export const humanMentorRoutes: FastifyPluginAsync<{ db: Pool }> = async (app: FastifyInstance, opts) => {
  const { db } = opts;

  const messagesFor = async (requestId: string) =>
    (await db.query(
      `SELECT id, author_type AS "authorType", author_name AS "authorName", body, created_at AS "createdAt"
         FROM public.mentor_messages WHERE request_id = $1::uuid ORDER BY created_at`,
      [requestId],
    )).rows;

  // ---- Learner ---------------------------------------------------------------

  app.post('/api/v1/mentor/requests', { config: { rateLimit: { max: 10, timeWindow: '1 hour' } } }, async (req, reply) => {
    const userId = await learnerId(req, reply);
    if (!userId) return;
    const parsed = CreateRequestSchema.safeParse(req.body ?? {});
    if (!parsed.success) return reply.status(400).send({ error: parsed.error.errors[0].message });
    const d = parsed.data;
    const client = await db.connect();
    try {
      await client.query('BEGIN');
      const open = await client.query(
        `SELECT COUNT(*)::int AS n FROM public.mentor_requests WHERE learner_id = $1::uuid AND status IN ('open','claimed')`,
        [userId],
      );
      if (open.rows[0].n >= OPEN_LIMIT) {
        await client.query('ROLLBACK');
        return reply.status(429).send({ error: `You already have ${OPEN_LIMIT} open questions with mentors. Wait for a reply or close one first.` });
      }
      const ins = await client.query(
        `INSERT INTO public.mentor_requests (learner_id, subject, question_id, language, context)
         VALUES ($1::uuid, $2, $3, $4, $5::jsonb) RETURNING id`,
        [userId, d.subject, d.questionId ?? null, d.language, JSON.stringify({ myAttempt: d.myAttempt ?? null, hintsSeen: d.hintsSeen ?? 0 })],
      );
      const id = ins.rows[0].id;
      await client.query(
        `INSERT INTO public.mentor_messages (request_id, author_type, author_name, body) VALUES ($1::uuid, 'learner', 'You', $2)`,
        [id, d.message],
      );
      await client.query('COMMIT');
      return reply.status(201).send({ success: true, id });
    } catch (err) {
      await client.query('ROLLBACK').catch(() => undefined);
      return sendInternalError(reply, err);
    } finally {
      client.release();
    }
  });

  app.get('/api/v1/mentor/requests', async (req, reply) => {
    const userId = await learnerId(req, reply);
    if (!userId) return;
    try {
      const res = await db.query(
        `SELECT ${REQUEST_COLUMNS},
                (SELECT body FROM public.mentor_messages m WHERE m.request_id = r.id ORDER BY created_at DESC LIMIT 1) AS "lastMessage"
           FROM public.mentor_requests r WHERE r.learner_id = $1::uuid ORDER BY r.updated_at DESC LIMIT 50`,
        [userId],
      );
      return reply.send({ success: true, requests: res.rows });
    } catch (err) {
      return sendInternalError(reply, err);
    }
  });

  app.get<{ Params: { id: string } }>('/api/v1/mentor/requests/:id', async (req, reply) => {
    const userId = await learnerId(req, reply);
    if (!userId) return;
    try {
      const res = await db.query(`SELECT ${REQUEST_COLUMNS} FROM public.mentor_requests r WHERE r.id = $1::uuid AND r.learner_id = $2::uuid`, [req.params.id, userId]);
      if (!res.rows[0]) return reply.status(404).send({ error: 'Request not found.' });
      return reply.send({ success: true, request: res.rows[0], messages: await messagesFor(req.params.id) });
    } catch (err) {
      return sendInternalError(reply, err);
    }
  });

  app.post<{ Params: { id: string } }>('/api/v1/mentor/requests/:id/messages', { config: { rateLimit: { max: 30, timeWindow: '1 hour' } } }, async (req, reply) => {
    const userId = await learnerId(req, reply);
    if (!userId) return;
    const parsed = MessageSchema.safeParse(req.body ?? {});
    if (!parsed.success) return reply.status(400).send({ error: 'Write a message first.' });
    if (hasContact(parsed.data.body)) return reply.status(400).send({ error: "Please don't share phone numbers or emails. Mentors reply here in the app." });
    try {
      const upd = await db.query(
        `UPDATE public.mentor_requests SET status = CASE WHEN status = 'answered' THEN 'claimed' ELSE status END, updated_at = now()
          WHERE id = $1::uuid AND learner_id = $2::uuid AND status <> 'closed' RETURNING id`,
        [req.params.id, userId],
      );
      if (!upd.rows[0]) return reply.status(404).send({ error: 'This conversation is closed.' });
      await db.query(`INSERT INTO public.mentor_messages (request_id, author_type, author_name, body) VALUES ($1::uuid, 'learner', 'You', $2)`, [req.params.id, parsed.data.body]);
      return reply.status(201).send({ success: true });
    } catch (err) {
      return sendInternalError(reply, err);
    }
  });

  app.post<{ Params: { id: string } }>('/api/v1/mentor/requests/:id/rate', async (req, reply) => {
    const userId = await learnerId(req, reply);
    if (!userId) return;
    const parsed = RateSchema.safeParse(req.body ?? {});
    if (!parsed.success) return reply.status(400).send({ error: 'Choose 1 to 5 stars.' });
    try {
      const res = await db.query(
        `UPDATE public.mentor_requests SET learner_rating = $3, learner_comment = $4, status = 'closed', updated_at = now()
          WHERE id = $1::uuid AND learner_id = $2::uuid AND status IN ('answered','claimed','closed') RETURNING id`,
        [req.params.id, userId, parsed.data.rating, parsed.data.comment ? redactContact(parsed.data.comment) : null],
      );
      if (!res.rows[0]) return reply.status(400).send({ error: 'You can rate once a mentor has replied.' });
      return reply.send({ success: true });
    } catch (err) {
      return sendInternalError(reply, err);
    }
  });

  // ---- Mentor (staff) --------------------------------------------------------

  const staffGuard = { preHandler: requireStaffRole([...MENTOR_ROLES]) };

  app.get('/api/v1/management/mentor/requests', staffGuard, async (req, reply) => {
    const q = (req.query ?? {}) as { status?: string };
    const status = ['open', 'claimed', 'answered', 'closed'].includes(q.status ?? '') ? q.status : null;
    try {
      const [list, stats] = await Promise.all([
        db.query(
          `SELECT ${REQUEST_COLUMNS}, r.context, r.claimed_by_email AS "claimedByEmail",
                  COALESCE(u.full_name, 'Learner') AS "learnerName",
                  q.question_text AS "questionText", q.subject_id AS "questionSubject",
                  (SELECT COUNT(*)::int FROM public.mentor_messages m WHERE m.request_id = r.id) AS "messageCount"
             FROM public.mentor_requests r
             LEFT JOIN public.users u ON u.id = r.learner_id
             LEFT JOIN public.questions q ON q.id = r.question_id
            WHERE ($1::text IS NULL OR r.status = $1)
            ORDER BY CASE r.status WHEN 'open' THEN 0 WHEN 'claimed' THEN 1 ELSE 2 END, r.created_at ASC
            LIMIT 200`,
          [status],
        ),
        db.query(
          `SELECT COUNT(*) FILTER (WHERE status = 'open')::int AS "open",
                  COUNT(*) FILTER (WHERE status = 'claimed')::int AS "claimed",
                  COUNT(*) FILTER (WHERE status = 'answered')::int AS "answered",
                  ROUND(AVG(learner_rating)::numeric, 1)::float AS "avgRating",
                  ROUND(EXTRACT(EPOCH FROM percentile_cont(0.5) WITHIN GROUP (ORDER BY answered_at - created_at)) / 3600, 1)::float AS "medianHoursToAnswer"
             FROM public.mentor_requests`,
        ),
      ]);
      return reply.send({ success: true, requests: list.rows, stats: stats.rows[0] });
    } catch (err) {
      return sendInternalError(reply, err);
    }
  });

  app.get<{ Params: { id: string } }>('/api/v1/management/mentor/requests/:id/messages', staffGuard, async (req, reply) => {
    try {
      return reply.send({ success: true, messages: await messagesFor(req.params.id) });
    } catch (err) {
      return sendInternalError(reply, err);
    }
  });

  app.post<{ Params: { id: string } }>('/api/v1/management/mentor/requests/:id/claim', staffGuard, async (req, reply) => {
    const staff = (req as any).staffUser as StaffJwtPayload;
    try {
      const res = await db.query(
        `UPDATE public.mentor_requests SET status = 'claimed', claimed_by_email = $2, claimed_by_name = $3, claimed_at = now(), updated_at = now()
          WHERE id = $1::uuid AND (status = 'open' OR claimed_by_email = $2) RETURNING id`,
        [req.params.id, staff.email, mentorDisplayName(staff.email)],
      );
      if (!res.rows[0]) return reply.status(409).send({ error: 'Another mentor already took this one.' });
      return reply.send({ success: true });
    } catch (err) {
      return sendInternalError(reply, err);
    }
  });

  app.post<{ Params: { id: string } }>('/api/v1/management/mentor/requests/:id/reply', staffGuard, async (req, reply) => {
    const staff = (req as any).staffUser as StaffJwtPayload;
    const parsed = MessageSchema.safeParse(req.body ?? {});
    if (!parsed.success) return reply.status(400).send({ error: 'Write a reply first.' });
    const client = await db.connect();
    try {
      await client.query('BEGIN');
      const res = await client.query(
        `UPDATE public.mentor_requests
            SET status = 'answered', claimed_by_email = COALESCE(claimed_by_email, $2),
                claimed_by_name = COALESCE(claimed_by_name, $3), answered_at = COALESCE(answered_at, now()), updated_at = now()
          WHERE id = $1::uuid AND status <> 'closed' AND (claimed_by_email IS NULL OR claimed_by_email = $2 OR $4)
          RETURNING id`,
        [req.params.id, staff.email, mentorDisplayName(staff.email), staff.role === 'super_admin'],
      );
      if (!res.rows[0]) {
        await client.query('ROLLBACK');
        return reply.status(409).send({ error: 'This request is closed or claimed by another mentor.' });
      }
      await client.query(
        `INSERT INTO public.mentor_messages (request_id, author_type, author_name, author_email, body) VALUES ($1::uuid, 'mentor', $2, $3, $4)`,
        [req.params.id, mentorDisplayName(staff.email), staff.email, redactContact(parsed.data.body)],
      );
      await client.query(
        `INSERT INTO public.staff_audit_logs (actor_email, actor_role, action, entity_type, entity_id, metadata)
         VALUES ($1, $2, 'mentor.request.replied', 'mentor_request', $3, '{}'::jsonb)`,
        [staff.email, staff.role, req.params.id],
      );
      await client.query('COMMIT');
      return reply.send({ success: true });
    } catch (err) {
      await client.query('ROLLBACK').catch(() => undefined);
      return sendInternalError(reply, err);
    } finally {
      client.release();
    }
  });

  app.post<{ Params: { id: string } }>('/api/v1/management/mentor/requests/:id/close', staffGuard, async (req, reply) => {
    try {
      await db.query(`UPDATE public.mentor_requests SET status = 'closed', updated_at = now() WHERE id = $1::uuid`, [req.params.id]);
      return reply.send({ success: true });
    } catch (err) {
      return sendInternalError(reply, err);
    }
  });
};

/** Learners see a first name only, never the mentor's email. */
export function mentorDisplayName(email: string): string {
  const local = (email.split('@')[0] || 'mentor').split(/[._-]/)[0];
  return `Mentor ${local.charAt(0).toUpperCase()}${local.slice(1, 20)}`;
}

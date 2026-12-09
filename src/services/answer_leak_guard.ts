/**
 * Server-side streaming output guard for Socratic hints.
 *
 * LLM tokens are buffered with a small lookback window, scanned, and only the
 * part that can no longer be the start of a forbidden phrase is released to the
 * learner. Every pattern has a bounded maximum length and the lookback is at
 * least that long, so a forbidden phrase is always fully inside the buffer when
 * it is scanned and can never be emitted half-way.
 *
 *  - L1 / L2: block any statement of an option letter as the answer
 *    ("the answer is B", "option (c) is correct", "সঠিক উত্তর খ"), and any
 *    occurrence of the correct option's full text (or, for very short answers,
 *    the value when stated as the answer / result).
 *  - L3: reasoning may be explained, but "the answer is X" statements (letter
 *    or correct option text) are still redacted.
 */

export const ANSWER_REDACTION = '[answer hidden]';

export interface AnswerGuardConfig {
  tier: 1 | 2 | 3;
  /** Full text of the verified correct option, if known. */
  correctOptionText?: string | null;
}

/** Maximum length any letter-assertion pattern below can match. */
const LETTER_PATTERN_MAX = 90;
/** Correct option texts longer than this are not text-matched (MCQ options are short). */
const MAX_TEXT_MATCH_CHARS = 300;
const MIN_FULL_TEXT_MATCH_CHARS = 4;

const escapeRegex = (value: string) => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/** Case-insensitive literal without the `i` flag (so bare option letters stay case-sensitive). */
const ci = (word: string) => word.replace(/[a-z]/g, (c) => `[${c}${c.toUpperCase()}]`);
const words = (...list: string[]) => `(?:${list.map(ci).join('|')})`;
const SP = String.raw`\s{1,3}`;
const OSP = String.raw`\s{0,3}`;

// Option letter: "B", "(b)", "[C]", Bangla ka-nga. Lowercase latin letters only count when
// bracketed, so ordinary words such as "a" are never treated as an option.
const BN_LETTER = String.raw`[ক-ঙ]`;
const BN_CHAR = String.raw`[ঀ-৿]`;
const LETTER = String.raw`(?:[(\[]\s{0,2}(?:[A-Ea-e]|${BN_LETTER})\s{0,2}[)\]]|\b[A-E]\b(?![\w'])|(?<!${BN_CHAR})${BN_LETTER}(?!${BN_CHAR}))`;
const VERB = `(?:${['is', 'would be', 'will be', 'should be', 'must be', 'hobe', 'holo'].map((w) => w.split(' ').map(ci).join(SP)).join('|')}|=|:|হলো|হল|হবে)`;
const OPTION_WORD = String.raw`(?:${words('option', 'choice', 'opt')}\.?|অপশন|বিকল্প)`;
const WB = String.raw`\b`;

const LETTER_PATTERNS: RegExp[] = [
  // "the correct answer is (B)", "right option: C", "final answer = D"
  new RegExp(`${words('correct', 'right', 'final', 'true')}${SP}${words('answer', 'option', 'choice', 'ans')}${OSP}${VERB}?${OSP}(?:${OPTION_WORD}${OSP})?${LETTER}`, 'g'),
  // "answer is B", "ans: (c)", "answer would be option A"
  new RegExp(`${WB}${words('answer', 'ans', 'uttor', 'uttar')}${OSP}${VERB}${OSP}(?:${OPTION_WORD}${OSP})?${LETTER}`, 'g'),
  // "option B is correct", "(C) is the right answer", "choice D is the answer"
  new RegExp(`(?:${OPTION_WORD}${OSP})?${LETTER}${OSP}(?:${words('is')}|${words('would')}${SP}${words('be')}|হলো|হল)${OSP}(?:${words('the')}${SP})?(?:${words('correct', 'right', 'answer')}|সঠিক)`, 'g'),
  // "choose option B", "go with (c)", "mark D"
  new RegExp(`${WB}(?:${words('choose', 'select', 'pick', 'mark', 'tick', 'circle')}|${ci('go')}${SP}${ci('with')})${SP}(?:${OPTION_WORD}${OSP})?${LETTER}`, 'g'),
  // Bangla: "sothik uttor: kha", "uttor hobe (ga)"
  new RegExp(`(?:সঠিক${OSP})?উত্তর(?:টি)?${OSP}(?:হলো|হল|হবে|:|=|-)?${OSP}(?:${OPTION_WORD}${OSP})?${LETTER}`, 'g'),
];

/** Whitespace-tolerant, case-insensitive literal pattern for `text`. */
function literalPattern(text: string): string {
  return text.trim().split(/\s+/).map(escapeRegex).join(String.raw`\s{1,3}`);
}

function normalizeOptionText(text: string | null | undefined): string {
  return String(text ?? '')
    .replace(/\$+/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

export class AnswerLeakGuard {
  private pending = '';
  private readonly patterns: RegExp[];
  private readonly lookback: number;
  public redactions = 0;

  constructor(config: AnswerGuardConfig) {
    const patterns = [...LETTER_PATTERNS.map((re) => new RegExp(re.source, re.flags))];
    let maxLen = LETTER_PATTERN_MAX;

    const text = normalizeOptionText(config.correctOptionText);
    if (text && text.length <= MAX_TEXT_MATCH_CHARS) {
      const literal = literalPattern(text);
      const assertion = String.raw`(?:answer|ans|result|উত্তর|ফলাফল|uttor)\s{0,3}${VERB}?\s{0,3}`;
      // "answer is <correct text>" is blocked in every tier.
      patterns.push(new RegExp(String.raw`${assertion}${literal}(?!\w|[.,]\d)`, 'gi'));
      maxLen = Math.max(maxLen, text.length * 3 + 60);

      if (config.tier !== 3) {
        if (text.length >= MIN_FULL_TEXT_MATCH_CHARS) {
          // Any verbatim occurrence of the correct option text.
          patterns.push(new RegExp(String.raw`(?<![\w])${literal}(?![\w])`, 'gi'));
        }
        // Leading numeric value of the correct option (e.g. "42" of "42 m/s") stated as a result.
        const numeric = text.match(/^-?\d+(?:[.,]\d+)?(?:\s*\/\s*\d+)?/)?.[0];
        if (numeric) {
          const num = literalPattern(numeric);
          patterns.push(new RegExp(String.raw`(?:${assertion}|=\s{0,3}|equals\s{1,3}|সমান\s{0,3})${num}(?![\d/]|[.,]\d)`, 'gi'));
        }
      }
    }

    this.patterns = patterns;
    this.lookback = Math.max(120, maxLen + 10);
  }

  private redact(input: string): string {
    let out = input;
    for (const re of this.patterns) {
      re.lastIndex = 0;
      out = out.replace(re, () => {
        this.redactions += 1;
        return ANSWER_REDACTION;
      });
    }
    return out;
  }

  /** Add streamed text; returns the portion that is now safe to emit (may be ''). */
  push(chunk: string): string {
    if (!chunk) return '';
    this.pending = this.redact(this.pending + chunk);
    if (this.pending.length <= this.lookback) return '';
    let cut = this.pending.length - this.lookback;
    // Never split a UTF-16 surrogate pair.
    const code = this.pending.charCodeAt(cut - 1);
    if (code >= 0xd800 && code <= 0xdbff) cut -= 1;
    const safe = this.pending.slice(0, cut);
    this.pending = this.pending.slice(cut);
    return safe;
  }

  /** End of stream: scan and release whatever is still buffered. */
  flush(): string {
    const rest = this.redact(this.pending);
    this.pending = '';
    return rest;
  }

  /** Convenience for non-streamed text. */
  static sanitize(text: string, config: AnswerGuardConfig): { text: string; redactions: number } {
    const guard = new AnswerLeakGuard(config);
    const out = guard.push(text) + guard.flush();
    return { text: out, redactions: guard.redactions };
  }
}

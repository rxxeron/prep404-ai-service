import assert from 'assert';
import { ANSWER_REDACTION, AnswerLeakGuard } from '../src/services/answer_leak_guard';
import { redactContactInfo, redactContactInfoDeep } from '../src/services/pii_redaction';
import { ollamaKeepAlive } from '../src/services/ollama_options';

/** Feed text through the guard in small random-sized chunks, as a stream would. */
function streamThrough(text: string, guard: AnswerLeakGuard, seed = 7): string {
  let out = '';
  let i = 0;
  let s = seed;
  while (i < text.length) {
    s = (s * 1103515245 + 12345) % 2147483648;
    const size = 1 + (s % 5);
    out += guard.push(text.slice(i, i + size));
    i += size;
  }
  return out + guard.flush();
}

function run() {
  console.log('Running answer_leak_guard.test.ts...');

  // --- L1/L2: option-letter statements are blocked, even split across chunks
  const leaks = [
    'Think about energy first. The correct answer is (B) because energy is conserved.',
    'So the answer is C.',
    'Option D is correct here.',
    '(c) is the right answer.',
    'You should choose option A.',
    'Final answer: B',
    'সঠিক উত্তর: খ',
    'Uttor hobe (C)',
  ];
  for (const text of leaks) {
    const guard = new AnswerLeakGuard({ tier: 1, correctOptionText: '9.8 m/s^2' });
    const out = streamThrough(text, guard);
    assert.ok(out.includes(ANSWER_REDACTION), `expected redaction in: ${text} -> ${out}`);
    assert.ok(guard.redactions >= 1);
  }

  // --- Normal Socratic text passes through unchanged
  const benign = 'A ball is thrown upward. What is a good first step? Consider the forces acting on it, and write a free-body diagram.';
  const g1 = new AnswerLeakGuard({ tier: 1, correctOptionText: '20 m' });
  assert.strictEqual(streamThrough(benign, g1), benign);
  assert.strictEqual(g1.redactions, 0);

  // --- L1/L2: correct option text is blocked anywhere; leading numeric value blocked as a result
  const g2 = new AnswerLeakGuard({ tier: 2, correctOptionText: 'Mitochondria' });
  const out2 = streamThrough('The organelle you want is the mitochondria, the powerhouse.', g2);
  assert.ok(!/mitochondria/i.test(out2), out2);

  const g3 = new AnswerLeakGuard({ tier: 2, correctOptionText: '42 m/s' });
  const out3 = streamThrough('Plug in: v = 42, so you are done.', g3);
  assert.ok(!out3.includes('42'), out3);
  // An intermediate value that merely contains the digits is not touched
  const g3b = new AnswerLeakGuard({ tier: 2, correctOptionText: '42 m/s' });
  assert.strictEqual(streamThrough('Set up v = 420 / 10 first.', g3b), 'Set up v = 420 / 10 first.');

  // --- L3: reasoning (including the value) is allowed, "the answer is X" is not
  const g4 = new AnswerLeakGuard({ tier: 3, correctOptionText: '42 m/s' });
  const out4 = streamThrough('Using v = u + at we get v = 42 m/s. So the answer is 42 m/s, which is option B is correct.', g4);
  assert.ok(out4.includes('v = 42 m/s'), out4);
  assert.ok(!/answer is 42/i.test(out4), out4);
  assert.ok(!/option B is correct/.test(out4), out4);

  // --- Lowercase article "a" is never mistaken for an option letter
  const g5 = new AnswerLeakGuard({ tier: 1 });
  const t5 = 'The answer is a function of time, so think about rates.';
  assert.strictEqual(streamThrough(t5, g5), t5);

  // --- Long text is released incrementally (bounded lookback), not only at flush
  const g6 = new AnswerLeakGuard({ tier: 1 });
  const early = g6.push('x'.repeat(1000));
  assert.ok(early.length > 0 && early.length < 1000);

  // --- PII redaction
  assert.strictEqual(redactContactInfo('mail me at rafi.k+1@gmail.com'), 'mail me at [email redacted]');
  assert.strictEqual(redactContactInfo('call 01712-345678 now'), 'call [phone redacted] now');
  assert.strictEqual(redactContactInfo('+8801912345678'), '[phone redacted]');
  const deep = redactContactInfoDeep({ questionText: 'q', note: ['x@y.com'] });
  assert.deepStrictEqual(deep, { questionText: 'q', note: ['[email redacted]'] });

  // --- keep_alive env parsing
  const prev = process.env.OLLAMA_KEEP_ALIVE;
  delete process.env.OLLAMA_KEEP_ALIVE;
  assert.strictEqual(ollamaKeepAlive(), -1);
  process.env.OLLAMA_KEEP_ALIVE = '30m';
  assert.strictEqual(ollamaKeepAlive(), '30m');
  process.env.OLLAMA_KEEP_ALIVE = '3600';
  assert.strictEqual(ollamaKeepAlive(), 3600);
  process.env.OLLAMA_KEEP_ALIVE = 'garbage';
  assert.strictEqual(ollamaKeepAlive(), -1);
  if (prev === undefined) delete process.env.OLLAMA_KEEP_ALIVE; else process.env.OLLAMA_KEEP_ALIVE = prev;

  console.log('answer_leak_guard.test.ts passed');
}

run();

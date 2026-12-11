import assert from 'assert';
import { CreateRequestSchema, hasContact, mentorDisplayName, redactContact } from '../src/routes/human_mentor.routes';

assert.strictEqual(hasContact('call me 01712345678'), true);
assert.strictEqual(hasContact('+880 1712-345-678'), true);
assert.strictEqual(hasContact('mail a.b@x.com'), true);
assert.strictEqual(hasContact('integrate x^2 from 0 to 1'), false);
assert.strictEqual(redactContact('wa 01712345678 ok'), 'wa [contact removed] ok');

assert.strictEqual(CreateRequestSchema.safeParse({ subject: 'Integration', message: 'I am stuck on step two of this one' }).success, true);
const bad = CreateRequestSchema.safeParse({ subject: 'Help', message: 'please whatsapp me at 01712345678' });
assert.strictEqual(bad.success, false);

assert.strictEqual(mentorDisplayName('rafi.hasan@prep404.com'), 'Mentor Rafi');
console.log('human_mentor.test.ts passed');

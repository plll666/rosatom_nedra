import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { registerHooks } from 'node:module';
import { test } from 'node:test';

// Use the same extensionless imports as the Vite build.
const hooks = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (context.parentURL?.endsWith('/interpretationTransfer.ts') &&
        ['./sceneData', './sectionTraces'].includes(specifier)) {
      return nextResolve(specifier + '.ts', context);
    }
    return nextResolve(specifier, context);
  },
});
const { identifySheet, makeInterpretation, maxInterpretationBytes, mergeInterpretation, parseInterpretation,
  readInterpretation, verifyInterpretation, writeInterpretation } = await import('../src/three/interpretationTransfer.ts');
hooks.deregister();

const sheet = { page: 2, sha256: 'a'.repeat(64), width: 120, height: 100 };
const a = { number: 'A', index: 0, top: 100, bottom: 90, lithology: 'Пески' };
const b = { ...a, number: 'B', index: 1 };
const link = { a, b, status: 'confirmed' };
const roof = [{ x: 10, y: 30, anchor: { number: 'A', index: -1 } }, { x: 80, y: 35 }];
const lens = { id: 'one', name: 'Линза', roof, base: [roof[0], { x: 42, y: 49 }, roof[1]],
  observations: [{ number: 'C', status: 'absent' }] };
const contents = { traces: [lens], links: [link] };
const envelope = { format: 'nedra-section-interpretation', version: 1, sheet, ...contents };
const parse = value => parseInterpretation(new TextEncoder().encode(JSON.stringify(value)).buffer);

test('round-trips an interpretation and retains only transfer fields', async () => {
  const blob = makeInterpretation(contents, sheet);
  assert.equal(blob.type, 'application/json');
  assert.deepEqual(parseInterpretation(await blob.arrayBuffer()), envelope);

  const unsafeExtra = JSON.parse('{"__proto__":{"unsafe":true},"index":5}');
  const point = { ...roof[0], ...unsafeExtra, anchor: { ...roof[0].anchor, extra: 1 } };
  const imported = parse({ ...envelope, extra: true,
    traces: [{ ...lens, other: 1, roof: [point, roof[1]] }],
    links: [{ ...link, a: { ...a, extra: 1 }, extra: true }] });
  assert.deepEqual(imported, envelope);
  assert.equal(imported.traces[0].roof[0].unsafe, undefined);
});

test('rejects invalid format, unsupported versions and out-of-bounds data', () => {
  assert.throws(() => parse({ ...envelope, format: 'report' }), /format/);
  assert.throws(() => parse({ ...envelope, version: 7 }), /версия/);
  assert.throws(() => parse({ ...envelope, sheet: { ...sheet, width: 0 } }), /sheet.width/);
  assert.throws(() => parse({ ...envelope, sheet: { ...sheet, sha256: 'abc' } }), /sheet.sha256/);
  assert.throws(() => parse({ ...envelope, traces: [{ ...lens, roof: [...roof].reverse() }] }), /roof/);
  assert.throws(() => parse({ ...envelope, traces: [{ ...lens, roof: [roof[0], { x: 120, y: 0 }] }] }), /roof/);
  assert.throws(() => parse({ ...envelope, traces: [{ ...lens, base: [roof[0], { x: 42, y: 1 }, roof[1]] }] }), /base/);
  assert.throws(() => parse({ ...envelope, traces: [{ ...lens, observations: [{ number: 'C', status: 'yes' }] }] }), /observations/);
  assert.throws(() => parse({ ...envelope, links: [{ ...link, b: { ...b, top: 89 } }] }), /links/);
  assert.throws(() => parse({ ...envelope, links: [{ ...link, b: a }] }), /links/);
  assert.throws(() => parseInterpretation(new ArrayBuffer(maxInterpretationBytes + 1)), /2 МиБ/);
  assert.throws(() => parseInterpretation(Uint8Array.of(255).buffer), /UTF-8/);
});

test('requires a match on page number, SHA-256 and both raster dimensions', () => {
  const file = parse(envelope);
  assert.doesNotThrow(() => verifyInterpretation(file, sheet));
  for (const mismatch of [{ page: 3 }, { sha256: 'b'.repeat(64) }, { width: 80 }, { height: 80 }]) {
    assert.throws(() => verifyInterpretation(file, { ...sheet, ...mismatch }), /другому источнику или листу/);
  }
});

test('merges new IDs and counts conflicts without replacing the local records', () => {
  const additional = { ...lens, id: 'additional' };
  const c = { ...b, number: 'C' };
  const newLink = { a, b: c, status: 'rejected' };
  const imported = parse({ ...envelope, traces: [{ ...lens, name: 'Другая' }, additional, additional],
    links: [{ a: b, b: a, status: 'rejected' }, newLink, newLink] });
  const result = mergeInterpretation(contents, imported);
  assert.deepEqual(result, { data: { traces: [lens, additional], links: [link, newLink] },
    traces: 1, links: 1, skippedTraces: 2, skippedLinks: 2 });
  assert.deepEqual(mergeInterpretation(result.data, imported), {
    data: result.data, traces: 0, links: 0, skippedTraces: 3, skippedLinks: 3,
  });
  assert.deepEqual(mergeInterpretation({ traces: [], links: [] }, parse(envelope), lens.id).data.traces, []);
});

test('reads existing storage and replaces it atomically even if storage fills up', () => {
  const old = new Map([['leaf', JSON.stringify([lens])], ['leaf:links', JSON.stringify([link])]]);
  let allowWrite = false;
  const storage = {
    getItem: key => old.get(key) ?? null,
    setItem(key, value) {
      if (!allowWrite) throw new DOMException('Storage full', 'QuotaExceededError');
      old.set(key, value);
    },
  };
  assert.deepEqual(readInterpretation(storage, 'leaf'), contents);
  const updated = { traces: [{ ...lens, name: 'Изменено' }], links: [] };
  assert.throws(() => writeInterpretation(storage, 'leaf', updated), { name: 'QuotaExceededError' });
  assert.deepEqual(readInterpretation(storage, 'leaf'), contents);
  allowWrite = true;
  writeInterpretation(storage, 'leaf', updated);
  assert.deepEqual(readInterpretation(storage, 'leaf'), updated);
  assert.deepEqual(readInterpretation(storage, 'other'), { traces: [], links: [] });
});

test('hashes bytes from the current origin and fails closed on an unavailable raster', async t => {
  const bytes = Uint8Array.of(1, 2, 3);
  const signal = new AbortController().signal;
  const globals = { window: globalThis.window, createImageBitmap: globalThis.createImageBitmap };
  t.after(() => Object.assign(globalThis, globals));
  globalThis.window = { location: new URL('http://localhost:8000/') };
  const fetch = t.mock.method(globalThis, 'fetch', async () => new Response(bytes, { headers: { 'Content-Type': 'image/png' } }));
  const close = t.mock.fn();
  globalThis.createImageBitmap = async () => ({ width: sheet.width, height: sheet.height, close });
  assert.deepEqual(await identifySheet('/api/preview.png', 2, signal),
    { ...sheet, sha256: createHash('sha256').update(bytes).digest('hex') });
  assert.equal(fetch.mock.calls[0].arguments[0].href, 'http://localhost:8000/api/preview.png');
  assert.equal(fetch.mock.calls[0].arguments[1].cache, 'no-store');
  assert.equal(close.mock.callCount(), 1);
  await assert.rejects(identifySheet('https://other.invalid/image.png', 2, signal), /Не удалось проверить источник/);
  assert.equal(fetch.mock.callCount(), 1);
  fetch.mock.mockImplementation(async () => new Response('<html>missing raster</html>', { headers: { 'Content-Type': 'text/html' } }));
  await assert.rejects(identifySheet('/api/preview.png', 2, signal), /Не удалось проверить источник/);
  fetch.mock.mockImplementation(async () => new Response(bytes, { headers: { 'Content-Type': 'image/png' } }));
  globalThis.createImageBitmap = async () => { throw new Error('Bad raster'); };
  await assert.rejects(identifySheet('/api/preview.png', 2, signal), /Не удалось проверить источник/);
});

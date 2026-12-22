'use strict';
const assert = require('node:assert/strict');
const { mkdtempSync, readFileSync, readdirSync, rmSync } = require('node:fs');
const { tmpdir } = require('node:os');
const path = require('node:path');
const { test } = require('node:test');
const { open, output } = require('..');

const data = path.join(__dirname, '../../tests/data');
const photo = path.join(data, 'progressive-420.jpg');
const moving = path.join(data, 'moving/keep.gif');

test('reads and resizes from a path and a buffer', async () => {
  const info = await open(photo).info();
  assert.deepEqual(info, { format: 'jpeg', width: 161, height: 119, orientation: 1, hasAlpha: false, frames: 1 });
  const bytes = readFileSync(photo);
  const a = await open(photo).resize(80, 80).jpeg(70).toBuffer();
  const b = await open(new Uint8Array(bytes)).resize(80, 80).jpeg(70).toBuffer();
  const arrayBuffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length);
  const c = await open(arrayBuffer).resize(80, 80).jpeg(70).toBuffer();
  assert.ok(a.equals(b) && a.equals(c));
  const { width, height } = await open(a).info();
  assert.deepEqual([width, height], [80, 59]);
});

test('makes several images', async () => {
  const images = await open(photo).png().toBuffers([
    output(),
    output().resize(40, 40, 'cover').webp(60),
    output().resize(30, 30, 'pad').pngPalette(16),
    output().webpLossless(),
    output().gif(),
  ]);
  const infos = await Promise.all(images.map((i) => open(i).info()));
  assert.deepEqual(infos.map((i) => i.format), ['png', 'webp', 'png', 'webp', 'gif']);
  assert.deepEqual(infos.map((i) => i.width), [161, 40, 30, 161, 161]);
});

test('every step has an effect', async () => {
  const plain = await open(photo).png().toBuffer();
  const steps = [
    (p) => p.rotate(-90),
    (p) => p.flipHorizontal(),
    (p) => p.flipVertical(),
    (p) => p.crop(1, 2, 30, 40),
    (p) => p.pad(3).background(1, 2, 3),
    (p) => p.blur(2),
    (p) => p.sharpen(),
    (p) => p.grayscale(),
    (p) => p.overlay(open(moving).resize(20, 20), { position: 'top-left', margin: [4, -2], opacity: 0.5 }),
    (p) => p.overlay(moving, { share: 0.2, tile: true }),
  ];
  for (const step of steps) {
    const out = await step(open(photo).png()).toBuffer();
    assert.ok(!out.equals(plain), String(step));
  }
  const same = await open(photo).png().enlarge(false).autoOrient().toSrgb().keepMetadata().fastShrink(false).toBuffer();
  assert.ok(same.equals(plain));
});

test('keeps animations', async () => {
  const out = await open(moving).animated().resize(20, 20).webp().toBuffer();
  assert.equal((await open(out).info()).frames, 5);
});

test('saves files, all or none', async () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'btrimg-'));
  try {
    await open(photo).save(path.join(dir, 'a.webp'));
    await open(photo).saveMany([
      [path.join(dir, 'b.png'), output()],
      [path.join(dir, 'c.jpg'), output().resize(10, 10)],
    ]);
    await assert.rejects(open(photo).saveMany([[path.join(dir, 'd.png'), output()], [path.join(dir, 'e.bmp'), output()]]));
    assert.deepEqual(readdirSync(dir).sort(), ['a.webp', 'b.png', 'c.jpg']);
    assert.equal((await open(path.join(dir, 'a.webp')).info()).format, 'webp');
  } finally {
    rmSync(dir, { recursive: true });
  }
});

test('errors say whose fault they are', async () => {
  const fails = (p, code) => assert.rejects(p, (e) => e instanceof Error && e.code === code && !e.message.startsWith(code));
  await fails(open(Buffer.from('nothing')).toBuffer(), 'DECODE');
  await fails(open('/does/not/exist').toBuffer(), 'IO');
  await fails(open(photo).maxPixels(100).toBuffer(), 'LIMIT_EXCEEDED');
  await fails(open(photo).crop(0, 0, 999, 9).toBuffer(), 'INVALID_ARGUMENT');
  await fails(open(photo).jpeg(300).toBuffer(), 'INVALID_ARGUMENT');
  await fails(open(photo).resize(9, 9, 'other').toBuffer(), 'INVALID_ARGUMENT');
  await fails(open(photo).blur('x').toBuffer(), 'INVALID_ARGUMENT');
  assert.throws(() => open(5), { code: 'INVALID_ARGUMENT' });
  assert.throws(() => open(photo).resize(-1, 5), { code: 'INVALID_ARGUMENT' });
  assert.throws(() => open(photo).background(256, 0, 0), { code: 'INVALID_ARGUMENT' });
});

test('does not block other work', async () => {
  let ticks = 0;
  const timer = setInterval(() => ticks++, 1);
  await Promise.all(Array.from({ length: 8 }, () => open(photo).resize(3000, 3000).webp().toBuffer()));
  clearInterval(timer);
  assert.ok(ticks > 5, `${ticks}`);
});

test('AVIF works, or says that it is not there', async () => {
  try {
    const out = await open(photo).avif(60).avifSpeed('fast').toBuffer();
    assert.equal((await open(out).info()).format, 'avif');
  } catch (e) {
    assert.equal(e.code, 'INVALID_ARGUMENT');
  }
});

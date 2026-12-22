'use strict';

const native = require('./btrimg.node');

/** Runs a native function and turns its errors into ones with a `code`. */
async function call(f, ...args) {
  try {
    return await f(...args);
  } catch (e) {
    const [, code, message] = /^([A-Z_]+) ([^]*)$/.exec(e.message) ?? [, 'INVALID_ARGUMENT', e.message];
    throw Object.assign(new Error(message), { code });
  }
}

/** Whole numbers that fit; the native side would wrap others around. */
function whole(name, numbers, min = 0) {
  for (const n of numbers) {
    if (!Number.isInteger(n) || n < min || n > 0x7fffffff) {
      throw Object.assign(new RangeError(`${name}: ${n} is not a whole number that is possible here`), {
        code: 'INVALID_ARGUMENT',
      });
    }
  }
  return numbers;
}

/** What a pipeline and an output have in common. */
class Target {
  constructor() {
    this._settings = {};
  }
  _set(name, value) {
    this._settings[name] = value;
    return this;
  }
  _encode(format, options) {
    return this._set('encoding', { format, ...options });
  }
  resize(width, height, fit = 'inside') {
    whole('resize', [width, height]);
    return this._set('resize', { width, height, fit });
  }
  jpeg(quality = 80) {
    return this._encode('jpeg', { quality: whole('jpeg', [quality])[0] });
  }
  webp(quality = 80) {
    return this._encode('webp', { quality: whole('webp', [quality])[0] });
  }
  avif(quality = 55) {
    return this._encode('avif', { quality: whole('avif', [quality])[0] });
  }
  webpLossless() {
    return this._encode('webp-lossless');
  }
  png() {
    return this._encode('png');
  }
  png16() {
    return this._encode('png16');
  }
  pngPalette(colours = 256) {
    return this._encode('png-palette', { colours: whole('pngPalette', [colours])[0] });
  }
  gif() {
    return this._encode('gif');
  }
}

class Output extends Target {}

class Pipeline extends Target {
  constructor(input) {
    super();
    if (input instanceof ArrayBuffer) {
      input = Buffer.from(input);
    } else if (ArrayBuffer.isView(input) && !Buffer.isBuffer(input)) {
      input = Buffer.from(input.buffer, input.byteOffset, input.byteLength);
    }
    if (typeof input !== 'string' && !Buffer.isBuffer(input)) {
      throw Object.assign(new TypeError('the input must be a path or a buffer'), { code: 'INVALID_ARGUMENT' });
    }
    this._input = input;
  }
  _add(name, value) {
    return this._set(name, [...(this._settings[name] ?? []), value]);
  }
  rotate(degrees) {
    whole('rotate', [degrees], -0x7fffffff);
    return this._add('turns', String(degrees));
  }
  flipHorizontal() {
    return this._add('turns', 'h');
  }
  flipVertical() {
    return this._add('turns', 'v');
  }
  crop(x, y, width, height) {
    return this._set('crop', whole('crop', [x, y, width, height]));
  }
  pad(top, right = top, bottom = top, left = right) {
    return this._set('pad', whole('pad', [top, right, bottom, left]));
  }
  overlay(image, options = {}) {
    if (!(image instanceof Pipeline)) image = new Pipeline(image);
    const { position, margin, opacity, share, tile } = options;
    if (margin) whole('margin', margin, -0x7fffffff);
    return this._add('overlays', {
      input: image._input,
      settings: image._settings,
      position,
      margin,
      opacity,
      share,
      tile,
    });
  }
  background(red, green, blue) {
    const colour = whole('background', [red, green, blue]);
    if (colour.some((c) => c > 255)) {
      throw Object.assign(new RangeError('background: colours are 0 to 255'), { code: 'INVALID_ARGUMENT' });
    }
    return this._set('background', colour);
  }
  blur(sigma) {
    return this._set('blur', sigma);
  }
  sharpen(sigma = 0.7, amount = 0.5) {
    return this._set('sharpen', [sigma, amount]);
  }
  avifSpeed(speed) {
    return this._set('avifSpeed', speed);
  }
  maxPixels(pixels) {
    return this._set('maxPixels', pixels);
  }
  maxMemory(bytes) {
    return this._set('maxMemory', bytes);
  }

  info() {
    return call(native.info, this._input, this._settings);
  }
  async toBuffer() {
    return (await this.toBuffers([new Output()]))[0];
  }
  toBuffers(outputs) {
    return call(native.run, this._input, this._settings, outputs.map((o) => o._settings));
  }
  save(path) {
    return this.saveMany([[path, new Output()]]);
  }
  async saveMany(outputs) {
    const paths = outputs.map(([path]) => path);
    const settings = outputs.map(([, output]) => output._settings);
    await call(native.run, this._input, this._settings, settings, paths);
  }
}

for (const name of [
  'grayscale',
  'dither',
  'enlarge',
  'autoOrient',
  'fastShrink',
  'toSrgb',
  'keepMetadata',
  'animated',
]) {
  Pipeline.prototype[name] = function (on = true) {
    return this._set(name, Boolean(on));
  };
}

module.exports = {
  open: (input) => new Pipeline(input),
  output: () => new Output(),
};

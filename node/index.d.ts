/** How to treat the requested box. See the `Fit` type of the Rust crate. */
export type Fit = 'inside' | 'cover' | 'fill' | 'pad';

export type Position =
  | 'top-left' | 'top' | 'top-right'
  | 'left' | 'center' | 'right'
  | 'bottom-left' | 'bottom' | 'bottom-right';

/** Why something failed, in the `code` of the error. */
export type ErrorCode = 'IO' | 'DECODE' | 'ENCODE' | 'INVALID_ARGUMENT' | 'LIMIT_EXCEEDED' | 'OTHER';

export interface Info {
  format: 'jpeg' | 'png' | 'webp' | 'gif' | 'avif' | 'unknown';
  width: number;
  height: number;
  /** An EXIF orientation from 1 to 8. */
  orientation: number;
  hasAlpha: boolean;
  frames: number;
}

export interface OverlayOptions {
  position?: Position;
  /** How far to move it in from the sides, in pixels. */
  margin?: [x: number, y: number];
  /** 0 for invisible to 1 for no change. */
  opacity?: number;
  /** Fit it within this share of the picture below. */
  share?: number;
  tile?: boolean;
}

interface Target {
  /** The default fit is `inside`. */
  resize(width: number, height: number, fit?: Fit): this;
  /** The default quality is 80. */
  jpeg(quality?: number): this;
  /** The default quality is 80. */
  webp(quality?: number): this;
  webpLossless(): this;
  /** The default quality is 55. Fails unless the package was built with AVIF. */
  avif(quality?: number): this;
  png(): this;
  png16(): this;
  /** From 2 to 256 colours, which is the default. */
  pngPalette(colours?: number): this;
  gif(): this;
}

/** One of several images. What is set here replaces the settings of the pipeline. */
export interface Output extends Target {}

export interface Pipeline extends Target {
  rotate(degrees: number): this;
  flipHorizontal(): this;
  flipVertical(): this;
  crop(x: number, y: number, width: number, height: number): this;
  /** Like in CSS, sides that are left out are the same as the opposite one. */
  pad(top: number, right?: number, bottom?: number, left?: number): this;
  overlay(image: Pipeline | string | Uint8Array | ArrayBuffer, options?: OverlayOptions): this;
  background(red: number, green: number, blue: number): this;
  blur(sigma: number): this;
  /** The defaults of 0.7 and 0.5 suit pictures that were made much smaller. */
  sharpen(sigma?: number, amount?: number): this;
  grayscale(on?: boolean): this;
  dither(on?: boolean): this;
  enlarge(on?: boolean): this;
  autoOrient(on?: boolean): this;
  fastShrink(on?: boolean): this;
  toSrgb(on?: boolean): this;
  keepMetadata(on?: boolean): this;
  animated(on?: boolean): this;
  avifSpeed(speed: 'fast' | 'medium' | 'slow'): this;
  maxPixels(pixels: number): this;
  maxMemory(bytes: number): this;

  /** Read the size and format without decoding. */
  info(): Promise<Info>;
  toBuffer(): Promise<Buffer>;
  /** Several images from one decode. */
  toBuffers(outputs: Output[]): Promise<Buffer[]>;
  /** The extension decides the format, unless one was set. */
  save(path: string): Promise<void>;
  saveMany(outputs: [path: string, output: Output][]): Promise<void>;
}

/** Start from a path or the content of a file. Nothing happens until it is written. */
export function open(input: string | Uint8Array | ArrayBuffer): Pipeline;
export function output(): Output;

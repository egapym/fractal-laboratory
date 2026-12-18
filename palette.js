/**
 * @author Bert Baron
 * @modified
 */

import { isConvergenceIteration } from './customFunctionParser.mjs'
import { calculatePixelOrbitTrap, TRAP_MODE, TRAP_SHAPE } from './orbitTrap.mjs'
import { CONVERGED_FLAG } from './sharedCalculations.mjs'

export const DEFAULT_BITMAP_BACKGROUND_COLOR = '#002580'
const DEFAULT_BITMAP_BACKGROUND_RGB = [0, 37, 128]

function hexColorToRgb(hex, fallback = DEFAULT_BITMAP_BACKGROUND_RGB) {
  const color = String(hex ?? '').trim()
  const match = /^#?([0-9a-fA-F]{6})$/.exec(color)
  if (!match) return fallback

  const value = Number.parseInt(match[1], 16)
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255]
}

function blendBitmapPixelOverBackground(bitmapData, idx, bgR, bgG, bgB) {
  const alpha = bitmapData[idx + 3]
  if (alpha < 10) return [bgR, bgG, bgB]
  if (alpha >= 255) return [bitmapData[idx], bitmapData[idx + 1], bitmapData[idx + 2]]

  const alphaRatio = alpha / 255
  const invAlpha = 1 - alphaRatio
  return [
    Math.round(bitmapData[idx] * alphaRatio + bgR * invAlpha),
    Math.round(bitmapData[idx + 1] * alphaRatio + bgG * invAlpha),
    Math.round(bitmapData[idx + 2] * alphaRatio + bgB * invAlpha),
  ]
}

function sampleBitmapTrapColor(value, bitmapData, width, height, background) {
  if (!(value < -0.5)) return background
  const packed = -value - 1
  const u = Math.floor(packed / 4096) / 4095
  const v = Math.round(packed % 4096) / 4095
  const x = Math.min(Math.floor(u * width), width - 1)
  const y = Math.min(Math.floor(v * height), height - 1)
  return blendBitmapPixelOverBackground(bitmapData, (y * width + x) * 4, ...background)
}

// Float32 の (-1, 0) に 24 ビット RGB を格納する。UV は -1 以下、距離は 0 以上を使う。
const BITMAP_RGB_SCALE = 2 ** 25
const BITMAP_RGB_OFFSET = 2 ** 24

export function createOrbitTrapSupersampler(trapSpec, {
  samples, dr, di, coordinateMask, fixedRe, fixedIm, iterate, maxIter, escapeRadius, imaginaryAxis,
}) {
  const isBitmap = trapSpec.shape === TRAP_SHAPE.BITMAP && trapSpec.mode !== TRAP_MODE.TIA
  const { bitmapData, bitmapWidth, bitmapHeight } = trapSpec
  if (isBitmap && (!bitmapData || !(bitmapWidth > 0 && bitmapHeight > 0))) return () => 0

  const background = isBitmap ? hexColorToRgb(trapSpec.bitmapBackgroundColor) : null
  const step = 1 / samples
  const sampleCount = samples * samples
  return (re, im) => {
    let sum = 0
    let red = 0
    let green = 0
    let blue = 0
    for (let sy = 0; sy < samples; sy++) {
      for (let sx = 0; sx < samples; sx++) {
        const sr = re + dr * (sx + 0.5) * step
        const si = im + di * (sy + 0.5) * step
        const cr = coordinateMask & 1 ? fixedRe : sr
        const ci = coordinateMask & 2 ? fixedIm : si
        const zr = coordinateMask & 4 ? sr : fixedRe
        const zi = coordinateMask & 8 ? si : fixedIm
        const value = calculatePixelOrbitTrap(cr, ci, zr, zi, iterate, maxIter, trapSpec, escapeRadius, imaginaryAxis)
        if (isBitmap) {
          const [r, g, b] = sampleBitmapTrapColor(value, bitmapData, bitmapWidth, bitmapHeight, background)
          red += r
          green += g
          blue += b
        } else {
          sum += value
        }
      }
    }
    if (!isBitmap) return sum / sampleCount
    const rgb = (Math.round(red / sampleCount) << 16) | (Math.round(green / sampleCount) << 8) |
      Math.round(blue / sampleCount)
    return (rgb - BITMAP_RGB_OFFSET) / BITMAP_RGB_SCALE
  }
}

export function getPalette(id) {
  const palette = PALETTES.find((p) => p.id === id)
  if (palette) return palette
  return BLUE_GOLD
}

export function initPallet(palette, density, rotate, _exp, max_iter) {
  const rgbaBuffer = new Uint8ClampedArray(max_iter * 4 + 20)
  // 0 と 1 は透明として読み飛ばす。
  // 2 と 3 は発散しなかった集合内の点の色。
  // スムージング時に 1 つずらして参照するため、先頭側を重ねて確保する

  // セット内の点の色を設定する (index 2 と 3)
  const [inSetR, inSetG, inSetB] = palette.inSetColor || [0, 0, 0]
  rgbaBuffer[8] = inSetR // 添字 2 × 4
  rgbaBuffer[9] = inSetG
  rgbaBuffer[10] = inSetB
  rgbaBuffer[11] = 255
  rgbaBuffer[12] = inSetR // 添字 3 × 4
  rgbaBuffer[13] = inSetG
  rgbaBuffer[14] = inSetB
  rgbaBuffer[15] = 255

  // 密度は指数的に補正する
  density = 2 ** (density / 10)
  for (let i = 0; i <= max_iter; i++) {
    const v = density * i // Math.pow(i*2, 0.9)

    const [r, g, b] = palette.getColor(v, rotate)
    rgbaBuffer[(i + 4) * 4] = r
    rgbaBuffer[(i + 4) * 4 + 1] = g
    rgbaBuffer[(i + 4) * 4 + 2] = b
    rgbaBuffer[(i + 4) * 4 + 3] = 255
  }

  return rgbaBuffer
}

// 厳密さは未検証だが、発色は良い変換
function toSRGB(r, g, b) {
  function toSRGBComponent(c) {
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
  }

  return [toSRGBComponent(r), toSRGBComponent(g), toSRGBComponent(b)]
}

// 事前計算済み lookup buffer を使う通常パレットの基底クラス。
// 派生クラスは getColor(v, rotate) だけ実装すればよい。
class NormalPalette {
  constructor() {
    // スムーズ描画と skipTopLeft 最適化に対応するか。
    // 生データから各ピクセル色を計算する特殊パレットでは false にする。
    this.supportsSmooth = true
  }

  /**
   * 事前計算済み lookupBuffer から bufferData を埋める。
   * Offscreen.render() から呼ばれる。
   */
  renderPixels(bufferData, smoothData, values, smooth, _signs, lookupBuffer, withSmooth) {
    for (let i = 0; i < values.length; i++) {
      const iter = values[i]
      bufferData[i * 4] = lookupBuffer[iter * 4]
      bufferData[i * 4 + 1] = lookupBuffer[iter * 4 + 1]
      bufferData[i * 4 + 2] = lookupBuffer[iter * 4 + 2]
      bufferData[i * 4 + 3] = lookupBuffer[iter * 4 + 3]
      if (withSmooth) {
        smoothData[i * 4] = lookupBuffer[iter * 4 + 4]
        smoothData[i * 4 + 1] = lookupBuffer[iter * 4 + 5]
        smoothData[i * 4 + 2] = lookupBuffer[iter * 4 + 6]
        smoothData[i * 4 + 3] = smooth[i]
      }
    }
  }

  /**
   * 事前計算済み lookupBuffer を使ってプレビュー帯を描く。
   * renderPalette() から呼ばれる。
   */
  renderPreview(ctx, width, height, lookupBuffer) {
    const offset = 4
    const paletteSize = lookupBuffer.length / 4 - offset
    for (let i = 0; i < paletteSize; i++) {
      const colorIndex = i + offset
      const pos = Math.floor((i * width) / paletteSize)
      const w = Math.floor(((i + 1) * width) / paletteSize) - pos
      const r = lookupBuffer[colorIndex * 4]
      const g = lookupBuffer[colorIndex * 4 + 1]
      const b = lookupBuffer[colorIndex * 4 + 2]
      ctx.fillStyle = `rgb(${r},${g},${b})`
      ctx.fillRect(pos, 0, w, height)
    }
  }
}

class BlueGoldPalette extends NormalPalette {
  constructor() {
    super()
    this.id = 'blue_gold'
    this.name = 'Blue & Gold'
    this.wavelengths = [80, 81, 85]
    this.mirrorPosition = 565
    this.inSetColor = [0, 0, 0] // 集合内の点を黒にする。
  }

  getColor(v, rotate) {
    let idx = (v * 2 + 590 + (rotate / 180) * this.mirrorPosition) % (this.mirrorPosition * 2)
    if (idx >= this.mirrorPosition) {
      idx = this.mirrorPosition - (idx - this.mirrorPosition)
    }

    const r = Math.cos((idx / this.wavelengths[0]) * Math.PI) * 0.5 + 0.5
    const g = Math.cos((idx / this.wavelengths[1]) * Math.PI) * 0.5 + 0.5
    const b = Math.cos((idx / this.wavelengths[2]) * Math.PI) * 0.5 + 0.5

    const [rr, gg, bb] = toSRGB(r, g, b)
    return [Math.round(rr * 255), Math.round(gg * 255), Math.round(bb * 255)]
  }
}

class GrayScalePalette extends NormalPalette {
  constructor(id, name, min, max) {
    super()
    this.id = id
    this.name = name
    this.min = min
    this.max = max
    this.inSetColor = [0, 0, 0] // 集合内の点を黒にする。
  }

  getColor(v, rotate) {
    const idx = v * 1.6 + (rotate / 180) * 80
    const f = Math.sin((idx / 80) * Math.PI - Math.PI / 3) * 127 + 128
    return [f, f, f]
  }
}

class SingleColorPalette extends NormalPalette {
  constructor(id, name, color) {
    super()
    this.id = id
    this.name = name
    this.color = color
    this.inSetColor = [0, 0, 0] // 集合内の点を黒にする。
  }

  getColor() {
    return this.color
  }
}

class InvertedSingleColorPalette extends SingleColorPalette {
  constructor(id, name, color, inSetColor) {
    super(id, name, color)
    this.inSetColor = inSetColor
  }
}

class IndexedPalette extends NormalPalette {
  constructor(id, name, colors, mirror, reverse, inSetColor = null) {
    super()
    this.id = id
    this.name = name
    this.colors = []
    this.colors = this.colors.concat(colors)
    reverse && this.colors.reverse()
    if (mirror) {
      this.colors = this.colors.concat(this.colors.slice(1, this.colors.length - 1).reverse())
    }
    this.inSetColor = inSetColor || [0, 0, 0] // 未指定なら黒を使う。
  }

  getColor(v, rotate) {
    const palette = this.colors
    const scaled = (v * palette.length) / 100 + (rotate / 360) * palette.length
    return this.getInterpolationFunctions().map((fn) => Math.round(fn(scaled)))
  }

  getInterpolationFunctions() {
    if (!this.interpolationFunctions) {
      this.interpolationFunctions = [0, 1, 2].map((i) => monotoneCubicInterpolationFN(this.colors.map((c) => c[i])))
    }
    return this.interpolationFunctions
  }
}

const BLUE_GOLD = new BlueGoldPalette()

// Ultra Fractal 風の配色。こちらは色間隔を等間隔にしている。
const MANDELBROT = new IndexedPalette(
  'mandelbrot',
  'Mandelbrot',
  [
    [0, 7, 100],
    [32, 107, 203],
    [237, 255, 255],
    [255, 170, 0],
    [0, 2, 0],
  ],
  false,
)

export const CUSTOM_MANDELBROT_PALETTE = new IndexedPalette(
  'mandelbrot_custom', 'Custom', MANDELBROT.colors, false, false, MANDELBROT.inSetColor,
)

export const DEFAULT_MANDELBROT_COLORS = [...MANDELBROT.colors, MANDELBROT.inSetColor]

export function setCustomMandelbrotColors(colors, inSetColor) {
  CUSTOM_MANDELBROT_PALETTE.colors = colors
  CUSTOM_MANDELBROT_PALETTE.inSetColor = inSetColor
  CUSTOM_MANDELBROT_PALETTE.interpolationFunctions = null
}

const LAVA = new IndexedPalette(
  'lava',
  'Lava',
  [
    [0, 0, 0],
    [10, 0, 0],
    [20, 0, 0], // [20, 0, 0],
    [40, 0, 0],
    [80, 0, 0],
    [160, 10, 0],
    [200, 40, 0],
    [240, 90, 0],
    [255, 160, 0],
    [255, 220, 10],
    [255, 255, 80],
    [255, 255, 160],
    [255, 255, 255],
  ],
  true,
)
const FALL = new IndexedPalette(
  'fall',
  'Fall',
  [
    [25, 25, 25],
    [128, 0, 0],
    [255, 69, 0],
    [255, 140, 0],
    [255, 215, 0],
    [255, 239, 184],
  ],
  false,
)
const OCEAN = new IndexedPalette(
  'ocean',
  'Ocean',
  [
    [0, 0, 51],
    [0, 0, 102],
    [0, 0, 153],
    [0, 51, 102],
    [0, 102, 204],
    [51, 153, 255],
    [102, 178, 255],
    [153, 204, 255],
    [204, 229, 255],
    [255, 255, 255],
  ],
  true,
)
const POP = new IndexedPalette(
  'pop',
  'Pop',
  [
    [255, 0, 0],
    [255, 165, 0],
    [255, 255, 0],
    [0, 128, 0],
    [0, 0, 255],
    [128, 0, 128],
    [255, 0, 255],
    [255, 192, 203],
    [255, 99, 71],
    [0, 255, 255],
    [0, 255, 0],
    [255, 0, 128],
  ],
  false,
)
const SKY_WATER = new IndexedPalette(
  'sky_water',
  'Sky & Water',
  [
    [0, 0, 51],
    [0, 51, 102],
    [0, 102, 153],
    [0, 153, 204],
    [51, 153, 204],
    [102, 178, 255],
    [153, 204, 255],
    [178, 223, 255],
    [204, 238, 255],
    [229, 255, 255],
    [255, 255, 255],
    [51, 153, 204],
    [0, 102, 153],
  ],
  false,
)
const JEWELLERY = new IndexedPalette(
  'jewellery',
  'Jewellery',
  [
    [0, 0, 51],
    [0, 0, 102],
    [0, 0, 153],
    [0, 102, 204],
    [51, 153, 255],
    [0, 102, 102],
    [0, 128, 128],
    [204, 204, 255],
    [255, 204, 0],
    [255, 0, 0],
    [255, 0, 255],
    [255, 255, 255],
    [51, 153, 255],
    [0, 0, 153],
  ],
  false,
)

// ============================================================
// 反復回数の偶奇や z の符号で色分けする特殊パレット。
// 標準の lookup buffer は使わず、renderPixels() / renderPreview() を直接実装する。
// ============================================================

class StripePalette {
  constructor() {
    this.id = 'stripe'
    this.name = 'Stripe'
    this.supportsSmooth = false
    this.inSetColor = [0, 0, 0]
    this.color1 = [255, 255, 0] // 奇数イテレーション
    this.color2 = [0, 0, 255] // 偶数イテレーション
  }

  // 描画では使わないが、initPallet() から呼ばれても壊れないように置く
  getColor() {
    return [0, 0, 0]
  }

  renderPixels(bufferData, _smoothData, values) {
    const c1 = this.color1
    const c2 = this.color2
    for (let i = 0; i < values.length; i++) {
      const iter = values[i]
      let r, g, b
      if (iter <= 3) {
        r = 0
        g = 0
        b = 0
      } else if ((iter & 1) === 1) {
        r = c1[0]
        g = c1[1]
        b = c1[2]
      } else {
        r = c2[0]
        g = c2[1]
        b = c2[2]
      }
      bufferData[i * 4] = r
      bufferData[i * 4 + 1] = g
      bufferData[i * 4 + 2] = b
      bufferData[i * 4 + 3] = 255
    }
  }

  renderPreview(ctx, width, height) {
    const c1 = this.color1
    const c2 = this.color2
    ctx.fillStyle = `rgb(${c1[0]},${c1[1]},${c1[2]})`
    ctx.fillRect(0, 0, Math.floor(width / 2), height)
    ctx.fillStyle = `rgb(${c2[0]},${c2[1]},${c2[2]})`
    ctx.fillRect(Math.floor(width / 2), 0, width - Math.floor(width / 2), height)
  }
}

class GridPalette {
  constructor() {
    this.id = 'grid'
    this.name = 'Grid'
    this.supportsSmooth = false
    this.inSetColor = [0, 0, 0]
    this.color1 = [255, 255, 0] // 同符号
    this.color2 = [0, 0, 255] // 異符号
  }

  // 描画では使わないが、initPallet() から呼ばれても壊れないように置く
  getColor() {
    return [0, 0, 0]
  }

  renderPixels(bufferData, _smoothData, values, _smooth, signs) {
    const c1 = this.color1
    const c2 = this.color2
    for (let i = 0; i < values.length; i++) {
      const s = signs[i] & ~CONVERGED_FLAG
      let r, g, b
      if (s === 1) {
        r = c1[0]
        g = c1[1]
        b = c1[2]
      } else if (s === 2) {
        r = c2[0]
        g = c2[1]
        b = c2[2]
      } else {
        r = 0
        g = 0
        b = 0
      }
      bufferData[i * 4] = r
      bufferData[i * 4 + 1] = g
      bufferData[i * 4 + 2] = b
      bufferData[i * 4 + 3] = 255
    }
  }

  renderPreview(ctx, width, height) {
    const c1 = this.color1
    const c2 = this.color2
    ctx.fillStyle = `rgb(${c1[0]},${c1[1]},${c1[2]})`
    ctx.fillRect(0, 0, Math.floor(width / 2), height)
    ctx.fillStyle = `rgb(${c2[0]},${c2[1]},${c2[2]})`
    ctx.fillRect(Math.floor(width / 2), 0, width - Math.floor(width / 2), height)
  }
}

// ============================================================
// Orbit trap パレット
//
// 汎用的な OrbitTrapPalette クラスを定義する。
// trapSpec (TRAP_SHAPE + TRAP_MODE + パラメータ) と着色関数 colorFn を
// コンストラクタに渡すだけで、任意の組み合わせのパレットを作成できる。
// ============================================================

/**
 * HSL → RGB 変換 (Pythonのget_color_hslと同等)
 * @param {number} h - 色相 0〜1
 * @param {number} s - 彩度 0〜1
 * @param {number} l - 輝度 0〜1
 * @returns {[number, number, number]} RGB 各0〜255
 */
function hslToRgb(h, s, l) {
	const coef = [0, 4, 2] // R, G, B チャンネルのオフセット
return coef.map((c) => {
  const val = Math.max(0, Math.min(1, Math.abs(((c + 6 * h) % 6) - 3) - 1))
  return Math.round((l + s * (val - 0.5) * (1 - Math.abs(2 * l - 1))) * 255)
})
}

/**
 * 汎用Orbit trapパレット。
 *
 * trapSpec でトラップの形状・データ収集モードを指定し、
 * colorFn で収集した値を色に変換する。
 * 新しいパレットを追加する際はこのクラスのインスタンスを PALETTES に追加するだけでよい。
 *
 * @example
 * // リングトラップ + DISTANCE_CLOSEST + コサインRGB
 * new OrbitTrapPalette(
 *   'my_ring', 'My Ring Trap',
 *   { mode: TRAP_MODE.DISTANCE_CLOSEST, shape: TRAP_SHAPE.RING, tx: 0, ty: 0, size: 0.5 },
 *   (dist) => hslToRgb(dist % 1.0, 1.0, 0.5)
 * )
 */
export class OrbitTrapPalette {
  /**
   * @param {string}   id       - パレットID (一意)
   * @param {string}   name     - 表示名
   * @param {import('./orbitTrap.mjs').TrapSpec} trapSpec - トラップ計算仕様
   * @param {Function} colorFn  - (value: number, iter: number) => [r, g, b] | null
   *                              null を返すと inSetColor を使用
   * @param {Object}   [options]
   * @param {number[]} [options.inSetColor=[0,0,0]] - セット内ピクセルの色
   */
  constructor(id, name, trapSpec, colorFn, options = {}) {
    this.id = id
    this.name = name
    // trapSpec はインスタンスプロパティとして保持。
    // index.js が task.trapSpec = palette.trapSpec でタスクに付加する。
    this.trapSpec = trapSpec
    this._colorFn = colorFn
    this.supportsSmooth = false
    this.inSetColor = options.inSetColor ?? [0, 0, 0]
    // Orbit trap 計算は CPU ワーカーで行うため、GPU パスを使用しない。
    // index.js はこのフラグが true の場合、useGpu がONでも CPU パスにフォールバックする。
    this.requiresCpu = true
  }

  // initPallet() から呼ばれることがあるためダミー実装が必要
  getColor() {
    return [0, 0, 0]
  }

  /**
   * @param {Uint8ClampedArray} bufferData
   * @param {Uint8ClampedArray} smoothData
   * @param {Int32Array}        values
   * @param {Uint8Array}        smooth
   * @param {Int8Array}         signs
   * @param {Uint8ClampedArray} lookupBuffer
   * @param {boolean}           withSmooth
   * @param {Float32Array}      zreal
   * @param {Float32Array}      zimag
   * @param {Float32Array|null} otData - calculatePixelOrbitTrap の結果 (1ピクセル1値)
   */
  renderPixels(bufferData, _smoothData, _values, _smooth, _signs, _lookupBuffer, _withSmooth, _zreal, _zimag, otData) {
    const values = _values
    const [inR, inG, inB] = this.inSetColor
    const isBitmapShape = this.trapSpec?.shape === 'bitmap' && this.trapSpec.mode !== TRAP_MODE.TIA
    const background = hexColorToRgb(this.trapSpec?.bitmapBackgroundColor)
    const { bitmapData, bitmapWidth, bitmapHeight } = this.trapSpec ?? {}

    const hasBitmapImage = isBitmapShape && bitmapData && bitmapWidth > 0 && bitmapHeight > 0

    for (let i = 0; i < values.length; i++) {
      const iter = values[i]
      // iter が小さすぎる場合 (セット内または非常に早い脱出) は inSetColor
      if (iter <= 3 || !otData) {
        bufferData[i * 4] = inR
        bufferData[i * 4 + 1] = inG
        bufferData[i * 4 + 2] = inB
        bufferData[i * 4 + 3] = 255
        continue
      }
      const val = otData[i]

      if (isBitmapShape) {
        let rgb = background
        if (hasBitmapImage) {
          if (val > -1 && val < 0) {
            const packed = val * BITMAP_RGB_SCALE + BITMAP_RGB_OFFSET
            rgb = [(packed >> 16) & 255, (packed >> 8) & 255, packed & 255]
          } else {
            rgb = sampleBitmapTrapColor(val, bitmapData, bitmapWidth, bitmapHeight, background)
          }
        }
        const [outR, outG, outB] = rgb
        bufferData[i * 4] = outR
        bufferData[i * 4 + 1] = outG
        bufferData[i * 4 + 2] = outB
        bufferData[i * 4 + 3] = 255
        continue
      }

      const rgb = this._colorFn(val, iter)
      if (!rgb) {
        bufferData[i * 4] = inR
        bufferData[i * 4 + 1] = inG
        bufferData[i * 4 + 2] = inB
      } else {
        bufferData[i * 4] = rgb[0]
        bufferData[i * 4 + 1] = rgb[1]
        bufferData[i * 4 + 2] = rgb[2]
      }
      bufferData[i * 4 + 3] = 255
    }
  }

  /**
   * colorFn を 0〜1 の値範囲で可視化するプレビュー。
   * CAPTURE_FIRST モードは 1〜20 の範囲でプレビューする。
   */
  renderPreview(ctx, width, height, _lookupBuffer) {
    const isCaptureFirst = this.trapSpec.mode === TRAP_MODE.CAPTURE_FIRST
    for (let i = 0; i < width; i++) {
      const t = i / width
      const val = isCaptureFirst ? 1 + t * 19 : t
      const rgb = this._colorFn(val, 10) ?? this.inSetColor
      ctx.fillStyle = 'rgb(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ')'
      ctx.fillRect(i, 0, 1, height)
    }
  }
}

// ============================================================
// Orbit trapパレット
// 新しいパレットを追加する場合は同様のパターンで追加する。
// ============================================================

/**
 * カスタムOrbit trapパレットのカラーパターン識別子。
 * makeOrbitTrapColorFn() に渡すと対応する着色関数を返す。
 */
export const COLOR_PATTERN = {
  COSINE_RGB: 'cosine_rgb', // コサインRGB (ring/cross系に最適)
  HSL_CAPTURE: 'hsl_capture', // HSL捕捉着色 (capture_first系に最適)
  TIA_TRIANGLE: 'tia_triangle', // TIA三角波HSL (TIA系に最適)
}

const CROSS_COSINE_PHASES = [Math.PI, 0.75 * Math.PI, 0.5 * Math.PI]

function crossCosineColor(alpha) {
  return CROSS_COSINE_PHASES.map((phase) => Math.round((Math.cos(alpha - phase) + 1) * 127.5))
}

const CROSS_COSINE_SWATCHES = [crossCosineColor(0), crossCosineColor(Math.PI)]

export const DEFAULT_ORBIT_TRAP_PATTERN_COLORS = {
  [COLOR_PATTERN.COSINE_RGB]: CROSS_COSINE_SWATCHES,
  [COLOR_PATTERN.HSL_CAPTURE]: [[255, 0, 0]],
  [COLOR_PATTERN.TIA_TRIANGLE]: [[0, 0, 0], [51, 204, 51], [255, 255, 255]],
}

export const DEFAULT_ORBIT_TRAP_CYCLES = {
  [COLOR_PATTERN.COSINE_RGB]: 3,
  [COLOR_PATTERN.TIA_TRIANGLE]: 4,
}

export function rgbToHsl(color) {
  const [r, g, b] = color.map((channel) => channel / 255)
  const max = Math.max(r, g, b)
  const min = Math.min(r, g, b)
  const lightness = (max + min) / 2
  const delta = max - min
  if (delta === 0) return [0, 0, lightness]

  let hue
  if (max === r) hue = (g - b) / delta
  else if (max === g) hue = (b - r) / delta + 2
  else hue = (r - g) / delta + 4
  const saturation = delta / (1 - Math.abs(2 * lightness - 1))
  return [((hue + 6) % 6) / 6, saturation, lightness]
}

function mixChannel(start, end, amount) {
  return Math.round(start + (end - start) * amount)
}

export function makeOrbitTrapColorFn(
  patternId,
  colors,
  cycles = DEFAULT_ORBIT_TRAP_CYCLES[patternId],
) {
  switch (patternId) {
    case COLOR_PATTERN.COSINE_RGB: {
      const frequency = cycles * 2 * Math.PI
      if (colors) {
        const [dark, light] = colors
        return (distance) => {
          const alpha = Math.sqrt(Math.max(distance, 0)) * frequency
          const amount = (1 - Math.cos(alpha)) * 0.5
          return dark.map((channel, i) => mixChannel(channel, light[i], amount))
        }
      }
      return (distance) => crossCosineColor(Math.sqrt(Math.max(distance, 0)) * frequency)
    }
    case COLOR_PATTERN.HSL_CAPTURE: {
      const [baseHue, saturation, lightness] = rgbToHsl((colors ?? DEFAULT_ORBIT_TRAP_PATTERN_COLORS[patternId])[0])
      return (encoded) => {
        if (encoded === 0) return null
        const capturedIter = Math.floor(encoded)
        const phase = capturedIter / 6 + baseHue
        return hslToRgb(phase - Math.floor(phase), saturation, (encoded - capturedIter) * lightness * 1.5)
      }
    }
    default: {
      const [dark, midpoint, light] = colors ?? DEFAULT_ORBIT_TRAP_PATTERN_COLORS[COLOR_PATTERN.TIA_TRIANGLE]
      const frequency = cycles ?? DEFAULT_ORBIT_TRAP_CYCLES[COLOR_PATTERN.TIA_TRIANGLE]
      return (tia) => {
        const phase = tia * frequency - Math.floor(tia * frequency)
        const luminance = 1 - 2 * Math.abs(phase - 0.5)
        const start = luminance < 0.5 ? dark : midpoint
        const end = luminance < 0.5 ? midpoint : light
        const amount = luminance < 0.5 ? luminance * 2 : luminance * 2 - 1
        return start.map((channel, i) => mixChannel(channel, end[i], amount))
      }
    }
  }
}

function normalizeOrbitTrapCycles(patternId, value) {
  return Number.isFinite(value) ? Math.max(0, Math.min(64, value)) : DEFAULT_ORBIT_TRAP_CYCLES[patternId]
}

/** orbit trap: クロストラップ + DISTANCE_CLOSEST + コサインRGB */
const OT_CROSS_COSINE = new OrbitTrapPalette(
  'orbit_trap_ring',
  'Orbit trap Cross (Cosine)',
  {
    mode: TRAP_MODE.DISTANCE_CLOSEST,
    shape: TRAP_SHAPE.CROSS,
    tx: 0.1,
    ty: -0.1,
  },
  makeOrbitTrapColorFn(COLOR_PATTERN.COSINE_RGB),
)
OT_CROSS_COSINE._colorPatternId = COLOR_PATTERN.COSINE_RGB

/** orbit trap: クロストラップ + CAPTURE_FIRST + HSL着色 */
const OT_CROSS_HSL = new OrbitTrapPalette(
  'orbit_trap_cross',
  'Orbit trap (HSL)',
  {
    mode: TRAP_MODE.CAPTURE_FIRST,
    shape: TRAP_SHAPE.CROSS,
    tx: 0.25,
    ty: 0.25,
    threshold: 0.05,
    startIter: 3,
  },
  makeOrbitTrapColorFn(COLOR_PATTERN.HSL_CAPTURE),
)
OT_CROSS_HSL._colorPatternId = COLOR_PATTERN.HSL_CAPTURE

/** orbit trap 3.py: TIA (三角不等式平均) + 三角波輝度 + HSL */
const OT_TIA = new OrbitTrapPalette(
  'orbit_trap_tia',
  'Orbit trap TIA',
  { mode: TRAP_MODE.TIA },
  makeOrbitTrapColorFn(COLOR_PATTERN.TIA_TRIANGLE),
)
OT_TIA._colorPatternId = COLOR_PATTERN.TIA_TRIANGLE

/**
 * UIから全パラメータをリアルタイムに変更できるカスタムOrbit trapパレット。
 * trapSpec と colorFn が可変で、UI変更のたびに index.js から更新される。
 */
export class CustomOrbitTrapPalette extends OrbitTrapPalette {
  constructor() {
    const defaultTrapSpec = {
      mode: TRAP_MODE.DISTANCE_CLOSEST,
      shape: TRAP_SHAPE.RING,
      tx: 0,
      ty: 0,
      size: 0.5,
      angle: 0,
      bitmapBackgroundColor: DEFAULT_BITMAP_BACKGROUND_COLOR,
      // HTMLのot-threshold初期値(0.5)と一致させる。
      // Infinityのままにするとユーザーがモードを変えた際にUIと内部状態が乖離する。
      threshold: 0.5,
      startIter: 0,
      captureStep: 1,
    }
    super('orbit_trap_custom', 'Orbit Trap (Custom)', defaultTrapSpec, makeOrbitTrapColorFn(COLOR_PATTERN.COSINE_RGB))
    this._colorPatternId = COLOR_PATTERN.COSINE_RGB
    this.colorsByPattern = { ...DEFAULT_ORBIT_TRAP_PATTERN_COLORS }
    this.restorePatternSettings()
  }

  /**
   * カラーパターンを変更する。
   * @param {string} patternId - COLOR_PATTERN の値
   */
  setColorPattern(patternId) {
    this._colorPatternId = Object.hasOwn(DEFAULT_ORBIT_TRAP_PATTERN_COLORS, patternId)
      ? patternId : COLOR_PATTERN.COSINE_RGB
    this._colorFn = makeOrbitTrapColorFn(this._colorPatternId, this.patternColors, this.patternCycles)
  }

  get patternColors() {
    const colors = this.colorsByPattern[this._colorPatternId]
    // 2つのプリセット色見本で Cross (Cosine) の1周期を表す。
    if (this._colorPatternId === COLOR_PATTERN.COSINE_RGB &&
      CROSS_COSINE_SWATCHES.every((color, i) => color.every((channel, j) => channel === colors[i][j]))) {
      return undefined
    }
    return colors
  }

  get patternCycles() {
    return this.patternSettings[this._colorPatternId]?.cycles
  }

  setPatternColors(patternId, colors) {
    this.colorsByPattern[patternId] = colors
    if (patternId === this._colorPatternId) this.setColorPattern(patternId)
  }

  setPatternCycles(patternId, value) {
    this.patternSettings[patternId].cycles = normalizeOrbitTrapCycles(patternId, value)
    if (patternId === this._colorPatternId) this.setColorPattern(patternId)
  }

  restorePatternSettings(settings) {
    this.patternSettings = Object.fromEntries(Object.keys(DEFAULT_ORBIT_TRAP_CYCLES).map((patternId) => [
      patternId, { cycles: normalizeOrbitTrapCycles(patternId, settings?.[patternId]?.cycles) },
    ]))
    this.setColorPattern(this._colorPatternId)
  }

  /**
   * trapSpec の一部または全部を更新する。
   * @param {Partial<TrapSpec>} updates
   */
  updateTrapSpec(updates) {
    Object.assign(this.trapSpec, updates)
  }

  /**
   * トラップ設定と色パターンを既定値へ戻す。
   * UI のリセットボタンから使う。
   */
  resetTrapSpec() {
    const defaultTrapSpec = {
      mode: TRAP_MODE.DISTANCE_CLOSEST,
      shape: TRAP_SHAPE.RING,
      tx: 0,
      ty: 0,
      size: 0.5,
      angle: 0,
      bitmapBackgroundColor: DEFAULT_BITMAP_BACKGROUND_COLOR,
      threshold: 0.5,
      startIter: 0,
      captureStep: 1,
    }
    Object.assign(this.trapSpec, defaultTrapSpec)
    this._colorPatternId = COLOR_PATTERN.COSINE_RGB
    this.colorsByPattern = { ...DEFAULT_ORBIT_TRAP_PATTERN_COLORS }
    this.restorePatternSettings()
  }
}

/** UI操作用シングルトン */
export const CUSTOM_ORBIT_TRAP_PALETTE = new CustomOrbitTrapPalette()

export function getConvergenceSupersampling(component, iterationFunction, supersampling, density = component.density) {
  if (!supersampling || component.palette.id !== 'convergence' || !isConvergenceIteration(iterationFunction)) return null
  return { density: Number(density), rotate: Number(component.rotate) }
}

export function convergenceLight(value) {
  return 220 / (1 + Math.max(0, value - 1) / 18)
}

export function convergenceRgb(converged, real, imag, light, rotate) {
  if (converged) {
    const hue = Math.atan2(-imag, real) / (2 * Math.PI) + rotate / 360
    return hslToRgb(hue - Math.floor(hue), 0.82, 0.12 + light / 560)
  }
  const gray = Math.round(light * 0.24)
  return [gray, gray, gray]
}

class ConvergencePalette extends NormalPalette {
  constructor() {
    super()
    this.id = 'convergence'
    this.name = 'Convergence Basins'
    this.inSetColor = [0, 0, 0]
    this.supportsSmooth = false
  }

  getColor(value) {
    const light = convergenceLight(value)
    return [light, light, light]
  }

  renderPixels(buffer, _smoothData, values, _smooth, signs, lookup, _withSmooth, real, imag, _otData, rotate) {
    for (let i = 0; i < values.length; i++) {
      const offset = i * 4
      const light = lookup[values[i] * 4] ?? 0
      const [r, g, b] = convergenceRgb(signs[i] & CONVERGED_FLAG, real[i], imag[i], light, rotate)
      buffer[offset] = r
      buffer[offset + 1] = g
      buffer[offset + 2] = b
      buffer[offset + 3] = lookup[values[i] * 4 + 3] ?? 255
    }
  }

  renderPreview(ctx, width, height, _lookup, rotate) {
    for (let x = 0; x < width; x++) {
      const hue = x / width + rotate / 360
      ctx.fillStyle = `rgb(${hslToRgb(hue - Math.floor(hue), 0.82, 0.5).join(',')})`
      ctx.fillRect(x, 0, 1, height)
    }
  }
}

export const MAX_ORBIT_PERIOD = 64

export function orbitPeriodRgb(period, rotate) {
  if (period < 0) return [255, 255, 255]
  if (period === 0) return [50, 54, 64]
  const hue = 0.53 + (period - 1) * 0.61803398875 + rotate / 360
  return hslToRgb(hue - Math.floor(hue), 0.78, 0.55)
}

class OrbitPeriodPalette extends NormalPalette {
  constructor(showPeriodLabels = false) {
    super()
    this.id = showPeriodLabels ? 'orbit_period_labels' : 'orbit_period'
    this.name = showPeriodLabels ? 'Orbit Period (Labels)' : 'Orbit Period'
    // 汎用 GPU 経路の f32 反復を避け、標準 Mandelbrot では専用の固定小数点経路を使う。
    this.requiresCpu = true
    this.supportsSmooth = false
    this.colorsOrbitPeriod = true
    this.showPeriodLabels = showPeriodLabels
    this.inSetColor = orbitPeriodRgb(0, 0)
  }

  getColor() {
    return orbitPeriodRgb(-1, 0)
  }

  renderPreview(ctx, width, height, _lookup, rotate) {
    const count = 10
    for (let i = 0; i < count; i++) {
      const x = Math.floor((i * width) / count)
      ctx.fillStyle = `rgb(${orbitPeriodRgb(i - 1, rotate).join(',')})`
      ctx.fillRect(x, 0, Math.floor(((i + 1) * width) / count) - x, height)
    }
  }
}

export const PALETTES = [
  MANDELBROT,
  BLUE_GOLD,
  LAVA,
  FALL,
  OCEAN,
  SKY_WATER,
  POP,
  JEWELLERY,
  new GrayScalePalette('gray_scale', 'Gray Scale', 0, 255),
  new SingleColorPalette('black_white', 'Pure B/W', [255, 255, 255]),
  new InvertedSingleColorPalette('white_black', 'Pure W/B', [0, 0, 0], [255, 255, 255]),
  new StripePalette(),
  new GridPalette(),
  new OrbitPeriodPalette(),
  new OrbitPeriodPalette(true),
  new ConvergencePalette(),
  CUSTOM_MANDELBROT_PALETTE,
  OT_CROSS_COSINE,
  OT_CROSS_HSL,
  OT_TIA,
  CUSTOM_ORBIT_TRAP_PALETTE,
]

// 単調三次補間
function monotoneCubicInterpolationFN(values) {
  const N = values.length
  const delta = []
  for (let k = 0; k < N; k++) {
    delta.push(values[(k + 1) % N] - values[k])
  }

  const m = []
  for (let k = 1; k <= N; k++) {
    const dk = delta[k % N]
    const dk1 = delta[(k + 1) % N]
    m[(k + 1) % N] = dk * dk1 <= 0 ? 0 : (dk + dk1) / 2
    // 単純平均版の式は参考用に残す
  }

  for (let k = 0; k < N; k++) {
    if (delta[k] !== 0) {
      const alpha = m[k] / delta[k]
      const beta = m[(k + 1) % N] / delta[k]
      if (alpha < 0) {
        m[k] = 0
      }
      if (beta < 0) {
        m[(k + 1) % N] = 0
      }

      const sqRadius = alpha * alpha + beta * beta
      if (sqRadius > 9) {
        const tau = 3 / Math.sqrt(sqRadius)
        m[k] = tau * alpha * delta[k]
        m[(k + 1) % N] = tau * beta * delta[k]
      }
    }
  }

  return (x) => {
    const t = x - Math.floor(x)
    let k = Math.floor(x)
    if (k < 0) k += N

    const yk0 = values[k % N]
    const yk1 = values[(k + 1) % N]

    return yk0 * h00(t) + m[k % N] * h10(t) + yk1 * h01(t) + m[(k + 1) % N] * h11(t)
  }
}

function h00(t) {
	return (1 + 2 * t) * (1 - t) ** 2
}

function h10(t) {
	return t * (1 - t) ** 2
}

function h01(t) {
	return t * t * (3 - 2 * t)
}

function h11(t) {
	return t * t * (t - 1)
}

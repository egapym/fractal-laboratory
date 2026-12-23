import { DensityExposure, getDensityExposure, mapDensityChannel } from './buddhabrotExposure.mjs'

// CPU で露出を差分更新する。部分更新の間は密度が増えるだけだが、露出や表示設定が変われば密度のある画素を配色し直す。
export class CpuDensityColorMap {
  constructor(r, g, b, width, height, pixels) {
    this.r = r
    this.g = g
    this.b = b
    this.width = width
    this.height = height
    this.pixels = pixels
    this.max = 0
    this.meter = new DensityExposure()
    this.peaks = new Float32Array(width * height)
    this.initialized = false
    this.active = new Set()
  }

  update(brightness, gamma, chunks) {
    const { r, g, b, width, height, pixels } = this
    const length = width * height
    const sparse = this.initialized && chunks?.length > 0 &&
      chunks.every((chunk) => chunk.indices?.length > 0)
    const dirty = sparse ? new Set() : null
    let max = sparse ? this.max : 0
    if (sparse) {
      for (const chunk of chunks) {
        for (const index of chunk.indices) {
          const i = chunk.y * width + chunk.x + index
          dirty.add(i)
          const value = (r[i] || 0) + (g[i] || 0) + (b[i] || 0)
          if (value > 0) this.active.add(i)
          if (value > max) max = value
        }
      }
    } else {
      this.active.clear()
      pixels.fill(0)
      for (let i = 0; i < length; i++) {
        pixels[i * 4 + 3] = 255
        const value = (r[i] || 0) + (g[i] || 0) + (b[i] || 0)
        if (value > 0) this.active.add(i)
        if (value > max) max = value
      }
    }
    if (!sparse) {
      this.meter = new DensityExposure()
      this.peaks.fill(0)
    }
    for (const i of sparse ? dirty : this.active) {
      if (sparse) this.meter.add(this.peaks[i], -1)
      this.peaks[i] = Math.max(r[i] || 0, g[i] || 0, b[i] || 0)
      this.meter.add(this.peaks[i])
    }
    const scale = this.meter.scale()
    const full = !sparse || scale !== this.scale || brightness !== this.brightness || gamma !== this.gamma
    const color = (i) => {
      const di = i * 4
      pixels[di] = (255 * mapDensityChannel(r[i] || 0, scale, brightness, gamma)) | 0
      pixels[di + 1] = (255 * mapDensityChannel(g[i] || 0, scale, brightness, gamma)) | 0
      pixels[di + 2] = (255 * mapDensityChannel(b[i] || 0, scale, brightness, gamma)) | 0
      pixels[di + 3] = 255
    }
    let x = width, y = height, right = 0, bottom = 0
    if (full) {
      // 対応する正のガンマ値では、密度ゼロの画素は黒のままになる。
      // 正規化が変わったときも、密度のある画素だけを更新すればよい。
      if (gamma > 0) {
        for (const i of this.active) color(i)
      } else {
        for (let i = 0; i < length; i++) color(i)
      }
      x = y = 0
      right = width
      bottom = height
    } else {
      for (const i of dirty) {
        color(i)
        const px = i % width, py = Math.floor(i / width)
        x = Math.min(x, px)
        y = Math.min(y, py)
        right = Math.max(right, px + 1)
        bottom = Math.max(bottom, py + 1)
      }
    }
    this.max = max
    this.scale = scale
    this.brightness = brightness
    this.gamma = gamma
    this.initialized = true
    return { x, y, width: right - x, height: bottom - y, max, full }
  }
}

const POSITIVE_FLOAT_INFINITY = 0x7f800000
const COLOR_BUCKET_SHIFT = 16

// 密度は Float32、出力は8ビット。同じ測光・色変換で、各色値に変わる最小の Float32 を求める。
function makeDensityColorLookup(scale, brightness, gamma) {
  const trial = new Float32Array(1)
  const bits = new Uint32Array(trial.buffer)
  const thresholds = new Uint32Array(256)
  for (let color = 1; color <= 255; color++) {
    let left = thresholds[color - 1], right = POSITIVE_FLOAT_INFINITY
    while (left < right) {
      const mid = (left + right) >>> 1
      bits[0] = mid
      const mapped = (255 * mapDensityChannel(trial[0], scale, brightness, gamma)) | 0
      if (mapped < color) left = mid + 1
      else right = mid
    }
    thresholds[color] = left
  }
  const coarse = new Uint8Array((POSITIVE_FLOAT_INFINITY >>> COLOR_BUCKET_SHIFT) + 1)
  let first = 0
  for (let i = 0; i < coarse.length; i++) {
    const low = i << COLOR_BUCKET_SHIFT
    while (first < 255 && low >= thresholds[first + 1]) first++
    coarse[i] = first
  }
  return (value) => {
    // 負値と NaN は従来どおり黒。正の無限大は上限の色になる。
    if (value > POSITIVE_FLOAT_INFINITY) return 0
    let color = coarse[value >>> COLOR_BUCKET_SHIFT]
    while (color < 255 && value >= thresholds[color + 1]) color++
    return color
  }
}

// 完成済みのアニメーションフレームでは部分更新の管理が不要。Set や画素別ピーク配列を使わず、全体描画と同じ測光と整数丸めを行う。
export function mapBuddhabrotFrame(r, g, b, pixels, brightness, gamma) {
  const scale = getDensityExposure(r, g, b)
  if (r.length >= 32768 && r instanceof Float32Array && g instanceof Float32Array && b instanceof Float32Array &&
    r.length === g.length && r.length === b.length && scale > 0 && Number.isFinite(scale) &&
    brightness >= 0.0001 && brightness <= 100 && gamma >= 0.0001 && gamma <= 1000) {
    const view = channel => new Uint32Array(channel.buffer, channel.byteOffset, channel.length)
    const [red, green, blue] = [view(r), view(g), view(b)]
    const colorAt = makeDensityColorLookup(scale, brightness, gamma)
    for (let i = 0; i < r.length; i++) {
      const offset = i * 4
      pixels[offset] = colorAt(red[i])
      pixels[offset + 1] = colorAt(green[i])
      pixels[offset + 2] = colorAt(blue[i])
      pixels[offset + 3] = 255
    }
    return
  }
  for (let i = 0; i < r.length; i++) {
    const offset = i * 4
    pixels[offset] = (255 * mapDensityChannel(r[i] || 0, scale, brightness, gamma)) | 0
    pixels[offset + 1] = (255 * mapDensityChannel(g[i] || 0, scale, brightness, gamma)) | 0
    pixels[offset + 2] = (255 * mapDensityChannel(b[i] || 0, scale, brightness, gamma)) | 0
    pixels[offset + 3] = 255
  }
}

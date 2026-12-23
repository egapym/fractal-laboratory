export const BUDDHA_DEFAULT_BRIGHTNESS = 1.0
export const BUDDHA_DEFAULT_GAMMA = 1.5
export const BUDDHA_TARGET_BRIGHTNESS = 0.1

// 表示用ガンマの変更を露出補正で相殺しないよう、測光条件を固定する。
const METERING_GAMMA = 4.8
export const BUDDHA_REFERENCE_BRIGHTNESS = 1.2

// 空の背景を黒に保ち、軌道がまばらでも過度に露出を上げないよう、密度のある画素だけで測光する。
// 対数密度の階級を使い、Float32 の広い密度範囲で安定して測光する。
export class DensityExposure {
  constructor() {
    this.histogram = new Map()
    this.count = 0
    this.logSum = 0
  }

  add(value, count = 1) {
    if (!(value > 0) || !Number.isFinite(value)) return
    const bin = Math.round(Math.log2(value) * 128)
    const next = (this.histogram.get(bin) || 0) + count
    if (next) this.histogram.set(bin, next)
    else this.histogram.delete(bin)
    this.count += count
    this.logSum += bin * count
  }

  scale() {
    if (!this.count) return 0
    const center = this.logSum / this.count / 128
    const bins = Array.from(this.histogram, ([bin, count]) => [2 ** (bin / 128 - center), count])
    // 固定の基準曲線で測光し、手動のガンマ調整を自動露出で相殺しないようにする。
    // 中間調の基準を低くして、明るい軌道を保ちながら背景ノイズを暗くする。
    let low = -80,
      high = 80
    for (let step = 0; step < 32; step++) {
      const mid = (low + high) / 2
      const exposure = 2 ** mid
      let sum = 0
      for (const [density, count] of bins) {
        const x = density * exposure
        sum += count * (-Math.expm1(-x)) ** METERING_GAMMA
      }
      if (sum / this.count < BUDDHA_TARGET_BRIGHTNESS) low = mid
      else high = mid
    }
    return 2 ** ((low + high) / 2 - center)
  }
}


// Float32 の全画面は有限の階級を直接数え、出現した順番で従来の測光へ渡す。
function getFullFrameFloat32Exposure(r, g, b) {
  const offset = 149 * 128
  const histogram = new Uint32Array(offset + 128 * 128 + 1)
  const order = new Int16Array(histogram.length)
  let distinct = 0, count = 0, logSum = 0
  for (let i = 0; i < r.length; i++) {
    const value = Math.max(r[i] || 0, g[i] || 0, b[i] || 0)
    if (!(value > 0) || !Number.isFinite(value)) continue
    const bin = Math.round(Math.log2(value) * 128)
    if (histogram[bin + offset]++ === 0) order[distinct++] = bin
    count++
    logSum += bin
  }
  const meter = new DensityExposure()
  for (let i = 0; i < distinct; i++) {
    const bin = order[i]
    meter.histogram.set(bin, histogram[bin + offset])
  }
  meter.count = count
  meter.logSum = logSum
  return meter.scale()
}

export function getDensityExposure(r, g, b) {
  if (r.length >= 32768 && r.length <= 0xffffffff && r instanceof Float32Array &&
    g instanceof Float32Array && b instanceof Float32Array && r.length === g.length && r.length === b.length)
    return getFullFrameFloat32Exposure(r, g, b)

  const meter = new DensityExposure()
  for (let i = 0; i < r.length; i++) meter.add(Math.max(r[i] || 0, g[i] || 0, b[i] || 0))
  return meter.scale()
}

// 高輝度側を滑らかに圧縮し、露出を上げた際の急な白飛びを防ぐ。
export function mapDensityChannel(value, scale, brightness, gamma) {
  const x = Math.max(0, value) * scale * (brightness / BUDDHA_REFERENCE_BRIGHTNESS)
  return (-Math.expm1(-x)) ** gamma
}

/** Fractal Laboratory プロジェクトの一部。ライセンスは GPL-3.0。 */
import { getBuddhabrotParameterCoefficient } from './buddhabrotProjection.mjs'
import { compileIterationFunction } from './customFunctionParser.mjs'

// 両サンプラーとも脱出点を除くため、初回の反復で脱出しない点だけが軌道に寄与する。z1=a*c+b ならその範囲は円盤になる。
export function getInitialBuddhabrotSamplingRange({
  iterationFunction = 'z^2 + c',
  fractalType = 'custom',
  z0Components = 'both',
  z0Real = 0,
  z0Imag = 0,
  escapeRadius = 4,
} = {}) {
  const disk = (x, y, radius) => ({
    samplingCenter: { x: x || 0, y: y || 0 },
    samplingZoom: 2 / radius,
    samplingRadius: radius,
  })
  const fallback = () => disk(0, 0, 4)
  if (!(escapeRadius > 0) || !Number.isFinite(escapeRadius)) return fallback()
  // Julia では z0 をサンプリングし、半径 R の外にある初期点は計上しない。
  if (fractalType === 'julia' || fractalType === 'julia-custom') return disk(0, 0, escapeRadius)
  // z0 が標本ごとに変わると、初回の反復を定数項が共通の一次式として扱えない。
  if (z0Components !== 'both') return fallback()
  try {
    const a = getBuddhabrotParameterCoefficient(iterationFunction)
    if (!a || ![z0Real, z0Imag].every(Number.isFinite)) return fallback()
    const b = compileIterationFunction(iterationFunction)(z0Real, z0Imag, 0, 0, 0, { z: [] })
    if (!b.every((value) => Number.isFinite(value) && Math.abs(value) < 1e20)) return fallback()
    const magnitude = Math.hypot(...a)
    const radius = escapeRadius / magnitude
    const x = -(b[0] * (a[0] / magnitude) + b[1] * (a[1] / magnitude)) / magnitude
    const y = -(b[1] * (a[0] / magnitude) - b[0] * (a[1] / magnitude)) / magnitude
    // 同じ範囲を GPU の float32 のユニフォームとシェーダー定数に渡す。
    if (
      ![x, y, radius, 2 / radius].every((value) => Number.isFinite(Math.fround(value))) ||
      Math.fround(radius) <= 0 ||
      Math.fround(2 / radius) <= 0
    )
      return fallback()
    return disk(x, y, radius)
  } catch {
    return fallback()
  }
}

// 32ビット語を可逆に混ぜる。WebGPU のサンプル生成にも同じ定数を使う。
export function mixBuddhabrotSampleWord(value) {
  value = Math.imul(value ^ (value >>> 16), 0x21f0aaad)
  value = Math.imul(value ^ (value >>> 15), 0x735a2d97)
  return (value ^ (value >>> 15)) >>> 0
}

// 軌道を保存せず、描画ごとに同じワーカーのシードを再現する。
export function getBuddhabrotSampleSeed(seed, stream) {
  return mixBuddhabrotSampleWord((seed >>> 0) + Math.imul(stream + 1, 0x9e3779b9)) || 1
}

// 構造化クローンと設定保存のどちらでも桁を維持する。
export function fixedBuddhabrotView(view) {
  if (!(view.requiredPrecision > 27) || !view.zoom?.toJSON) return undefined
  return { zoom: view.zoom.toJSON(), center: view.center.map(value => value.toJSON()) }
}

export class FixedBuddhabrotSamples {
  constructor(createSeed = () => crypto.getRandomValues(new Uint32Array(1))[0]) {
    this.createSeed = createSeed
    this.views = new Map()
  }
  clear() {
    this.views.clear()
  }
  reseed(kind) {
    const view = this.views.get(kind)
    if (view) view.sampleSeed = this.createSeed()
  }
  apply(params, kind, baseline = params) {
    if (!this.views.has(kind)) {
      this.views.set(kind, {
        sampleSeed: baseline.sampleSeed ?? this.createSeed(),
        fixedSampling: baseline.fixedSampling ?? (baseline.samplingCenter ? undefined : baseline.fixedView),
        samplingCenter: { ...(baseline.samplingCenter || baseline.center) },
        samplingZoom: baseline.samplingZoom || baseline.zoom,
        samplingRadius: baseline.samplingRadius,
        samplingAspect: baseline.samplingAspect ?? baseline.height / baseline.width,
      })
    }
    return { ...params, ...this.views.get(kind) }
  }
}

import { fromNumber, toNumber } from './fxp.mjs'
import { isConvergenceIteration } from './customFunctionParser.mjs'
import { MAX_ORBIT_PERIOD, orbitPeriodRgb } from './palette.js'

const TOLERANCE_SQUARED = 1e-16
const REPEATS = 3

function detectPeriod(real, imag, length) {
  const maxPeriod = Math.min(MAX_ORBIT_PERIOD, Math.floor(length / REPEATS))
  // 末尾の3周を比較し、すべての点が一致する最短の周期を採用する。
  for (let period = 1; period <= maxPeriod; period++) {
    let j = length - 1
    const start = length - (REPEATS - 1) * period
    for (; j >= start; j--) {
      const dr = real[j] - real[j - period]
      const di = imag[j] - imag[j - period]
      if (dr * dr + di * di > TOLERANCE_SQUARED) break
    }
    if (j < start) return period
  }
  return 0
}

function createFloatSampler(task, iterate, sentinel, record) {
  const isCustom = task.fractalType === 'custom' || task.fractalType === 'julia-custom'
  const isJulia = task.fractalType === 'julia' || task.fractalType === 'julia-custom'
  const fixedRe = isJulia ? (task.juliaRe ?? 0) : (task.z0Real ?? 0)
  const fixedIm = isJulia ? (task.juliaIm ?? 0) : (task.z0Imag ?? 0)
  const bailout = isCustom && isConvergenceIteration(task.iterationFunction) ? Infinity : (task.escapeRadius ?? 4) ** 2
  const axis = isCustom ? -1 : 1

  return (re, screenIm) => {
    const im = axis * screenIm
    const cr = isJulia ? fixedRe : re
    const ci = isJulia ? -axis * fixedIm : im
    let zr = isJulia ? re : fixedRe
    let zi = isJulia ? im : -axis * fixedIm
    const history = iterate ? { z: [] } : null
    for (let n = 0; n <= task.maxIter; n++) {
      const rr = zr * zr
      const ii = zi * zi
      const magnitude = rr + ii
      if (!(magnitude <= bailout) || magnitude === Infinity) return -1
      record(n, zr, zi)
      if (n === task.maxIter) break
      if (iterate) {
        const result = iterate(zr, zi, cr, ci, n, history)
        if (result[2]) return 0
        zr = result[0]
        zi = result[1]
        if (Math.abs(zr) >= sentinel || Math.abs(zi) >= sentinel) return -1
      } else {
        zi = 2 * zr * zi + ci
        zr = rr - ii + cr
      }
    }
    return null
  }
}

function createFixedSampler(task, scale, record) {
  const shift = BigInt(scale)
  const initialReal = fromNumber(task.z0Real ?? 0, scale).bigInt
  const initialImag = fromNumber(-(task.z0Imag ?? 0), scale).bigInt
  const radius = fromNumber(task.escapeRadius ?? 4, scale).bigInt
  const bailout = (radius * radius) >> shift

  return (cr, ci) => {
    let zr = initialReal
    let zi = initialImag
    for (let n = 0; n <= task.maxIter; n++) {
      const rr = (zr * zr) >> shift
      const ii = (zi * zi) >> shift
      if (rr + ii > bailout) return -1
      record(n, zr, zi)
      if (n === task.maxIter) break
      zi = ((2n * zr * zi) >> shift) + ci
      zr = rr - ii + cr
    }
    return null
  }
}

function sampleAxis(start, end, offset, size, frameSize, samples, fixed) {
  if (fixed) {
    const span = end.bigInt - start.bigInt
    const denominator = BigInt(2 * samples * frameSize)
    return Array.from({ length: size * samples }, (_, i) => {
      const numerator = 2 * (offset * samples + i) + (samples > 1 ? 1 : 0)
      return start.bigInt + (span * BigInt(numerator)) / denominator
    })
  }
  const origin = start.toNumber()
  const step = (end.toNumber() - origin) / frameSize
  return Array.from({ length: size * samples }, (_, i) =>
    origin + step * (offset + (i + (samples > 1 ? 0.5 : 0)) / samples),
  )
}

export function renderOrbitPeriod(task, ctx, iterate = null, sentinel = Infinity) {
  const { w, h, maxIter, periodRotation } = task
  const fixed = task.fractalType === 'mandelbrot' && task.requiredPrecision > 58
  const scale = task.frameTopLeft[0].scale
  const samples = Math.max(1, task.supersampling || 1)
  const xs = sampleAxis(task.frameTopLeft[0], task.frameBottomRight[0], task.xOffset, w, task.frameWidth, samples, fixed)
  const ys = sampleAxis(task.frameTopLeft[1], task.frameBottomRight[1], task.yOffset, h, task.frameHeight, samples, fixed)
  const length = Math.min(maxIter + 1, REPEATS * MAX_ORBIT_PERIOD)
  const first = maxIter + 1 - length
  const real = new Float64Array(length)
  const imag = new Float64Array(length)
  const trace = fixed
    ? createFixedSampler(task, scale, (n, zr, zi) => {
      if (n < first) return
      real[n - first] = toNumber(zr, scale)
      imag[n - first] = toNumber(zi, scale)
    })
    : createFloatSampler(task, iterate, sentinel, (n, zr, zi) => {
      if (n < first) return
      real[n - first] = zr
      imag[n - first] = zi
    })
  const colors = Array.from({ length: MAX_ORBIT_PERIOD + 2 }, (_, i) => orbitPeriodRgb(i - 1, periodRotation))
  const rgba = new Uint8ClampedArray(w * h * 4)
  const orbitPeriods = task.showPeriodLabels ? new Uint8Array(w * h) : null
  const sampleCount = samples * samples
  for (let y = 0; y < h; y++) {
    if (ctx.shouldStop(task.jobToken)) break
    for (let x = 0; x < w; x++) {
      let red = 0
      let green = 0
      let blue = 0
      let pixelPeriod
      for (let sy = 0; sy < samples; sy++) {
        for (let sx = 0; sx < samples; sx++) {
          const period = trace(xs[x * samples + sx], ys[y * samples + sy]) ?? detectPeriod(real, imag, length)
          if (orbitPeriods && period !== pixelPeriod) pixelPeriod = pixelPeriod === undefined ? period : 0
          const color = colors[period + 1]
          red += color[0]
          green += color[1]
          blue += color[2]
        }
      }
      const offset = (y * w + x) * 4
      if (orbitPeriods && pixelPeriod > 0) orbitPeriods[offset / 4] = pixelPeriod
      rgba[offset] = red / sampleCount
      rgba[offset + 1] = green / sampleCount
      rgba[offset + 2] = blue / sampleCount
      rgba[offset + 3] = 255
    }
  }
  return { type: 'answer', task, rgba, orbitPeriods }
}

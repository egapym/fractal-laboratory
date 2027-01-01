import { coordinateMask } from './sharedCalculations.mjs'
import { fromNumber, toNumber } from './fxp.mjs'
import { isAutonomousIteration, isAutonomousStep, isConvergenceIteration } from './customFunctionParser.mjs'
import { convergingPeriod } from './convergingPeriod.mjs'
import { homePeriod, homeReach, returnsHome } from './homePeriod.mjs'
import { orbitPeriodRgb } from './palette.js'
import { createFoldedOrbitPair, PAIR_TAIL_START } from './orbitPeriodSimd.mjs'

export const TOLERANCE_SQUARED = 1e-16
// 丸めの違いで候補を落とさないよう、候補抽出だけ比較幅を広げる。
export const LONG_CANDIDATE_TOLERANCE_SQUARED = TOLERANCE_SQUARED * 1024
export const REPEATS = 3
// この周期までは、短い末尾だけを保持して判定する。それより長い周期は、残った画素だけ軌道全体から求める。
export const SHORT_ORBIT_PERIOD = 64
export const ORBIT_PERIOD_CPU_PIXEL = 254
let cachedColorKey
let cachedColors

// 一つの標本で保持する点の上限。反復が極端に多い場合も、Worker のメモリーを使い切らない。
const HISTORY_LENGTH = REPEATS * 2 ** 19
// 浮動小数点の軌道で周期点を区別できる倍率（座標のビット数）の上限。
const ABSOLUTE_PERIOD_BITS = 48
// これより拡大した画角では、画面の大半を占める長い周期が反復の上限までに収束しきらないことが多い。
const CONVERGING_PERIOD_BITS = 20

export const shortPeriodLimit = (maxIter) => Math.min(SHORT_ORBIT_PERIOD, Math.floor((maxIter + 1) / REPEATS))

function detectPeriod(real, imag, length, first = 0, shortest = 1) {
  const maxPeriod = Math.floor((length - first) / REPEATS)
  // 末尾の3周を比較し、すべての点が一致する最短の周期を採用する。
  for (let period = shortest; period <= maxPeriod; period++) {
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

// 短い周期へゆっくり近づく軌道では、長い間隔の点が先に一致することがある。
// 短い間隔の差も縮み続けていれば、その間隔を周期とする。
function settledPeriod(real, imag, length, first, period) {
  const gap = (n, lag) => Math.hypot(real[n] - real[n - lag], imag[n] - imag[n - lag])
  const end = length - 1
  let back = end - period
  while (back - 2 * period >= first && end - back < (length - first) / 2 && gap(back - period, period) < 1e-4) back -= period
  const before = gap(back, period)
  if (before < 1e-12 || gap(end, period) > 0.5 * before) return period
  for (let lag = 1; lag < period; lag++) {
    const start = gap(back, lag)
    // 周期が正しければ、短い間隔の差は before の数倍しか変わらない。
    if (start >= 4 * before && gap(end, lag) < 0.5 * start) return lag
  }
  return period
}

function detectAnyPeriod(real, imag, length, first = 0) {
  const period = detectPeriod(real, imag, length, first)
  return period > SHORT_ORBIT_PERIOD ? settledPeriod(real, imag, length, first, period) : period
}

// 参照軌道の末尾から、画面の大半を占める周期を見積もる。画素ごとの判定には使わない。
export function referencePeriod(orbit, longest) {
  const points = orbit.slice(-REPEATS * longest)
  return detectAnyPeriod(points.map(([x]) => x), points.map(([, y]) => y), points.length)
}

// 深い倍率では、周期点どうしの距離が比較の閾値より小さい。始点へ戻った点を相対的に比べる範囲を返す。
// 始点が画素ごとに変わる Julia 集合と、z のほかに反復番号や履歴にも依存する式では、戻る位置に意味がない。
export function homeRange(task) {
  if (!(task.requiredPrecision > ABSOLUTE_PERIOD_BITS)) return 0
  const custom = task.fractalType === 'custom' || task.fractalType === 'julia-custom'
  if (coordinateMask(task.fractalType === 'julia' || task.fractalType === 'julia-custom', task) ||
      (custom && task.iterationFunction && !isAutonomousIteration(task.iterationFunction))) return 0
  return homeReach(task.requiredPrecision)
}

// 許容差まで縮む前の軌道からも周期を求める画角かどうか。同じ写像を繰り返す式だけに使える。
// 収束式も、初回の式を通した後は同じ写像を繰り返す。
// 浅い倍率の収束式には、残りの反復での縮みを微分から見積もる判定がないので、倍率の下限を設けない。
export function findsConverging({ requiredPrecision, fractalType, iterationFunction }) {
  // 標準の Mandelbrot と Julia では、直前に使ったカスタム式が残っていても見ない。
  const formula = fractalType === 'mandelbrot' || fractalType === 'julia' ? null : iterationFunction
  return requiredPrecision > (isConvergenceIteration(formula) ? 0 : CONVERGING_PERIOD_BITS) && requiredPrecision <= ABSOLUTE_PERIOD_BITS &&
    (!formula || isAutonomousStep(formula))
}

// 比較の閾値から十分離れている場合に限り、座標差を含んでも同じ周期になる。
// 始点へ戻る軌道は、近くにあっても付随する円ごとに周期が違うので共有できない。
export function periodSharingRadius(orbit, task) {
  const range = homeRange(task)
  if (range && returnsHome(orbit, 2 ** (range + 1))) return 0
  const length = REPEATS * Math.floor(Math.min(orbit.length, HISTORY_LENGTH) / REPEATS)
  if (length < REPEATS) return 0
  const first = orbit.length - length
  const tolerance = Math.sqrt(TOLERANCE_SQUARED)
  let largestCoordinate = 1
  for (let n = first; n < orbit.length; n++)
    largestCoordinate = Math.max(largestCoordinate, Math.abs(orbit[n][0]), Math.abs(orbit[n][1]))
  if (!Number.isFinite(largestCoordinate)) return 0
  const roundoff = 32 * Number.EPSILON * largestCoordinate
  let rejectionMargin = Infinity, budget = 2 ** 25
  for (let period = 1; period <= Math.floor(length / REPEATS); period++) {
    // 不成立の余裕が既知の最小値を下回らない場合、この候補を最後まで比較しても証明は強くならない。
    const rejectedAt = (tolerance + rejectionMargin) ** 2
    let largestDistance = 0
    const start = orbit.length - (REPEATS - 1) * period
    for (let n = orbit.length - 1; n >= start; n--) {
      const dr = orbit[n][0] - orbit[n - period][0]
      const di = orbit[n][1] - orbit[n - period][1]
      largestDistance = Math.max(largestDistance, dr * dr + di * di)
      // 共有できるかどうかを調べる時間が、画素ごとの判定を上回らないようにする。
      if (!--budget) return 0
      if (largestDistance > TOLERANCE_SQUARED && largestDistance >= rejectedAt &&
          Math.sqrt(largestDistance) - tolerance >= rejectionMargin) break
    }
    const distance = Math.sqrt(largestDistance)
    if (largestDistance <= TOLERANCE_SQUARED) {
      // 各点の実部・虚部が r ずつ動くと点対の距離は最大 2√2*r だけ変わる。
      // 成立した周期と、それより短い周期が不成立だった証拠の両方を守る。
      return Math.max(0, Math.min(rejectionMargin, tolerance - distance) * 0.2 - roundoff)
    }
    rejectionMargin = Math.min(rejectionMargin, distance - tolerance)
  }
  // 全候補が不成立のときも、それぞれに十分な不成立の余裕があれば周期 0 を共有できる。
  return Number.isFinite(rejectionMargin) ? Math.max(0, rejectionMargin * 0.2 - roundoff) : 0
}

function createQuadraticSampler(task, first, real, imag, customAxis) {
  const isJulia = task.fractalType === 'julia' || task.fractalType === 'julia-custom'
  const axis = customAxis ? -1 : 1
  const mask = coordinateMask(isJulia, task)
  const fixedRe = isJulia ? task.juliaRe ?? 0 : task.z0Real ?? 0
  const fixedIm = -axis * (isJulia ? task.juliaIm ?? 0 : task.z0Imag ?? 0)
  const bailout = Math.min((task.escapeRadius ?? 4) ** 2, Number.MAX_VALUE)
  const last = real.length - 1

  return (re, screenIm) => {
    const im = axis * screenIm
    const cr = mask & 1 ? fixedRe : re
    const ci = mask & 2 ? fixedIm : im
    let zr = mask & 4 ? re : fixedRe
    let zi = mask & 8 ? im : fixedIm

    // 周期判定に使う末尾だけを書き出し、それ以前の反復では記録位置の分岐を省く。
    for (let n = 0; n < first; n++) {
      const rr = zr * zr
      const ii = zi * zi
      if (!(rr + ii <= bailout)) return -1
      zi = 2 * zr * zi + ci
      zr = rr - ii + cr
    }
    for (let i = 0; i < last; i++) {
      const rr = zr * zr
      const ii = zi * zi
      if (!(rr + ii <= bailout)) return -1
      real[i] = zr
      imag[i] = zi
      zi = 2 * zr * zi + ci
      zr = rr - ii + cr
    }
    if (!(zr * zr + zi * zi <= bailout)) return -1
    real[last] = zr
    imag[last] = zi
    return null
  }
}

let foldedOrbitPair
const getFoldedOrbitPair = () => {
  if (foldedOrbitPair === undefined) foldedOrbitPair = createFoldedOrbitPair(REPEATS * SHORT_ORBIT_PERIOD)
  return foldedOrbitPair
}

// 2つの標本を同じ配列に持つSIMD末尾の比較。倍精度の差・二乗・加算の順序は変更しない。
function detectPackedPeriod(tail, length, lane) {
  const end = PAIR_TAIL_START + length * 4 + lane
  const maxPeriod = Math.floor(length / REPEATS)
  for (let period = 1; period <= maxPeriod; period++) {
    let i = end - 4
    const offset = period * 4
    const start = end - (REPEATS - 1) * offset
    for (; i >= start; i -= 4) {
      const dr = tail[i] - tail[i - offset]
      const di = tail[i + 2] - tail[i + 2 - offset]
      if (dr * dr + di * di > TOLERANCE_SQUARED) break
    }
    if (i < start) return period
  }
  return 0
}

function createBurningShipSampler(task, first, real, imag, imagFactor) {
  const isJulia = task.fractalType === 'julia-custom'
  const mask = coordinateMask(isJulia, task)
  const fixedRe = isJulia ? task.juliaRe ?? 0 : task.z0Real ?? 0
  const fixedIm = isJulia ? task.juliaIm ?? 0 : task.z0Imag ?? 0
  const bailout = (task.escapeRadius ?? 4) ** 2
  const last = real.length - 1

  // SIMD の採否は反復の長さで決める。
  const pairKernel = task.w * (task.supersampling || 1) >= 2 && task.maxIter >= 447 && task.maxIter < 0x7fffffff
    ? getFoldedOrbitPair() : null

  function finish(cr, ci, zr, zi, n) {
    for (; n < first; n++) {
      const rr = zr * zr
      const ii = zi * zi
      if (!(rr + ii <= bailout)) return -1
      zi = imagFactor * Math.abs(zr) * Math.abs(zi) + ci
      zr = rr - ii + cr
    }
    for (let i = n - first; i < last; i++) {
      const rr = zr * zr
      const ii = zi * zi
      if (!(rr + ii <= bailout)) return -1
      real[i] = zr
      imag[i] = zi
      zi = imagFactor * Math.abs(zr) * Math.abs(zi) + ci
      zr = rr - ii + cr
    }
    if (!(zr * zr + zi * zi <= bailout)) return -1
    real[last] = zr
    imag[last] = zi
    return null
  }
  const single = (re, screenIm) => {
    const im = -screenIm
    return finish(mask & 1 ? fixedRe : re, mask & 2 ? fixedIm : im,
      mask & 4 ? re : fixedRe, mask & 8 ? im : fixedIm, 0)
  }
  if (pairKernel) {
    const { scratch, advance } = pairKernel
    const result = new Int16Array(2)
    single.pair = (x, nextX, screenIm) => {
      const im = -screenIm
      const a = mask & 1 ? fixedRe : x, b = mask & 1 ? fixedRe : nextX
      const c = mask & 2 ? fixedIm : im
      scratch[0] = mask & 4 ? x : fixedRe
      scratch[1] = mask & 4 ? nextX : fixedRe
      scratch[2] = scratch[3] = mask & 8 ? im : fixedIm
      scratch[4] = a
      scratch[5] = b
      scratch[6] = scratch[7] = c
      scratch[8] = scratch[9] = bailout
      scratch[10] = scratch[11] = imagFactor < 0 ? -1 : 1
      const n = advance(first, task.maxIter)
      if (n > task.maxIter) {
        result[0] = detectPackedPeriod(scratch, real.length, 0)
        result[1] = detectPackedPeriod(scratch, real.length, 1)
      } else {
        for (let lane = 0; lane < 2; lane++) {
          for (let k = 0; k < n - first; k++) {
            real[k] = scratch[PAIR_TAIL_START + k * 4 + lane]
            imag[k] = scratch[PAIR_TAIL_START + k * 4 + lane + 2]
          }
          result[lane] = finish(lane ? b : a, c, scratch[lane], scratch[lane + 2], n) ?? detectPeriod(real, imag, real.length)
        }
      }
      return result
    }
  }
  return single
}

function createFloatSampler(task, iterate, sentinel, first, real, imag) {
  const isCustom = task.fractalType === 'custom' || task.fractalType === 'julia-custom'
  const isJulia = task.fractalType === 'julia' || task.fractalType === 'julia-custom'
  const mask = coordinateMask(isJulia, task)
  const fixedRe = isJulia ? (task.juliaRe ?? 0) : (task.z0Real ?? 0)
  const fixedIm = isJulia ? (task.juliaIm ?? 0) : (task.z0Imag ?? 0)
  const bailout = isCustom && isConvergenceIteration(task.iterationFunction) ? Infinity : (task.escapeRadius ?? 4) ** 2
  const axis = isCustom ? -1 : 1
  // 脱出判定が上限値より先に効く場合は、コンパイル済みの2次式と同じ演算を直接行う。
  const variant = bailout < sentinel ** 2 ? iterate?.orbitVariant : null
  if (!iterate || variant === 'mandelbrot') return createQuadraticSampler(task, first, real, imag, isCustom)
  const burningShipFactor = variant === 'burning_ship_conjugate' ? -2 : variant === 'burning_ship' ? 2 : 0
  if (burningShipFactor) return createBurningShipSampler(task, first, real, imag, burningShipFactor)
  const tricorn = variant === 'tricorn'
  const sine = variant === 'sin'
  const cosine = variant === 'cos'
  const tangent = variant === 'tan_squared'
  const exponential = variant === 'exp_square_imag'
  const evaluate = tricorn || sine || cosine || tangent || exponential ? null : iterate.orbitPeriodEvaluator?.() ?? iterate
  // 非周期の境界軌道が多い式は、比較の負荷を加えずに反復する。
  const skipRepeated = !tricorn && iterate.autonomous === true && task.maxIter >= 64
  const checkStride = task.periodGpuRgba ? 1 : 8

  return (re, screenIm) => {
    const im = axis * screenIm
    const cr = mask & 1 ? fixedRe : re
    const ci = mask & 2 ? -axis * fixedIm : im
    let zr = mask & 4 ? re : fixedRe
    let zi = mask & 8 ? im : -axis * fixedIm
    const history = evaluate && !evaluate.autonomous ? { z: [] } : null
    let checkpointRe = zr
    let checkpointIm = zi
    let checkpointAt = 0
    let checkpointSpan = checkStride
    let lastRe = NaN
    let lastIm = NaN
    let sinRe, cosRe, sinhIm, coshIm
    for (let n = 0; n <= task.maxIter; n++) {
      const rr = zr * zr
      const ii = zi * zi
      const magnitude = rr + ii
      if (!(magnitude <= bailout) || magnitude === Infinity) return -1
      if (skipRepeated && (n & (checkStride - 1)) === 0) {
        if (n >= first && checkpointAt < first) {
          checkpointRe = zr
          checkpointIm = zi
          checkpointAt = n
          checkpointSpan = checkStride
        } else if (n > checkpointAt) {
          const cycle = n - checkpointAt
          // -0 の符号も含めて完全一致したときだけ、同じ軌道を繰り返すと判定する。
          if (Object.is(zr, checkpointRe) && Object.is(zi, checkpointIm)) {
            if (n >= first) {
              for (let i = n - first; i < real.length; i++) {
                real[i] = real[i - cycle]
                imag[i] = imag[i - cycle]
              }
              break
            }
            n += Math.floor((first - n) / cycle) * cycle
          } else if (cycle === checkpointSpan) {
            checkpointRe = zr
            checkpointIm = zi
            checkpointAt = n
            checkpointSpan *= 2
          }
        }
      }
      if (n >= first) {
        real[n - first] = zr
        imag[n - first] = zi
      }
      if (n === task.maxIter) break
      if (tricorn) {
        const cross = zr * -zi
        zi = cross + cross + ci
        zr = rr - ii + cr
      } else if (sine || cosine || tangent) {
        // 片方の成分が先に収束しても、その成分の三角・双曲線関数の値を再利用できる。
        if (zr !== lastRe || (zr === 0 && !Object.is(zr, lastRe))) {
          lastRe = zr
          sinRe = Math.sin(zr)
          cosRe = Math.cos(zr)
        }
        if (zi !== lastIm || (zi === 0 && !Object.is(zi, lastIm))) {
          lastIm = zi
          sinhIm = Math.sinh(zi)
          coshIm = Math.cosh(zi)
        }
        if (sine) {
          zr = sinRe * coshIm + cr
          zi = cosRe * sinhIm + ci
        } else if (cosine) {
          zr = cosRe * coshIm + cr
          zi = -sinRe * sinhIm + ci
        } else {
          // sin と cos の値を共有し、式評価器と同じ順に除算してから二乗する。
          const a = sinRe * coshIm, b = cosRe * sinhIm
          const x = cosRe * coshIm, y = -sinRe * sinhIm
          const denom = Math.max(x * x + y * y, 1e-12)
          const u = (a * x + b * y) / denom, v = (b * x - a * y) / denom
          zr = u * u - v * v + cr
          zi = u * v + v * u + ci
        }
      } else if (exponential) {
        const phase = (zr * zi + zi * zr) * zi
        const scale = Math.exp((rr - ii) * zi)
        zr = scale * Math.cos(phase) + cr
        zi = scale * Math.sin(phase) + ci
      } else if (evaluate) {
        const result = evaluate(zr, zi, cr, ci, n, history)
        if (result[2]) return 0
        zr = result[0]
        zi = result[1]
        if (Math.abs(zr) >= sentinel || Math.abs(zi) >= sentinel) return -1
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

export function sampleAxis(start, end, offset, size, frameSize, samples, fixed) {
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

// 共役を保つ式に限り、固定する虚部が 0 または両方とも画素座標の場合に行を共用する。
export function canMirrorPeriodRows(task, variant) {
  if (variant !== 'sin' && variant !== 'cos' && variant !== 'tan_squared' && variant !== 'tricorn') return false
  const isJulia = task.fractalType === 'julia-custom'
  const mask = coordinateMask(isJulia, task)
  const fixedImag = (isJulia ? task.juliaIm : task.z0Imag) ?? 0
  return fixedImag === 0 || (!(mask & 2) && !!(mask & 8))
}

// GPU 転送前の倍精度で全サブピクセルが対称な場合だけ、CPU 補正後の色と周期も一致する。
export function oppositePeriodRow(ys, y, opposite, samples) {
  for (let i = 0; i < samples; i++) {
    if (ys[y * samples + i] !== -ys[(opposite + 1) * samples - i - 1]) return false
  }
  return true
}

// どの画素も同じ周期になる画面。
export function uniformPeriod({ w, h, periodRotation, periodStyle, showPeriodLabels }, period) {
  const rgba = new Uint8ClampedArray(w * h * 4), [r, g, b] = orbitPeriodRgb(period, periodRotation, periodStyle)
  new Uint32Array(rgba.buffer).fill(((255 << 24) | (b << 16) | (g << 8) | r) >>> 0)
  return { rgba, orbitPeriods: showPeriodLabels ? new Uint32Array(w * h).fill(period) : null }
}

export function renderOrbitPeriod(task, ctx, iterate = null, sentinel = Infinity, deep = null) {
  const { w, h, maxIter, periodRotation } = task
  const fixed = task.fractalType === 'mandelbrot' && task.requiredPrecision > 58 && !coordinateMask(false, task)
  const scale = task.frameTopLeft[0].scale
  const samples = Math.max(1, task.supersampling || 1)
  // 高精度経路はサブピクセル番号から直接座標を復元し、周期判定に必要な末尾だけを保持する。
  const positions = size => Array.from({ length: size * samples }, (_, i) => (i + (samples > 1 ? 0.5 : 0)) / samples)
  const xs = deep ? positions(w) : sampleAxis(task.frameTopLeft[0], task.frameBottomRight[0], task.xOffset, w, task.frameWidth, samples, fixed)
  const ys = deep ? positions(h) : sampleAxis(task.frameTopLeft[1], task.frameBottomRight[1], task.yOffset, h, task.frameHeight, samples, fixed)
  const history = Math.min(maxIter + 1, HISTORY_LENGTH)
  const length = deep || fixed ? history : Math.max(1, REPEATS * shortPeriodLimit(maxIter))
  const first = maxIter + 1 - length
  const real = new Float64Array(length)
  const imag = new Float64Array(length)
  const range = 2 ** (homeRange(task) || -Infinity)
  const start = [task.z0Real ?? 0, (fixed ? -1 : 1) * (task.z0Imag ?? 0)]
  const deepPeriod = (from = 0) => (range
    ? homePeriod(real, imag, length, first ? from : Math.max(1, from), start, range) : null) ??
    detectAnyPeriod(real, imag, length, from)
  const record = (n, zr, zi) => {
    if (n < first) return
    real[n - first] = zr
    imag[n - first] = zi
  }
  const trace = deep ? (x, y) => {
    const result = deep.direct(x, y, null, record)
    if (result[4]) return 0
    if (result[0] !== 2) return -1
    // GPU から読み戻した軌道は、末尾だけのことがある。
    return deepPeriod(Math.max(0, (deep.availableFrom ?? 0) - first))
  } : fixed
    ? createFixedSampler(task, scale, (n, zr, zi) => {
      if (n < first) return
      real[n - first] = toNumber(zr, scale)
      imag[n - first] = toNumber(zi, scale)
    })
    : createFloatSampler(task, iterate, sentinel, first, real, imag)
  // 収束の途中の軌道は、末尾だけでは決まらない。はじめから軌道全体を記録する。
  const converging = !deep && !fixed && findsConverging(task)
  if (converging) trace.pair = null
  // 短い末尾で決まらなかった標本だけを、軌道全体を記録しながら求め直す。
  let longTrace
  const longPeriod = (x, y) => {
    if (!converging && history < REPEATS * (SHORT_ORBIT_PERIOD + 1)) return 0
    if (!longTrace) {
      const points = [new Float64Array(history), new Float64Array(history)]
      const sample = createFloatSampler(task, iterate, sentinel, maxIter + 1 - history, ...points)
      longTrace = (re, im) => sample(re, im) ??
        ((converging && convergingPeriod(...points, history)) || detectAnyPeriod(...points, history))
    }
    return longTrace(x, y)
  }
  const periodOf = (x, y) => {
    if (converging) return longPeriod(x, y)
    const known = trace(x, y)
    if (known !== null) return known
    if (fixed) return deepPeriod()
    return detectPeriod(real, imag, length) || longPeriod(x, y)
  }
  // 同じワーカーが処理するタイル間では回転済みのパレットを共用する。
  const colorKey = JSON.stringify([periodRotation, task.periodStyle])
  if (!cachedColors || cachedColorKey !== colorKey) {
    cachedColors = new Map()
    cachedColorKey = colorKey
  }
  const colors = cachedColors
  const colorOf = (period) => {
    let color = colors.get(period)
    if (!color) colors.set(period, (color = orbitPeriodRgb(period, periodRotation, task.periodStyle)))
    return color
  }
  const rgba = task.periodGpuRgba ?? new Uint8ClampedArray(w * h * 4)
  const orbitPeriods = task.showPeriodLabels ? task.periodGpuLabels ?? new Uint32Array(w * h) : null
  const sampleCount = samples * samples
  // GPU 補正中は行のコピーを GPU 側のタイル結合に任せ、未計算の行を読まない。
  const mirror = !deep && !fixed && !task.periodGpuRgba && canMirrorPeriodRows(task, iterate?.orbitVariant)
  for (let y = 0; y < h; y++) {
    if (ctx.shouldStop(task.jobToken)) break
    const opposite = h - y - (samples > 1 ? 1 : 0)
    if (mirror && opposite < y && oppositePeriodRow(ys, y, opposite, samples)) {
      rgba.copyWithin(y * w * 4, opposite * w * 4, (opposite + 1) * w * 4)
      orbitPeriods?.copyWithin(y * w, opposite * w, (opposite + 1) * w)
      continue
    }
    for (let x = 0; x < w; x++) {
      const offset = (y * w + x) * 4
      if (task.periodGpuRgba && rgba[offset + 3] !== ORBIT_PERIOD_CPU_PIXEL) continue
      if (samples === 1 && trace.pair && x + 1 < w && (!task.periodGpuRgba || rgba[offset + 7] === ORBIT_PERIOD_CPU_PIXEL)) {
        const pair = trace.pair(xs[x], xs[x + 1], ys[y])
        for (let i = 0; i < 2; i++) {
          const period = pair[i] || longPeriod(xs[x + i], ys[y])
          const color = colorOf(period)
          const j = offset + i * 4
          rgba[j] = color[0]
          rgba[j + 1] = color[1]
          rgba[j + 2] = color[2]
          rgba[j + 3] = 255
          if (orbitPeriods && period > 0) orbitPeriods[offset / 4 + i] = period
        }
        x++
        continue
      }
      let red = 0
      let green = 0
      let blue = 0
      let pixelPeriod
      for (let sy = 0; sy < samples; sy++) {
        if (samples > 1 && samples % 2 === 0 && trace.pair) {
          for (let sx = 0; sx < samples; sx += 2) {
            const pair = trace.pair(xs[x * samples + sx], xs[x * samples + sx + 1], ys[y * samples + sy])
            for (let i = 0; i < 2; i++) {
              const period = pair[i] || longPeriod(xs[x * samples + sx + i], ys[y * samples + sy])
              if (orbitPeriods && period !== pixelPeriod) pixelPeriod = pixelPeriod === undefined ? period : 0
              const color = colorOf(period)
              red += color[0]
              green += color[1]
              blue += color[2]
            }
          }
          continue
        }
        for (let sx = 0; sx < samples; sx++) {
          const period = periodOf(xs[x * samples + sx], ys[y * samples + sy])
          if (orbitPeriods && period !== pixelPeriod) pixelPeriod = pixelPeriod === undefined ? period : 0
          const color = colorOf(period)
          red += color[0]
          green += color[1]
          blue += color[2]
        }
      }
      if (orbitPeriods && pixelPeriod > 0) orbitPeriods[offset / 4] = pixelPeriod
      rgba[offset] = red / sampleCount
      rgba[offset + 1] = green / sampleCount
      rgba[offset + 2] = blue / sampleCount
      rgba[offset + 3] = 255
    }
  }
  return { type: 'answer', task, rgba, orbitPeriods }
}

import { prepareBuddhabrotReferenceGpu } from './buddhabrotDeepReferenceGpu.mjs'
import { getBuddhabrotAnalyticModel, getBuddhabrotCenteredAnalyticModel, getBuddhabrotPolynomialModel, getBuddhabrotShiftedAnalyticModel } from './buddhabrotDeepAnalyticGpu.mjs'
import { prepareBuddhabrotLimbGpu, refineBuddhabrotLimbGpu } from './buddhabrotDeepLimbGpu.mjs'
import { getBuddhabrotDrivenModel, getBuddhabrotLinearModel, prepareBuddhabrotDeepLinearGpu } from './buddhabrotDeepLinearGpu.mjs'
import { prepareBuddhabrotDeepQuadraticGpu } from './buddhabrotDeepQuadraticGpu.mjs'
import { CustomDeepZoom, MAX_DELTA_BITS } from './customDeepZoom.mjs'
import { fixedFormula } from './customFixedFormula.mjs'
import { fixedEscapeCheck } from './customFixedMath.mjs'
import { getParsedIteration, getQuadraticOrbitVariant, isAutonomousIteration } from './customFunctionParser.mjs'
import { createOrbitBatch } from './customOrbitGpu.mjs'
import { orbitStaysLinear, perturbationProgram } from './customPerturbation.mjs'
import { FxP, fromJSON, toNumber } from './fxp.mjs'
import { coordinateMask } from './sharedCalculations.mjs'

// 区間全体で同じ画素・画面外に入る場合だけ確定する。未確定は -2。
function boundedPixel(value, error, size) {
  const low = value - error, high = value + error
  if (high < 0 || low >= size) return -1
  const pixel = Math.floor(low)
  return low >= 0 && high < size && pixel === Math.floor(high) ? pixel : -2
}

// 取得領域と投影領域は独立している。固定小数点を基準に、誤差内で変わらない画素だけを倍精度で確定する。
export function createDeepTrajectory(opts, projection) {
  // closedCycle は、どの軌道も閉じる式の番号 [始まり, 終わり]。その先は写像を続けず、一周期の点を繰り返す。
  const { width, height, maxIter, fixedView, fixedSampling, juliaFixed, closedCycle } = opts
  const precision =
    Math.max(128, fixedView?.zoom.scale ?? 0, fixedSampling?.zoom.scale ?? 0, juliaFixed?.[0].scale ?? 0) + 64
  const formula = opts.iterationFunction || 'z^2+c'
  const { evaluate, math, convergence } = fixedFormula(formula, precision)
  const autonomous = isAutonomousIteration(formula)
  // c と定数だけの式は初回以降の全訪問が同じ位置。Julia の初期点は別に残す。
  const stationary = autonomous && !/\b(?:z|zReal|zImag|iterIndex)\b/.test(getParsedIteration(formula).step)
  const { literal, unit, mul } = math
  const fixed = (value) => fromJSON(value).withScale(precision).bigInt
  const center = (view, fallback) => (view ? view.center.map(fixed) : [fallback.x, fallback.y].map(literal))
  const display = center(fixedView, opts.center)
  const zoom = fixedView ? fixed(fixedView.zoom) : literal(opts.zoom)
  const sampling = fixedSampling ?? (opts.samplingCenter ? null : fixedView)
  const source = center(sampling, opts.samplingCenter ?? opts.center)
  const sampleZoom = sampling ? fixed(sampling.zoom) : literal(opts.samplingZoom ?? opts.zoom)
  const half = (2n * unit * unit) / sampleZoom
  const vertical =
    opts.samplingAspect === undefined
      ? (half * BigInt(height)) / BigInt(width)
      : mul(half, literal(opts.samplingAspect))
  const isJulia = opts.fractalType === 'julia' || opts.fractalType === 'julia-custom'
  const mask = coordinateMask(isJulia, opts)
  const fixedC = juliaFixed
    ? [fixed(juliaFixed[0]), -fixed(juliaFixed[1])]
    : [opts.juliaRe ?? 0, opts.juliaIm ?? 0].map(literal)
  const initial = [opts.z0Real ?? 0, opts.z0Imag ?? 0].map(literal)
  const radius = convergence ? null : math.abs(literal(opts.escapeRadius ?? 4))
  const escapes = fixedEscapeCheck(radius)
  const limit = literal(1e20), min = -limit
  const outside = ([x, y]) => x <= min || x >= limit || y <= min || y >= limit || escapes(x, y)
  const [xx, xy, yx, yy, tx, ty] = [
    projection.xx,
    projection.xy,
    projection.yx,
    projection.yy,
    projection.tx,
    projection.ty,
  ].map(literal)
  const span = 4n * unit * unit
  const scale = zoom * BigInt(width)
  const shiftX = (span * BigInt(width)) / 2n
  const shiftY = (span * BigInt(height)) / 2n
  const right = span * BigInt(width)
  const bottom = span * BigInt(height)
  // 正確に画面内へ入る整数範囲を先に求める。範囲外の点の座標積・除算を省く。
  const shift = BigInt(2 * precision + 2)
  const validProjection = scale > 0n && height > 0
  const realLow = validProjection ? display[0] - shiftX / scale : 0n
  const realHigh = validProjection ? display[0] + (shiftX - 1n) / scale : 0n
  const imagLow = validProjection ? -display[1] - (shiftY - 1n) / scale : 0n
  const imagHigh = validProjection ? -display[1] + shiftY / scale : 0n
  function project(points, n, x, y, reference = false) {
    if (!projection.identity) [x, y] = [mul(xx, x) + mul(xy, y) + tx, mul(yx, x) + mul(yy, y) + ty]
    if (reference || !validProjection) {
      const u = shiftX + (x - display[0]) * scale
      const v = shiftY - (y + display[1]) * scale
      points[n * 2] = reference ? toNumber(u, 2 * precision + 2) : u < 0n || u >= right ? -1 : Number(u / span)
      points[n * 2 + 1] = reference ? toNumber(v, 2 * precision + 2) : v < 0n || v >= bottom ? -1 : Number(v / span)
      return
    }
    // 範囲内の座標は非負なので、2 の冪での切り捨て除算と右シフトが一致する。
    points[n * 2] = x < realLow || x > realHigh ? -1 : Number((shiftX + (x - display[0]) * scale) >> shift)
    points[n * 2 + 1] = y < imagLow || y > imagHigh ? -1 : Number((shiftY - (y + display[1]) * scale) >> shift)
  }

  const trajectory = []
  function renderTrajectory(points, count) {
    for (let i = 0; i < count; i++) project(points, i, trajectory[2 * i], trajectory[2 * i + 1])
    return count
  }

  function repeatPoint(points, count, end) {
    const x = points[2 * count - 2], y = points[2 * count - 1]
    for (; count < end; count++) {
      points[2 * count] = x
      points[2 * count + 1] = y
    }
    return count
  }

  const sampleX = (random, dx) => source[0] + (opts.samplingRadius ? literal(dx) : mul(half, literal(2 * random - 1)))
  const sampleY = (random, dy) => -source[1] + (opts.samplingRadius ? literal(dy) : mul(vertical, literal(1 - 2 * random)))
  function direct(points, x, y) {
    const frame = {
      c: [mask & 1 ? fixedC[0] : x, mask & 2 ? fixedC[1] : y],
      z: [mask & 4 ? x : initial[0], mask & 8 ? y : initial[1]],
      n: 0,
      history: [],
    }
    if (outside(frame.z)) return 0
    const first = frame.z
    let count = 0
    if (isJulia) {
      trajectory[0] = frame.z[0]
      trajectory[1] = frame.z[1]
      count = 1
    }
    for (; frame.n < maxIter; frame.n++) {
      const z = evaluate(frame)
      if (!z || outside(z)) return opts.mode === 'antibuddha' ? 0 : renderTrajectory(points, count)
      trajectory[2 * count] = z[0]
      trajectory[2 * count + 1] = z[1]
      count++
      if (closedCycle && frame.n + 1 === closedCycle[1]) {
        if (opts.mode !== 'antibuddha') return 0
        // 最後の点には丸めが残るので、周期の始まりの点に戻す。
        const period = closedCycle[1] - closedCycle[0], from = count - 1 - period
        if (from >= 0) for (let k = 0; k < 2; k++) trajectory[2 * count - 2 + k] = trajectory[2 * from + k]
        else [trajectory[2 * count - 2], trajectory[2 * count - 1]] = first
        renderTrajectory(points, count)
        for (const end = count + maxIter - closedCycle[1]; count < end; count++)
          for (let k = 0; k < 2; k++) points[2 * count + k] = points[2 * (count - period) + k]
        return count
      }
      if (stationary || (autonomous && z[0] === frame.z[0] && z[1] === frame.z[1])) {
        // 固定点の残りの訪問も同じ回数・順序でヒストグラムへ渡す。
        if (opts.mode !== 'antibuddha') return 0
        renderTrajectory(points, count)
        return repeatPoint(points, count, count + maxIter - frame.n - 1)
      }
      frame.z = z
    }
    return opts.mode === 'antibuddha' ? renderTrajectory(points, count) : 0
  }

  // 既知の二次式は同じ固定小数点の乗算・切り捨てを使い、脱出判定に平方を共用する。
  // Tricorn は先に共役してから積を丸める。通常式・実虚折り返しでは倍化してから積を丸める。
  const bits = BigInt(precision)
  const kind = getQuadraticOrbitVariant(formula)
  const cross =
    kind === 'mandelbrot' ? (x, y) => (2n * x * y) >> bits :
    kind === 'tricorn' ? (x, y) => ((x * -y) >> bits) * 2n :
    kind === 'burning_ship' ? (x, y) => (2n * math.abs(x) * math.abs(y)) >> bits :
    kind === 'burning_ship_conjugate' ? (x, y) => -((2n * math.abs(x) * math.abs(y)) >> bits) : null
  const quadratic = cross && radius !== null && radius <= 64n * unit && Number.isSafeInteger(maxIter) && maxIter >= 0
  const squareRadius = quadratic ? radius * radius : 0n
  const anti = opts.mode === 'antibuddha'
  const pixelScale = toNumber(scale, precision + 2)
  const displayR = toNumber(display[0], precision)
  const displayI = toNumber(display[1], precision)
  const attemptBound = !opts.directOnly && quadratic && projection.identity && validProjection && precision <= 480 &&
    pixelScale > 0 && pixelScale <= 2 ** 38 && width <= 2 ** 20 && height <= 2 ** 20 &&
    Math.abs(displayR) < 8 && Math.abs(displayI) < 8
  const unit8 = unit * 8n
  const bailout = quadratic ? toNumber(squareRadius, precision * 2) : 0
  // IEEE 754 の基本演算、固定座標の変換、固定小数点の積の切り捨てを覆う余裕。
  // 許可範囲では座標は ±8 以内、反復中は脱出半径64以内、固定側の量子は最大 2^-192。
  const rounding = 16 * Number.EPSILON
  function bounded(points, cr, ci, zr, zi) {
    if (!attemptBound || cr <= -unit8 || cr >= unit8 || ci <= -unit8 || ci >= unit8 ||
      zr <= -unit8 || zr >= unit8 || zi <= -unit8 || zi >= unit8) return -1
    let x = toNumber(zr, precision), y = toNumber(zi, precision)
    const a = toNumber(cr, precision), b = toNumber(ci, precision)
    const cSize = 1 + Math.abs(a) + Math.abs(b)
    const cError = rounding * cSize
    let error = rounding * (1 + Math.abs(x) + Math.abs(y)), count = 0
    let uncertainProjection = false
    for (let n = 0; n <= maxIter; n++) {
      if (!(error < 0.05)) return -1
      const xx = x * x, yy = y * y
      const q = xx + yy
      // sqrt 自体の精度には依存せず、平方を比較してノルムの上界であることを検証する。
      const magnitude = q < 1e-24 ? 1e-11 : Math.sqrt(q) * (1 + rounding)
      if (!(magnitude * magnitude >= q * (1 + 4 * Number.EPSILON))) return -1
      // (z+δ)²-z²=2zδ+δ²。共役・絶対値の折り返しは誤差を増幅しない。
      const drift = (2 * magnitude + error) * error * (1 + rounding)
      const qError = drift + rounding * (1 + q + bailout)
      const diff = q - bailout
      if (Math.abs(diff) <= qError) return -1
      if (diff > 0) return anti ? 0 : uncertainProjection ? -1 : count
      if (n || isJulia) {
        if (!uncertainProjection) {
          const u = width / 2 + (x - displayR) * pixelScale
          const v = height / 2 - (y + displayI) * pixelScale
          // 桁落ちする中心座標との差も、座標の絶対誤差を先に囲ってから画素へ変換する。
          const guard = (error + rounding * (4 + magnitude + Math.abs(displayR) + Math.abs(displayI))) *
            pixelScale * (1 + rounding) + rounding * (width + height + 1)
          const xPixel = boundedPixel(u, guard, width)
          const yPixel = boundedPixel(v, guard, height)
          if (xPixel === -2 || yPixel === -2) uncertainProjection = true
          points[2 * count] = xPixel
          points[2 * count + 1] = yPixel
        }
        count++
      }
      if (n === maxIter) break
      error = (drift + cError + rounding * (cSize + q)) * (1 + rounding)
      y = (kind === 'tricorn' ? -2 * x * y : kind === 'mandelbrot' ? 2 * x * y :
        (kind === 'burning_ship' ? 2 : -2) * Math.abs(x) * Math.abs(y)) + b
      x = xx - yy + a
    }
    return anti ? uncertainProjection ? -1 : count : 0
  }
  function trace(points, randomX, randomY, dx, dy) {
    const x = sampleX(randomX, dx)
    const y = sampleY(randomY, dy)
    if (!quadratic) return direct(points, x, y)
    const cr = mask & 1 ? fixedC[0] : x
    const ci = mask & 2 ? fixedC[1] : y
    let zr = mask & 4 ? x : initial[0]
    let zi = mask & 8 ? y : initial[1]
    if (cr <= min || cr >= limit || ci <= min || ci >= limit || zr <= min || zr >= limit || zi <= min || zi >= limit)
      return direct(points, x, y)
    const predictedLength = bounded(points, cr, ci, zr, zi)
    if (predictedLength >= 0) return predictedLength
    let count = 0
    let anchorR = zr, anchorI = zi, anchorAt = 0, span = 8
    for (let n = 0; n <= maxIter; n++) {
      const rr = zr * zr
      const ii = zi * zi
      if (rr + ii > squareRadius) return anti ? 0 : renderTrajectory(points, count)
      if (n || isJulia) {
        trajectory[2 * count] = zr
        trajectory[2 * count + 1] = zi
        count++
      }
      if (n === maxIter) break
      if (n && (n & 7) === 0) {
        const cycle = n - anchorAt
        // 同じ c に対して両成分が完全一致したときだけ残りの周期を共用する。
        if (zr === anchorR && zi === anchorI) {
          if (!anti) return 0
          renderTrajectory(points, count)
          const end = count + maxIter - n
          for (; count < end; count++) {
            points[count * 2] = points[(count - cycle) * 2]
            points[count * 2 + 1] = points[(count - cycle) * 2 + 1]
          }
          return count
        }
        if (cycle === span) {
          anchorR = zr
          anchorI = zi
          anchorAt = n
          span *= 2
        }
      }
      zi = cross(zr, zi) + ci
      zr = (rr >> bits) - (ii >> bits) + cr
    }
    return anti ? renderTrajectory(points, count) : 0
  }

  // 取得範囲の中心からの変位のみを GPU に送り、投影の基準位置を固定小数点で一度だけ求める。
  trace.prepareGpu = async (device, stopped) => {
    if (opts.directOnly || closedCycle || stopped()) return null
    if (quadratic && projection.identity) {
      const [sx, sy] = source.map(v => toNumber(v, precision))
      const dx = toNumber(half, precision), dy = toNumber(vertical, precision)
      const sample = opts.samplingRadius
        ? (rx, ry) => {
          const r = opts.samplingRadius * Math.sqrt(rx), angle = 2 * Math.PI * ry
          return [sx + r * Math.cos(angle), -sy - r * Math.sin(angle)]
        }
        : (rx, ry) => [sx + (2 * rx - 1) * dx, -sy + (1 - 2 * ry) * dy]
      const extentX = opts.samplingRadius || Math.abs(dx)
      const extentY = opts.samplingRadius || Math.abs(dy)
      if (Math.abs(sx) + extentX <= 8 && Math.abs(sy) + extentY <= 8) {
        const canRefine = validProjection && precision >= 130 && !opts.samplingRadius &&
          maxIter <= 8192 && pixelScale <= 2 ** 45 && width <= 8192 && height <= 8192
        function prepareRefinement(digits) {
          const firstIsParameter = !isJulia && mask === 0 && initial.every(v => v === 0n) &&
            !opts.samplingRadius && opts.samplingAspect === undefined && sampleZoom === zoom && source.every((v, i) => v === display[i])
          const firstPoint = new Int32Array(2)
          const firstPixel = firstIsParameter ? (rx, ry) => {
            const u = rx * width, v = ry * height
            const x = Math.floor(u), y = Math.floor(v)
            // 通常は同じ矩形内の乱数から直接求まる。画素境界ではサンプリングの丸めまで含めて決める。
            if (Math.min(u - x, 1 - (u - x), v - y, 1 - (v - y)) > 1e-8) return y * width + x
            project(firstPoint, 0, sampleX(rx, 0), sampleY(ry, 0))
            return firstPoint[0] >= 0 && firstPoint[1] >= 0 ? firstPoint[1] * width + firstPoint[0] : -1
          } : null
          return prepareBuddhabrotLimbGpu(device, opts, {
            variant: kind, precision, display, c: fixedC, z0: initial, mask, isJulia,
            radius: toNumber(radius, precision), squareRadius, zoomScale: scale, span, pixelScale,
            sample: (rx, ry) => [sampleX(rx, 0), sampleY(ry, 0)], firstPixel, digits,
          }, stopped)
        }
        try {
          const batch = await prepareBuddhabrotDeepQuadraticGpu(device, opts, {
            variant: kind, display: [displayR, displayI], c: fixedC.map(v => toNumber(v, precision)),
            z0: initial.map(v => toNumber(v, precision)), mask, pixelScale, radius: toNumber(radius, precision), isJulia, sample,
            // 同じ長方形を z0=0 で描く場合、最初の z=c の画素は座標差ではなく標本番号で求められる。
            firstRaster: pixelScale > 2 ** 38 && !isJulia && mask === 0 && initial.every(v => v === 0n) &&
              !opts.samplingRadius && opts.samplingAspect === undefined && sampleZoom === zoom &&
              source.every((v, i) => v === display[i]),
          }, stopped)
          if (batch) return canRefine ? refineBuddhabrotLimbGpu(batch, prepareRefinement, stopped) : batch
          if (canRefine) {
            const limb = await prepareRefinement(9)
            if (limb) return refineBuddhabrotLimbGpu(limb, prepareRefinement, stopped, 9)
          }
        } catch (error) {
          // 新しいパイプラインを使えないデバイスでも、既存の摂動経路を試す。
          if (!stopped()) console.warn('Buddhabrot fixed-point WebGPU:', error)
        }
      }
    }
    const view = [projection.xx, projection.xy, projection.yx, projection.yy]
    const zeroFixedOffset = fixedC.every((v, i) => !(mask & (1 << i)) || v === 0n) &&
      initial.every((v, i) => (mask & (4 << i)) || v === 0n)
    if (!quadratic && radius !== null && validProjection && tx === 0n && ty === 0n && zeroFixedOffset &&
      view.every(x => Number.isFinite(x) && Math.abs(x) <= 16) &&
      display.every(v => v === 0n) && source.every(v => v === 0n)) {
      const model = getBuddhabrotLinearModel(formula)
      if (model) {
        const exp = (v, scale) => v.toString(2).length - 1 - scale
        const disk = opts.samplingRadius
        const inputExponent = disk ? Math.floor(Math.log2(disk)) : exp(half > vertical ? half : vertical, precision)
        const pixelExponent = exp(scale, precision + 2)
        if ((disk || half > 0n && vertical > 0n) && precision + inputExponent >= 40) {
          const scaledRadius = disk / 2 ** inputExponent
          const dx = toNumber(half, precision + inputExponent), dy = toNumber(vertical, precision + inputExponent)
          const sample = disk ? (rx, ry) => {
            const r = scaledRadius * Math.sqrt(rx), a = 2 * Math.PI * ry
            return [r * Math.cos(a), -r * Math.sin(a)]
          } : (rx, ry) => [(2 * rx - 1) * dx, (1 - 2 * ry) * dy]
          try {
            const batch = await prepareBuddhabrotDeepLinearGpu(device, opts, {
              rows: model, inputExponent, pixelExponent, projection: toNumber(scale, precision + 2 + pixelExponent),
              radius: toNumber(radius, precision), mask, isJulia, sample, view,
            }, stopped)
            if (batch) return batch
          } catch (error) {
            if (!stopped()) console.warn('Buddhabrot scaled linear WebGPU:', error)
          }
        }
      }
    }
    // ごく狭い標本域で参照がすぐ画面外へ脱出する場合は、標本ごとに不変項を評価せず既存摂動を使う。
    function preferShortReference() {
      if (!sampling || opts.samplingRadius || half > literal(1e-12) || vertical > literal(1e-12)) return false
      const x = source[0], y = -source[1]
      const center = {
        c: [mask & 1 ? fixedC[0] : x, mask & 2 ? fixedC[1] : y],
        z: [mask & 4 ? x : initial[0], mask & 8 ? y : initial[1]], n: 0, history: [],
      }
      const point = new Int32Array(2)
      for (; center.n <= Math.min(8, maxIter); center.n++) {
        if (outside(center.z)) return true
        if (center.n || isJulia) {
          project(point, 0, ...center.z)
          if (point[0] >= 0 && point[1] >= 0) return false
        }
        const next = evaluate(center)
        if (!next || (next[0] === center.z[0] && next[1] === center.z[1])) return false
        center.z = next
      }
      return false
    }
    const axisIdentity = projection.xx === 1 && projection.yy === 1 && projection.xy === 0 && projection.yx === 0
    const anchor = [display[0] - tx, -display[1] - ty]
    if (!quadratic && !stationary && radius !== null && validProjection &&
      (axisIdentity || display.every(v => v === 0n) && tx === 0n && ty === 0n) &&
      view.every(x => Number.isFinite(x) && Math.abs(x) <= 16) && anchor.every(v => math.abs(v) <= 8n * unit)) {
      const linear = getBuddhabrotDrivenModel(formula)
      const canUseAnalytic = !linear && precision <= 2048 && pixelScale >= 2 ** 24
      let analytic = canUseAnalytic && !opts.samplingRadius && anchor.every(v => v === 0n) ?
        getBuddhabrotAnalyticModel(formula) : null
      let parameterAnchor
      if (canUseAnalytic && !analytic) {
        const dyadic = values => values.every(v => v % (unit >> 16n) === 0n)
        if (dyadic(anchor)) {
          // 円盤の標本域は投影中心から独立。成分固定の Julia では固定値も反映する。
          const candidates = [[source[0], -source[1]], anchor, [0n, 0n]]
          const tried = new Set()
          for (const candidate of candidates) {
            const c = candidate.map((v, i) => mask & (1 << i) ? fixedC[i] : v)
            const key = c.join(',')
            if (tried.has(key) || !dyadic(c)) continue
            tried.add(key)
            const model = getBuddhabrotCenteredAnalyticModel(formula,
              [anchor, c].map(pair => pair.map(v => toNumber(v, precision))))
            // 数式上と固定小数点評価の両方で同一の固定点であることを確認する。
            const result = model && evaluate({ z: anchor, c, n: 0, history: [] })
            if (result && result.every((v, i) => v === anchor[i])) {
              // c の一次係数が消える式では、正確な駆動値と c の変位を別々に保持する。
              // 狭い矩形の |δc| は 1/256 未満。広域の場合は従来の同一指数モデルを残す。
              const narrow = !opts.samplingRadius && half <= unit / 4096n && vertical <= unit / 4096n &&
                [source[0], -source[1]].every((v, i) => mask & (1 << i) || math.abs(v - c[i]) <= unit / 4096n)
              const fixedInitial = !isJulia && !(mask & 12) && initial.every((v, i) => v === anchor[i])
              analytic = model.zeroParameterDerivative && narrow && fixedInitial ? {
                ...model, highOrder: true, rows: model.rows.map((row, i) => [...row.slice(0, 2), Number(i === 0), Number(i === 1)]),
                // 二変数の Cauchy 評価：純粋な c 項を除いた剰余は 2r|δz|(|δz|+|δc|) 以下。
                remainder: model.quadraticRemainder * (model.oddDifference ? 32 : 2),
                cubicRemainder: model.oddDifference, roundingBits: model.roundingBits + 1,
              } : model
              parameterAnchor = c
              break
            }
          }
        }
      }
      if (canUseAnalytic && !analytic && axisIdentity && !opts.samplingRadius &&
        half <= unit / 4096n && vertical <= unit / 4096n) {
        // 非固定点でも B への距離を保つ。軌道が B から離れても、標本ごとの固定小数点駆動値を使って続ける。
        const c = [mask & 1 ? fixedC[0] : source[0], mask & 2 ? fixedC[1] : -source[1]]
        const extent = Math.hypot(mask & 1 ? 0 : toNumber(half, precision), mask & 2 ? 0 : toNumber(vertical, precision))
        const center = anchor.map(v => toNumber(v, precision)), parameter = c.map(v => toNumber(v, precision))
        const span = extent * 1.00002 + 1e-300, bailout = toNumber(radius, precision)
        const candidate = getBuddhabrotPolynomialModel(formula, center, parameter, span, bailout) ||
          getBuddhabrotShiftedAnalyticModel(formula, center, parameter, span, bailout)
        // 参照の移動が入力幅に比べて大きい場合、従来の共有軌道を優先する。
        // 表示中心近傍で脱出時刻が標本ごとに変わる条件には、個別軌道が有効。
        const drift = candidate && evaluate({ z: anchor, c, n: 0, history: [] })
        if (drift && drift.every((v, i) => math.abs(v - anchor[i]) <= 64n * (half + vertical)))
          analytic = candidate
      }
      const rows = linear || analytic?.rows
      if (rows) {
        const leading = !isJulia && maxIter > 0 && (parameterAnchor ?
          initial.some((v, i) => v !== anchor[i]) : anchor.some(v => v !== 0n))
        const exponent = (v, bits) => {
          const digits = v.toString(16)
          return (digits.length - 1) * 4 + 31 - Math.clz32(parseInt(digits[0], 16)) - bits
        }
        const pixelExponent = exponent(scale, precision + 2)
        const disk = opts.samplingRadius
        const maxCoordinate = 64n * unit
        const small = (pair, cap) => pair.every(v => math.abs(v) <= cap)
        const frame = { z: anchor, c: [0n, 0n], n: 0, history: [] }
        const firstPoint = new Int32Array(2)
        let constantDrive
        const fixedDrive = (mask & 3) === 3
        const separateDrive = analytic?.highOrder
        const driveAnchor = separateDrive ? anchor : parameterAnchor ?? anchor
        function drivenInput(rx, ry) {
          const distance = disk ? disk * Math.sqrt(rx) : 0
          const angle = disk ? 2 * Math.PI * ry : 0
          const x = sampleX(rx, distance * Math.cos(angle)), y = sampleY(ry, -distance * Math.sin(angle))
          frame.c[0] = mask & 1 ? fixedC[0] : x
          frame.c[1] = mask & 2 ? fixedC[1] : y
          if (!small(frame.c, maxCoordinate)) return null
          let z = [mask & 4 ? x : initial[0], mask & 8 ? y : initial[1]]
          if (!small(z, maxCoordinate)) return null
          frame.z = anchor
          let drive = frame.c
          if (!parameterAnchor || separateDrive) {
            drive = analytic?.parameterSign === 1 ? frame.c :
              analytic?.parameterSign === -1 ? [-frame.c[0], -frame.c[1]] :
              fixedDrive && constantDrive !== undefined ? constantDrive : evaluate(frame)
            if (fixedDrive) constantDrive = drive
            if (!drive || !small(drive, 1024n * unit)) return null
          }
          let first = 0xffffffff
          if (leading) {
            // 深い非原点の打ち消しで最初の可視点を失わないように、最初だけ厳密な画素を渡す。
            if (outside(z)) return null
            frame.z = z
            z = !parameterAnchor && z[0] === anchor[0] && z[1] === anchor[1] ? drive : evaluate(frame)
            if (!z || outside(z)) return null
            project(firstPoint, 0, z[0], z[1])
            if (firstPoint[0] >= 0 && firstPoint[1] >= 0) first = firstPoint[1] * width + firstPoint[0]
          }
          const offsets = [z[0] - anchor[0], z[1] - anchor[1], drive[0] - driveAnchor[0], drive[1] - driveAnchor[1]]
          const magnitude = offsets.reduce((m, v) => math.abs(v) > m ? math.abs(v) : m, 0n)
          const e = Math.max((analytic && !separateDrive && !analytic.polynomial && !analytic.shiftedAnalytic ? 64 : 40) - precision, exponent(magnitude, precision))
          const values = [...offsets.map(v => toNumber(v, precision + e)), e, first]
          if (separateDrive) {
            const [cr, ci] = frame.c.map((v, i) => toNumber(v - parameterAnchor[i], precision))
            const error = (Math.abs(cr) + Math.abs(ci)) * 1e-6 + 1e-28
            if (!(Math.hypot(cr, ci) + error < 1 / 256)) return null
            values.push(cr, ci, error)
          }
          return values
        }
        try {
          const batch = await prepareBuddhabrotDeepLinearGpu(device, opts, {
            rows, inputExponent: 0, pixelExponent, projection: toNumber(scale, precision + 2 + pixelExponent),
            radius: toNumber(radius, precision), isJulia, view, drivenInput, leading, preferExisting: preferShortReference,
            analytic, precision,
            anchor: anchor.map(v => toNumber(v, precision)),
          }, stopped)
          if (batch) return batch
        } catch (error) {
          if (!stopped()) console.warn('Buddhabrot driven linear WebGPU:', error)
        }
      }
    }
    if (!sampling || opts.samplingRadius || stopped()) return null
    const requiredPrecision = fromJSON(sampling.zoom).bits() + Math.ceil(Math.log2(width)) + 5
    // 既存の汎用摂動では大きい仮数の差を投影できない。正確な参照の反復ごとに局所差分を検証する。
    // 履歴の零参照は従来の不正確な棄却を戻さず、元の固定小数点と同じ添字を使う場合だけ対象。
    const coarseJulia = isJulia && juliaFixed && juliaFixed[0].scale + 64 < (fixedView?.zoom.scale ?? 0) &&
      fixedC.some(v=>v % (unit >> 16n) !== 0n)
    async function referenceGpu() {
      if (quadratic || stationary || radius === null || !projection.identity || half <= 0n || vertical <= 0n ||
        coarseJulia || !(requiredPrecision > 48 || !autonomous) || stopped()) return null
      const magnitude = half > vertical ? half : vertical
      const exponent = magnitude.toString(2).length - 1 - precision
      const c = [mask & 1 ? fixedC[0] : source[0], mask & 2 ? fixedC[1] : -source[1]]
      const z = [mask & 4 ? source[0] : initial[0], mask & 8 ? -source[1] : initial[1]]
      try {
        const scene = {
          math, evaluate, formula, mask, c, initial: z, exponent, radius: toNumber(radius, precision), outside, isJulia,
          projectionFactor: toNumber(scale, precision + 2 - exponent),
          projectReference: (point, z) => project(point, 0, z[0], z[1], true),
          sample: (rx, ry) => [toNumber(sampleX(rx, 0) - source[0], precision + exponent),
            toNumber(sampleY(ry, 0) + source[1], precision + exponent)],
        }
        // 原点が取得域内にあり、固定成分が零なら、零参照の一次履歴に限って指数分離の軌道を試せる。
        // 履歴付き非線形の零参照に対してこの短縮は行わない。
        if (!autonomous && math.abs(source[0]) <= half && math.abs(source[1]) <= vertical &&
          fixedC.every((v,i)=>!(mask & (1 << i)) || v===0n) &&
          initial.every((v,i)=>(mask & (4 << i)) || v===0n) &&
          math.abs(display[0]) <= half && math.abs(display[1]) <= vertical && scene.radius >= 1/256) {
          const batch = await prepareBuddhabrotReferenceGpu(device, opts, {
            ...scene, c:[0n,0n], initial:[0n,0n], originAlternative:true,
            sample: (rx,ry)=>[toNumber(sampleX(rx,0),precision+exponent),toNumber(sampleY(ry,0),precision+exponent)],
          }, stopped)
          if (batch) return batch
        }
        const batch = await prepareBuddhabrotReferenceGpu(device, opts, scene, stopped)
        if (batch) return batch
      } catch (error) {
        if (!stopped()) console.warn('Buddhabrot moving-reference WebGPU:', error)
      }
      return null
    }
    // 非発散軌道が長い Anti では、従来の汎用摂動で既に確定できる式の係数準備を増やさない。
    // 従来経路を準備できないときは検証付き移動参照を試す。履歴式は新しい検証を優先。
    const preferLegacy = anti && autonomous && !!perturbationProgram(formula)
    if (!preferLegacy) {
      const verified = await referenceGpu()
      if (verified) return verified
    }
    const referenceFallback = () => preferLegacy ? referenceGpu() : null
    if (requiredPrecision > MAX_DELTA_BITS || maxIter > 100000) return referenceFallback()
    const edge = (sign) => [
      new FxP(source[0] + sign * half, precision),
      new FxP(source[1] + sign * vertical, precision),
    ]
    const task = {
      ...opts,
      iterationFunction: formula,
      maxIter: stationary ? Math.min(1, maxIter) : maxIter,
      precision: precision - 64,
      requiredPrecision,
      w: 2,
      h: 2,
      frameWidth: 2,
      frameHeight: 2,
      xOffset: 0,
      yOffset: 0,
      frameTopLeft: edge(-1n),
      frameBottomRight: edge(1n),
      recordOrbit: true,
    }
    const reference = new Float64Array(2 * (task.maxIter + 1))
    let recorded = 0
    const record = (n, _x, _y, z) => {
      project(reference, n, z[0], z[1], true)
      recorded++
    }
    // 参照軌道の固定小数点座標を計算した時点で投影する。倍精度からの再構築や同じ式の再評価は不要。
    const deep = new CustomDeepZoom(task, stopped, true, record)
    if (!deep.program || deep.stopped()) return referenceFallback()
    const ref = deep.references[0]
    // 数値局所モデルは固定小数点ではなく倍精度の脱出判定を使うため、従来の独立した記録・照合を残す。
    const result = deep.program.local ? deep.direct(1, 1, null, record) : ref.result
    if (recorded !== ref.orbit.length || deep.stopped()) return referenceFallback()
    const keep = (result[0] === 2) === (opts.mode === 'antibuddha')
    // 履歴を含む零参照では、f32 で丸められた高次の初期変位が後から増幅する場合がある。
    // この参照の非脱出だけで採否や全訪問を確定せず、固定小数点で個別に確認する。
    if (result[0] === 2 && deep.program.history &&
      ref.orbit.every(([x, y]) => x === 0 && y === 0)) return null
    // 参照と脱出判定が一致すれば棄却する軌道では、同じ許容幅で成否だけを転送する。
    // 一致しない標本は従来どおり CPU で再計算する。
    const compactRadius = fixedView ? 1e-12 : 0.01
    // 指数が 120 を超えると、GPU は差分の二次の項を省く。参照が 0 の近くを通る式ではその項が主になり、
    // 脱出する標本まで参照と同じ非脱出と判定される。省いても変わらない参照だけに成否を任せる。
    if (!keep && deep.exponent > 120 && !deep.program.local &&
      !orbitStaysLinear(deep, ref, Math.min(compactRadius, 1e30 * 2 ** -deep.exponent))) return referenceFallback()
    const batch = await createOrbitBatch(device, deep, 2 * 1024 ** 2, !keep, null, { compactRadius })
    if (!batch) return referenceFallback()
    const end = recorded - (result[0] !== 2 && !result[4] ? 1 : 0)
    const projectionScale = toNumber(scale, precision + deep.exponent + 2)
    const dx = deep.scaledStep[0]
    const dy = -deep.scaledStep[1]
    return {
      dispose: batch.dispose,
      capacity: batch.capacity,
      async compute(count, random) {
        const offsets = new Float32Array(count * 2)
        for (let i = 0; i < count; i++) {
          const [x, y] = random(i)
          offsets[i * 2] = (2 * x - 1) * dx
          offsets[i * 2 + 1] = (1 - 2 * y) * dy
        }
        const data = await batch.compute(offsets)
        return (points, i) => {
          if (!data.valid(i)) return null
          if (!keep) return 0
          let length = 0
          for (let n = isJulia ? 0 : 1; n < end; n++) {
            const x = data.mantissa(i, n, 0),
              y = data.mantissa(i, n, 1)
            if (Math.max(Math.abs(x), Math.abs(y)) * projectionScale > 1024) return null
            const du = (projection.xx * x + projection.xy * y) * projectionScale
            const dv = (projection.yx * x + projection.yy * y) * projectionScale
            // 固定小数点から無限大へ変換された参照点は、小さな差分では画面内に戻らない。
            if (!(Math.abs(du) <= 1e150 && Math.abs(dv) <= 1e150)) return null
            const u = reference[2 * n] + du
            const v = reference[2 * n + 1] - dv
            // 画素境界に近い場合は固定小数点で再投影する。
            if (Number.isNaN(u) || Number.isNaN(v)) return null
            if (
              u >= -1 &&
              v >= -1 &&
              u <= width + 1 &&
              v <= height + 1 &&
              (Math.abs(u - Math.round(u)) < 0.001 || Math.abs(v - Math.round(v)) < 0.001)
            )
              return null
            points[length * 2] = u < 0 || u >= width ? -1 : Math.floor(u)
            points[length * 2 + 1] = v < 0 || v >= height ? -1 : Math.floor(v)
            length++
          }
          return stationary && result[0] === 2 && length ? repeatPoint(points, length, length + maxIter - 1) : length
        }
      },
    }
  }
  return trace
}

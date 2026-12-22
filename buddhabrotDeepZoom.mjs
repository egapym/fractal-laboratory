import { CustomDeepZoom, MAX_DELTA_BITS } from './customDeepZoom.mjs'
import { fixedFormula } from './customFixedFormula.mjs'
import { fixedEscapeCheck } from './customFixedMath.mjs'
import { getParsedIteration, isAutonomousIteration } from './customFunctionParser.mjs'
import { createOrbitBatch } from './customOrbitGpu.mjs'
import { FxP, fromJSON, toNumber } from './fxp.mjs'
import { coordinateMask } from './sharedCalculations.mjs'

// 取得領域と投影領域は独立している。画素番号が確定するまでは絶対座標を Number に戻さない。
export function createDeepTrajectory(opts, projection) {
  const { width, height, maxIter, fixedView, fixedSampling, juliaFixed } = opts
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
  const escapes = fixedEscapeCheck(convergence ? null : math.abs(literal(opts.escapeRadius ?? 4)))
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
  function project(points, n, [x, y], reference = false) {
    if (!projection.identity) [x, y] = [mul(xx, x) + mul(xy, y) + tx, mul(yx, x) + mul(yy, y) + ty]
    const u = shiftX + (x - display[0]) * scale
    const v = shiftY - (y + display[1]) * scale
    if (reference) {
      points[n * 2] = toNumber(u, 2 * precision + 2)
      points[n * 2 + 1] = toNumber(v, 2 * precision + 2)
      return
    }
    // 深い倍率の画面外座標は Int32 に格納すると表示域へ折り返すため、除算前に判定する。
    points[n * 2] = u < 0n || u >= right ? -1 : Number(u / span)
    points[n * 2 + 1] = v < 0n || v >= bottom ? -1 : Number(v / span)
  }

  function repeatPoint(points, count, end) {
    const x = points[2 * count - 2], y = points[2 * count - 1]
    for (; count < end; count++) {
      points[2 * count] = x
      points[2 * count + 1] = y
    }
    return count
  }

  function trace(points, randomX, randomY, dx, dy) {
    const x = source[0] + (opts.samplingRadius ? literal(dx) : mul(half, literal(2 * randomX - 1)))
    const y = -source[1] + (opts.samplingRadius ? literal(dy) : mul(vertical, literal(1 - 2 * randomY)))
    const frame = {
      c: [mask & 1 ? fixedC[0] : x, mask & 2 ? fixedC[1] : y],
      z: [mask & 4 ? x : initial[0], mask & 8 ? y : initial[1]],
      n: 0,
      history: [],
    }
    if (outside(frame.z)) return 0
    let count = 0
    if (isJulia) project(points, count++, frame.z)
    for (; frame.n < maxIter; frame.n++) {
      const z = evaluate(frame)
      if (!z || outside(z)) return opts.mode === 'antibuddha' ? 0 : count
      project(points, count++, z)
      if (stationary || (autonomous && z[0] === frame.z[0] && z[1] === frame.z[1])) {
        // 固定点の残りの訪問も同じ回数・順序でヒストグラムへ渡す。
        if (opts.mode !== 'antibuddha') return 0
        return repeatPoint(points, count, count + maxIter - frame.n - 1)
      }
      frame.z = z
    }
    return opts.mode === 'antibuddha' ? count : 0
  }

  // 取得範囲の中心からの変位のみを GPU に送り、投影の基準位置を固定小数点で一度だけ求める。
  trace.prepareGpu = async (device, stopped) => {
    if (!sampling || opts.samplingRadius || stopped()) return null
    const requiredPrecision = fromJSON(sampling.zoom).bits() + Math.ceil(Math.log2(width)) + 5
    if (requiredPrecision > MAX_DELTA_BITS || maxIter > 100000) return null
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
      project(reference, n, z, true)
      recorded++
    }
    // 参照軌道の固定小数点座標を計算した時点で投影する。倍精度からの再構築や同じ式の再評価は不要。
    const deep = new CustomDeepZoom(task, stopped, true, record)
    if (!deep.program || deep.stopped()) return null
    const ref = deep.references[0]
    // 数値局所モデルは固定小数点ではなく倍精度の脱出判定を使うため、従来の独立した記録・照合を残す。
    const result = deep.program.local ? deep.direct(1, 1, null, record) : ref.result
    if (recorded !== ref.orbit.length || deep.stopped()) return null
    const keep = (result[0] === 2) === (opts.mode === 'antibuddha')
    // 参照と脱出判定が一致すれば棄却する軌道では、同じ許容幅で成否だけを転送する。
    // 一致しない標本は従来どおり CPU で再計算する。
    const batch = await createOrbitBatch(device, deep, 2 * 1024 ** 2, !keep, null, {
      compactRadius: fixedView ? 1e-12 : 0.01,
    })
    if (!batch) return null
    const end = recorded - (result[0] !== 2 && !result[4] ? 1 : 0)
    const pixelScale = toNumber(scale, precision + deep.exponent + 2)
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
            if (Math.max(Math.abs(x), Math.abs(y)) * pixelScale > 1024) return null
            const u = reference[2 * n] + (projection.xx * x + projection.xy * y) * pixelScale
            const v = reference[2 * n + 1] - (projection.yx * x + projection.yy * y) * pixelScale
            // 画素境界に近い場合は固定小数点で再投影する。
            if (!Number.isFinite(u + v)) return null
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

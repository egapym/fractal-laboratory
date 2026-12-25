// 画面の近くにある小さい相似形の核（始点がちょうど始点へ戻る c）を求め、一周期ぶんの参照軌道を作る。
// 参照が閉じるので、最大反復回数を増やしても参照の計算と区間の表は一周期の長さで済む。
// 式の名前や形には依存しない。一周期後に始点へ戻ることを、固定小数点の軌道で確かめてから使う。
import { extended, makeLinearizer } from './rebasedPerturbation.mjs'

// 短い反復では、一周期の軌道を求め直す時間に見合わない。
const MIN_ITERATIONS = 8192
const MIN_REPEATS = 8
// 候補ごとに一周期の微分が要るので、当てはまらない画角で調べ続けない。
const MAX_ATTEMPTS = 3
const MAX_STEPS = 24
// 核がこの画面数より遠いと、参照からの画素の位置に f32 の桁が残らない。
const REACH = 4n
// 一周期後のずれを c に直した大きさの、画素の間隔に対する上限（2 の冪）。
const PRECISION = 30n

const abs = (v) => (v < 0n ? -v : v)
const largest = (values) => values.map(abs).reduce((a, b) => (a > b ? a : b))

// 値と 2 の指数から固定小数点の整数へ戻す。小さい値の桁を落とさないよう、先に仮数を [1,2) へそろえる。
function fixedPoint(value, exponent, precision) {
  if (!value) return 0n
  const k = Math.floor(Math.log2(Math.abs(value)))
  const shift = BigInt(exponent + k + precision - 52), mantissa = BigInt(Math.round(value * 2 ** -k * 2 ** 52))
  return shift < 0n ? mantissa >> -shift : mantissa << shift
}

// n 反復後の点を c で微分する。深い画角では倍精度の範囲を越えるので、2 の指数を分ける。
function derivative(linearize, orbit, c, n) {
  let m = [0, 0, 0, 0], exponent = 0
  for (let k = 0; k < n; k++) {
    const { a, b } = linearize(...orbit[k], ...c, 0, k)
    const unit = 2 ** -exponent
    m = [
      a[0] * m[0] + a[1] * m[2] + unit * b[0], a[0] * m[1] + a[1] * m[3] + unit * b[1],
      a[2] * m[0] + a[3] * m[2] + unit * b[2], a[2] * m[1] + a[3] * m[3] + unit * b[3],
    ]
    const peak = Math.max(...m.map(Math.abs))
    if (!(peak < Infinity)) return null
    if (peak > 2 ** 64 || (peak > 0 && peak < 2 ** -64)) {
      const shift = Math.floor(Math.log2(peak))
      m = m.map((v) => v * 2 ** -shift)
      exponent += shift
    }
  }
  return { m, exponent }
}

export function makePeriodFinder(deep) {
  const { task, precision, program } = deep
  if (!deep.rebasable || !deep.autonomous || deep.mask || program.converge || program.comparisons || program.history ||
    (task.recordOrbit && !task.closeOrbit) || task.maxIter < MIN_ITERATIONS || deep.bailout === Infinity) return null
  const pixel = deep.span.map((v, i) => abs(v) / BigInt(deep.size[i])).reduce((a, b) => (a < b ? a : b))
  const reach = REACH * largest(deep.span)
  // 核の近くの軌道は、画面の幅の数乗根まで始点に近づく。それより遠い点では微分を求めない。
  let closest = 1n << BigInt(Math.max(0, precision - Math.max(8, Math.floor(task.requiredPrecision / 5))))
  let attempts = 0, linearize
  return (orbit, n) => {
    if (attempts >= MAX_ATTEMPTS || n * MIN_REPEATS > task.maxIter) return null
    const [start] = orbit.fixed, distance = largest(orbit.fixed[n].map((v, i) => v - start[i]))
    if (distance >= closest) return null
    closest = distance
    attempts++
    linearize ??= makeLinearizer(program)
    return refine(deep, linearize, orbit, n, pixel >> PRECISION, reach)
  }
}

// ニュートン法で c を核へ動かす。ずれが画素の間隔より十分小さくなった軌道を、閉じた参照として返す。
function refine(deep, linearize, orbit, n, tolerance, reach) {
  const { precision } = deep, center = orbit.fixedC, start = orbit.fixed[0], escape = Math.sqrt(deep.bailout)
  let c = center, fixed = orbit.fixed.slice(0, n + 1), points = orbit.slice(0, n + 1)
  for (let step = 0; step < MAX_STEPS; step++) {
    const slope = derivative(linearize, points, c.map((v) => deep.number(v)), n)
    if (!slope) return null
    const [p, q, r, s] = slope.m, det = p * s - q * r
    if (!(Math.abs(det) > 1e-9 * (p * p + q * q + r * r + s * s))) return null
    const parts = fixed[n].map((v, i) => extended(v - start[i], precision)), top = Math.max(parts[0][1], parts[1][1])
    const [x, y] = parts.map(([m, k]) => m * 2 ** Math.max(-200, k - top))
    const move = [(s * x - q * y) / det, (p * y - r * x) / det]
    if (!move.every(Number.isFinite)) return null
    const shift = x || y ? move.map((v) => fixedPoint(v, top - slope.exponent, precision)) : [0n, 0n]
    const size = largest(shift)
    if (size <= tolerance) {
      fixed[n] = start
      points[n] = points[0]
      return Object.assign(points, { fixed, fixedC: c, period: n })
    }
    c = c.map((v, i) => v - shift[i])
    if (size > reach || largest(c.map((v, i) => v - center[i])) > reach) return null
    const frame = { c, z: start, n: 0, history: [] }
    fixed = [start]
    points = [points[0]]
    for (; frame.n < n; frame.n++) {
      if (!(frame.n & 127) && deep.stopped()) return null
      const next = deep.evaluate(frame)
      if (!next) return null
      const point = next.map((v) => deep.number(v))
      if (!(Math.hypot(...point) < escape)) return null
      fixed.push((frame.z = next))
      points.push(point)
    }
  }
  return null
}

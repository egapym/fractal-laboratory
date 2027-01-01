// 画面の近くにある小さい相似形の核（始点がちょうど始点へ戻る c）を求め、一周期ぶんの参照軌道を作る。
// 参照が閉じるので、最大反復回数を増やしても参照の計算と区間の表は一周期の長さで済む。
// 式の名前や形には依存しない。一周期後に始点へ戻ることを、固定小数点の軌道で確かめてから使う。
import { FixedOrbit, fixedPoint, FollowedOrbit, makeSpread, readNumber, rescale } from './deepReference.mjs'
import { followFrom, pixelLog, restateOrbit } from './orbitFollow.mjs'
import { extended, makeLinearizer, makeSlopes } from './rebasedPerturbation.mjs'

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
// 前の画角で求めた核の軌道に許す、上の上限からの緩み（2 の冪）。
const SPARE = 10
// 軌道の差を一次式で動かしてよい大きさ（2 の冪）。二次の項は、この大きさの比でしか残らない。
const LINEAR_LIMIT = -56
// 脱出していない点の座標を倍精度へ直すときの丸めより、十分大きい幅。
const ROUNDING = 2 ** -24

const abs = (v) => (v < 0n ? -v : v)
const largest = (values) => values.map(abs).reduce((a, b) => (a > b ? a : b))

// n 反復後の点を c で微分する。深い画角では倍精度の範囲を越えるので、2 の指数を分ける。
function derivative(program, points, fixed, fixedC, precision, n) {
  const slopes = makeSlopes(program), spread = makeSpread(0), c = fixedC.map((v) => readNumber(v, precision))
  for (let k = 0; k < n; k++) {
    const step = slopes(...points[k], ...c, k, spread, () => [fixed.at(k), fixedC, precision])
    spread.follow(step)
    if (Number.isNaN(spread.small)) return null
  }
  return spread
}

export function makePeriodFinder(deep) {
  const { task, precision, program } = deep
  if (!deep.rebasable || !deep.autonomous || deep.mask || program.converge || program.comparisons || program.history ||
    (task.recordOrbit && !task.closeOrbit) || task.maxIter < MIN_ITERATIONS || deep.bailout === Infinity) return null
  const pixel = deep.span.map((v, i) => abs(v) / BigInt(deep.size[i])).reduce((a, b) => (a < b ? a : b))
  const reach = REACH * largest(deep.span)
  // 核の近くの軌道は、画面の幅の数乗根まで始点に近づく。それより遠い点では微分を求めない。
  let closest = 1n << BigInt(Math.max(0, precision - Math.max(8, Math.floor(task.requiredPrecision / 5))))
  let attempts = 0, linearize, nearest = deep.number(closest)
  return (orbit, n, spread = null) => {
    if (attempts >= MAX_ATTEMPTS || n * MIN_REPEATS > task.maxIter) return null
    // 倍精度の丸めを見込んでも近づいていない点は、固定小数点の引き算をしない。
    const [x, y] = orbit[n], [u, v] = orbit[0]
    if (Math.max(Math.abs(x - u), Math.abs(y - v)) > 2 * nearest + ROUNDING) return null
    const { fixed } = orbit, start = fixed.at(0), distance = largest(fixed.at(n).map((v, i) => v - start[i]))
    if (distance >= closest) return null
    closest = distance
    nearest = deep.number(closest)
    attempts++
    linearize ??= makeLinearizer(program)
    return refine(deep, linearize, orbit, n, pixel >> PRECISION, reach, spread)
  }
}

// ほかの画角のために周期で閉じた参照を、この画角でも使えるかどうか。center は画面の中心の c。
// 核が画面から離れすぎると画素の位置に f32 の桁が残らず、画素の間隔に比べて核の位置が粗いと軌道が閉じない。
export function servesView(deep, orbit, center) {
  if (!orbit?.period) return true
  return largest(orbit.fixedC.map((v, i) => v - center[i])) <= REACH * largest(deep.span) &&
    !(orbit.nearness > pixelLog(deep) - Number(PRECISION) + SPARE)
}

// source は、核へ動かす前の、位置の誤差が丸めだけの軌道。ほかの画角の参照は、閉じた軌道ではなくこちらとの差で求める。
function close({ core, precision, nearness }, points, fixed, c, start, n, source) {
  points = points.slice(0, n)
  points.push(points[0])
  fixed = Array.isArray(fixed) ? fixed.slice(0, n) : fixed.copy(n)
  fixed.push(start)
  Object.assign(points, { fixed, fixedC: c, period: n, precision, source, nearness })
  if (core) core.closed = points
  return points
}

// c を shift だけ戻した軌道を、もとの軌道からの差で求める。二次の項が画素の間隔に影響する場合は null を返す。
function shiftOrbit(deep, linearize, points, fixed, c, shift, n) {
  const parts = shift.map((v) => extended(-v, deep.precision)), parameter = c.map((v) => deep.number(v))
  const base = Math.max(...parts.map(([, k]) => k)), dc = parts.map(([v, k]) => v * 2 ** Math.max(-1000, k - base))
  const moves = new Float64Array(2 * n), exponents = new Float64Array(n)
  let x = 0, y = 0, exponent = base
  for (let k = 0; k + 1 < n; k++) {
    const { a, b, bend, large, lost } = linearize(...points[k], ...parameter, 0, k), unit = 2 ** Math.max(-1000, base - exponent)
    // 臨界点の近くを通る軌道では、小さいずれでも二次の項が一次の項に並ぶ。
    if (lost || k && bend > 0 && !(exponent + Math.log2(bend / large) < LINEAR_LIMIT)) return null
    const next = [0, 2].map((i) => a[i] * x + a[i + 1] * y + unit * (b[i] * dc[0] + b[i + 1] * dc[1]))
    const size = Math.max(...next.map(Math.abs)), top = size > 0 ? Math.floor(Math.log2(size)) : 0
    ;[x, y] = next.map((v) => v * 2 ** -top)
    // 差を足す前後で桁の基準がずれないよう、点ごとに指数を持つ。
    exponent = size > 0 ? exponent + top : base
    if (!(exponent < LINEAR_LIMIT)) return null
    moves[2 * k + 2] = x
    moves[2 * k + 3] = y
    exponents[k + 1] = exponent
  }
  const copy = fixed.copy(n, (k, i) => [moves[2 * k + i], exponents[k]])
  return { fixed: copy, points: Array.from({ length: n }, (_, k) => copy.numbers(k)) }
}

// 動かした c の一周期の軌道を、芯との差で求め直す。差は二つ組の桁で持つ。位置の誤差が、核の位置に許す大きさより十分小さくなければ null を返す。
function followAgain(deep, core, c, start, first, n) {
  const orbit = [first], end = followFrom(deep, core, { c, z: start }, orbit, makeSpread(0), n, () => null, null, 1)
  return end?.kind === 'finished' && orbit.length === n + 1 && orbit.error < pixelLog(deep) - Number(PRECISION) - 4 ? orbit : null
}

// ニュートン法で c を核へ動かす。ずれが画素の間隔より十分小さくなった軌道を、閉じた参照として返す。
// spread があれば、初めの軌道の微分はその値を使う。
function refine(deep, linearize, orbit, n, tolerance, reach, spread) {
  const { precision } = deep, center = orbit.fixedC, start = orbit.fixed.at(0), escape = Math.sqrt(deep.bailout)
  let c = center, { fixed } = orbit, points = orbit
  const { core } = fixed, nearness = pixelLog(deep) - Number(PRECISION), state = { core, precision, nearness }
  const sourceOf = () => core ?? Object.assign(points.slice(0, n + 1), { fixed, fixedC: c, precision })
  for (let step = 0; step < MAX_STEPS; step++) {
    const slope = !step && spread ? { m: spread.m.slice(), exponent: spread.exponent } : derivative(deep.program, points, fixed, c, precision, n)
    if (!slope) return null
    const [p, q, r, s] = slope.m, det = p * s - q * r
    if (!(Math.abs(det) > 1e-9 * (p * p + q * q + r * r + s * s))) return null
    const parts = fixed.at(n).map((v, i) => extended(v - start[i], precision)), top = Math.max(parts[0][1], parts[1][1])
    const [x, y] = parts.map(([m, k]) => m * 2 ** Math.max(-200, k - top))
    const move = [(s * x - q * y) / det, (p * y - r * x) / det]
    if (!move.every(Number.isFinite)) return null
    const shift = x || y ? move.map((v) => fixedPoint(v, top - slope.exponent, precision)) : [0n, 0n]
    const size = largest(shift)
    if (size <= tolerance) {
      return close(state, points, fixed, c, start, n, sourceOf())
    }
    const source = sourceOf()
    c = c.map((v, i) => v - shift[i])
    if (size > reach || largest(c.map((v, i) => v - center[i])) > reach) return null
    // 芯から同じ核の軌道を求めてあれば、それを使う。
    const known = core?.closed
    if (known?.period === n && known.nearness <= nearness + SPARE && largest(c.map((v, i) => v - rescale(known.fixedC[i], known.precision, precision))) <= tolerance << BigInt(SPARE))
      return restateOrbit(known, precision)
    // 差が十分小さければ、動かした c の軌道は一次式で求まる。長い桁の計算をもう一周しなくてよい。
    const moved = fixed instanceof FixedOrbit && shiftOrbit(deep, linearize, points, fixed, c, shift, n)
    if (moved) return close(state, moved.points, moved.fixed, c, start, n, source)
    const again = core && followAgain(deep, core, c, start, points[0], n)
    if (deep.stopped()) return null
    if (again) {
      points = again
      fixed = again.fixed
      continue
    }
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

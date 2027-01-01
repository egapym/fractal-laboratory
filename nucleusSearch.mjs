// 小さい相似形の核（臨界点 z0 がちょうど z0 へ戻る c）を探す。深さを指定して作る方法と、画面の中と近くから選ぶ方法がある。
// 臨界点が反発する周期点へ落ちる c（Misiurewicz 点）のそばでは、n 反復後の点を z0 へ戻す c が、どの n にも一つずつある。
// 周期点の乗数の分だけ n ごとに深くなるので、狙った深さの n を先に決めてから、ニュートン法で核へ寄せる。
// 微分は固定小数点の差分から求め、式の形には依存しない。
import { coilOf, escapesFrom } from './coiledOrbit.mjs'
import { fixedFormula } from './customFixedFormula.mjs'
import { passageKind, passingHome, runHere } from './cyclePassage.mjs'
import { getParsedIteration, isAutonomousIteration } from './customFunctionParser.mjs'
import { fixedPoint } from './deepReference.mjs'
import { over } from './longComplex.mjs'

// Misiurewicz 点を探す計算の桁数と、そのときの差分の刻み（2 の冪）。
const SEARCH_BITS = 384,
  SEARCH_STEP = 128
// 始点へ落ちる前後の反復数の上限。
const MAX_APPROACH = 4,
  MAX_CYCLE = 3
// ニュートン法で一致した桁に、次の一歩まで残す余裕。
const SLACK = 12
// 核の位置に残す、相似形の大きさより細かい桁。相似形の中をさらに 10^38 倍まで拡大できる。
const DETAIL = 128
// 核の位置にこれより多くの桁が要るときは、周期軌道を回る部分をまとめて求める。
const PASSED_GOAL = 6000
// まとめて求める核に余分に残す桁。相似形の中へ寄ったときに、核を求め直さずに済む。
const INNER_DETAIL = 4096
// その計算を始める前に求めておく桁と、そのもとになる Misiurewicz 点に、微分の大きさより余分に要る桁。
const GUESS = 320,
  NEAR_DETAIL = 1024
// 計算の誤差に残す余裕の桁。
const GUARD = 64
// 画面の中の点の違いを一次式で表せるとみなす、曲がりの小ささ（2^-LINEAR）。
const LINEAR = 20
// 点どうしの開きが、z0 までの距離の 2^-APART より小さければ、核の候補は現れない。
const APART = 6
// これより始点に近い点を途中で通る軌道は、短い周期の核か、深さの見積もりが合わない核になる。
const NEAREST = -12
// 縦横の微分の比（2 の冪）。これを超えると、相似形が潰れている。
const SKEW = 6
// 深い核の大きさを見積もるために測っておく、浅い核の深さ（log2）と、見積もりの誤差。
const FORESEEN = 300,
  FORESEEN_ERROR = 0.5
// 周期を選ぶときの深さの見積もりの誤差（2 の冪）。できた核が指定より浅くならないように、この分だけ深く狙う。
const MARGIN = 2
// 選ぶ周期の下限。これより短い周期では、深さの見積もりが合わない。
const FIRST_PERIOD = 9
// 深さ（log2）がこれより浅いときは、短い周期の相似形しかないので、下限を置かない。
const SHALLOW = 12
// 相似形のほかに、大きな円に付いた小さな円の核もある。それが混ざる深さ（log2）の上限。
const DISCS = 64

const abs = (v) => (v < 0n ? -v : v)
const sub = (a, b) => a.map((v, i) => v - b[i])
const rescale = (v, from, to) => (to >= from ? v << BigInt(to - from) : v >> BigInt(from - to))
/** 2^-bits を単位とした整数の大きさ（log2）。 */
export function logOf(v, bits) {
  if (!v) return -Infinity
  const text = abs(v).toString(16),
    head = text.slice(0, 14)
  return Math.log2(parseInt(head, 16)) + 4 * (text.length - head.length) - bits
}
const sizeOf = (z, bits) => Math.max(...z.map((v) => logOf(v, bits)))
// k 番目の成分を 2^-step だけ動かした点。
const nudge = (point, k, bits, step) => point.map((v, i) => (i === k ? v + (1n << BigInt(bits - step)) : v))
const average = (size) => (size(0) + size(1)) / 2

// 二行二列の行列を、最大の成分を 1 前後にそろえた仮数と、2 の指数で持つ。
function scaled(m, exponent) {
  const top = Math.floor(Math.log2(Math.max(...m.map(Math.abs))))
  return Number.isFinite(top)
    ? { m: m.map((v) => v * 2 ** -top), exponent: exponent + top }
    : { m: [0, 0, 0, 0], exponent: -Infinity }
}
const times = (a, b) =>
  scaled(
    [
      a.m[0] * b.m[0] + a.m[1] * b.m[2],
      a.m[0] * b.m[1] + a.m[1] * b.m[3],
      a.m[2] * b.m[0] + a.m[3] * b.m[2],
      a.m[2] * b.m[1] + a.m[3] * b.m[3],
    ],
    a.exponent + b.exponent,
  )
function plus(a, b) {
  const top = Math.max(a.exponent, b.exponent),
    [s, t] = [a, b].map(({ exponent }) => 2 ** (exponent - top))
  return Number.isFinite(top)
    ? scaled(
        a.m.map((v, i) => v * s + b.m[i] * t),
        top,
      )
    : a
}
// 縦と横の拡大率の相乗平均と比（どちらも log2）。
function stretch({ m, exponent }) {
  const det = Math.abs(m[0] * m[3] - m[1] * m[2]),
    sum = m.reduce((total, v) => total + v * v, 0)
  return { mean: Math.log2(det) / 2 + exponent, skew: Math.log2(sum / det) - 1 }
}
// 差分の列 [∂/∂x, ∂/∂y]（2^-bits が単位）を、刻み 2^-step で割った行列。
function matrixOf([p, q], bits, step) {
  const values = [p[0], q[0], p[1], q[1]],
    logs = values.map((v) => logOf(v, bits)),
    top = Math.max(...logs)
  return scaled(
    values.map((v, i) => (v ? Math.sign(Number(v)) * 2 ** (logs[i] - top) : 0)),
    top + step,
  )
}

/** 核を探せない式か、始点が臨界点でない設定。 */
export class UnsupportedFormula extends Error {}

/** 一つの式の反復を、桁数を選んで計算する道具。 */
class Formula {
  constructor(formula, z0, radius) {
    getParsedIteration(formula)
    if (!isAutonomousIteration(formula))
      throw new UnsupportedFormula('The formula must depend only on z and c (no n, zAt, zDelay or converge)')
    Object.assign(this, { formula, z0, radius })
    this.tools = new Map()
    this.analytic = this.isAnalytic()
    this.degree = this.localDegree()
  }

  // 桁数を 64 の倍数へそろえ、式の定数を求め直す回数を減らす。
  static round = (bits) => Math.ceil(bits / 64) * 64

  at(bits) {
    let found = this.tools.get(bits)
    if (!found) {
      if (this.tools.size > 8) this.tools.delete(this.tools.keys().next().value)
      const { evaluate } = fixedFormula(this.formula, bits, null, true)
      found = {
        step: (z, c) => evaluate({ z, c, n: 0, history: [] }),
        start: this.z0.map((v) => fixedPoint(v, 0, bits)),
      }
      this.tools.set(bits, found)
    }
    return found
  }

  // z から count 反復した点。途中で脱出するか、visit が false を返せば null を返す。
  run(z, c, count, bits, visit) {
    const { step } = this.at(bits),
      limit = fixedPoint(this.radius, 0, bits)
    for (let n = 0; n < count; n++) {
      z = step(z, c)
      if (!z || abs(z[0]) > limit || abs(z[1]) > limit || visit?.(z, n + 1) === false) return null
    }
    return z
  }

  // 一反復の微分。z と c のどちらで微分するかを選ぶ。
  slope(z, c, which) {
    const bits = SEARCH_BITS,
      { step } = this.at(bits),
      by = 1n << BigInt(bits - SEARCH_STEP)
    const columns = [0, 1].map((k) => {
      const [up, down] = [by, -by].map((move) => {
        const [u, v] = [z, c].map((point, i) =>
          point.map((value, j) => (i === which && j === k ? value + move : value)),
        )
        return step(u, v)
      })
      return up && down && sub(up, down)
    })
    return columns.every(Boolean) ? matrixOf(columns, bits, SEARCH_STEP - 1) : null
  }

  // 数点での微分がコーシー・リーマンの関係を満たせば、横の差分から縦の差分も決まる。
  isAnalytic() {
    return [
      [0.37, 0.53],
      [-0.61, 0.29],
      [0.43, -0.71],
      [-0.23, -0.47],
    ].every(([x, y]) => {
      const [z, c] = [
        [x, y],
        [y + 0.13, x - 0.17],
      ].map((point) => point.map((v) => fixedPoint(v, 0, SEARCH_BITS)))
      return [0, 1].every((which) => {
        const slope = this.slope(z, c, which)
        return slope && Math.hypot(slope.m[0] - slope.m[3], slope.m[1] + slope.m[2]) < 1e-9
      })
    })
  }

  // z0 での写像の次数 d（f(z0 + h) - f(z0) が h^d に比例する）。c によらず 2 以上なら臨界点になる。
  localDegree() {
    const bits = 2048,
      { step, start } = this.at(bits)
    const degrees = [
      [0.31, 0.22],
      [-0.57, 0.41],
    ].map((point) => {
      const c = point.map((v) => fixedPoint(v, 0, bits)),
        base = step(start, c)
      const [near, far] = [160, 80].map((k) => {
        const next = base && step([start[0] + (1n << BigInt(bits - k)), start[1]], c)
        return next ? sizeOf(sub(next, base), bits) : NaN
      })
      return (far - near) / 80
    })
    const degree = Math.round(degrees[0])
    return degrees.every((v) => Math.abs(v - degree) < 0.01) ? degree : NaN
  }

  // z0 の近くで f(z0 + h) - f(z0) ≈ K·h^d となる K の大きさ（log2）。
  bend(c, from) {
    const bits = 1024,
      { step, start } = this.at(bits),
      parameter = c.map((v) => rescale(v, from, bits)),
      base = step(start, parameter)
    return average((k) => sizeOf(sub(step(nudge(start, k, bits, 80), parameter), base), bits)) + 80 * this.degree
  }
}

// value(c, bits) を 0 にする c への一歩。刻みは 2^-step。
function newtonStep(tool, value, c, bits, step) {
  const base = value(c, bits)
  if (!base) return null
  const by = 1n << BigInt(bits - step),
    columns = []
  for (let k = 0; k < (tool.analytic ? 1 : 2); k++) {
    const moved = value(nudge(c, k, bits, step), bits)
    if (!moved) return null
    columns.push(sub(moved, base))
  }
  if (tool.analytic) columns.push([-columns[0][1], columns[0][0]])
  const move = tool.analytic ? ratio(base, columns[0], bits - step) : correction(columns, base, by)
  return move && { c: sub(c, move), size: sizeOf(move, bits), columns }
}

// 正則な式では、微分の列の一つ目が複素数の微分になる。
const ratio = (base, slope, bits) => (slope.some(Boolean) ? over(base, slope, bits) : null)
// 微分の列 columns（刻み by での差）から、base を 0 にする移動量を求める。
function correction([[p, r], [q, s]], base, by) {
  const det = p * s - q * r
  return det ? [s * base[0] - q * base[1], p * base[1] - r * base[0]].map((v) => (v * by) / det) : null
}

// 微分の大きさが 2^slope の所で、value を 0 にする c を求める。初めは同じ桁で繰り返し、近づいてからは一歩ごとに桁を倍にする。
// 位置の誤差は 2^-(slope + goal) になる。
function solve(tool, value, c, from, slope, goal, steps, reach) {
  const start = c,
    lift = Math.max(0, Math.ceil(slope))
  let bits = Formula.round(lift + 256),
    close = false
  c = c.map((v) => rescale(v, from, bits))
  for (let k = 0; k < steps && !close; k++) {
    const next = newtonStep(tool, value, c, bits, lift + 80)
    if (!next || !(next.size < 3)) return null
    c = next.c
    close = next.size < -(lift + 40)
    // 深い画角では、許すずれがこの段階の桁より細かい。丸めによる動きは、離れたものと扱わない。
    if (
      reach !== undefined &&
      sizeOf(
        c.map((v, i) => v - rescale(start[i], from, bits)),
        bits,
      ) > Math.max(reach, 16 - bits)
    )
      return null
  }
  if (!close) return null
  // 丸め誤差は微分の大きさだけ拡大されるので、その分の桁を足す。
  const widen = (known, next) => {
    const wide = Formula.round(lift + next + 64)
    c = c.map((v) => rescale(v, bits, wide))
    bits = wide
    return lift + known
  }
  let known = 64,
    last = null
  for (const next of digitsUpTo(goal)) {
    const sure = widen(known, next)
    last = newtonStep(tool, value, c, bits, sure + SLACK)
    if (!last || last.size > SLACK - sure) return null
    Object.assign(last, { bits, step: sure + SLACK })
    c = last.c
    known = next
  }
  if (known < goal) {
    // 全桁の計算は重いので、一度で済ませる。一つ前の微分は、残りの三分の一の桁まで正しい。
    const sure = widen(known, goal),
      base = value(c, bits)
    if (!base) return null
    const columns = last.columns.map((column) => column.map((v) => rescale(v, last.bits, bits))),
      move = tool.analytic
        ? ratio(base, columns[0], bits - last.step)
        : correction(columns, base, 1n << BigInt(bits - last.step))
    if (!move || sizeOf(move, bits) > SLACK - sure) return null
    c = sub(c, move)
  }
  return { c, bits }
}

// goal 桁へ届くまでに、二度ずつ計算して桁を倍にしていく途中の桁数。長い計算では、最後の一歩を残して三分の二で止める。
function digitsUpTo(goal) {
  const digits = []
  let next = goal
  if (goal > 1000) next = Math.ceil((2 * goal) / 3) + 2 * SLACK
  for (; next > 64; next = Math.ceil((next + SLACK) / 2)) digits.unshift(next)
  return digits
}

// 臨界点が、approach 反復の後に長さ cycle の反発する周期軌道へ落ちる c を探す。
function findLanding(tool, random, longest) {
  const bits = SEARCH_BITS,
    approach = 1 + Math.floor(random() * longest),
    cycle = 1 + Math.floor(random() * MAX_CYCLE)
  const width = 2 ** (1 + Math.floor(random() * 3)),
    first = [0, 1].map(() => fixedPoint((2 * random() - 1) * width, 0, bits))
  const value = (c, digits) => {
    const z = tool.run(tool.at(digits).start, c, approach, digits),
      end = z && tool.run(z, c, cycle, digits)
    return end && sub(end, z)
  }
  const found = solve(tool, value, first, bits, 0, 128, 60)
  if (!found) return null
  const c = found.c.map((v) => rescale(v, found.bits, bits)),
    { start } = tool.at(bits),
    points = [start]
  // 始点の近くへ戻る軌道は、始点を含む吸引する周期軌道か、短い周期の核のそばになる。
  if (!tool.run(start, c, approach + cycle, bits, (z) => sizeOf(sub(z, start), bits) > NEAREST / 2 && !!points.push(z)))
    return null
  const inZ = points.map((z) => tool.slope(z, c, 0)),
    inC = points.map((z) => tool.slope(z, c, 1))
  if (![...inZ.slice(1), ...inC].every(Boolean)) return null
  // n 番目の点での微分。周期軌道の上では、同じ値を繰り返す。
  const at = (n) => (n < approach ? n : approach + ((n - approach) % cycle))
  return { c: found.c, bits: found.bits, value, approach, cycle, at, inZ: (n) => inZ[at(n)], inC: (n) => inC[at(n)] }
}

// 相似形の大きさは、縦横を λ 倍して w -> w^d + c' に直したときの、c の一単位の幅。c と z での微分だけで決まる。
const depthOf = (inC, inZ, degree) => inC + inZ / (degree - 1)

// 周期軌道へ落ちる軌道の、c と z での微分。変換 w -> by.z·w + by.c で進める。sized は、その反復数を周期とする核の、微分と相似形の大きさの見積もり。
function motionOf(tool, landing) {
  const bend = tool.bend(landing.c, landing.bits),
    { inZ, inC } = landing
  const still = { m: [0, 0, 0, 0], exponent: -Infinity },
    same = { m: [1, 0, 0, 1], exponent: 0 }
  const advance = (state, by) => ({ c: plus(times(by.z, state.c), by.c), z: times(by.z, state.z) }),
    at = (n) => ({ z: inZ(n), c: inC(n) })
  const sized = ({ c, z }) => {
    const { mean, skew } = stretch(c)
    return { slope: mean, skew, depth: depthOf(mean, stretch(z).mean + bend, tool.degree) }
  }
  return { still, same, advance, at, sized }
}

// 核のまわりの相似形が 2^-depth 以下になる、最も短い周期を選ぶ。周期軌道の上では毎周同じ変換を繰り返すので、
// 2^k 周ぶんを一つの変換にまとめて進み、数百万の周期でも数十歩で届く。
function choosePeriod(tool, landing, depth, longest) {
  const { approach, cycle } = landing,
    { same, still, advance, at, sized } = motionOf(tool, landing)
  const reached = (state) => sized(state).depth >= depth + MARGIN
  let state = { c: landing.inC(0), z: same },
    n = 1
  for (; n < Math.max(depth < SHALLOW ? 2 : FIRST_PERIOD, approach); n++) state = advance(state, at(n))
  const leaps = [{ z: same, c: still }]
  for (let i = 0; i < cycle; i++) leaps[0] = advance(leaps[0], at(n + i))
  while (n + cycle * 2 ** leaps.length <= longest) leaps.push(advance(leaps.at(-1), leaps.at(-1)))
  for (let k = leaps.length - 1; k >= 0; k--) {
    const length = cycle * 2 ** k,
      next = n + length <= longest && advance(state, leaps[k])
    if (!next || reached(next)) continue
    state = next
    n += length
  }
  for (; n <= longest; n++) {
    if (reached(state)) return sized(state).skew < SKEW ? { period: n, slope: sized(state).slope } : null
    state = advance(state, at(n))
  }
  return null
}

// 深い核の周期を選び直す。見積もりと実際の大きさの差は、周期を周期軌道の長さで割った余りだけで決まるので、同じ余りの浅い核で測っておく。
// 返すのは、相似形の大きさが 2^-aim に最も近い周期と、その大きさ。測れなければ null。
function foresee(tool, landing, { period }, aim, longest) {
  const { approach, cycle } = landing,
    { same, advance, at, sized } = motionOf(tool, landing),
    turns = cycle * (tool.analytic ? 1 : 2),
    rough = choosePeriod(tool, landing, FORESEEN, longest)
  if (!rough) return null
  const sizes = function* (from, count) {
    let state = { c: landing.inC(0), z: same },
      n = 1
    for (; n < approach; n++) state = advance(state, at(n))
    let lap = at(n)
    for (let i = 1; i < cycle; i++) lap = advance(lap, at(n + i))
    for (let laps = Math.floor((from - n) / cycle); laps; laps = Math.floor(laps / 2)) {
      if (laps % 2) state = advance(state, lap)
      if (laps > 1) lap = advance(lap, lap)
    }
    n = from - ((from - approach) % cycle)
    for (; n < from + count; n++) {
      if (n >= from) yield { period: n, ...sized(state) }
      state = advance(state, at(n))
    }
  }
  const off = new Map()
  for (const { period: n, slope, depth } of sizes(rough.period, turns)) {
    const found = refine(tool, landing, { period: n, slope }, Number.isFinite, false, false)
    if (found) off.set(n % turns, found.depth - depth)
  }
  let best = null
  for (const { period: n, slope, skew, depth } of sizes(Math.max(rough.period, period - 2 * turns), 4 * turns)) {
    const error = off.get(n % turns)
    if (error === undefined || n > longest || skew >= SKEW) continue
    const one = { period: n, slope, depth: depth + error }
    if (!best || Math.abs(one.depth - aim) < Math.abs(best.depth - aim)) best = one
  }
  return best
}

// Misiurewicz 点 M のそばの c = M + d で、始点から period 反復した後の、始点からのずれを求める関数を返す。
// M の軌道はすぐに周期軌道へ落ちるので、そこからのずれ e は初め一次式 e' = A·e + B·d で進み、何周ぶんでもまとめて計算できる。
// 桁が要るのは、ずれが大きくなってからの残りの反復だけで、そこでも誤差の拡大が減るにつれて桁を減らせる。
// 返す関数は、d、2^-bits の単位、始点のずれ dz、途中の点を調べる visit を受け取る。
function follow(tool, landing, { c: near, bits: full }, period, slope) {
  const { approach, cycle, at } = landing,
    lift = Math.max(0, Math.ceil(slope)),
    last = approach + cycle - 1
  const points = [tool.at(full).start]
  for (let n = 0; n < last; n++) points.push(tool.at(full).step(points[n], near))
  // n 反復後の点を c で微分した大きさ（log2）。周期軌道の上では、一周ごとに同じ量だけ増える。
  const slopes = [-Infinity],
    settled = Math.min(period, approach + 4 * cycle)
  for (let n = 0, c = landing.inC(0); n < settled; n++) {
    if (n) c = plus(times(landing.inZ(n), c), landing.inC(n))
    slopes.push(stretch(c).mean)
  }
  const rate = (slope - slopes[settled]) / Math.max(1, period - settled),
    slopeAt = (n) => (n <= settled ? slopes[n] : slopes[settled] + rate * (n - settled))

  // 桁数ごとに、一次式で進める反復数 from と、その間の変換を一度だけ求める。
  const levels = new Map()
  const levelOf = (bits) => {
    let level = levels.get(bits)
    if (level) return level
    const digits = bits - lift + GUARD
    // d は 2^(8 - slope) まで動く。
    const from = Math.floor(settled + (slope - digits - 8 - slopes[settled]) / rate)
    if (!(rate > 0) || from <= last + cycle) level = { from: 0 }
    else {
      const wide = 2 * digits,
        h = digits + GUARD,
        work = Formula.round(wide + 2 * GUARD),
        { step } = tool.at(work),
        c = near.map((v) => rescale(v, full, work))
      const steps = points.map((point, n) => {
        if (!n) return null
        const z = point.map((v) => rescale(v, full, work)),
          base = step(z, c),
          slopesOf = (move) => [0, 1].map((k) => sub(move(k), base))
        return {
          z: bigMatrix(slopesOf((k) => step(nudge(z, k, work, h), c)), h - work, digits),
          c: bigMatrix(slopesOf((k) => step(z, nudge(c, k, work, h))), h - work, digits),
        }
      })
      // 一反復目の後から from 反復目まで。
      const then = (first, next) => ({ z: bigTimes(next.z, first.z, digits), c: bigPlus(bigTimes(next.z, first.c, digits), next.c, digits) })
      let whole = { z: bigMatrix([[1n, 0n], [0n, 1n]], 0, digits), c: bigMatrix([[0n, 0n], [0n, 0n]], 0, digits) },
        lap = whole
      for (let n = 1; n < approach; n++) whole = then(whole, steps[n])
      for (let n = approach; n <= last; n++) lap = then(lap, steps[n])
      for (let laps = Math.floor((from - approach) / cycle); laps; laps = Math.floor(laps / 2)) {
        if (laps % 2) whole = then(whole, lap)
        if (laps > 1) lap = then(lap, lap)
      }
      level = { from: from - ((from - approach) % cycle), whole }
    }
    levels.set(bits, level)
    return level
  }

  return (d, bits, dz = null, visit = null) => {
    const { from, whole } = levelOf(bits),
      // 反復 n で要る桁。その後に誤差が拡大される分だけ、初めほど多い。
      needed = (n) => Math.min(Formula.round(bits + GUARD), Formula.round(bits - lift + 2 * GUARD + Math.max(0, slope - slopeAt(n))))
    const offset = dz ?? [0n, 0n]
    let now = from ? needed(from) : Formula.round(bits + GUARD),
      z
    if (from) {
      const fine = Formula.round(bits + GUARD),
        { step, start } = tool.at(fine),
        first = step(start.map((v, i) => v + rescale(offset[i], bits, fine)), near.map((v, i) => rescale(v, full, fine) + rescale(d[i], bits, fine)))
      if (!first) return null
      const e = sub(first, points[1].map((v) => rescale(v, full, fine))),
        moved = [apply(whole.z, e, fine, now), apply(whole.c, d, bits, now)]
      z = points[at(from)].map((v, i) => rescale(v, full, now) + moved[0][i] + moved[1][i])
    } else z = tool.at(now).start.map((v, i) => v + rescale(offset[i], bits, now))
    const exact = Math.max(full, bits),
      parameter = near.map((v, i) => rescale(v, full, exact) + rescale(d[i], bits, exact))
    for (let n = from; n < period; ) {
      // 桁数は、一割ほど減らせるたびに切り替える。
      let end = n + 1
      const enough = now - Math.max(64, now >> 4)
      if (needed(period) > enough) end = period
      else {
        let high = period
        for (end = n + 1; end < high; ) {
          const middle = (end + high) >> 1
          if (needed(middle) > enough) end = middle + 1
          else high = middle
        }
      }
      const c = parameter.map((v) => rescale(v, exact, now)),
        offsetAt = n
      z = tool.run(z, c, end - n, now, visit && ((point, k) => visit(point, offsetAt + k, now)))
      if (!z) return null
      n = end
      if (n < period) {
        const next = needed(n)
        z = z.map((v) => rescale(v, now, next))
        now = next
      }
    }
    return sub(z, tool.at(now).start).map((v) => rescale(v, now, bits))
  }
}

// 桁数 digits の仮数と 2 の指数で持つ、二行二列の行列。列 [∂/∂x, ∂/∂y] から作る。
function bigMatrix([p, q], exponent, digits) {
  return trimmed([p[0], q[0], p[1], q[1]], exponent, digits)
}
function trimmed(m, exponent, digits) {
  const size = Math.max(...m.map((v) => logOf(v, 0)))
  if (size === -Infinity) return { m: [0n, 0n, 0n, 0n], exponent: 0 }
  const extra = Math.floor(size) - digits
  return extra > 0 ? { m: m.map((v) => v >> BigInt(extra)), exponent: exponent + extra } : { m, exponent }
}
const bigTimes = ({ m: a, exponent: x }, { m: b, exponent: y }, digits) =>
  trimmed(
    [a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3]],
    x + y,
    digits,
  )
const toExponent = (v, from, to) => (from >= to ? v << BigInt(from - to) : v >> BigInt(to - from))
function bigPlus(a, b, digits) {
  const top = (m) => Math.max(...m.m.map((v) => logOf(v, 0))) + m.exponent,
    low = Math.max(top(a), top(b)) - digits - 2
  if (low === -Infinity) return a
  // 大きいほうの桁より細かい部分は捨てる。
  const exponent = Math.floor(low)
  return trimmed(a.m.map((v, i) => toExponent(v, a.exponent, exponent) + toExponent(b.m[i], b.exponent, exponent)), exponent, digits)
}
// 行列を、2^-from が単位の点に掛け、2^-to を単位にして返す。
const apply = ({ m, exponent }, [x, y], from, to) =>
  [m[0] * x + m[1] * y, m[2] * x + m[3] * y].map((v) => rescale(v, from - exponent, to))

// 選んだ周期の核を、Misiurewicz 点のすぐそばから求める。最後の桁まで求める前に大きさを測り、accepts に合わなければやめる。
// later なら、長い桁が要る深い核は、残りの計算 work を付けて途中の桁で返す。certain は、そのときに分かっている桁。
function refine(tool, landing, { period, slope }, accepts, later, passes = slope > PASSED_GOAL * (tool.degree - 1) && passageKind(tool, landing.c, landing.bits, landing.approach, landing.cycle)) {
  // 周期軌道を回る部分をまとめて求めるときは、この点から核の見当が付くだけの桁で足りる。
  const lift = Math.max(0, Math.ceil(slope)),
    near = solve(tool, landing.value, landing.c, landing.bits, 0, passes ? lift + NEAR_DETAIL : 2 * lift + DETAIL + 4 * GUARD, 60, -100)
  if (!near) return null
  const along = follow(tool, landing, near, period, slope),
    // 途中で始点の近くへ戻るものは、短い周期の核か、深さの見積もりが合わない核になる。
    apart = (z, n, bits) => n === period || sizeOf(sub(z, tool.at(bits).start), bits) > NEAREST
  const from = Formula.round(lift + 256),
    zero = [0n, 0n]
  // 微分は周期が一つ延びるごとに大きくなるので、隣の核へ移らない範囲だけを許す。
  const first = solve(tool, along, zero, from, slope, 128, 40, 6 - slope)
  if (!first || !along(first.c, first.bits, null, apart)) return null
  const closing = (dz, dc, bits) => along(first.c.map((v, i) => rescale(v, first.bits, bits) + dc[i]), bits, dz),
    depth = measure(tool, closing, slope)
  if (!accepts(depth)) return null
  const goal = Math.max(128, Math.ceil(depth - slope) + DETAIL),
    usual = () => solve(tool, along, first.c, first.bits, slope, goal, 40),
    again = () => refine(tool, landing, { period, slope }, accepts, false, false),
    whole = ({ c, bits }) => ({ c: near.c.map((v, i) => rescale(v, near.bits, bits) + c[i]), bits })
  if (passes) {
    if (!(goal > PASSED_GOAL)) return again()
    const guess = solve(tool, along, first.c, first.bits, slope, GUESS, 40)
    if (guess && !tool.analytic && !isMapOutlined(tool, closing, whole(guess), slope, depth)) return null
    const work = function* (width) {
      const found = guess && (yield* homeward(tool, landing.approach, passes, near, along, guess, { period, slope }, goal + INNER_DETAIL, width))
      return found ? { period, ...whole(found), depth } : again()
    }
    return later ? { period, ...whole(first), depth, certain: slope + 64, work } : runHere(work())
  }
  const found = usual()
  if (!found) return null
  const { c, bits } = whole(found)
  if (depth < DISCS && !(roundness(tool, c, bits, period, slope, depth) < ROUND)) return null
  const end = (dz, dc, digits) => along(found.c.map((v, i) => rescale(v, bits, digits) + dc[i]), digits, dz)
  if (!tool.analytic && !isOutlined(tool, end, c, bits, { period, slope }, depth)) return null
  return { period, c, bits, depth }
}

// 長い桁が要る深い核を、周期軌道を回る部分をまとめて求める。返すのは solve と同じく、near からのずれ。扱えない条件では null。
function* homeward(tool, approach, kind, near, along, guess, { period, slope }, goal, width) {
  const lift = Math.max(0, Math.ceil(slope)),
    { cycle } = kind,
    enter = approach + ((period - approach) % cycle)
  const trail = (back) => {
    let passed = null
    along(guess.c, guess.bits, null, (point, n, scale) => {
      if (n === period - back * cycle) passed = { point, bits: scale }
      return true
    })
    return passed
  }
  // 結果の桁は、もとの見当の桁に、周期軌道へ近づく分を足したところまで正しい。余分に残す桁に足りるように、少ない桁で一度求めておく。
  let last = guess
  for (const digits of [INNER_DETAIL + GUESS, goal + GUARD]) {
    const bits = Formula.round(lift + digits),
      passed = yield* passingHome(tool, {
        near: near.c,
        from: near.bits,
        guess: last.c.map((v) => rescale(v, last.bits, bits)),
        enter,
        kind,
        count: (period - enter) / cycle,
        digits,
        bits,
        trail,
      }, width)
    if (!passed) return null
    last = { c: sub(passed.c, near.c.map((v) => rescale(v, near.bits, bits))), bits }
  }
  return last
}

// 核のまわりの相似形の大きさを、c と z を少しずらした軌道から測り直す。
// end は、始点のずれ、c のずれ、桁数を受け取り、一周期後のずれを返す。
function measure(tool, end, slope) {
  const { degree } = tool,
    lift = Math.max(0, Math.ceil(slope)),
    bits = Formula.round(lift + 256),
    zero = [0n, 0n],
    base = end(zero, zero, bits)
  // どちらのずれも、一周期後に 2^-64 から 2^-128 ほど動く大きさにする。
  const inC = lift + 128,
    inZ = Math.ceil((lift + 64) / degree)
  const moved = (dz, dc) => {
    const next = base && end(dz, dc, bits)
    return next ? sizeOf(sub(next, base), bits) : NaN
  }
  // 解析的な式では、縦と横の拡大率が等しい。
  const size = tool.analytic ? (one) => one(0) : average
  return depthOf(
    size((k) => moved(zero, nudge(zero, k, bits, inC))) + inC,
    size((k) => moved(nudge(zero, k, bits, inZ), zero)) + degree * inZ,
    degree,
  )
}

const after = (time) => {
  const until = performance.now() + time
  return () => performance.now() >= until
}

// 種から決まる乱数。同じ種なら同じ核になる。
function randomFrom(seed) {
  let state = (Math.floor(Math.abs(seed)) * 2654435761 + 1) >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32
  }
}

// 画面を分けて調べる区画の一辺の数。粗い区画ほど、大きい相似形が見つかる。図形の大部分が入る広い画角で
// 見つからないときだけ、さらに細かく分ける。深い画角では、範囲を広げるほうが早い。
const GRIDS = [[1, 3, 6], [12], [24]]
// より近いものを探し直すときの分け方。
const FINE = [1, 3, 6, 12]
// 図形の大部分が入る広い画角の倍率（log2）。ほとんどの点がすぐ発散するので、細かく分けても軽い。
const BROAD = 3
// 画面の広さの 2^-FINEST 倍より近い核は、小さすぎるので調べない。
const FINEST = 24
// 一つの点から調べる核の数、比べるために集める相似形の数、一つの画角で核を求める回数の上限。
const TRIES = 4,
  ENOUGH = 16,
  MOST = 200
// 相似形が二つ見つかった後は、周期と桁数の積の合計がこれを超えたら打ち切る。
const HEAVY = 2e7
// 一つの画角を調べる時間の目安（ミリ秒）と、その間に一周期を計算する回数。どれだけ重い式でも SHORTEST までの周期は調べる。
const SURVEY_TIME = 1000,
  SURVEY_RUNS = 200,
  SHORTEST = 60
// 最も近いものを選ぶときに比べる、大きさの差（log2）。画面で見えないほど小さい相似形は、中心の近くに限りなくあるので比べない。
const COMPARABLE = 6
// 全体が見えているとみなす、相似形と画面の大きさの差（log2）。4 倍に拡大した画角から、約 11 倍に縮小した画角まで。
// z^2 + c では、相似形に付いた小さな核は大きくても 1/53（2^-5.7）ほどなので、元の相似形と同時にはこの範囲に入らない。
const CROPPED = 2,
  REDUCED = 3.5
// より近いものを探し直す回数の上限。
const CLOSER = 8
// 図形の全体や、その大きな一部を、相似形として扱わない（2^-LEAST より大きい核を除く）。
const LEAST = 3
// 相似形の中での、微分の相対的な変化。くびれのある相似形では 0 に近く、親の円に付いた円では 1 に近い。
const ROUND = 0.5
// 相似形の輪郭を確かめるときに、内側と外側で軌道を追う周期の数と、外側にあるべき向きの数（8 方向のうち）。
// 外側は、移動先で設定する反復回数（miniCopies.mjs の TURNS 周期ぶん）までに脱出すれば見える。
const INSIDE_TURNS = 12,
  OUTSIDE_TURNS = 50,
  OUTLINE = 6,
  // 一周期分の写像だけで調べるときに、相似形から離れたとみなす大きさ。
  MAP_ESCAPE = 2 ** 10,
  // 相似形から離れた後、これだけ反復しても脱出しない点は、ほかの図形の内側にある。
  BURIED = 5000
// 画面の外を探すときに広げる範囲（倍率 2^-WIDEST まで）。
const WIDEST = 3
// 相似形の全体が上下に収まる、画面の高さ / 幅。
const UPRIGHT = 0.625
// 倍率を変えずに見せられる、相似形と画面の大きさの差（log2）。画面からはみ出すものより、小さめのものを広く許す。
const LARGER = 0.3,
  SMALLER = 1.3
// 倍率に合うものを探す回数と時間（ミリ秒）の上限。超えたら、それまでで最も近い大きさのものを使う。
const ATTEMPTS = 30,
  PATIENCE = 1500
// これより大きい相似形（2^-FEWEST）は数が少なく、何度選んでも同じものになる。
const FEWEST = 10
// 場所の種類を増やすため、周期軌道へ落ちるまでの反復数を広く取る。
const SPREAD = 8
// 最も近いものを探すときの周期の上限。長い周期では探索にも描画にも時間がかかる。
const LONGEST = 5000
// ランダムに選ぶときの周期の上限。描画の軽い短い周期で届かない深さでは、次の上限まで延ばす。
const PERIODS = [2000, 10_000]
// 深さ（log2）に対する周期の上限。一反復で深くなる量が小さい所ほど、長い周期が要る。
const longestAt = (depth) => Math.max(PERIODS.at(-1), Math.ceil(2 * depth))
// 大きさの合わない深い核をこれだけ見送るごとに、許す差を 1（log2）ずつ広げる。
const WIDENING = 16
// 範囲から外れた核が続いたときに、時間の上限を過ぎても作り直す回数。深い核は一つ作るだけで上限を過ぎる。
const RETRIES = 8
// 周期を見積もるために集める場所の数（上限を選ぶときと、目安を示すとき）と、その時間（ミリ秒）。一つも見つからないうちは PATIENCE まで続ける。
const FEW_PLACES = 10,
  PLACES = 40,
  SAMPLING_TIME = 400

// 小さい整数に収まるように、2^shift で割って倍精度にする。
const near = (v, shift) => Number(shift > 0 ? v >> BigInt(shift) : v)

// 倍率 depth の画面を調べるときに、点をずらす量（2^-step）と桁数。
const finestOf = (depth) => {
  const step = Math.ceil(depth) + FINEST + 40
  return { step, bits: Formula.round(step + 96) }
}

// 画面の中の点は、しばらくは同じ軌道をたどる。中心の軌道と、c による微分だけで全体を表せる反復数 n まで、一度に進める。
// 返す at は、中心から offset（2^-bits 単位）だけ離れた点の、n 反復後の値を求める。
function together(tool, center, from, depth, longest) {
  const { bits } = finestOf(depth),
    { step: next, start } = tool.at(bits),
    limit = fixedPoint(tool.radius, 0, bits),
    base = center.map((v) => rescale(v, from, bits)),
    // 画面の全体を囲むひし形の頂点。
    far = Math.floor(depth) - 2,
    points = (tool.analytic ? [0] : [0, 1]).map((k) => [1n, -1n].map((sign) => base.map((v, i) => (i === k ? v + sign * (1n << BigInt(bits - far)) : v))))
  let n = 0,
    z = start,
    columns = [[0n, 0n], [0n, 0n]],
    pairs = points.map(() => [start, start])
  while (n < longest) {
    const middle = next(z, base)
    if (!middle || abs(middle[0]) > limit || abs(middle[1]) > limit) break
    const ends = pairs.map((pair, k) => pair.map((one, i) => next(one, points[k][i])))
    if (!ends.flat().every(Boolean)) break
    const straight = ends.every(([up, down]) => {
      const bend = up.map((v, i) => v + down[i] - 2n * middle[i])
      return sizeOf(bend, bits) < sizeOf(sub(up, down), bits) - LINEAR
    })
    if (!straight) break
    pairs = ends
    columns = pairs.map(([up, down]) => sub(up, down))
    if (tool.analytic) columns.push([-columns[0][1], columns[0][0]])
    z = middle
    n++
  }
  // 分かれ始めてからも、点どうしの開きが z0 までの距離よりずっと小さい間は、どの点にも核の候補は現れない。
  const reaches = (most) => {
    let middle = z,
      spread = pairs.flat()
    for (let k = n + 1; k <= most; k++) {
      middle = next(middle, base)
      if (!middle || abs(middle[0]) > limit || abs(middle[1]) > limit) return true
      spread = spread.map((one, i) => next(one, points[i >> 1][i % 2]))
      if (!spread.every(Boolean)) return true
      const apart = Math.max(...spread.map((one) => sizeOf(sub(one, middle), bits)))
      if (apart > sizeOf(sub(middle, start), bits) - APART) return true
    }
    return false
  }
  const shift = BigInt(bits - far + 1),
    [p, q] = columns
  return { n, bits, reaches, at: ([x, y]) => z.map((v, i) => v + ((p[i] * x + q[i] * y) >> shift)) }
}

// c の軌道から、周期 n の核までの距離の見積もり |z_n - z0| / |dz_n/dc| が、それまでで最も短くなる n を順に返す。
// shared は、画面の中心から offset だけ離れた c までに共通する、初めの軌道。
function* approaches(tool, c, from, depth, longest, shared = null, offset = null) {
  const { step, bits: full } = finestOf(depth),
    exact = c.map((v) => rescale(v, from, full)),
    sides = tool.analytic ? [0] : [0, 1],
    exactMoved = sides.map((k) => nudge(exact, k, full, step)),
    begin = shared?.n ?? 0
  let bits, next, start, limit, base, moved, coarse
  const use = (digits) => {
    bits = digits
    ;({ step: next, start } = tool.at(bits))
    limit = fixedPoint(tool.radius, 0, bits)
    base = exact.map((v) => rescale(v, full, bits))
    moved = exactMoved.map((point) => point.map((v) => rescale(v, full, bits)))
    coarse = Math.max(0, bits - 1000)
  }
  use(full)
  let z = begin ? shared.at(offset) : start,
    others = sides.map((k) => (begin ? shared.at(nudge(offset, k, full, step)) : start)),
    least = Infinity,
    last = begin,
    shift = 0
  for (let n = begin + 1; n <= longest; n++) {
    const before = [z, others]
    z = next(z, base)
    if (!z || abs(z[0]) > limit || abs(z[1]) > limit) return
    others = others.map((other, i) => next(other, moved[i]))
    if (!others.every(Boolean)) return
    // 差は反復とともに大きくなるので、倍精度に収まる桁を追いかける。
    let size
    for (;;) {
      size =
        others.reduce((sum, other) => sum + Math.hypot(near(other[0] - z[0], shift), near(other[1] - z[1], shift)), 0) /
        sides.length
      if (size < 2 ** 500) break
      shift += 400
    }
    while (shift && size < 2 ** 60) {
      shift = Math.max(0, shift - 400)
      size =
        others.reduce((sum, other) => sum + Math.hypot(near(other[0] - z[0], shift), near(other[1] - z[1], shift)), 0) /
        sides.length
    }
    const slope = Math.log2(size) + shift - bits + step
    // 軌道の誤差は c のずれとみなせるので、微分が大きいほど少ない桁で足りる。z0 の近くへ戻ると微分が小さくなり、また桁が要る。
    const needed = tool.analytic && slope > 0 ? Formula.round(Math.max(192, full - Math.floor(slope))) : full
    if (needed > bits) {
      const [oldZ, oldOthers] = before,
        old = bits
      use(Math.min(full, needed + 64))
      z = oldZ.map((v) => rescale(v, old, bits))
      others = oldOthers.map((other) => other.map((v) => rescale(v, old, bits)))
      shift = 0
      n--
      continue
    }
    // 差が大きくなると、微分の見積もりに使えない。
    if (slope - step > -16) return
    // 倍精度の範囲より近くへ戻ったときだけ、時間のかかる正確な大きさを求める。
    const back = Math.hypot(near(z[0] - start[0], coarse), near(z[1] - start[1], coarse))
    const distance = (back > 2 ? Math.log2(back) + coarse - bits : sizeOf(sub(z, start), bits)) - slope
    if (distance < least) {
      least = distance
      last = n
      yield { period: n, slope, distance }
    } else if (n > 4 * last + 200) return // 吸引される軌道では、もう近づかない。
    if (needed < bits - Math.max(128, bits >> 3)) {
      const old = bits
      use(needed + 64)
      z = z.map((v) => rescale(v, old, bits))
      others = others.map((other) => other.map((v) => rescale(v, old, bits)))
      shift = 0
    }
  }
}

// c の近くにある周期 period の核を求める。相似形でないか、2^-smallest より小さければ null を返す。
function settle(tool, c, from, { period, slope }, reach, smallest = Infinity) {
  const value = (point, bits, dz = [0n, 0n]) => {
    const { start } = tool.at(bits),
      end = tool.run(start.map((v, i) => v + dz[i]), point, period, bits)
    return end && sub(end, start)
  }
  const first = solve(tool, value, c, from, slope, 128, 24, reach)
  if (!first) return null
  const depth = measure(tool, (dz, dc, bits) => value(first.c.map((v, i) => rescale(v, first.bits, bits) + dc[i]), bits, dz), slope)
  if (!(depth >= LEAST && depth <= smallest && depth < Infinity)) return null
  if (!(roundness(tool, first.c, first.bits, period, slope, depth) < ROUND)) return null
  const found = solve(tool, value, first.c, first.bits, slope, Math.max(128, Math.ceil(depth - slope) + DETAIL), 24)
  if (!found || !isFirstReturn(tool, found.c, found.bits, period, slope, depth)) return null
  const end = (dz, dc, bits) => value(found.c.map((v, i) => rescale(v, found.bits, bits) + dc[i]), bits, dz)
  if (!tool.analytic && !isOutlined(tool, end, found.c, found.bits, { period, slope }, depth)) return null
  return { period, c: found.c, bits: found.bits, depth }
}

// 中心のそばは脱出せず、相似形の外側はほとんどの向きで脱出するか。
// 折り返しのある式では、図形の内側に埋もれた核や、相似形が細く引き伸ばされた核もあり、中央に移動しても形が見えない。
// end は measure と同じく、始点のずれ、c のずれ、桁数から、一周期後のずれを返す。
function isOutlined(tool, end, c, from, { period, slope }, depth) {
  const full = Formula.round(Math.ceil(depth) + 192),
    size = Math.floor(depth),
    base = c.map((v) => rescale(v, from, full))
  const stays = (distance, turn, turns) => {
    const angle = ((turn + 0.25) / 8) * 2 * Math.PI,
      offset = [Math.cos(angle), Math.sin(angle)].map((v) =>
        fixedPoint(v * distance * 2 ** (size - depth), -size, full),
      ),
      point = base.map((v, i) => v + offset[i])
    let gap = [0n, 0n],
      bits = full
    for (let n = 0; n < turns; n++) {
      // 始点から離れるほど、次の一周期に要る桁は減る。相似形から離れた後は、わずかな桁で足りる。
      const away = tool.degree * sizeOf(gap, bits)
      if (away <= 4 - slope) gap = end(gap, offset, bits)
      else {
        const next = Math.min(bits, Formula.round(Math.max(256, 128 - Math.floor(away)))),
          { start } = tool.at(next),
          z = tool.run(
            start.map((v, i) => v + rescale(gap[i], bits, next)),
            point.map((v) => rescale(v, full, next)),
            period,
            next,
          )
        gap = z && sub(z, start)
        bits = next
      }
      if (!gap) return false
    }
    return true
  }
  return looksOutlined(stays)
}

// stays は、中心からの距離（相似形の大きさに対する比）、向き、周期の数から、脱出しないかを返す。
function looksOutlined(stays) {
  let outside = 0
  for (let turn = 0; turn < 8 && outside + 8 - turn >= OUTLINE; turn++) if (!stays(4, turn, OUTSIDE_TURNS)) outside++
  if (outside < OUTLINE) return false
  for (let turn = 0; turn < 8; turn++) if (!stays(0.1, turn, INSIDE_TURNS)) return false
  return true
}

// isOutlined と同じことを、一周期分の写像 u → Z·φ(u) + C·δ だけで調べる（u は始点からのずれ、δ は c のずれ）。深い相似形では、ほかの項は効かない。
// φ は始点の次の点の動きで、u の degree 乗に比例する。Z と C は、end で少しずらした軌道から求める。相似形から離れた点の続きは、短い軌道で追う。
function isMapOutlined(tool, end, { c, bits: from }, slope, depth) {
  const { degree } = tool,
    bits = Formula.round(Math.max(0, Math.ceil(slope)) + 256),
    few = 1024,
    small = 100,
    { step, start } = tool.at(few),
    parameter = c.map((v) => rescale(v, from, few)),
    still = step(start, parameter)
  const read = (v, scale) => Number(rescale(v, scale, 200)) * 2 ** -200,
    bend = (u) => {
      const to = step(start.map((v, i) => v + fixedPoint(u[i], -small, few)), parameter)
      return to && sub(to, still).map((v) => read(v << BigInt(degree * small), few))
    }
  // 横と、斜めへのずれ。
  const ways = [[1, 0], [0.6, 0.8]],
    zero = [0n, 0n],
    base = end(zero, zero, bits),
    inC = Math.ceil(slope) + 128,
    inZ = Math.ceil((Math.max(0, slope) + 64) / degree),
    // u を 2^-unit、δ を 2^-size を単位にそろえると、どちらの係数もほぼ 1 になる。
    unit = Math.round(depth - slope),
    size = Math.floor(depth)
  const moved = (way, by, inParameter, lift) => {
    const move = way.map((v) => fixedPoint(v, -by, bits)),
      next = base && end(...(inParameter ? [zero, move] : [move, zero]), bits)
    return next && sub(next, base).map((v) => read(rescale(v, 0, lift), bits))
  }
  const inverse = ([p, q]) => {
    const size = p[0] * q[1] - p[1] * q[0]
    return [q[1] / size, -q[0] / size, -p[1] / size, p[0] / size]
  }
  // 列 to へ移る行列。from の列は、そのときのずれ。
  const matrix = (to, [a, b, p, q]) => [to[0][0] * a + to[1][0] * p, to[0][0] * b + to[1][0] * q, to[0][1] * a + to[1][1] * p, to[0][1] * b + to[1][1] * q]
  const bent = ways.map(bend),
    byZ = ways.map((way) => moved(way, inZ, false, degree * inZ - unit * (degree - 1))),
    byC = ways.map((way) => moved(way, inC, true, inC + unit - size))
  if (![...bent, ...byZ, ...byC].every(Boolean)) return false
  const Z = matrix(byZ, inverse(bent)),
    C = matrix(byC, inverse(ways)),
    apply = (m, v) => [m[0] * v[0] + m[1] * v[1], m[2] * v[0] + m[3] * v[1]]
  const coil = coilOf({ formula: tool.formula, start: tool.z0, c, bits: from })
  if (!coil || ![...Z, ...C].every(Number.isFinite)) return false
  const stays = (distance, turn, turns) => {
    const angle = ((turn + 0.25) / 8) * 2 * Math.PI,
      add = apply(C, [Math.cos(angle), Math.sin(angle)].map((v) => v * distance * 2 ** (size - depth)))
    let u = [0, 0]
    for (let n = 0; n < turns; n++) {
      u = apply(Z, bend(u) ?? [Infinity, Infinity]).map((v, i) => v + add[i])
      if (Math.hypot(...u) < MAP_ESCAPE) continue
      const away = Math.ceil(unit) + 64
      return !escapesFrom(coil, u.map((v) => fixedPoint(v, -unit, away)), away, tool.radius, BURIED)
    }
    return true
  }
  return looksOutlined(stays)
}

// 周期の約数で、すでに始点へ戻っていないか。相似形の大きさよりずっと小さく c を動かしたときの動きと比べる。
function isFirstReturn(tool, c, bits, period, slope, depth) {
  // 途中で始点の近くへ一度も戻らなければ、少ない桁だけで分かる。
  const few = Formula.round(Math.max(0, Math.ceil(slope)) + 128)
  if (few < bits) {
    const { start } = tool.at(few)
    const apart = (z, n) => period % n !== 0 || sizeOf(sub(z, start), few) > NEAREST
    if (tool.run(start, c.map((v) => rescale(v, bits, few)), period >> 1, few, apart)) return true
  }
  const { start } = tool.at(bits),
    near = nudge(c, 0, bits, Math.ceil(depth) + DETAIL / 2)
  let z = start,
    other = start
  const { step } = tool.at(bits)
  for (let n = 1; n <= period / 2; n++) {
    z = step(z, c)
    other = step(other, near)
    if (!z || !other) return false
    if (period % n === 0 && sizeOf(sub(z, start), bits) < sizeOf(sub(other, z), bits)) return false
  }
  return true
}

// 相似形の幅だけ c を動かしたときの、c と z での微分の相対的な変化。
function roundness(tool, c, from, period, slope, depth) {
  const { degree } = tool,
    lift = Math.max(0, Math.ceil(slope), Math.ceil(depth)),
    bits = Formula.round(lift + 320),
    { start } = tool.at(bits),
    by = Math.ceil(depth) + 30,
    inZ = Math.ceil((Math.max(0, slope) + 64) / degree)
  c = c.map((v) => rescale(v, from, bits))
  const run = (z, point) => tool.run(z, point, period, bits),
    base = run(start, c),
    bent = base && run(nudge(start, 0, bits, inZ), c)
  if (!bent) return NaN
  let most = 0
  for (const k of tool.analytic ? [0] : [0, 1]) {
    const points = [nudge(c, k, bits, by), nudge(c, k, bits, by).map((v, i) => 2n * c[i] - v)]
    const [up, down] = points.map((point) => run(start, point)),
      [upBent, downBent] = points.map((point) => run(nudge(start, 0, bits, inZ), point))
    if (![up, down, upBent, downBent].every(Boolean)) return NaN
    const sum = up.map((v, i) => v + down[i] - 2n * base[i])
    const inC = sizeOf(sum, bits) - sizeOf(sub(up, down), bits),
      inBend = sizeOf(sub(sub(upBent, up), sub(downBent, down)), bits) - 1 - sizeOf(sub(bent, base), bits)
    most = Math.max(most, 2 ** (inC + by - depth) + 2 ** (inBend + by - depth))
  }
  return most
}

// 画面の中の相似形を集める。apart は、画面の中心からの距離（画面の半幅が 1）。
// most は画面に共通の軌道で、longest はそこから分かれた後で、許す反復数。
function survey(tool, center, from, { depth, sides, most, longest, smallest = Infinity, until, sets, settled }) {
  const bits = Math.max(from, Math.ceil(depth) + 64),
    middle = center.map((v) => rescale(v, from, bits)),
    whole = Math.floor(depth),
    // 画面の半幅は 2^(1 - depth)。
    half = sides.map((side) => fixedPoint(side * 2 ** (1 + whole - depth), -whole, bits))
  const place = (v, k) => middle[k] + ((half[k] * BigInt(Math.round(v * 2 ** 32))) >> 32n)
  const found = [],
    shared = together(tool, middle, bits, depth, most),
    // 共通の軌道の途中で戻ってくる核は、中心の軌道だけで見つかる。
    early = []
  for (const seed of approaches(tool, middle, bits, depth, shared.n))
    if (seed.distance <= 1.5 - depth) early.push({ ...seed, c: middle, cell: 1 - depth })
  const reached = shared.reaches(shared.n + longest)
  let work = 0
  for (const grids of sets) {
    const seeds = [...early]
    for (const grid of reached ? grids : []) {
      const cell = 1 - depth - Math.log2(grid)
      for (let i = 0; i < grid * grid && performance.now() < until; i++) {
        const c = [i % grid, Math.floor(i / grid)].map((v, k) => place((2 * v + 1) / grid - 1, k))
        let tries = 0
        const offset = c.map((v, k) => rescale(v - middle[k], bits, shared.bits))
        for (const seed of approaches(tool, c, bits, depth, shared.n + longest, shared, offset)) {
          if (seed.distance > cell + 0.5) continue
          seeds.push({ ...seed, c, cell })
          if (++tries === TRIES) break
        }
      }
    }
    // 周期の短い核ほど、まわりの相似形が大きい。
    seeds.sort((a, b) => a.period - b.period)
    let runs = 0
    for (const seed of seeds) {
      if (found.length >= ENOUGH || runs >= MOST || performance.now() > until || (found.length > 1 && work > HEAVY))
        break
      // 求めた核がこの点の見積もりと同じ距離にあれば、同じ核とみなす。
      const known = found.some((one) => {
        const gap = one.c.map((v, i) => rescale(v, one.bits, bits) - seed.c[i])
        return one.period === seed.period && Math.abs(sizeOf(gap, bits) - seed.distance) < 1
      })
      if (known) continue
      runs++
      work += seed.period * bits
      const one = settled(seed, bits, seed.cell + 2, smallest)
      if (!one) continue
      const at = one.c.map((v, i) => Number(((rescale(v, one.bits, bits) - middle[i]) << 40n) / half[i]) / 2 ** 40),
        apart = Math.hypot(...at)
      if (Math.max(...at.map(Math.abs)) > 1) continue
      if (!found.some((other) => other.period === one.period && Math.abs(other.apart - apart) < 2 ** -20))
        found.push({ ...one, apart })
    }
    if (found.length) break
  }
  return found
}

// 調べる範囲を倍率（log2）で返す。深い所では一度に大きく広げ、図形の全体に近づいたら少しずつ広げる。
function* widening(depth) {
  let view = depth
  for (let step = 2; view > BROAD; step *= 2) {
    yield view
    view = Math.max(view - step, Math.min(view - 0.5, BROAD - 1))
  }
  for (; view > -WIDEST; view--) yield view
}

// 一つの画角を SURVEY_TIME ほどで調べられる周期。一反復の重さは式と桁数で百倍以上違うので、実際に測る。
function affordablePeriod(tool, depth) {
  const bits = Formula.round(Math.max(0, depth) + 256),
    { step } = tool.at(bits),
    // 下位の桁まで埋まった、発散しない大きさの点。
    [z, c] = [7n, 11n].map((d) => [(3n << BigInt(bits)) / d, (2n << BigInt(bits)) / (d + 2n)])
  let least = Infinity
  // 始めの数回は、コードの最適化が済んでいないので遅い。
  for (let batch = 0; batch < 8; batch++) {
    const began = performance.now()
    // 同じ値では前の結果が使い回されるので、少しずつ変える。
    for (let n = 1; n <= 16; n++) {
      const by = BigInt(16 * batch + n) << BigInt(bits - 20)
      step([z[0] + by, z[1] - by], c)
    }
    least = Math.min(least, (performance.now() - began) / 16)
  }
  return Math.max(SHORTEST, Math.floor(SURVEY_TIME / (SURVEY_RUNS * Math.max(least, 1e-4))))
}

// 画面の中央に、いま全体が見えている相似形。なければ null。
function shownAt(tool, center, bits, depth, longest) {
  const quarter = -1 - depth
  let tries = 0
  for (const seed of approaches(tool, center, bits, depth, longest)) {
    if (seed.distance > quarter) continue
    // これより短い周期の核がすぐそばにいくつもある点では、全体が見えている相似形はない。
    if (++tries > TRIES) return null
    const one = settle(tool, center, bits, seed, quarter + 1)
    if (!one || Math.abs(one.depth - depth) > CROPPED) continue
    const apart = sizeOf(
      one.c.map((v, i) => v - rescale(center[i], bits, one.bits)),
      one.bits,
    )
    if (apart < quarter) return { ...one, centered: apart < quarter - 4 }
  }
  return null
}

/**
 * 画面の中心に最も近い相似形の核を一つ返す。全体が見える大きさの相似形の核が画面の中にあれば、より近くに小さな核があっても、それを返す。
 * centered は、すでに中央にあることを表す。
 * center は 2^-bits を単位とした整数の組、depth は倍率（log2）、aspect は画面の高さ / 幅、longest は許す周期の上限。
 */
export function findNearestNucleus({
  formula,
  center,
  bits,
  depth,
  aspect = 1,
  z0 = [0, 0],
  radius = 4,
  longest = LONGEST,
}) {
  const tool = criticalFormula(formula, z0, radius),
    // ランダムな移動で選んだ、周期の長いものも見分ける。
    most = Math.max(longest, longestAt(depth)),
    fitted = depth + shrinkage(aspect),
    shown = shownAt(tool, center, bits, fitted, most)
  if (shown) return shown
  // 範囲を変えて調べ直すときに、同じ核を求め直さない。
  const kept = []
  const settled = (seed, from, reach, smallest) => {
    const apart = (one) => sizeOf(one.c.map((v, i) => rescale(v, one.bits, from) - seed.c[i]), from),
      same = kept.find((one) => one.period === seed.period && Math.abs(apart(one) - seed.distance) < 2 ** -10)
    if (same) return same.depth <= smallest && apart(same) <= reach ? same : null
    const one = settle(tool, seed.c, from, seed, reach, smallest)
    if (one) kept.push(one)
    return one
  }
  const until = performance.now() + SURVEY_TIME
  let affordable = Math.min(longest, affordablePeriod(tool, depth))
  const look = (view, options) => {
    // 時間のかかる式では、範囲を変えるたびに、調べる周期と時間を短くする。
    const late = performance.now() > until
    if (late) affordable = Math.min(affordable, Math.max(SHORTEST, affordable >> 2))
    return survey(tool, center, bits, {
      ...options,
      depth: view,
      most,
      settled,
      longest: affordable,
      until: performance.now() + (late ? SURVEY_TIME / 4 : SURVEY_TIME),
    })
  }
  const nearest = (found) => found.reduce((best, one) => (one.apart < best.apart ? one : best))
  // 画面の中に相似形がなければ、見つかるまで範囲を広げる。
  for (const view of widening(depth)) {
    const found = look(view, { sides: [1, aspect], sets: view < BROAD ? GRIDS : GRIDS.slice(0, 1) })
    if (!found.length) continue
    // 中央から外れていても、全体が見えている相似形を、まわりの小さな核より優先する。
    const whole = view === depth ? found.filter((one) => one.depth >= fitted - CROPPED && one.depth <= fitted + REDUCED) : []
    if (whole.length) return nearest(whole)
    const smallest = Math.max(view, Math.min(...found.map((one) => one.depth))) + COMPARABLE,
      similar = found.filter((one) => one.depth <= smallest)
    // 広い範囲では大きいものから集めるので、近くのものを見落とす。候補までの距離に範囲を縮め、より近いものがなくなるまで調べる。
    let best = nearest(similar)
    // ちょうど中心にあれば（距離 0）、より近いものはない。
    for (let within = view - Math.log2(best.apart), tries = 0; best.apart > 0 && tries < CLOSER; tries++) {
      const close = look(within, { sides: [1, 1], sets: [performance.now() < until ? FINE : GRIDS[0]], smallest })
      if (!close.length || nearest(close).apart > 0.95) break
      best = nearest(close)
      within -= Math.log2(best.apart)
    }
    return best
  }
  // 図形から遠く離れた画面では、図形の全体から集めた相似形のうち最も近いものを選ぶ。
  let best = null,
    tries = 0
  for (const one of findNuclei({
    formula,
    z0,
    radius,
    longest,
    depth: FEWEST,
    approach: SPREAD,
    stop: after(PATIENCE),
  })) {
    const gap = sizeOf(
      one.c.map((v, i) => v - rescale(center[i], bits, one.bits)),
      one.bits,
    )
    if (!best || gap < best.gap) best = { ...one, gap }
    if (++tries === ATTEMPTS) break
  }
  return best
}

function criticalFormula(formula, z0, radius) {
  const tool = new Formula(formula, z0, radius)
  if (!(tool.degree >= 2))
    throw new UnsupportedFormula(
      `z0 = ${z0.join(', ')} is not an exact critical point of the formula for every c; set z0 to a zero of its z-derivative`,
    )
  return tool
}

/**
 * 相似形が 2^-depth 以下の大きさになる核を、順に返す。
 * 返す値は、周期、核の位置 c（2^-bits を単位とした整数の組）、相似形の大きさ depth（2^-depth）。
 * longest は許す周期の上限、attempts は続けて失敗してよい回数、stop は打ち切るかどうかを返す関数、accepts は相似形の大きさで選ぶ関数、aim は深い核を選ぶときに近づけたい大きさ（log2）、approach は周期軌道へ落ちるまでの反復数の上限（大きいほど場所が増える）。
 */
export function* findNuclei({
  formula,
  depth,
  z0 = [0, 0],
  radius = 4,
  seed = 1,
  longest = Math.max(100_000, longestAt(depth)),
  attempts = 4000,
  accepts = Number.isFinite,
  stop = () => false,
  approach = MAX_APPROACH,
  later = false,
  aim = null,
}) {
  const tool = criticalFormula(formula, z0, radius),
    random = randomFrom(seed),
    seen = new Set()
  const late = after(PATIENCE)
  let passed = 0
  for (let missed = 0; missed < attempts && !stop(); missed++) {
    const landing = findLanding(tool, random, approach),
      chosen = landing && choosePeriod(tool, landing, depth, longest)
    if (!chosen) continue
    // 同じ Misiurewicz 点からは、同じ核しか得られない。
    const key = landing.c.map((v) => rescale(v, landing.bits, 64)).join()
    if (seen.has(key)) continue
    seen.add(key)
    // 深い核は一つ求めるだけで時間がかかるので、大きさの合いそうなものだけを求める。見積もりの誤差の分だけ狭い範囲から始め、合うものがなければ広げていく。
    const deep = aim !== null && chosen.slope > PASSED_GOAL * (tool.degree - 1),
      choice = (deep && foresee(tool, landing, chosen, aim + (SMALLER - LARGER) / 2, longest)) || chosen
    if (choice.depth !== undefined && !late() && !fits(choice, aim, passed / WIDENING - FORESEEN_ERROR)) {
      passed++
      continue
    }
    const found = refine(tool, landing, choice, accepts, later)
    if (!found) continue
    missed = 0
    yield found
  }
}

// 横長の画面で、相似形の上下が切れないように縮める量（log2）。
export const shrinkage = (aspect) => Math.max(0, Math.log2(UPRIGHT / aspect))

// size（log2）の倍率でちょうど全体が見える大きさか。
const fits = (one, size, more = 0) => one.depth > size - LARGER - more && one.depth < size + SMALLER + more

// 深さ depths のそれぞれに届く核の周期を、いくつもの場所で見積もる。届かない場所は Infinity にする。
function samplePeriods(tool, seed, depths, longest, most) {
  const random = randomFrom(seed),
    enough = after(SAMPLING_TIME),
    late = after(PATIENCE),
    found = depths.map(() => [])
  for (let places = 0; places < most && !(places ? enough() : late()); ) {
    const landing = findLanding(tool, random, SPREAD)
    if (!landing) continue
    places++
    depths.forEach((depth, i) => {
      found[i].push(choosePeriod(tool, landing, depth, Math.min(longest, longestAt(depth)))?.period ?? Infinity)
    })
  }
  return found
}

// 見積もった周期 periods のどれかが収まる上限から順に返す。PERIODS で足りない深さでは、短いほうの四分の一から始める。
function stagesFor(periods, depth, longest) {
  const quick = periods.toSorted((a, b) => a - b)[periods.length >> 2] ?? 0,
    limits = [...PERIODS, Math.min(longestAt(depth), Math.max(PERIODS.at(-1), quick)), longestAt(depth)]
  const stages = [...new Set(limits.map((stage) => Math.min(stage, longest)))]
  const first = stages.findIndex((stage) => periods.some((period) => period <= stage))
  return stages.slice(first < 0 ? -1 : first)
}

/**
 * 倍率 least から most（log2）までで、findRandomNucleus が選ぶ核の周期の目安 { low, high } を返す。届かなければ null。
 * low は浅い端での短めの周期、high は深い端での長めの周期。
 */
export function predictPeriods({ formula, z0 = [0, 0], radius = 4, aspect = 1, least, most, longest = Infinity, seed = 1 }) {
  const tool = criticalFormula(formula, z0, radius),
    depths = [least, most].map((v) => Math.max(FEWEST, v + shrinkage(aspect)))
  const [shallow, deep] = samplePeriods(tool, seed, depths, longest, PLACES).map((periods, i) => {
    const [stage] = stagesFor(periods, depths[i], longest)
    return periods.filter((period) => period <= stage).sort((a, b) => a - b)
  })
  if (!shallow.length) return null
  return {
    low: shallow[Math.floor(shallow.length / 10)],
    high: deep.length ? deep[Math.floor(deep.length * 0.9)] : Infinity,
  }
}

/**
 * 倍率が least から most（log2）までの間に収まる相似形をランダムに一つ選んで、画角と核を返す。なければ null。
 * 倍率 reach（log2）の近くで選び、見つからなければ least まで浅くしながら探す。longest は許す周期の上限。
 * center と bits は findNearestNucleus と同じいまの画角で、すでに中央に見えている相似形は選ばない。
 */
export function findRandomNucleus(options) {
  return runHere(searchRandomly(options))
}

/** findRandomNucleus と同じ。深い核の長い計算は、runSegment に渡す条件の並びを yield して頼む。width は、同時に頼む数の目安。 */
export function* searchRandomly({ center, bits, aspect = 1, least, most, reach, longest = Infinity, ...options }, width = 1) {
  const { formula, z0 = [0, 0], radius = 4, seed = 1 } = options,
    tool = criticalFormula(formula, z0, radius)
  // 倍率を範囲の端に合わせても全体が見えるものまで選ぶ。
  const range = [least - LARGER, most + SMALLER].map((v) => v + shrinkage(aspect)),
    shallowest = Math.max(FEWEST, least + shrinkage(aspect)),
    late = after(PATIENCE)
  // FEWEST より浅い範囲だけを指定されたときは、その範囲で探す。
  for (let target = Math.min(range[1], Math.max(shallowest, reach + shrinkage(aspect))); ; ) {
    const [periods] = samplePeriods(tool, seed, [target], longest, FEW_PLACES)
    for (const stage of stagesFor(periods, target, longest)) {
      const near = pickNear({ ...options, longest: stage, approach: SPREAD, later: true }, target, range, { center, bits }),
        nucleus = near?.work ? yield* near.work(width) : near
      if (!nucleus) continue
      // 1e50 倍を 9.99e49 倍と表示しないよう、下端では計算の誤差より少しだけ大きくする。
      const zoom = Math.max(least + 1e-9, Math.min(most, nucleus.depth - shrinkage(aspect)))
      return { ...nucleusView({ ...nucleus, depth: zoom + shrinkage(aspect) }, aspect), nucleus }
    }
    if (target <= shallowest) return null
    // 時間のかかる式では、すぐに最も浅い所へ移る。
    target = late() ? shallowest : Math.max(shallowest, target / 2)
  }
}

// 大きさが 2^-target に近い核を一つ選ぶ。大きさが 2^-low から 2^-high までの外にあるものと、shown の中心にあるものは除く。
function pickNear(options, target, [low, high], shown) {
  const late = after(PATIENCE),
    apart = (one) => Math.abs(one.depth - target)
  let best = null,
    tries = 0
  const stop = () => tries >= ATTEMPTS || (late() && (best !== null || tries === 0 || tries >= RETRIES)),
    accepts = (depth) => ++tries && depth >= low && depth <= high
  // 深さの見積もりには余裕が足されるので、その分だけ浅く頼む。
  for (const one of findNuclei({ ...options, depth: target - MARGIN, stop, accepts, aim: target })) {
    const gap = one.c.map((v, i) => v - rescale(shown.center[i], shown.bits, one.bits))
    if (sizeOf(gap, one.bits) > -(one.certain ?? one.depth) && (!best || apart(one) < apart(best))) best = one
    if (best && fits(best, target)) break
  }
  return best
}

/**
 * 核を中心に、相似形が倍率 1 の図形と同じ大きさに見える画角。aspect は画面の高さ / 幅で、横長の画面では上下が切れないように縮める。
 * 虚部は、画面と共有リンクに合わせて下を正にする。
 */
export function nucleusView({ c, bits, depth }, aspect = 1) {
  // 核から画面の大きさまでの桁に、画面の中を拡大できる余裕を足す。
  const scale = Math.min(bits, Math.ceil(depth) + DETAIL),
    log = depth - shrinkage(aspect),
    whole = Math.floor(log)
  return {
    center: [c[0], -c[1]].map((v) => ({ bigInt: v >> BigInt(bits - scale), scale })),
    zoom: { bigInt: BigInt(Math.round(2 ** (log - whole + 40))) << BigInt(whole + scale - 40), scale },
  }
}

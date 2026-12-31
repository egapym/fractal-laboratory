// 小さい相似形の核（臨界点 z0 がちょうど z0 へ戻る c）を、式と倍率を指定して作る。
// 臨界点が反発する周期点へ落ちる c（Misiurewicz 点）のそばでは、n 反復後の点を z0 へ戻す c が、どの n にも一つずつある。
// 周期点の乗数の分だけ n ごとに深くなるので、狙った深さの n を先に決めてから、ニュートン法で核へ寄せる。
// 微分は固定小数点の差分から求め、式の形には依存しない。
import { fixedFormula } from '../customFixedFormula.mjs'
import { getParsedIteration, isAutonomousIteration } from '../customFunctionParser.mjs'
import { fixedPoint } from '../deepReference.mjs'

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
// これより始点に近い点を途中で通る軌道は、短い周期の核か、深さの見積もりが合わない核になる。
const NEAREST = -12
// 縦横の微分の比（2 の冪）。これを超えると、相似形が潰れている。
const SKEW = 6
// 周期を選ぶときの深さの見積もりの誤差（2 の冪）。できた核が指定より浅くならないように、この分だけ深く狙う。
const MARGIN = 2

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

/** 一つの式の反復を、桁数を選んで計算する道具。 */
class Formula {
  constructor(formula, z0, radius) {
    getParsedIteration(formula)
    if (!isAutonomousIteration(formula))
      throw new Error('The formula must depend only on z and c (no n, zAt, zDelay or converge)')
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
  const [[p, r], [q, s]] = columns,
    det = p * s - q * r
  if (!det) return null
  const move = [s * base[0] - q * base[1], p * base[1] - r * base[0]].map((v) => (v * by) / det)
  return { c: sub(c, move), size: sizeOf(move, bits), columns }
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
    if (
      reach !== undefined &&
      sizeOf(
        c.map((v, i) => v - rescale(start[i], from, bits)),
        bits,
      ) > reach
    )
      return null
  }
  if (!close) return null
  // 丸め誤差は微分の大きさだけ拡大されるので、その分の桁を足す。
  for (let known = 64; known < goal; ) {
    const next = Math.min(goal, 2 * known - SLACK),
      wide = Formula.round(lift + next + 64)
    c = c.map((v) => rescale(v, bits, wide))
    bits = wide
    const moved = newtonStep(tool, value, c, bits, lift + known + SLACK)
    if (!moved || moved.size > -(lift + known - SLACK)) return null
    c = moved.c
    known = next
  }
  return { c, bits }
}

// 臨界点が、approach 反復の後に長さ cycle の反発する周期軌道へ落ちる c を探す。
function findLanding(tool, random) {
  const bits = SEARCH_BITS,
    approach = 1 + Math.floor(random() * MAX_APPROACH),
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
  return { c: found.c, bits: found.bits, value, inZ: (n) => inZ[at(n)], inC: (n) => inC[at(n)] }
}

// 相似形の大きさは、縦横を λ 倍して w -> w^d + c' に直したときの、c の一単位の幅。c と z での微分だけで決まる。
const depthOf = (inC, inZ, degree) => inC + inZ / (degree - 1)

// 核のまわりの相似形が 2^-depth 以下になる、最も短い周期を選ぶ。
function choosePeriod(tool, landing, depth, longest) {
  const bend = tool.bend(landing.c, landing.bits)
  let c = landing.inC(0),
    z = { m: [1, 0, 0, 1], exponent: 0 }
  for (let n = 1; n <= longest; n++) {
    const { mean, skew } = stretch(c)
    if (n > 8 && depthOf(mean, stretch(z).mean + bend, tool.degree) >= depth + MARGIN)
      return skew < SKEW ? { period: n, slope: mean } : null
    c = plus(times(landing.inZ(n), c), landing.inC(n))
    z = times(landing.inZ(n), z)
  }
  return null
}

// 選んだ周期の核を、Misiurewicz 点のすぐそばから求める。
function refine(tool, landing, { period, slope }, depth) {
  const goal = Math.ceil(slope) + 128,
    near = solve(tool, landing.value, landing.c, landing.bits, 0, goal, 60, -100)
  if (!near) return null
  const value = (c, bits) => {
    const { start } = tool.at(bits),
      end = tool.run(start, c, period, bits)
    return end && sub(end, start)
  }
  // 微分は周期が一つ延びるごとに大きくなるので、隣の核へ移らない範囲だけを許す。
  const found = solve(
    tool,
    value,
    near.c,
    near.bits,
    slope,
    Math.max(128, Math.ceil(depth - slope) + DETAIL),
    40,
    6 - slope,
  )
  if (!found) return null
  const { c, bits } = found,
    { start } = tool.at(bits)
  // 途中で始点の近くへ戻らないことと、最後にちょうど戻ることを、求めた c で確かめる。
  const end = tool.run(start, c, period, bits, (z, n) => n === period || sizeOf(sub(z, start), bits) > NEAREST)
  if (!end) return null
  return { period, c, bits, gap: sizeOf(sub(end, start), bits), depth: measure(tool, c, bits, period, slope) }
}

// 核のまわりの相似形の大きさを、c と z を少しずらした軌道から測り直す。
function measure(tool, c, from, period, slope) {
  const { degree } = tool,
    lift = Math.max(0, Math.ceil(slope)),
    bits = Formula.round(lift + 256),
    { start } = tool.at(bits)
  c = c.map((v) => rescale(v, from, bits))
  const base = tool.run(start, c, period, bits)
  // どちらのずれも、一周期後に 2^-64 から 2^-128 ほど動く大きさにする。
  const inC = lift + 128,
    inZ = Math.ceil((lift + 64) / degree)
  return depthOf(
    average((k) => sizeOf(sub(tool.run(start, nudge(c, k, bits, inC), period, bits), base), bits)) + inC,
    average((k) => sizeOf(sub(tool.run(nudge(start, k, bits, inZ), c, period, bits), base), bits)) + degree * inZ,
    degree,
  )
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

/**
 * 相似形が 2^-depth 以下の大きさになる核を、順に返す。
 * 返す値は、周期、核の位置 c（2^-bits を単位とした整数の組）、相似形の大きさ depth（2^-depth）、一周期後のずれ gap（log2）。
 * longest は許す周期の上限、attempts は続けて失敗してよい回数。
 */
export function* findNuclei({ formula, depth, z0 = [0, 0], radius = 4, seed = 1, longest = 100_000, attempts = 4000 }) {
  const tool = new Formula(formula, z0, radius),
    random = randomFrom(seed),
    seen = new Set()
  if (!(tool.degree >= 2))
    throw new Error(
      `z0 = ${z0.join(', ')} is not an exact critical point of the formula for every c; set z0 to a zero of its z-derivative`,
    )
  for (let missed = 0; missed < attempts; missed++) {
    const landing = findLanding(tool, random),
      choice = landing && choosePeriod(tool, landing, depth, longest)
    if (!choice) continue
    // 同じ Misiurewicz 点からは、同じ核しか得られない。
    const key = landing.c.map((v) => rescale(v, landing.bits, 64)).join()
    if (seen.has(key)) continue
    seen.add(key)
    const found = refine(tool, landing, choice, depth)
    if (!found) continue
    missed = 0
    yield found
  }
}

// 小さい相似形の核（臨界点 z0 がちょうど z0 へ戻る c）を探す。深さを指定して作る方法と、画面の中と近くから選ぶ方法がある。
// 臨界点が反発する周期点へ落ちる c（Misiurewicz 点）のそばでは、n 反復後の点を z0 へ戻す c が、どの n にも一つずつある。
// 周期点の乗数の分だけ n ごとに深くなるので、狙った深さの n を先に決めてから、ニュートン法で核へ寄せる。
// 微分は固定小数点の差分から求め、式の形には依存しない。
import { fixedFormula } from './customFixedFormula.mjs'
import { getParsedIteration, isAutonomousIteration } from './customFunctionParser.mjs'
import { fixedPoint } from './deepReference.mjs'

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
// 選ぶ周期の下限。これより短い周期では、深さの見積もりが合わない。
const FIRST_PERIOD = 9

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
    if (n >= FIRST_PERIOD && depthOf(mean, stretch(z).mean + bend, tool.degree) >= depth + MARGIN)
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
  const moved = (z, point) => {
    const end = base && tool.run(z, point, period, bits)
    return end ? sizeOf(sub(end, base), bits) : NaN
  }
  return depthOf(
    average((k) => moved(start, nudge(c, k, bits, inC))) + inC,
    average((k) => moved(nudge(start, k, bits, inZ), c)) + degree * inZ,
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
// より近いものを探し直す回数の上限。
const CLOSER = 8
// 図形の全体や、その大きな一部を、相似形として扱わない（2^-LEAST より大きい核を除く）。
const LEAST = 3
// 相似形の中での、微分の相対的な変化。くびれのある相似形では 0 に近く、親の円に付いた円では 1 に近い。
const ROUND = 0.5
// 相似形の輪郭を確かめるときに、軌道を追う周期の数と、外側にあるべき向きの数（8 方向のうち）。
const OUTLINE_TURNS = 12,
  OUTLINE = 6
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
// ランダムに選ぶときの周期の上限。描画の軽い短い周期で見つからなければ、次の上限まで延ばす。
const PERIODS = [2000, 10_000]

// 小さい整数に収まるように、2^shift で割って倍精度にする。
const near = (v, shift) => Number(shift > 0 ? v >> BigInt(shift) : v)

// c の軌道から、周期 n の核までの距離の見積もり |z_n - z0| / |dz_n/dc| が、それまでで最も短くなる n を順に返す。
function* approaches(tool, c, from, depth, longest) {
  const step = Math.ceil(depth) + FINEST + 40,
    bits = Formula.round(step + 96),
    { step: next, start } = tool.at(bits)
  const limit = fixedPoint(tool.radius, 0, bits),
    base = c.map((v) => rescale(v, from, bits)),
    sides = tool.analytic ? [0] : [0, 1],
    moved = sides.map((k) => nudge(base, k, bits, step))
  let z = start,
    others = sides.map(() => start),
    least = Infinity,
    last = 0,
    shift = 0
  const coarse = Math.max(0, bits - 1000)
  for (let n = 1; n <= longest; n++) {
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
  }
}

// c の近くにある周期 period の核を求める。相似形でないか、2^-smallest より小さければ null を返す。
function settle(tool, c, from, { period, slope }, reach, smallest = Infinity) {
  const value = (point, bits) => {
    const { start } = tool.at(bits),
      end = tool.run(start, point, period, bits)
    return end && sub(end, start)
  }
  const first = solve(tool, value, c, from, slope, 128, 24, reach)
  if (!first) return null
  const depth = measure(tool, first.c, first.bits, period, slope)
  if (!(depth >= LEAST && depth <= smallest && depth < Infinity)) return null
  if (!(roundness(tool, first.c, first.bits, period, slope, depth) < ROUND)) return null
  const found = solve(tool, value, first.c, first.bits, slope, Math.max(128, Math.ceil(depth - slope) + DETAIL), 24)
  if (!found || !isFirstReturn(tool, found.c, found.bits, period, depth)) return null
  if (!tool.analytic && !isOutlined(tool, found.c, found.bits, period, depth)) return null
  return { period, c: found.c, bits: found.bits, depth }
}

// 中心のそばは脱出せず、相似形の外側はほとんどの向きで脱出するか。
// 折り返しのある式では、図形の内側に埋もれた核や、相似形が細く引き伸ばされた核もあり、中央に移動しても形が見えない。
function isOutlined(tool, c, from, period, depth) {
  const bits = Formula.round(Math.ceil(depth) + 192),
    { start } = tool.at(bits),
    size = Math.floor(depth),
    base = c.map((v) => rescale(v, from, bits))
  const stays = (distance, turn) => {
    const angle = ((turn + 0.25) / 8) * 2 * Math.PI,
      offset = [Math.cos(angle), Math.sin(angle)].map((v) =>
        fixedPoint(v * distance * 2 ** (size - depth), -size, bits),
      ),
      point = base.map((v, i) => v + offset[i])
    let z = start
    for (let n = 0; n < OUTLINE_TURNS && z; n++) z = tool.run(z, point, period, bits)
    return Boolean(z)
  }
  let outside = 0
  for (let turn = 0; turn < 8 && outside + 8 - turn >= OUTLINE; turn++) if (!stays(4, turn)) outside++
  if (outside < OUTLINE) return false
  for (let turn = 0; turn < 8; turn++) if (!stays(0.1, turn)) return false
  return true
}

// 周期の約数で、すでに始点へ戻っていないか。相似形の大きさよりずっと小さく c を動かしたときの動きと比べる。
function isFirstReturn(tool, c, bits, period, depth) {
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
function survey(tool, center, from, { depth, sides, longest, smallest = Infinity, until, sets }) {
  const bits = Math.max(from, Math.ceil(depth) + 64),
    middle = center.map((v) => rescale(v, from, bits)),
    whole = Math.floor(depth),
    // 画面の半幅は 2^(1 - depth)。
    half = sides.map((side) => fixedPoint(side * 2 ** (1 + whole - depth), -whole, bits))
  const place = (v, k) => middle[k] + ((half[k] * BigInt(Math.round(v * 2 ** 32))) >> 32n)
  const found = []
  let work = 0
  for (const grids of sets) {
    const seeds = []
    for (const grid of grids) {
      const cell = 1 - depth - Math.log2(grid)
      for (let i = 0; i < grid * grid && performance.now() < until; i++) {
        const c = [i % grid, Math.floor(i / grid)].map((v, k) => place((2 * v + 1) / grid - 1, k))
        let tries = 0
        for (const seed of approaches(tool, c, bits, depth, longest)) {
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
      const one = settle(tool, seed.c, bits, seed, seed.cell + 2, smallest)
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
    if (!one || Math.abs(one.depth - depth) > 2) continue
    const apart = sizeOf(
      one.c.map((v, i) => v - rescale(center[i], bits, one.bits)),
      one.bits,
    )
    if (apart < quarter) return { ...one, centered: apart < quarter - 4 }
  }
  return null
}

/**
 * 画面の中心に最も近い相似形の核を一つ返す。いま見えている相似形があれば、それを返す。centered は、すでに中央にあることを表す。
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
    shown = shownAt(tool, center, bits, depth + shrinkage(aspect), Math.max(longest, ...PERIODS))
  if (shown) return shown
  const until = performance.now() + SURVEY_TIME
  let affordable = Math.min(longest, affordablePeriod(tool, depth))
  const look = (view, options) => {
    // 時間のかかる式では、範囲を変えるたびに、調べる周期と時間を短くする。
    const late = performance.now() > until
    if (late) affordable = Math.min(affordable, Math.max(SHORTEST, affordable >> 2))
    return survey(tool, center, bits, {
      ...options,
      depth: view,
      longest: affordable,
      until: performance.now() + (late ? SURVEY_TIME / 4 : SURVEY_TIME),
    })
  }
  const nearest = (found) => found.reduce((best, one) => (one.apart < best.apart ? one : best))
  // 画面の中に相似形がなければ、見つかるまで範囲を広げる。
  for (const view of widening(depth)) {
    const found = look(view, { sides: [1, aspect], sets: view < BROAD ? GRIDS : GRIDS.slice(0, 1) })
    if (!found.length) continue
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
    until: performance.now() + PATIENCE,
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
 * 返す値は、周期、核の位置 c（2^-bits を単位とした整数の組）、相似形の大きさ depth（2^-depth）、一周期後のずれ gap（log2）。
 * longest は許す周期の上限、attempts は続けて失敗してよい回数、until は打ち切る時刻、approach は周期軌道へ落ちるまでの反復数の上限（大きいほど場所が増える）。
 */
export function* findNuclei({
  formula,
  depth,
  z0 = [0, 0],
  radius = 4,
  seed = 1,
  longest = 100_000,
  attempts = 4000,
  until = Infinity,
  approach = MAX_APPROACH,
}) {
  const tool = criticalFormula(formula, z0, radius),
    random = randomFrom(seed),
    seen = new Set()
  for (let missed = 0; missed < attempts && performance.now() < until; missed++) {
    const landing = findLanding(tool, random, approach),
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

// 横長の画面で、相似形の上下が切れないように縮める量（log2）。
const shrinkage = (aspect) => Math.max(0, Math.log2(UPRIGHT / aspect))

// size（log2）の倍率でちょうど全体が見える大きさか。
const fits = (one, size) => one.depth > size - LARGER && one.depth < size + SMALLER

/**
 * 相似形をランダムに一つ選んで、画角と核を返す。なければ null。
 * reach を渡さなければ、いまの倍率のまま全体が見えるものを選び、zoom を null にして返す。その大きさの相似形がほとんどない
 * 浅い倍率では、小さめのものを選び、その全体が見える倍率にする。
 * reach（log2）を渡すと、その倍率の近くで選ぶ。見つからなければ浅くしながら探す。返す倍率は、least から most（log2）までの間に収める。
 * center・bits・depth は findNearestNucleus と同じいまの画角で、すでに中央に見えている相似形は選ばない。
 */
export function findRandomNucleus({ center, bits, depth, aspect = 1, reach, least = 0, most = Infinity, ...options }) {
  const size = depth + shrinkage(aspect),
    // 倍率を範囲の端に合わせても全体が見えるものまで選ぶ。
    range = reach === undefined ? [-Infinity, Infinity] : [least - LARGER, most + SMALLER].map((v) => v + shrinkage(aspect)),
    shallowest = Math.max(FEWEST, least + shrinkage(aspect)),
    keeps = (one) => reach === undefined && fits(one, size),
    until = performance.now() + PATIENCE
  let nucleus = null
  for (const longest of PERIODS) {
    let target = reach === undefined ? Math.max(FEWEST, size) : Math.max(shallowest, reach + shrinkage(aspect))
    const pick = () => pickNear({ ...options, longest, approach: SPREAD }, target, range, { center, bits })
    let one = pick()
    // 任された深さまで届く相似形がなければ、浅くしながら探す。時間のかかる式では、すぐに最も浅い所へ移る。
    while (!one && reach !== undefined && target > shallowest) {
      target = performance.now() < until ? Math.max(shallowest, target / 2) : shallowest
      one = pick()
    }
    nucleus ??= one
    if (!one || (reach === undefined && size >= FEWEST && !keeps(one))) continue
    // 倍率を保てるものがあれば、それを優先する。
    nucleus = one
    break
  }
  if (!nucleus) return null
  const fitted = nucleus.depth - shrinkage(aspect)
  // 1e50 倍を 9.99e49 倍と表示しないよう、下端では計算の誤差より少しだけ大きくする。
  const zoom = reach === undefined ? fitted : Math.max(least + 1e-9, Math.min(most, fitted))
  const view = nucleusView({ ...nucleus, depth: zoom + shrinkage(aspect) }, aspect)
  return { center: view.center, zoom: keeps(nucleus) ? null : view.zoom, nucleus }
}

// 大きさが 2^-target に近い核を一つ選ぶ。大きさが 2^-low から 2^-high までの外にあるものと、shown の中心にあるものは除く。
function pickNear(options, target, [low, high], shown) {
  const until = performance.now() + PATIENCE,
    apart = (one) => Math.abs(one.depth - target)
  let best = null,
    tries = 0
  // 深さの見積もりには余裕が足されるので、その分だけ浅く頼む。
  for (const one of findNuclei({ ...options, depth: target - MARGIN, until })) {
    const gap = one.c.map((v, i) => v - rescale(shown.center[i], shown.bits, one.bits))
    if (one.depth >= low && one.depth <= high && sizeOf(gap, one.bits) > -one.depth && (!best || apart(one) < apart(best))) best = one
    if ((best && fits(best, target)) || ++tries === ATTEMPTS) break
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

// 芯との差を、必要な桁数の整数で進める道具。
// 二つ組（約 103 桁）で足りない、芯の c までの距離が画素の間隔よりはるかに大きい画角で使う。
// 芯の上の写像は、始点か c を少しずらした軌道との差から求める。式を計算できればよく、微分の式も、式ごとの場合分けも要らない。
// 写像は、通る区間の分だけを初めて使うときに作る。
import { bitUnit, evaluatorFor, fixedPoint, joinPoint, readNumber, rescale } from './deepReference.mjs'
import { extended, makeSlopes, NEVER } from './rebasedPerturbation.mjs'

// 写像に残す、差の桁より余分の桁。
const SPARE = 8
// 写像の桁数を広げる単位。少し深い画角でも同じ写像を使えるようにする。
const DIGIT_STEP = 64
// 式の定数を桁ごとに求め直さないように、計算の桁数をこの倍数へそろえる。
const BIT_STEP = 64
// 倍精度へ直す点の座標に残す、最も少ない桁。
const LEAST_BITS = 128

const roundUp = (v, unit) => Math.ceil(v / unit) * unit
const shifted = (v, k) => (k >= 0 ? v << BigInt(k) : v >> BigInt(-k))
const logOf = (v, bits) => {
  if (!v) return NEVER
  if (bits <= 1000) {
    const size = Math.abs(Number(v)) * 2 ** -bits
    if (size > 0 && size < Infinity) return Math.log2(size)
  }
  const [m, e] = extended(v, bits)
  return Math.log2(Math.abs(m)) + e
}
const sizeOf = (v, bits) => Math.max(logOf(v[0], bits), logOf(v[1], bits))

/** 芯の上の 2^l 反復ぶんの写像を、digits 桁の整数で持つ。levels は、同じ区間の倍精度の写像。 */
export class WideMaps {
  constructor(core, levels, digits, formula, conformal, block) {
    this.digits = roundUp(digits + SPARE, DIGIT_STEP)
    Object.assign(this, { core, levels, formula, conformal, block })
    this.nodes = levels.map(() => [])
  }

  // 区間の写像。作れなければ null を返す。
  at(l, i) {
    const found = this.nodes[l][i]
    if (found !== undefined) return found
    let node
    if (l) {
      const p = this.at(l - 1, 2 * i), q = p && this.at(l - 1, 2 * i + 1)
      node = q ? this.join(p, q, l, i) : null
    } else node = this.probe(i)
    return (this.nodes[l][i] = node)
  }

  // 値 v·2^e を、上位の桁だけ残した仮数と指数に直す。top は値の大きさ（log2）。
  trim(v, e, top) {
    const drop = Math.max(0, Math.floor(top) - this.digits - SPARE - e)
    return { v: drop ? v.map((x) => x >> BigInt(drop)) : v, e: e + drop }
  }

  // 初めの点と c を少しずらした軌道との差から、一区間の写像を求める。
  probe(i) {
    const { core, digits, formula, conformal, block } = this, [{ near, wide, e, low }] = this.levels, from = i * block
    if (near[i] === NEVER) return null
    // 二次の項が digits 桁に現れない幅だけずらす。near と wide は、60 桁に現れない幅。
    const across = Math.floor(near[i] + 60 - digits - SPARE), along = Math.floor(Math.min(wide[i], 0) + 60 - digits - SPARE)
    // 途中の点の丸めが、区間の終わりの差に digits 桁より上で現れない桁数。
    const last = e[2 * i], turn = e[2 * i + 1]
    const bits = roundUp(Math.max(digits + SPARE - across - low[i], digits + SPARE - along + last - low[i] - turn, LEAST_BITS) + SPARE, BIT_STEP)
    const evaluate = evaluatorFor(formula, bits), c = core.fixedC.map((v) => rescale(v, core.precision, bits)), start = core.near(from, bits)
    const run = (z, parameter) => {
      for (let k = 0; k < block; k++) if (!(z = evaluate({ z, c: parameter, n: from + k, history: [] }))) return null
      return z
    }
    // 芯の点に桁が残っていれば、もとの軌道は計算しなくてよい。
    const base = core.scale(from) >= bits && core.scale(from + block) >= bits ? core.near(from + block, bits) : run(start, c)
    if (!base) return null
    const h = 1n << BigInt(bits + across), g = 1n << BigInt(bits + along)
    const difference = (z, parameter) => run(z, parameter)?.map((v, k) => v - base[k])
    const column = (k, z, step) => z.map((v, j) => (j === k ? v + step : v))
    const x = difference(column(0, start, h), c), u = difference(start, column(0, c, g))
    const y = conformal ? null : difference(column(1, start, h), c), w = difference(start, column(1, c, g))
    if (!x || !u || !w || !conformal && !y) return null
    return {
      m: this.trim(conformal ? x : [x[0], y[0], x[1], y[1]], -bits - across, last),
      n: this.trim([u[0], w[0], u[1], w[1]], -bits - along, turn),
    }
  }

  // 続く二区間の写像を合わせる。
  join(p, q, l, i) {
    const { e } = this.levels[l], n = this.apply(q.m.v, p.n.v), shift = q.m.e + p.n.e - q.n.e
    const low = Math.min(0, shift), v = n.map((x, k) => (x << BigInt(shift - low)) + (q.n.v[k] << BigInt(-low)))
    return { m: this.trim(this.apply(q.m.v, p.m.v), q.m.e + p.m.e, e[2 * i]), n: this.trim(v, q.n.e + low, e[2 * i + 1]) }
  }

  // m を、縦の並びを二つ持つ行列か、一つのベクトルへ掛ける。正則な式の m は複素数で持つ。
  apply(m, v) {
    const [a, b, c, d] = m.length === 2 ? [m[0], -m[1], m[1], m[0]] : m
    if (v.length === 2) return [a * v[0] + b * v[1], c * v[0] + d * v[1]]
    return [a * v[0] + b * v[2], a * v[1] + b * v[3], c * v[0] + d * v[2], c * v[1] + d * v[3]]
  }
}

/**
 * 芯との差を整数で持ち、一反復か一区間ずつ進める。state は、番号 n と、対応する芯の番号 m を持つ。
 * shift と gap は、芯の c から見た今の c の差と、芯の始点から見た今の点の差（exact は、小数部が scale 桁の整数）。
 * guard は、画素の間隔より下に残す桁。
 */
export function makeWideSteps({ deep, core, orbit, state, spread, maps, digits, shift, gap, pixel, guard }) {
  const { precision, task } = deep, { fixed } = orbit, { levels, block } = maps, end = core.length - 1
  const linearize = makeSlopes(core.program), c = orbit.fixedC.map((v) => deep.number(v)), unit = bitUnit(precision)
  const parameters = new Map(), own = sizeOf(shift.exact, shift.scale), first = Math.ceil(guard - pixel)
  const parameter = (bits) => {
    let found = parameters.get(bits)
    if (!found) parameters.set(bits, found = orbit.fixedC.map((v) => rescale(v, precision, bits)))
    return found
  }
  // 画素の間の差が育った分だけ、小数部の桁を減らす。
  const needed = () => Math.min(precision, Math.max(LEAST_BITS, roundUp(first - Math.max(spread.small, first - precision), unit)))
  let bits = precision, d = gap.exact.map((v) => rescale(v, gap.scale, bits)), size = sizeOf(d, bits), loss = NEVER
  const place = (point) => {
    // 先頭の方が近ければ、先頭との差に直す。芯の終わりでは必ず直す。
    if (state.m < end) {
      const near = core.distance(state.m)
      if (near > size + 1.5 || near === NEVER && !state.m) return
    }
    point ??= core.near(state.m, bits).map((v, i) => v + d[i])
    const start = core.start.map((v) => rescale(v, core.precision, bits)), other = point.map((v, i) => v - start[i]), next = sizeOf(other, bits)
    if (state.m < end && !(next < size)) return
    d = other
    size = next
    state.seen = Math.max(state.seen, state.m)
    state.m = 0
  }
  return {
    // 直前に進めた分の、点の丸めの大きさ（log2）。
    loss: () => loss,
    settle: () => place(),
    single() {
      const step = linearize(...orbit[state.n], c[0], c[1], state.n, spread, () => [fixed.at(-1), orbit.fixedC, precision])
      spread.follow(step)
      if (step.lost || Number.isNaN(spread.small)) return false
      const need = needed(), use = Math.max(bits, need), from = core.near(state.m, use), evaluate = use === precision ? deep.evaluate : evaluatorFor(task.iterationFunction, use)
      let next = evaluate({ z: from.map((v, i) => v + (use > bits ? d[i] << BigInt(use - bits) : d[i])), c: parameter(use), n: state.n, history: [] })
      if (!next) return false
      if (use > need) next = next.map((v) => v >> BigInt(use - need))
      bits = need
      state.m++
      state.n++
      const base = core.near(state.m, bits)
      d = next.map((v, i) => v - base[i])
      size = sizeOf(d, bits)
      loss = 2 - bits
      orbit.push([readNumber(next[0], bits), readNumber(next[1], bits)])
      fixed.pushOffset(state.m, d, bits)
      place(next)
      return true
    },
    // 芯に沿う最も長い区間を一度に進める。limit は進めてよい反復数。
    leap(limit) {
      const { m } = state, cut = digits - 60
      if (m & (block - 1)) return 0
      let found = -1
      for (let l = 0, i = m / block; l < levels.length && !(m & ((block << l) - 1)) && block << l <= limit; l++, i >>= 1) {
        if (i >= levels[l].length || !(size + cut <= levels[l].near[i] && own + cut <= levels[l].wide[i])) break
        found = l
      }
      if (found < 0) return 0
      const length = block << found, i = m / length, level = levels[found], node = maps.at(found, i)
      if (!node) return 0
      const o = 8 * i, pick = (v) => [v[o], v[o + 2], v[o + 4], v[o + 6]]
      spread.compose(pick(level.m), level.e[2 * i], pick(level.n), level.e[2 * i + 1])
      const need = needed(), x = maps.apply(node.m.v, d), y = maps.apply(node.n.v, shift.exact)
      d = x.map((v, k) => shifted(v, node.m.e - bits + need) + shifted(y[k], node.n.e - shift.scale + need))
      bits = need
      size = sizeOf(d, bits)
      // 写像は差の大きさに対して digits 桁、足した後の値は bits 桁で丸める。
      loss = Math.max(Math.max(size, own + Math.max(0, spread.large)) - digits, 2 - bits)
      for (let k = 1; k < length; k++) orbit.push(core.points[m + k])
      fixed.pushRun(m + 1, length - 1)
      state.m += length
      state.n += length
      const point = core.near(state.m, bits).map((v, k) => v + d[k])
      orbit.push([readNumber(point[0], bits), readNumber(point[1], bits)])
      fixed.pushOffset(state.m, d, bits)
      place(point)
      return length
    },
  }
}

// 道筋との差に使う桁（倍精度）と、省く二次の項の、一次の項に対する大きさ（2 の冪）。
export const PATH_DIGITS = 52
const PATH_BEND = 56

/**
 * すぐ近くの c の参照 path が芯に沿って進んだ道筋をたどり、path との小さい差だけを倍精度で進める。
 * どこを飛ばし、どこを一反復ずつ進めるかは path と同じになるので、長い桁の計算は、芯との差への足し算だけで済む。
 * move は、path の c から見た今の c の差（仮数の組と指数）。たどれなくなれば、rest が返す makeWideSteps で続ける。
 */
export function makePathSteps({ core, orbit, state, spread, levels, block, path, move, rest }) {
  const { from, base, offset, count } = path.fixed, { fixed } = orbit, linearize = makeSlopes(core.program), c = path.fixedC.map((v) => readNumber(v, path.fixed.precision))
  const sizeOfPair = (x, y, e) => (x || y ? Math.log2(Math.max(Math.abs(x), Math.abs(y))) + e : NEVER)
  const { m: [u, w], e: far } = move, reach = sizeOfPair(u, w, far), pick = (v, o) => [v[o], v[o + 2], v[o + 4], v[o + 6]]
  // 今いる点の区間の番号と、path との差 (x, y)·2^e。
  let k = 0, x = 0, y = 0, e = 0, size = NEVER, loss = NEVER, steps = null, last = null
  // 次の一歩の始まりの、芯の番号。path が先頭との差に直した所では 0 に戻っている。
  const startOf = (next) => (k || offset[0] || from[1] === 1 ? base[next] - 1 : 0)
  const leave = () => {
    // 差は、先頭との差に直す前の番号の点から測ってある。
    if (last) state.m = base[k]
    steps = rest(last ?? { exact: [0n, 0n], scale: core.precision })
    if (last) steps.settle()
    return steps
  }
  const advance = (a, p, b, q) => {
    const top = Math.max(size === NEVER ? NEVER : p + e, reach === NEVER ? NEVER : q + far)
    if (top === NEVER) return
    const s = size === NEVER ? 0 : 2 ** Math.max(-1000, p + e - top), t = reach === NEVER ? 0 : 2 ** Math.max(-1000, q + far - top)
    const next = (a[0] * x + a[1] * y) * s + (b[0] * u + b[1] * w) * t
    y = (a[2] * x + a[3] * y) * s + (b[2] * u + b[3] * w) * t
    x = next
    const by = x || y ? Math.floor(Math.log2(Math.max(Math.abs(x), Math.abs(y)))) : 0
    x *= 2 ** -by
    y *= 2 ** -by
    e = top + by
    size = sizeOfPair(x, y, e)
  }
  // path の点に差を足して、次の点に置く。
  const land = (next, m) => {
    const [a, b, bits] = offset[next], { n } = state, [p, q] = path[n], near = Math.min(p ? Math.log2(Math.abs(p)) : NEVER, q ? Math.log2(Math.abs(q)) : NEVER)
    const d = size === NEVER ? [a, b] : [a + fixedPoint(x, e, bits), b + fixedPoint(y, e, bits)]
    fixed.pushOffset(m, d, bits)
    // 差が倍精度の最下位より小さければ、同じ点になる。
    orbit.push(size < near - 60 ? path[n] : joinPoint(path[n], x * 2 ** e, y * 2 ** e, fixed, fixed.precision))
    last = { exact: d, scale: bits }
    loss = Math.max(Math.max(size, reach + Math.max(0, spread.large)) - PATH_DIGITS, 1 - bits)
    k = next
    state.m = m
    // path がここで先頭との差に直していれば、同じように直したものとして数える。
    if (k + 1 < from.length && startOf(k + 1) !== m) {
      state.seen = Math.max(state.seen, m)
      state.m = startOf(k + 1)
    }
  }
  return {
    loss: () => (steps ? steps.loss() : loss),
    leap(limit) {
      if (steps) return steps.leap(limit)
      // 始めの区間は始点を含む。
      const run = k || offset[0] ? k + 1 : 0, next = run + 1
      if (next >= from.length || offset[run] || !run && from[1] === 1) return 0
      const m = startOf(run), length = from[next] - state.n, l = Math.log2(length / block), i = m / length, level = levels[l]
      if (!level || !offset[next] || offset[next].length !== 3 || length > limit || !Number.isInteger(i) || !(size <= level.near[i] && reach <= level.wide[i])) return leave().leap(limit)
      const o = 8 * i, a = pick(level.m, o), b = pick(level.n, o), p = level.e[2 * i], q = level.e[2 * i + 1]
      spread.compose(a, p, b, q)
      advance(a, p, b, q)
      for (let j = 1; j < length; j++) orbit.push(core.points[m + j])
      fixed.pushRun(m + 1, length - 1)
      state.n += length
      land(next, m + length)
      return length
    },
    single() {
      if (steps) return steps.single()
      const next = k + 1
      if (next >= from.length || from[next] !== state.n + 1 || !offset[next] || offset[next].length !== 3 || from[next] >= count) return leave().single()
      const step = linearize(...path[state.n], c[0], c[1], state.n, spread, () => [path.fixed.at(state.n), path.fixedC, path.fixed.precision])
      const refined = step.shift !== undefined, bend = step.bend > 0 ? Math.log2(step.bend) - (step.depth ?? Math.log2(step.large)) : NEVER
      // 二次の項が残る差と、折り目の上や折り目をまたぎうる差は、長い桁で進める。
      if (step.lost || !refined && (step.mode || size !== NEVER && size > Math.log2(step.limit)) || !(size === NEVER || step.bend === 0 || bend + size < -PATH_BEND)) return leave().single()
      const m = startOf(next)
      spread.follow(step)
      if (Number.isNaN(spread.small)) return false
      advance(step.a, step.shift ?? 0, step.b, 0)
      state.n++
      land(next, m + 1)
      return true
    },
  }
}

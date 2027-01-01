// 深い画角の参照軌道を、必要な桁だけで進める。
// n 反復後の丸め誤差 ε は、c を ε/|dZ/dc| だけ動かすことと同じ影響しか持たない。画素の間の差 |dZ/dc| が育った分だけ
// 桁を減らしても、中心の位置の誤差は画素の間隔よりずっと小さいままになる。式の微分だけを使い、式の形には依存しない。
import { fixedFormula } from './customFixedFormula.mjs'
import { kernelProgram } from './customPerturbation.mjs'
import { toNumber } from './fxp.mjs'
import { followReturn } from './orbitFollow.mjs'
import { extended, makeLinearizer, makeSlopes, NEVER } from './rebasedPerturbation.mjs'
import { reuseSteps } from './repeatedPoints.mjs'

// これより短い桁では、桁を替える手間に見合わない。
const MIN_PRECISION = 1024
// 桁数を替える段数。級数の定数を桁ごとに求め直す式では少なくする。
const STEPS = 24, SPECIAL_STEPS = 6
const BIT_STEP = 64
const LEAST_BITS = 192
// 始点との差に残す桁。臨界点付近の記録は、この差から計算し直す。
const KEPT_BITS = 192
// 残した桁の合計がこれに届くまでは、全部の桁を残す。芯にしたとき、どの桁数の差も求められる。
const FULL_BITS = 2 ** 26
const GROUP = 2 ** 64

const abs = (v) => (v < 0n ? -v : v)
const bitLength = (v) => (v ? abs(v).toString(16).length * 4 : 0)

// 小数部 bits 桁の値を倍精度へ直す。長い値は上位だけを変換する。
export function readNumber(value, bits) {
  if (bits > 1000) {
    const top = Number(value >> BigInt(bits - 1000)) * 2 ** -1000
    if (Math.abs(top) > 2 ** -900 || !value) return top
  }
  return toNumber(value, bits)
}
// 芯の点 base に差を足した倍精度の点。軌道が 0 のそばへ戻る点では和が打ち消し合って桁が残らないので、固定小数点の点 fixed の末尾から読み直す。
export function joinPoint(base, u, v, fixed, precision) {
  const point = [base[0] + u, base[1] + v]
  return point.some((value, i) => Math.abs(value) < Math.abs(base[i]) * 2 ** -10) ? fixed.at(-1).map((value) => readNumber(value, precision)) : point
}
export const rescale = (v, from, to) => (to > from ? v << BigInt(to - from) : v >> BigInt(from - to))

// 参照軌道の固定小数点の点。全桁を残すと長い軌道でメモリーが足りなくなるので、始点との差の上位だけを残す。
// 最後の点は、続きを計算できるように元の桁のまま持つ。
export class FixedOrbit {
  constructor(start, precision) {
    this.precision = precision
    this.start = start
    this.parts = [0n, 0n]
    this.scales = [0, 0]
    this.last = start
    this.scale = precision
    // 求めた差を点ごとに 4 個ずつ覚える。写しとは、同じ点が並ぶ範囲だけを共有する。
    this.gaps = []
    this.shared = Infinity
    this.stored = 0
  }

  // 点の差に残した桁。
  get digits() {
    return this.stored < FULL_BITS ? Infinity : KEPT_BITS
  }

  get length() {
    return this.parts.length / 2
  }

  push(point, bits = this.precision) {
    const full = this.stored < FULL_BITS
    this.stored += 2 * bits
    for (let i = 0; i < 2; i++) {
      const gap = point[i] - rescale(this.start[i], this.precision, bits)
      // 差が 2^-64 より大きい普通の点では、桁数を数えずに済む。
      const high = !full && bits > 256 ? Number(gap >> BigInt(bits - 64)) : 0
      const drop = full ? 0 : Math.max(0, (high > 1 || high < -2 ? bits : bitLength(gap)) - KEPT_BITS)
      this.parts.push(gap >> BigInt(drop))
      this.scales.push(bits - drop)
    }
    this.last = point
    this.scale = bits
  }

  // 末尾の period 点を、length 点になるまで繰り返す。
  repeat(period, length) {
    const { parts, scales } = this
    while (this.length < length) {
      const k = parts.length - 2 * period
      parts.push(parts[k], parts[k + 1])
      scales.push(scales[k], scales[k + 1])
    }
    this.last = this.at(length - 1)
    this.scale = this.precision
  }

  // 負の番号は末尾の点だけを受け付ける。
  at(n) {
    if (n < 0) return this.last.map((v) => rescale(v, this.scale, this.precision))
    if (n >= this.length) return undefined
    return this.start.map((v, i) => v + rescale(this.parts[2 * n + i], this.scales[2 * n + i], this.precision))
  }

  // bits 桁に直した n 番目の点。
  near(n, bits) {
    return this.start.map((v, i) => rescale(v, this.precision, bits) + rescale(this.parts[2 * n + i], this.scales[2 * n + i], bits))
  }

  // 始点との差を、仮数と 2 の指数で返す。倍率によらないので、画角ごとに表を作り直すときも一度だけ求める。
  gap(n) {
    const { gaps } = this, at = 4 * n
    if (n < this.shared && gaps[at] !== undefined) return [[gaps[at], gaps[at + 1]], [gaps[at + 2], gaps[at + 3]]]
    const gap = [0, 1].map((i) => extended(this.parts[2 * n + i], this.scales[2 * n + i]))
    if (n < this.shared) [[gaps[at], gaps[at + 1]], [gaps[at + 2], gaps[at + 3]]] = gap
    return gap
  }

  // 倍精度の点。
  numbers(n) {
    return this.start.map((v, i) => readNumber(v, this.precision) + readNumber(this.parts[2 * n + i], this.scales[2 * n + i]))
  }

  // 同じ点を、別の桁数の軌道として読む。続きは加えない。
  restate(precision) {
    const next = new FixedOrbit(this.start.map((v) => rescale(v, this.precision, precision)), precision)
    for (const key of ['parts', 'scales', 'gaps', 'shared', 'stored']) next[key] = this[key]
    next.last = this.last.map((v) => rescale(v, this.scale, precision))
    next.scale = precision
    return next
  }

  // 先頭の count 点を写す。move は番号と座標軸から、差に足す値（仮数と 2 の指数）を返す。
  copy(count, move) {
    const next = new FixedOrbit(this.start, this.precision)
    next.parts = this.parts.slice(0, 2 * count)
    next.scales = this.scales.slice(0, 2 * count)
    next.stored = this.stored
    if (!move) {
      next.gaps = this.gaps
      next.shared = Math.min(this.shared, count, this.length)
    }
    if (move) for (let k = 2; k < 2 * count; k++) {
      const [value, exponent] = move(k >> 1, k & 1)
      if (!value) continue
      // 動かす量が残した桁より小さければ、その桁まで広げてから足す。
      let bits = Math.min(this.precision, Math.max(next.scales[k], 60 - exponent))
      // 切り捨てた桁は戻らないので、差の上位の桁が残るだけにとどめる。全桁まで広げると、長い軌道では一本で 100 MB を超える。
      if (bits > next.scales[k] && next.parts[k]) {
        const size = Math.max(bitLength(next.parts[k]) - next.scales[k], exponent)
        bits = Math.min(bits, Math.max(next.scales[k], KEPT_BITS - size))
      }
      next.parts[k] = rescale(next.parts[k], next.scales[k], bits) + fixedPoint(value, exponent, bits)
      next.scales[k] = bits
    }
    next.last = next.at(count - 1)
    next.scale = this.precision
    return next
  }
}

// 別の軌道（芯）のそばをたどる軌道の点。芯と同じ点とみなせる区間は番号だけを持つので、長い軌道でも場所を取らない。
export class FollowedOrbit extends FixedOrbit {
  constructor(core, precision, start) {
    super(start, precision)
    this.core = core
    // 区間の初めの番号、対応する芯の番号、芯との差（なければ null）。
    this.from = []
    this.base = []
    this.offset = []
    this.count = 0
    // 芯を離れて全桁で加えた点。
    this.rest = []
  }

  get length() {
    return this.count + (this.rest?.length ?? 0)
  }

  pushRun(m, count) {
    if (!count) return
    const k = this.from.length - 1
    // 芯に沿って続く区間はつなげる。
    if (k < 0 || this.offset[k] || this.count - this.from[k] !== m - this.base[k]) {
      this.from.push(this.count)
      this.base.push(m)
      this.offset.push(null)
    }
    this.count += count
  }

  // 芯の m 番目の点に、二つ組の差 d*2^e を足した点を加える。
  pushNear(m, d, e) {
    this.from.push(this.count++)
    this.base.push(m)
    this.offset.push([d[0], d[1], d[2], d[3], e])
  }

  // 芯の m 番目の点に、bits 桁の整数の差を足した点を加える。
  pushOffset(m, d, bits) {
    this.from.push(this.count++)
    this.base.push(m)
    this.offset.push([d[0], d[1], bits])
    this.wide = true
  }

  push(point, bits = this.precision) {
    this.rest.push(point.map((v) => rescale(v, bits, this.precision)))
  }

  // n 番目の点が入る区間。
  find(n) {
    const { from } = this
    let low = 0, high = from.length - 1
    while (low < high) {
      const middle = (low + high + 1) >> 1
      if (from[middle] <= n) low = middle
      else high = middle - 1
    }
    return low
  }

  at(n) {
    if (n < 0) n += this.length
    if (n >= this.count) return this.rest[n - this.count]
    if (!(n >= 0)) return undefined
    const k = this.find(n), { core, precision } = this, offset = this.offset[k]
    const point = core.fixed.at(this.base[k] + n - this.from[k]).map((v) => rescale(v, core.precision, precision))
    if (offset?.length === 3) return point.map((v, i) => v + rescale(offset[i], offset[2], precision))
    return offset ? point.map((v, i) => v + fixedPoint(offset[2 * i], offset[4], precision) + fixedPoint(offset[2 * i + 1], offset[4], precision)) : point
  }

  gap(n) {
    if (n < this.count) {
      const k = this.find(n)
      if (!this.offset[k]) return this.core.gap(this.base[k] + n - this.from[k])
    }
    return this.at(n).map((v, i) => extended(v - this.start[i], this.precision))
  }

  numbers(n) {
    return this.at(n).map((v) => readNumber(v, this.precision))
  }

  restate(precision) {
    const raise = (v) => rescale(v, this.precision, precision), next = new FollowedOrbit(this.core, precision, this.start.map(raise))
    for (const key of ['from', 'base', 'offset', 'count', 'wide']) next[key] = this[key]
    next.rest = this.rest.map((point) => point.map(raise))
    return next
  }

  repeat(period, length) {
    while (this.length < length) this.rest.push(this.at(this.length - period))
  }

  // 軌道の前の方と同じ点が least 個以上続く区間を、番号の順に返す。at 番目からの count 個は、from 番目からの点と同じ。
  twins(least) {
    const seen = new Int32Array(this.core.length).fill(-1), found = []
    for (let k = 0; k < this.from.length; k++) {
      if (this.offset[k]) continue
      const at = this.from[k], end = this.from[k + 1] ?? this.count, base = this.base[k]
      for (let n = at; n < end;) {
        const from = seen[base + n - at]
        let count = 1
        if (from < 0) seen[base + n - at] = n
        else {
          while (n + count < end && seen[base + n + count - at] === from + count) count++
          if (count >= least) found.push({ at: n, from, count, base: base + n - at })
        }
        n += count
      }
    }
    return found
  }

  // 点を別々に動かせるように、始点との差を持つ軌道へ直す。
  copy(count, move) {
    const next = new FixedOrbit(this.start, this.precision)
    for (let n = 1; n < count; n++) next.push(this.at(n))
    return move ? next.copy(count, move) : next
  }
}

// 参照の点を番号で読む。短い参照は、全桁の点を並べた配列のまま使う。
export const gapAt = (fixed, n, precision) => fixed.gap?.(n) ??
  fixed[n].map((v, i) => extended(v - fixed[0][i], precision))

// 値と 2 の指数から固定小数点の整数へ戻す。小さい値の桁を落とさないよう、先に仮数を [1,2) へそろえる。
export function fixedPoint(value, exponent, precision) {
  if (!value) return 0n
  const k = Math.floor(Math.log2(Math.abs(value)))
  // 倍精度の範囲の下限に近い値では、そろえる倍率が無限大になる。
  if (k < -1000) return fixedPoint(value * 2 ** 200, exponent - 200, precision)
  const shift = BigInt(exponent + k + precision - 52), mantissa = BigInt(Math.round(value * 2 ** -k * 2 ** 52))
  return shift < 0n ? mantissa >> -shift : mantissa << shift
}

// 画素の位置による微分を、2 の指数を分けて進める。
export function makeSpread(mask) {
  const free = [mask & 1 ? 0 : 1, mask & 2 ? 0 : 1]
  // 毎反復呼ぶので、配列を作り直さない。
  const m = [mask & 4 ? 1 : 0, 0, 0, mask & 8 ? 1 : 0]
  const spread = { m, exponent: 0, small: 0, large: 0, advance, compose, follow, save }
  // 今の状態へ戻す関数を返す。
  function save() {
    const values = m.slice(), { exponent, small, large } = spread
    return () => {
      values.forEach((v, k) => { m[k] = v })
      Object.assign(spread, { exponent, small, large })
    }
  }
  // makeSlopes が返す一反復の微分で進める。
  function follow({ a, b, shift }) {
    if (shift) compose(a, shift, b, 0)
    else advance(a, b)
  }
  // 係数の指数を分けて持つ写像 a·2^p, b·2^q で、何反復ぶんかをまとめて進める。
  function compose(a, p, b, q) {
    advance(a, b, q - p)
    spread.exponent += p
    spread.small += p
    spread.large += p
  }
  // shift は、b の仮数に掛ける 2 の指数。
  function advance(a, b, shift = 0) {
    const lift = Math.max(0, shift - spread.exponent)
    if (lift) {
      for (let k = 0; k < 4; k++) m[k] *= 2 ** -lift
      spread.exponent += lift
    }
    const p = m[0], q = m[1], r = m[2], s = m[3], unit = 2 ** (shift - spread.exponent), u = unit * free[0], w = unit * free[1]
    m[0] = a[0] * p + a[1] * r + u * b[0]
    m[1] = a[0] * q + a[1] * s + w * b[1]
    m[2] = a[2] * p + a[3] * r + u * b[2]
    m[3] = a[2] * q + a[3] * s + w * b[3]
    const outer = Math.hypot(m[0] + m[3], m[1] - m[2]), inner = Math.hypot(m[0] - m[3], m[1] + m[2])
    const large = (outer + inner) / 2, small = Math.abs(outer - inner) / 2
    if (!(large > 0 && large < Infinity)) {
      spread.small = large > 0 ? -Infinity : NaN
      return
    }
    spread.large = Math.log2(large) + spread.exponent
    spread.small = small > large * 2 ** -40 ? Math.log2(small) + spread.exponent : -Infinity
    if (large > GROUP || large < 1 / GROUP) {
      const shift = Math.floor(Math.log2(large)), scale = 2 ** -shift
      for (let k = 0; k < 4; k++) m[k] *= scale
      spread.exponent += shift
    }
  }
  return spread
}

/** 桁数を替える刻み。桁数の違う画角でも同じ式を使えるように、一定の倍数へそろえる。 */
export const bitUnit = (precision, special = false) => Math.ceil(precision / (special ? SPECIAL_STEPS : STEPS) / BIT_STEP) * BIT_STEP

const evaluators = new Map()
export function evaluatorFor(source, bits) {
  const key = bits + ' ' + source
  let found = evaluators.get(key)
  if (found) evaluators.delete(key)
  else found = fixedFormula(source, bits, null, true).evaluate
  evaluators.set(key, found)
  if (evaluators.size > 64) evaluators.delete(evaluators.keys().next().value)
  return found
}

export function canTaper(deep) {
  const program = deep.program && kernelProgram(deep.program)
  return deep.precision >= MIN_PRECISION && !!program?.ops && deep.rebasable && deep.autonomous && !program.history &&
    !program.comparisons && !program.converge && !deep.program.comparisons && (!deep.task.recordOrbit || !!deep.task.closeOrbit)
}

/**
 * 参照軌道を last 反復まで進め、orbit に倍精度の点を並べる。
 * visit は各点を調べ、軌道を閉じられたときに true を返す。戻り値は終わり方と、そのときの点。
 * 一反復ごとに中断できる。続けて進める場合は finishTrace、画面へ制御を返しながら進める場合は traceAhead を使う。
 */
export function* traceReference(deep, orbit, frame, last, visit) {
  const { precision, task, mask } = deep, program = kernelProgram(deep.program)
  const linearize = makeSlopes(program, reuseSteps(makeLinearizer(program))), spread = makeSpread(mask)
  const unit = bitUnit(precision, program.special)
  const parameters = new Map(), c = frame.c.map((v) => deep.number(v))
  const parameter = (bits) => {
    let found = parameters.get(bits)
    if (!found) parameters.set(bits, found = frame.c.map((v) => rescale(v, precision, bits)))
    return found
  }
  orbit.fixed = new FixedOrbit(frame.z, precision)
  const bailout = deep.bailout, near = 1e-9 * bailout
  let bits = precision, z = frame.z, [x, y] = orbit[0], exact = false
  let checkpoint = z, checkpointBits = bits, checkpointIndex = 0
  let evaluate = deep.evaluate, evaluated = precision
  // 始点の近くへ戻った後の反復は、長い桁を使わずに、自分の先頭との差で進める。
  const follow = deep.findCycle ? followReturn(deep, spread) : null
  for (let n = 0; n < last; n++) {
    if (!(n & 127) && deep.stopped()) return { kind: 'stopped' }
    yield
    let need = precision
    if (!exact) {
      const step = linearize(x, y, c[0], c[1], n, spread, () => [z, parameter(bits), bits])
      // 微分の相対的な桁が残らない点を通った後は、育ち方を見積もれないので桁を減らさない。
      if (step.lost) exact = true
      else {
        spread.follow(step)
        if (Number.isNaN(spread.small)) exact = true
        else if (spread.small > 0) need = Math.min(precision, Math.max(LEAST_BITS, Math.ceil((precision - spread.small) / unit) * unit))
      }
    }
    const use = Math.max(bits, need)
    // 全桁の区間では、準備済みの式を使う。特殊関数の定数は桁ごとに求め直すと重い。
    if (use !== evaluated) {
      evaluate = use === precision ? deep.evaluate : evaluatorFor(task.iterationFunction, use)
      evaluated = use
    }
    let next = evaluate({ z: use > bits ? z.map((v) => rescale(v, bits, use)) : z, c: parameter(use), n, history: [] })
    if (!next) return { kind: 'pole', n, x, y }
    if (use > need) next = next.map((v) => rescale(v, use, need))
    const previous = z, previousBits = bits
    z = next
    bits = need
    x = readNumber(z[0], bits)
    y = readNumber(z[1], bits)
    orbit.push([x, y])
    orbit.fixed.push(z, bits)
    if (Math.abs(x) >= 1e20 || Math.abs(y) >= 1e20) return { kind: 'overflow', n, x, y }
    const size = x * x + y * y
    if (Math.abs(size - bailout) < near ? deep.fixedEscapes(...orbit.fixed.at(-1)) : size > bailout) return { kind: 'escaped', n, x, y, point: orbit.fixed.at(-1) }
    const found = visit(orbit, n + 1, spread)
    if (found?.gap) {
      // 隙間を抜けた点から続ける。以降の桁は、隙間を抜けて育った画素の間の差から決まる。
      const { gap } = found
      n++
      spread.advance(gap.across, gap.shear.m, gap.shear.e)
      z = gap.point
      bits = precision
      ;[x, y] = orbit[n + 1]
      checkpoint = z
      checkpointBits = bits
      checkpointIndex = n + 1
      continue
    }
    if (found) return { kind: 'closed' }
    const end = !exact && follow?.(orbit, n + 1, last, visit)
    if (end) {
      if (end.kind !== 'gap') return end
      n = end.n
      spread.advance(end.gap.across, end.gap.shear.m, end.gap.shear.e)
      z = end.gap.point
      bits = precision
      ;[x, y] = orbit[n + 1]
      checkpoint = z
      checkpointBits = bits
      checkpointIndex = n + 1
      continue
    }
    // 残した桁の範囲で元の点へ戻った軌道は、同じ点を繰り返す。
    const same = (point, scale) => {
      const least = Math.min(bits, scale)
      return point.every((v, i) => rescale(v, scale, least) === rescale(z[i], bits, least))
    }
    const settled = same(previous, previousBits)
    if (settled || same(checkpoint, checkpointBits)) return { kind: 'repeated', n: n + 1, period: settled ? 1 : n + 1 - checkpointIndex }
    if (!(n & (n + 1))) {
      checkpoint = z
      checkpointBits = bits
      checkpointIndex = n + 1
    }
  }
  return { kind: 'finished' }
}

export function finishTrace(steps) {
  for (;;) {
    const { done, value } = steps.next()
    if (done) return value
  }
}

// 一度に続けて計算する時間（ミリ秒）。これを超えたら画面の更新と操作に制御を返す。
const SLICE = 40

/** 制御を返しながら最後まで進める。途中で止まったら null を返す。 */
export async function traceAhead(steps, stopped) {
  for (;;) {
    const until = performance.now() + SLICE
    do {
      const { done, value } = steps.next()
      if (done) return value
    } while (performance.now() < until)
    await new Promise((resolve) => setTimeout(resolve))
    if (stopped()) return null
  }
}

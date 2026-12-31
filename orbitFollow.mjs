// 参照軌道を、既に求めた軌道（芯）との差で進める。
// 芯は、同じ画角の軌道の、始点の近くへ戻るまでの部分か、前に描いた画角の参照。続きは芯のそばをたどり、離れれば先頭との差に直す。
// 芯との差に要る桁は、芯の c までの距離を画素の間隔で割った大きさで決まり、倍率によらない。足りる桁を選んで計算する。
// 差が小さい区間は芯と同じ点を通るので、2^k 反復ぶんの一次の写像で一度に進む。式の形には依存しない。
import { fixedMath } from './customFixedMath.mjs'
import { kernelProgram, makeDelta } from './customPerturbation.mjs'
import { bitUnit, evaluatorFor, fixedPoint, FixedOrbit, FollowedOrbit, gapAt, joinPoint, makeSpread, readNumber, rescale } from './deepReference.mjs'
import { add, lowPart, makePairedDelta, makePairedSlope, multiply, pairedKind, toPair } from './pairedDelta.mjs'
import { extended, isAnalytic, makeLinearizer, makeRecorder, makeSlopes, NEVER, reachOf } from './rebasedPerturbation.mjs'
import { makePathSteps, makeWideSteps, PATH_DIGITS, WideMaps } from './wideDelta.mjs'

// 軌道全体で許す誤差の、画素の間隔に対する大きさ（log2）。GPU の丸めは 1/50 画素前後なので、結果には現れない。
export const BUDGET = -16
// 差に使う桁と、省く二次の項の、一次の項に対する大きさ（2 の冪）。
const TIERS = [{ digits: 52, bend: 60, paired: false }, { digits: 103, bend: 104, paired: true }]
// 芯と同じ点とみなす差の、点の座標と始点との差に対する大きさ（2 の冪）。
const SAME = 60
// 一つの写像にまとめる最も短い長さ（2 の冪）。これより短い区間は一反復ずつ進める。
const FIRST = 3
const BLOCK = 2 ** FIRST
// 芯の長さの上限。写像の木は、一反復あたり約 40 バイトを使う。
const MAX_CORE = 2 ** 20
// 超越関数の値を求める固定小数点の桁数。
const VALUE_BITS = 176
// 二つ組の下位の桁まで倍精度に収まる、差の指数の下限。
const DEEPEST = -440
// 演算列と固定小数点の式が同じ値になることを、初めのこの回数だけ確かめる。許す違いは差に対する大きさ（2 の冪）。
const CHECKS = 6, MISMATCH = 2 ** -36

const unit = (k) => (k < -1000 ? 0 : 2 ** k)
const lift = (v) => (v > 0 ? Math.log2(v) : NEVER)
const largest = (m, o, n = 4) => {
  let top = 0
  for (let k = 0; k < n; k++) top = Math.max(top, Math.abs(m[o + 2 * k]))
  return top
}

/** 画素の間隔（2 の指数）。深い画角でも倍精度の範囲を下回らない。 */
export const pixelLog = ({ span, size, precision }) => Math.min(...span.map((v, i) => {
  const [value, exponent] = extended(v, precision)
  return value ? Math.log2(Math.abs(value) / size[i]) + exponent : Infinity
}))

// 積もる丸めを見込む反復数（log2）。
const stepsOf = ({ task }) => Math.log2(Math.max(Math.min(task.maxIter, 2 ** 20), 2))
// 許す誤差より下に残す桁。整数の差で進める間に積もる丸めを、この分だけ小さくする。
const GUARD = 4
// 整数の差に使う桁数の、芯の c までの距離の桁数に対する比の上限。測って決めた。
const WIDE_SHARE = 0.7
// 整数の差の最も少ない桁。芯と同じ点とみなす区間で、倍精度の値まで同じになるようにする。
const LEAST_DIGITS = 64
/** 芯の c までの距離（画素の間隔を単位とした log2）から決まる、差に要る桁数。 */
const digitsFor = (deep, distance) => Math.max(LEAST_DIGITS, Math.ceil(distance + stepsOf(deep) - BUDGET + GUARD))
/**
 * 差で進められる距離かどうか。二つ組を超える桁では、差が芯の点の 2^-digits より小さい区間しか飛ばせない。
 * 差は c のずれの平方根ほどまで育って戻るので、それより多くの桁が要る芯では、一反復ずつ進める区間が増えて得にならない。
 */
export const withinReach = (deep, distance) => digitsFor(deep, distance) <= Math.max(TIERS.at(-1).digits, -(distance + pixelLog(deep)) * WIDE_SHARE)

/** 参照を芯として使える式かどうか。 */
export function canFollow(deep) {
  const program = deep.program && kernelProgram(deep.program)
  return !!program?.ops && !!deep.rebasable && !!deep.autonomous && !program.history && !program.comparisons && !program.converge && !program.special && !deep.mask
}

// 芯を求め直すときの、小数部の最も少ない桁。
const LEAST_BITS = 192
// 全桁の軌道に積もる丸めの、最後の桁に対する大きさの上限（2 の冪）。
const ROUNDING = 16

/**
 * 全桁の軌道に積もる丸めを、画素の位置のずれに直した大きさ（log2）。
 * 位置による微分が小さい反復ほど、同じ丸めが大きいずれになる。重根の近くでは、点が合っていても位置は定まらない。
 */
export const roundingOf = (orbit, program, precision, count = orbit.length) => slopesOf(orbit, program, precision, count).error

/**
 * c のずれが、軌道の点とその始点からの差に、相対的にどれだけ大きく現れるか（log2）。
 * ずれにこれを足して十分小さければ、どの点も倍精度では区別できない。
 */
export const senseOf = (orbit, program, precision) => slopesOf(orbit, program, precision, orbit.length).sense

const measured = new WeakMap()
function slopesOf(orbit, program, precision, count) {
  // 軌道は後から延びることがあるので、点の数も比べる。
  const known = measured.get(orbit)
  if (known?.count === count) return { ...known, error: ROUNDING - precision - known.least }
  const spread = makeSpread(0), linearize = makeSlopes(program), c = orbit.fixedC.map((v) => readNumber(v, precision))
  const [p, q] = orbit[0], sizeOf = (v) => (v ? Math.log2(Math.abs(v)) : 0)
  let least = 0, sense = 0
  for (let n = 0; n + 1 < count; n++) {
    const step = linearize(orbit[n][0], orbit[n][1], c[0], c[1], n, spread, () => [orbit.fixed.at(n), orbit.fixedC, precision])
    // 微分が 0 になる点の近くでは、小さいずれでも二次の項が一次の項を超える。
    const { bend, large, lost } = step
    const curved = bend > 0 && (large > 0 || step.depth > NEVER) ? spread.large + Math.log2(bend) - (step.depth ?? Math.log2(large)) : NEVER
    if (curved > sense) sense = curved
    spread.follow(step)
    if (spread.small < least) least = spread.small
    if (lost || Number.isNaN(spread.large)) sense = Infinity
    const [x, y] = orbit[n + 1], u = Math.abs(x - p), w = Math.abs(y - q), near = Math.min(Math.abs(x) || 1, Math.abs(y) || 1, u, w)
    // これまでの最大を超えない点は調べない。
    if (sense === Infinity || near > 0 && spread.large - Math.log2(near) <= sense) continue
    // 始点に近い点の差には倍精度の桁が残らないので、固定小数点の点から求める。始点へちょうど戻る点は、続きの軌道が始めと同じになる。
    const gap = Math.min(u, w) > 2 ** -20 ? [[u, 0], [w, 0]] : gapAt(orbit.fixed, n + 1, precision)
    sense = Math.max(sense, spread.large - Math.min(sizeOf(x), sizeOf(y), ...gap.map(([v, k]) => (v ? sizeOf(v) + k : 0))))
  }
  // 閉じた軌道のまわりでは、一周期の微分の二乗の逆数の大きさまでが、同じ周期の範囲になる。
  if (orbit.period) sense = Math.max(sense, 2 * spread.small)
  const found = { count, least, last: spread.small, sense }
  if (count === orbit.length) measured.set(orbit, found)
  return { ...found, error: ROUNDING - precision - least }
}

const cores = new WeakMap()
/** 描き終えた参照の芯。先頭との差で進めた参照は、全桁で求めた部分だけを芯にする。 */
export function coreOf(orbit, program, precision) {
  if (orbit.fixed instanceof FollowedOrbit) return orbit.fixed.core
  const { source } = orbit
  if (source instanceof OrbitCore) return source
  let core = cores.get(orbit)
  if (core) return core
  if (source) {
    // 閉じた軌道の点は、核へ動かしたときの丸めを含む。動かす前の軌道なら、位置の誤差は全桁の計算の丸めだけで済む。
    const end = source.length - 1, { error, last } = slopesOf(source, program, source.precision, source.length)
    core = new OrbitCore(program, source.precision, source, source.length, error)
    core.home = core.distance(end) - last
    core.closed = orbit
  } else core = new OrbitCore(program, precision, orbit, orbit.length, orbit.error)
  cores.set(orbit, core)
  return core
}

/** 閉じた軌道を、別の桁数の固定小数点の軌道として読み直す。点は共有する。 */
export function restateOrbit(orbit, to) {
  const { fixed, fixedC, period, precision, source, nearness } = orbit, raise = (v) => rescale(v, precision, to)
  return Object.assign(orbit.slice(), { fixed: fixed.restate?.(to) ?? fixed.map((z) => z.map(raise)), fixedC: fixedC.map(raise), period, precision: to, source, nearness })
}

// 芯の点と、芯の上の一次の写像。写像は桁の組ごとに一度だけ作り、画角をまたいで使う。
export class OrbitCore {
  constructor(program, precision, orbit, length = orbit.length, error = roundingOf(orbit, program, precision, length)) {
    const { fixed } = orbit
    this.program = program
    this.precision = precision
    this.points = orbit
    this.fixed = fixed
    this.fixedC = orbit.fixedC
    this.length = length
    this.c = orbit.fixedC.map((v) => readNumber(v, this.precision))
    this.paired = pairedKind(this.program)
    this.start = fixed.at(0)
    // 芯の点の誤差を c のずれに直した大きさ（log2）。
    this.error = error
    // 芯の終わりから先頭へ戻るときの差を、c の差に直した大きさ（log2）。
    this.home = NEVER
    this.gaps = new Float64Array(4 * length).fill(NaN)
    this.pairs = new Float64Array(4 * length).fill(NaN)
    this.trees = []
    this.wide = null
  }

  // bits 桁に直した n 番目の点。
  near(n, bits) {
    return this.fixed.near?.(n, bits) ?? this.fixed.at(n).map((v) => rescale(v, this.precision, bits))
  }

  // n 番目の点の、小数部に残る桁。
  scale(n) {
    return this.fixed.scales ? Math.min(this.fixed.scales[2 * n], this.fixed.scales[2 * n + 1]) : this.precision
  }

  // 同じ c の軌道を、より長い桁で求め直す。倍精度の点と写像は変わらないので、そのまま使う。
  deepen(precision, formula, stopped) {
    const { points, c } = this, spread = makeSpread(0), linearize = makeLinearizer(this.program), unit = bitUnit(precision)
    const raise = (v) => rescale(v, this.precision, precision), start = this.start.map(raise), fixedC = this.fixedC.map(raise), fixed = new FixedOrbit(start, precision), parameters = new Map()
    let z = start, bits = precision, least = 0
    for (let n = 0; n + 1 < this.length; n++) {
      if (!(n & 127) && stopped()) return false
      const { a, b } = linearize(...points[n], ...c, 0, n)
      spread.advance(a, b)
      if (spread.small < least) least = spread.small
      const need = spread.small > 0 ? Math.min(precision, Math.max(LEAST_BITS, Math.ceil((precision - spread.small) / unit) * unit)) : precision, use = Math.max(bits, need)
      if (!parameters.has(use)) parameters.set(use, fixedC.map((v) => rescale(v, precision, use)))
      z = evaluatorFor(formula, use)({ z: use > bits ? z.map((v) => rescale(v, bits, use)) : z, c: parameters.get(use), n, history: [] })
      if (!z) return false
      if (use > need) z = z.map((v) => rescale(v, use, need))
      fixed.push(z, (bits = need))
    }
    Object.assign(this, { precision, start, fixedC, fixed, error: ROUNDING - precision - least })
    return true
  }

  // digits 桁の整数の写像。芯の点に桁が残っていなければ null を返す。
  mapsFor(digits, formula, stopped) {
    if (this.wide?.digits >= digits) return this.wide
    if (2 * digits > (this.fixed.digits ?? Infinity)) return null
    const levels = this.tree(0, stopped)
    return levels && (this.wide = new WideMaps(this, levels, digits, formula, isAnalytic(this.program), BLOCK))
  }

  gap(n) {
    const { gaps } = this, at = 4 * n
    if (Number.isNaN(gaps[at])) {
      const [[x, p], [y, q]] = gapAt(this.fixed, n, this.precision)
      gaps[at] = x
      gaps[at + 1] = p
      gaps[at + 2] = y
      gaps[at + 3] = q
    }
    return [[gaps[at], gaps[at + 1]], [gaps[at + 2], gaps[at + 3]]]
  }

  // 始点へそれまでで最も近づいた点の番号。
  get minima() {
    if (this.nearest) return this.nearest
    const found = []
    let least = -8
    for (let n = 1; n < this.length; n++) {
      const size = this.distance(n)
      if (size < least) {
        least = size
        found.push(n)
      }
    }
    return (this.nearest = found)
  }

  // 始点との差の大きさ（log2）。
  distance(n) {
    const [[x, p], [y, q]] = this.gap(n)
    return Math.max(x ? Math.log2(Math.abs(x)) + p : NEVER, y ? Math.log2(Math.abs(y)) + q : NEVER)
  }

  // 二つ組の点を target に書く。
  pair(n, target) {
    const { pairs } = this, at = 4 * n
    if (Number.isNaN(pairs[at])) {
      const z = this.fixed.at(n)
      ;[pairs[at], pairs[at + 1]] = toPair(z[0], this.precision)
      ;[pairs[at + 2], pairs[at + 3]] = toPair(z[1], this.precision)
    }
    for (let k = 0; k < 4; k++) target[k] = pairs[at + k]
    return target
  }

  // m 番目から count 反復ぶんの微分を、作ってある写像でまとめて順に渡す。写像のない所では single に番号を渡す。
  sweep(m, count, block, single) {
    const tree = this.trees.find(Boolean) ?? [], a = new Float64Array(4), b = new Float64Array(4)
    for (const end = m + count; m < end;) {
      let found = -1
      for (let l = 0; l < tree.length && !(m & ((BLOCK << l) - 1)) && m + (BLOCK << l) <= end; l++) {
        const i = m >> (FIRST + l)
        if (i >= tree[l].length || tree[l].near[i] === NEVER) break
        found = l
      }
      if (found < 0) {
        single(m++)
        continue
      }
      const { m: p, n: q, e } = tree[found], i = m >> (FIRST + found)
      for (let k = 0; k < 4; k++) {
        a[k] = p[8 * i + 2 * k]
        b[k] = q[8 * i + 2 * k]
      }
      block(a, e[2 * i], b, e[2 * i + 1])
      m += BLOCK << found
    }
  }

  tree(tier, stopped) {
    const found = this.trees[tier]
    if (found) return found
    const tree = buildTree(this, TIERS[tier], stopped)
    if (tree) this.trees[tier] = tree
    return tree
  }
}

// 二行二列の写像の積 out = p·q。上位と下位を交互に並べる。正則な写像は複素数の積で済む。
function product(p, i, q, j, out, o, conformal) {
  for (let r = 0; r < (conformal ? 1 : 2); r++) for (let k = 0; k < 2; k++) {
    const x = multiply(p[i + 4 * r], p[i + 4 * r + 1], q[j + 2 * k], q[j + 2 * k + 1]), xl = lowPart()
    const y = multiply(p[i + 4 * r + 2], p[i + 4 * r + 3], q[j + 4 + 2 * k], q[j + 5 + 2 * k])
    out[o + 4 * r + 2 * k] = add(x, xl, y, lowPart())
    out[o + 4 * r + 2 * k + 1] = lowPart()
  }
  if (conformal) mirror(out, o)
}
function mirror(m, o) {
  m[o + 4] = -m[o + 2]
  m[o + 5] = -m[o + 3]
  m[o + 6] = m[o]
  m[o + 7] = m[o + 1]
}
function scale(m, o, exponent) {
  const top = largest(m, o)
  if (!(top > 0)) return NEVER
  const shift = Math.floor(Math.log2(top)), by = 2 ** -shift
  for (let k = 0; k < 8; k++) m[o + k] *= by
  return exponent + shift
}
// out = p·2^i + q·2^j。戻り値は out の指数。
function sum(p, a, i, q, b, j, out, o, conformal) {
  const top = Math.max(i, j), u = unit(i - top), w = unit(j - top)
  for (let k = 0; k < (conformal ? 4 : 8); k += 2) {
    out[o + k] = add(p[a + k] * u, p[a + k + 1] * u, q[b + k] * w, q[b + k + 1] * w)
    out[o + k + 1] = lowPart()
  }
  if (conformal) mirror(out, o)
  return top
}

// 芯の上の 2^l 反復ぶんの写像 (δ, δc) → M·δ + N·δc を、倍々に合成する。
// near と wide は、区間のどの点でも芯と同じ点とみなせ、二次の項も省ける、δ と δc の大きさの上限（log2）。
function buildTree(core, { bend, paired }, stopped) {
  const { program, c, points } = core, count = core.length - 1, conformal = isAnalytic(program)
  const linearize = makeLinearizer(program)
  let slope = null, record = null
  if (paired) {
    if (core.paired === 'curved') {
      // 値だけを短い桁で求める。
      const cut = BigInt(Math.max(0, core.precision - VALUE_BITS)), bits = core.precision - Number(cut)
      const all = makeRecorder(program, bits, null, toPair), parameter = core.fixedC.map((v) => v >> cut)
      record = (n) => all(core.fixed.at(n).map((v) => v >> cut), parameter, n, null)
    }
    slope = makePairedSlope(program, record)
  }
  const level = (length) => ({ length, m: new Float64Array(8 * length), n: new Float64Array(8 * length), e: new Float64Array(2 * length), near: new Float64Array(length).fill(NEVER), wide: new Float64Array(length).fill(NEVER), low: null })
  let last = level(Math.floor(count / BLOCK))
  // 区間の途中で最も小さくなった写像の大きさ（log2）。
  last.low = new Float64Array(last.length)
  const parameter = new Float64Array(4), z = new Float64Array(4), a = new Float64Array(8), b = new Float64Array(8), t = new Float64Array(8)
  core.fixedC.forEach((v, i) => parameter.set(toPair(v, core.precision), 2 * i))
  for (let i = 0; i < last.length; i++) {
    if (!(i & 127) && stopped()) return null
    const o = 8 * i, { m, n } = last
    let near = Infinity, wide = Infinity, me = 0, ne = NEVER, low = Infinity
    for (let j = 0; j < BLOCK; j++) {
      const k = i * BLOCK + j, [x, y] = points[k], step = linearize(x, y, c[0], c[1], 0, k)
      let reach = NEVER
      const [[u, p], [w, q]] = core.gap(k)
      // 0 の点と、始点に重なる点では、どんなに小さい差も無視できない。
      if (!step.lost && !step.mode && step.large > 0 && (x || y) && (u || w)) {
        // 点の座標と始点との差の、どの成分から見ても無視できる大きさ。
        reach = Math.min(lift(step.limit), step.bend > 0 ? Math.log2(reachOf(step.a, 0) / step.bend) - bend : Infinity,
          Math.min(x ? lift(Math.abs(x)) : Infinity, y ? lift(Math.abs(y)) : Infinity,
            u ? lift(Math.abs(u)) + p : Infinity, w ? lift(Math.abs(w)) + q : Infinity) - SAME)
      }
      if (reach === NEVER || !k) {
        near = NEVER
        break
      }
      if (j) {
        near = Math.min(near, reach - 1 - lift(largest(m, o)) - me)
        wide = Math.min(wide, reach - 1 - (ne === NEVER ? NEVER : lift(largest(n, o)) + ne))
      } else near = reach - 1
      if (slope) {
        const found = slope(record ? null : core.pair(k, z), parameter, k)
        a.set(found.a)
        b.set(found.b)
      } else for (let r = 0; r < 4; r++) {
        a[2 * r] = step.a[r]
        b[2 * r] = step.b[r]
      }
      if (!j) {
        m.set(a, o)
        n.set(b, o)
        ne = 0
      } else {
        product(a, 0, m, o, t, 0, conformal)
        m.set(t, o)
        product(a, 0, n, o, t, 0, false)
        ne = sum(t, 0, ne, b, 0, 0, n, o, false)
      }
      me = scale(m, o, me)
      ne = scale(n, o, ne)
      low = Math.min(low, me)
    }
    last.near[i] = near
    last.wide[i] = wide
    last.low[i] = low
    last.e[2 * i] = me
    last.e[2 * i + 1] = ne
  }
  const levels = [last]
  while (last.length > 1) {
    const next = level(last.length >> 1)
    let used = false
    for (let i = 0; i < next.length; i++) {
      const p = 2 * i, q = p + 1
      if (last.near[p] === NEVER || last.near[q] === NEVER) continue
      const o = 8 * i, x = 8 * p, y = 8 * q, [me, ne] = [last.e[2 * p], last.e[2 * p + 1]]
      next.near[i] = Math.min(last.near[p], last.near[q] - 1 - lift(largest(last.m, x)) - me)
      next.wide[i] = Math.min(last.wide[p], last.wide[q], last.near[q] - 1 - (ne === NEVER ? NEVER : lift(largest(last.n, x)) + ne))
      product(last.m, y, last.m, x, next.m, o, conformal)
      next.e[2 * i] = scale(next.m, o, me + last.e[2 * q])
      product(last.m, y, last.n, x, t, 0, false)
      next.e[2 * i + 1] = scale(next.n, o, sum(t, 0, ne === NEVER ? NEVER : ne + last.e[2 * q], last.n, y, last.e[2 * q + 1], next.n, o, false))
      used = true
    }
    if (!used) break
    levels.push((last = next))
  }
  return levels
}

/** 二つの点の差を、二つ組の仮数と共通の指数に分ける。もとの整数も exact に残す。 */
function splitGap(values, precision) {
  const parts = values.map((v) => extended(v, precision)), top = Math.max(...parts.map(([v, k]) => (v ? k : NEVER)))
  const exact = values, scale = precision
  if (top === NEVER) return { m: new Float64Array(4), e: 0, exact, scale }
  // 上位の桁を 1 の位へそろえてから分ける。
  const shift = precision + top
  return { m: Float64Array.from(values.flatMap((v) => toPair(v, shift))), e: top, exact, scale }
}

/**
 * 軌道の続きを芯との差で進める道具を返す。必要な桁が足りなければ null を返す。
 * shift は芯の c から見た今の c の差、gap は n 番目の点と芯の始点との差。spread は画素の位置による微分で、一緒に進める。
 */
function makeFollow(deep, core, orbit, n, shift, gap, spread, least = 0, path = null) {
  const { precision } = deep, pixel = pixelLog(deep), known = 2 ** (core.error - pixel), { program, points } = core, end = core.length - 1
  const steps = stepsOf(deep)
  if (core.length > MAX_CORE || !(known < 2 ** (BUDGET + 1))) return null
  // 芯に沿う位置。seen は、これまでに離れた所の最も後の番号。
  const state = { n, m: 0, seen: 0 }
  const sizeOf = ({ m, e }) => { const top = largest(m, 0, 2); return top ? Math.log2(top) + e : NEVER }
  // 画素の間隔を単位とした、芯の c までの距離。
  const distance = Math.max(sizeOf(shift), core.home) - pixel
  const tier = TIERS.findIndex(({ digits, paired }, i) => i >= least && (!paired || core.paired) && distance + steps - digits < BUDGET)
  if (tier < 0) return followWide()
  const tree = core.tree(tier, deep.stopped)
  if (!tree) return null
  const { digits, bend } = TIERS[tier], conformal = isAnalytic(program)
  const linearize = makeSlopes(program), plain = core.paired === 'light' ? null : makeDelta(program)
  const exact = core.paired === 'light' ? makePairedDelta(program) : null
  const c = orbit.fixedC.map((v) => deep.number(v)), parameter = new Float64Array(4), z = new Float64Array(4), dc = new Float64Array(4), out = new Float64Array(4)
  core.fixedC.forEach((v, i) => parameter.set(toPair(v, core.precision), 2 * i))
  // c の差が 0 なら、差の指数がどれほど小さくても 0 のまま足す。
  const fixed = orbit.fixed, moved = !!(shift.m[0] || shift.m[2])
  const d = gap.m.slice(), a = new Float64Array(4), b = new Float64Array(4)
  let e = gap.e, spent = known, wrong = false, checks = CHECKS
  const settle = () => {
    const top = largest(d, 0, 2)
    if (!top) {
      e = 0
      return
    }
    const by = Math.floor(Math.log2(top)), u = 2 ** -by
    for (let k = 0; k < 4; k++) d[k] *= u
    e += by
  }
  settle()
  const size = () => { const top = largest(d, 0, 2); return top ? Math.log2(top) + e : NEVER }
  const charge = (count) => {
    const off = Math.max(size(), shift.m[0] || shift.m[2] ? sizeOf(shift) + Math.max(0, spread.large) : NEVER) - spread.small - pixel
    spent += count * 2 ** Math.min(100, off - digits)
    if (!(Math.log2(spent) <= BUDGET + 2)) wrong = true
  }
  // 先頭の方が近ければ、先頭との差に直す。芯の終わりでは必ず直す。
  const rebase = () => {
    const [[x, p], [y, q]] = core.gap(state.m), near = Math.max(x ? Math.log2(Math.abs(x)) + p : NEVER, y ? Math.log2(Math.abs(y)) + q : NEVER), own = size()
    if (state.m < end) {
      // 足しても差より小さくならない。
      if (near > own + 1.5 || near === NEVER && !state.m) return
      const top = Math.max(p, q, e), u = x * unit(p - top) + d[0] * unit(e - top), w = y * unit(q - top) + d[2] * unit(e - top)
      if (!(Math.hypot(u, w) < Math.hypot(d[0], d[2]) * unit(e - top))) return
    }
    const base = splitGap(core.fixed.at(state.m).map((v, i) => v - core.start[i]), core.precision)
    const top = base.m[0] || base.m[2] ? Math.max(base.e, e) : e, s = unit(base.e - top), t = unit(e - top)
    for (let k = 0; k < 4; k += 2) {
      d[k] = add(base.m[k] * s, base.m[k + 1] * s, d[k] * t, d[k + 1] * t)
      d[k + 1] = lowPart()
    }
    e = top
    state.seen = Math.max(state.seen, state.m)
    state.m = 0
    settle()
  }
  const place = () => {
    const u = unit(e)
    fixed.pushNear(state.m, d, e)
    orbit.push(joinPoint(points[state.m], d[0] * u, d[2] * u, fixed, precision))
    rebase()
  }
  // 固定小数点で一反復進める。芯の点に残っている桁によらないように、同じ点から始めた二つの軌道の差を取る。
  const careful = () => {
    const base = core.fixed.at(state.m), extra = Math.max(0, precision - core.precision), at = base.map((v) => (extra ? v << BigInt(extra) : v >> BigInt(core.precision - precision)))
    const from = core.fixedC.map((v) => (extra ? v << BigInt(extra) : v >> BigInt(core.precision - precision)))
    const u = deep.evaluate({ z: at, c: from, n: 0, history: [] })
    const w = deep.evaluate({ z: at.map((v, i) => v + fixedPoint(d[2 * i], e, precision) + fixedPoint(d[2 * i + 1], e, precision)), c: orbit.fixedC, n: 0, history: [] })
    if (!u || !w) return false
    const next = splitGap(w.map((v, i) => v - u[i]), precision)
    d.set(next.m)
    e = next.e
    return true
  }
  let before = null
  // 進める前の差に戻して、固定小数点で進める。
  const start = ([m, exponent]) => {
    d.set(m)
    e = exponent
    return careful()
  }
  function single() {
    const [x, y] = orbit[orbit.length - 1], step = linearize(x, y, c[0], c[1], state.n, spread, () => [fixed.at(-1), orbit.fixedC, precision]), own = size()
    spread.follow(step)
    if (step.lost || Number.isNaN(spread.small)) return false
    const flat = step.bend === 0 || lift(step.bend / step.large) + own < -digits - 4, top = own === NEVER ? shift.e : e
    let done = false
    if (checks) before = [d.slice(), e]
    // 桁が打ち消し合う点では、二つ組の差分にも桁が残らない。
    if (exact && !(step.cancelled ?? step.mode === 2) && (flat || top > DEEPEST)) {
      // δc を差と同じ指数にそろえる。
      const s = moved ? unit(shift.e - top) : 0
      for (let k = 0; k < 4; k++) dc[k] = shift.m[k] * s
      if (exact(core.pair(state.m, z), parameter, d, dc, unit(top), out)) {
        const large = largest(out, 0, 2)
        done = large > 2 ** -400 || (!large && !(shift.m[0] || shift.m[2]) && flat)
      }
      if (done) {
        d.set(out)
        e = top
      }
    } else if (flat && tier === 0 && !step.mode && own <= lift(step.limit)) {
      const s = moved ? unit(shift.e - top) : 0, x = d[0], y = d[2], u = shift.m[0] * s, w = shift.m[2] * s
      d.set([step.a[0] * x + step.a[1] * y + step.b[0] * u + step.b[1] * w, 0, step.a[2] * x + step.a[3] * y + step.b[2] * u + step.b[3] * w, 0])
      e = top
      done = true
    } else if (plain && !step.mode && top > -200 && shift.e > -900) {
      const u = unit(top), next = plain(points[state.m], core.c, [d[0] * u, d[2] * u], [shift.m[0] * unit(shift.e), shift.m[2] * unit(shift.e)], 0, null)
      done = Number.isFinite(next[0] + next[1]) && tier === 0
      if (done) {
        d.set([next[0], 0, next[1], 0])
        e = 0
      }
    }
    if (done && checks) {
      checks--
      const [x, , y] = d, quick = e
      if (!start(before)) return false
      const by = unit(quick - e), size = Math.hypot(d[0], d[2])
      if (!(Math.hypot(x * by - d[0], y * by - d[2]) <= MISMATCH * size)) return false
    } else if (!done && !careful()) return false
    settle()
    state.m++
    state.n++
    charge(1)
    place()
    return !wrong
  }
  // 芯に沿う最も長い区間を一度に進める。limit は進めてよい反復数。
  function leap(limit) {
    const { m } = state
    if (m & (BLOCK - 1)) return 0
    const own = size(), far = shift.m[0] || shift.m[2] ? sizeOf(shift) : NEVER
    let l = 0, found = -1
    for (; l < tree.length; l++) {
      const i = m >> (FIRST + l), level = tree[l]
      if (m & ((BLOCK << l) - 1) || i >= level.length || BLOCK << l > limit || !(own <= level.near[i] && far <= level.wide[i])) break
      found = l
    }
    if (found < 0) return 0
    const level = tree[found], i = m >> (FIRST + found), o = 8 * i, me = level.e[2 * i], ne = level.e[2 * i + 1], length = BLOCK << found
    const top = Math.max(own === NEVER ? NEVER : me + e, far === NEVER ? NEVER : ne + shift.e), s = own === NEVER ? 0 : unit(me + e - top), t = far === NEVER ? 0 : unit(ne + shift.e - top)
    for (let r = 0; r < 2; r++) {
      const x = multiply(level.m[o + 4 * r], level.m[o + 4 * r + 1], d[0], d[1]), xl = lowPart(), y = multiply(level.m[o + 4 * r + 2], level.m[o + 4 * r + 3], d[2], d[3])
      const p = add(x, xl, y, lowPart()), pl = lowPart()
      if (far === NEVER) {
        out[2 * r] = p * s
        out[2 * r + 1] = pl * s
        continue
      }
      const u = multiply(level.n[o + 4 * r], level.n[o + 4 * r + 1], shift.m[0], shift.m[1]), ul = lowPart(), w = multiply(level.n[o + 4 * r + 2], level.n[o + 4 * r + 3], shift.m[2], shift.m[3])
      const q = add(u, ul, w, lowPart()), ql = lowPart()
      out[2 * r] = add(p * s, pl * s, q * t, ql * t)
      out[2 * r + 1] = lowPart()
    }
    d.set(out)
    e = top
    settle()
    for (let k = 0; k < 4; k++) {
      a[k] = level.m[o + 2 * k]
      b[k] = level.n[o + 2 * k]
    }
    spread.compose(a, me, b, ne)
    for (let k = 1; k < length; k++) orbit.push(points[m + k])
    fixed.pushRun(m + 1, length - 1)
    state.m += length
    state.n += length
    charge(length)
    // 二次の項を省いた分。
    spent += 2 ** Math.min(100, size() - spread.small - pixel - bend + 3)
    place()
    return length
  }
  return {
    tier,
    get spent() { return Math.log2(spent) + pixel },
    run: (last, visit) => runFollow({ deep, core, orbit, state, spread }, leap, single, () => wrong, last, visit),
  }

  // 二つ組で足りない距離では、要るだけの桁の整数で進める。
  function followWide() {
    if (least > TIERS.length) return null
    const digits = digitsFor(deep, distance), maps = withinReach(deep, distance) ? core.mapsFor(digits, deep.task.iterationFunction, deep.stopped) : null
    if (!maps) return null
    const wide = (from) => makeWideSteps({ deep, core, orbit, state, spread, maps, digits, shift, gap: from, pixel, guard: stepsOf(deep) - BUDGET + GUARD })
    const steps = path ? makePathSteps({ core, orbit, state, spread, levels: maps.levels, block: BLOCK, path: path.orbit, move: path.move, rest: wide }) : wide(gap)
    let spent = path ? 2 ** (path.orbit.error - pixel) : known
    const pay = (count) => {
      if (count) spent += count * 2 ** Math.min(100, steps.loss() - spread.small - pixel)
      return count
    }
    return {
      tier: TIERS.length,
      get spent() { return Math.log2(spent) + pixel },
      run: (last, visit) => runFollow({ deep, core, orbit, state, spread }, (limit) => pay(steps.leap(limit)), () => pay(Number(steps.single())), () => !(Math.log2(spent) <= BUDGET + 2), last, visit),
    }
  }
}

// last 番目の点まで進める。visit は途中の点を調べ、軌道を閉じられたときに値を返す。戻り値は、終わり方とその番号。
function runFollow({ deep, core, orbit, state, spread }, leap, single, wrong, last, visit) {
  const { minima, length } = core, { bailout } = deep, { fixed } = orbit, end = length - 1
  let next = 0, look = 0
  while (next < minima.length && minima[next] <= state.seen) next++
  while (state.n < last) {
    if (!(look++ & 127) && deep.stopped()) return { kind: 'stopped' }
    const { m, seen } = state
    // 周期を探す番号と、始点へ近づく点では止まる。
    const power = 2 ** Math.ceil(Math.log2(state.n + 0.5)), pause = Math.min(last, power > state.n ? power : 2 * power)
    while (next < minima.length && (minima[next] <= seen || minima[next] <= m)) next++
    const limit = Math.min(pause - state.n, end - m, next < minima.length && m >= seen ? minima[next] - m : Infinity)
    if (!leap(limit) && !single() || wrong()) return { kind: 'wrong' }
    const { n } = state, [x, y] = orbit[n], q = x * x + y * y
    if (Math.abs(x) >= 1e20 || Math.abs(y) >= 1e20) return { kind: 'overflow', n: n - 1, x, y }
    if (Math.abs(q - bailout) < 1e-9 * bailout ? deep.fixedEscapes(...fixed.at(-1)) : q > bailout) return { kind: 'escaped', n: n - 1, x, y, point: fixed.at(-1) }
    const found = visit?.(orbit, n, spread)
    if (found?.gap) return { kind: 'gap', n, gap: found.gap }
    if (found) return { kind: 'closed' }
  }
  return { kind: 'finished' }
}

// 短い軌道は長い桁のまま進めても一瞬なので、この反復までは始めない。
export const START = 1024
// 始点との差の上限（2 の冪）。浅い画角では長い桁の計算が軽く、落ち着いた軌道を閉じる判定の方が効く。
const CLOSE = -48
// 芯にできなかった点の後は、これだけ始点に近い点まで待つ（2 の冪）。
const NEARER = 8

const split = (gap) => {
  const top = Math.max(...gap.map(([v, k]) => (v ? k : NEVER)))
  return { m: Float64Array.of(gap[0][0] * unit(gap[0][1] - top), 0, gap[1][0] * unit(gap[1][1] - top), 0), e: top }
}

/**
 * 始点の近くへ戻った軌道の続きを、その軌道自身の先頭を芯にして進める関数を返す。
 * 進められなければ null を返し、軌道と spread は呼ぶ前のまま残る。
 */
export function followReturn(deep, spread) {
  if (!canFollow(deep)) return null
  let nearest = CLOSE
  return (orbit, n, last, visit) => {
    if (n < START || orbit.gaps) return null
    const [u, v] = orbit[n], [p, q] = orbit[0]
    // 始点が 0 でなければ、倍精度の引き算には座標の丸めが残る。近い点だけを固定小数点で調べる。
    if (Math.max(Math.abs(u - p), Math.abs(v - q)) > Math.max(2 ** nearest, p || q ? 2 ** -40 : 0)) return null
    const { fixed } = orbit, { precision } = deep, gap = gapAt(fixed, n, precision), size = Math.max(...gap.map(([a, k]) => (a ? k : NEVER)))
    // 始点とちょうど重なる軌道は閉じている。
    if (size === NEVER || !(size <= nearest)) return null
    nearest = size - NEARER
    const start = fixed.at(0), still = { m: new Float64Array(4), e: 0, exact: [0n, 0n], scale: precision }, restore = spread.save()
    // 軌道を閉じると orbit の中身は入れ替わるので、芯の点は写しておく。
    const core = new OrbitCore(kernelProgram(deep.program), precision, Object.assign(orbit.slice(0, n + 1), { fixed, fixedC: orbit.fixedC }), n + 1)
    const followed = new FollowedOrbit(core, precision, start), base = splitGap(fixed.at(n).map((v, i) => v - start[i]), precision)
    core.home = size - spread.small
    followed.pushRun(0, n + 1)
    orbit.fixed = followed
    const follow = makeFollow(deep, core, orbit, n, still, base.m[0] || base.m[2] ? base : { ...base, ...split(gap) }, spread)
    const end = follow?.run(last, visit)
    if (follow && end.kind !== 'wrong') {
      orbit.error = follow.spent
      return end
    }
    restore()
    orbit.fixed = fixed
    orbit.length = n + 1
    return null
  }
}

/** 直前の参照 orbit の道筋をたどれるほど c が近ければ、c の差を付けて返す。 */
export function pathFrom(deep, core, c, orbit, precision) {
  const { fixed } = orbit, pixel = pixelLog(deep)
  if (!fixed.wide || fixed.core !== core || orbit.period || fixed.rest?.length || !(orbit.error - pixel < BUDGET)) return null
  const scale = Math.max(precision, deep.precision), parts = c.map((v, i) => extended(rescale(v, deep.precision, scale) - rescale(orbit.fixedC[i], precision, scale), scale))
  const e = Math.max(...parts.map(([, k]) => k)), m = parts.map(([v, k]) => (v ? v * unit(k - e) : 0))
  return e === NEVER || e - pixel + stepsOf(deep) - PATH_DIGITS < BUDGET ? { orbit, move: { m, e } } : null
}

/** 前に描いた画角の参照を芯にして、今の画角の中心の軌道を始めから求める。できなければ null を返す。path は、同じ芯に沿った、すぐ近くの参照の道筋。least は、差に使う桁の段の下限。 */
export function followFrom(deep, core, frame, orbit, spread, last, visit, path = null, least = 0) {
  const { precision } = deep, scale = Math.max(precision, core.precision)
  const raise = (values, bits) => values.map((v) => v << BigInt(scale - bits)), from = raise(core.fixedC, core.precision)
  const shift = splitGap(raise(frame.c, precision).map((v, i) => v - from[i]), scale)
  orbit.fixedC = frame.c
  const restore = spread.save()
  // 途中で桁が足りなくなれば、長い桁で始めからやり直す。
  for (let tier = least; ; tier++) {
    orbit.fixed = new FollowedOrbit(core, precision, frame.z)
    orbit.fixed.pushRun(0, 1)
    const follow = makeFollow(deep, core, orbit, 0, shift, { m: new Float64Array(4), e: 0, exact: [0n, 0n], scale: precision }, spread, tier, path)
    if (!follow) return null
    const end = follow.run(last, visit())
    if (end.kind !== 'wrong') {
      orbit.error = follow.spent
      return end
    }
    restore()
    orbit.length = 1
    delete orbit.gaps
    // 道筋をたどって外れたときは、同じ桁で、道筋なしにやり直す。
    tier = path ? follow.tier - 1 : follow.tier
    path = null
  }
}

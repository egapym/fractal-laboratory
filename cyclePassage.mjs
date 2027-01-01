// 反発する周期軌道のそばを長く回ってから始点へ戻る核を、一反復ずつ進めずに求める。
// 周期点のまわりには、一周期の写像 F がちょうど λ 倍になる座標 x がある（z = ψ(x)、F(ψ(x)) = ψ(λx)）。核の条件は、
// 何百万周しても「一周目の x を λ^k 倍すると、始点の x になる」という一つの式で書ける。始点の x だけが、長い計算を要する。
// 始点の x は、始点へ着く軌道の最後の T 周から求める。j 周前の点は ψ(μ^j x)（μ = 1/λ）なので、T + 1 個の点の一次結合で
// x の二乗以上の項を順に消すと、誤差は 2^-(log2|λ|·T²/2) まで減る。必要な周回は、桁数の平方根で済む。
// 一反復が、周期軌道のまわりで z か共役 z̄ の正則な関数になる式を扱う。式は、値を計算する関数だけから読み取る。
// 多項式なら係数を読み取って FFT の桁のまま進め、ほかの式は整数の桁で進めて、微分を差分から求める。
import { fixedFormula } from './customFixedFormula.mjs'
import { digitBits, drop, longComplex, longPower, over, release, reserve, RoundingError, sizeOf, times } from './longComplex.mjs'

// 式の形を調べる計算の桁数。
const FEW_BITS = 512
// 扱う多項式の次数の上限。
const MAX_DEGREE = 12
// 係数を整数とみなす丸めの幅（ビット）と、整数として扱う大きさの上限。
const NOISE = 24n,
  SMALL = 1024n
// ψ の二次の係数を求める計算の桁数。正しいのは、そのうちの三分の一。
const BEND_BITS = 900
// 丸めの誤差に残す桁。
const SPARE = 64
// 軌道を一周期ぶん進める計算と、外挿で点を一つ加える計算の重さ。周期一反復の二乗を 1 とする。
const ORBIT_COST = 2.75,
  POINT_COST = 5.75,
  // 多項式でない式の一反復は、この倍数だけ重いとみなす。
  GENERAL_COST = 6
// 最後の段だけで、軌道を一反復進める計算の重さと、軌道を区間に分ける桁数の下限。
const CHAIN_COST = 1.65,
  LEAST_SPLIT = 1500,
  // 多項式でない式は一反復が重いので、短い桁から分ける。
  LEAST_GENERAL_SPLIT = 60
// 式の向きを調べる差分の刻みと、比べる桁数（2 の冪）。
const KIND_STEP = 150,
  KIND_SURE = 60
// 折り返しのある式で、外挿に使う点を周期軌道からこれだけ近い所（2 の冪）に限る。始点の手前では、周期軌道と違う側で折り返すことがある。
const UNFOLDED = 24
// 差分から微分を求めるときに、桁に足す余裕。
const SLOPE_SPARE = 16
// 初めの見積もりに使う点の、周期点からの距離（2 の冪）と、そこから分かる桁数。
const SEED_DISTANCE = 48,
  SEED_BITS = 70,
  // 桁を倍にするたびに、丸めなどで失う桁。
  STEP_LOSS = 8

const abs = (v) => (v < 0n ? -v : v)
const shift = (v, by) => (by >= 0 ? v << BigInt(by) : v >> BigInt(-by))
export { over, sizeOf, times }
export const rescale = (z, from, to) => z.map((v) => shift(v, to - from))
export const add = (a, b) => [a[0] + b[0], a[1] + b[1]]
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1]]
// (a·2^e)^k を、仮数と 2 の指数で返す。
export function power(a, k, bits) {
  const trim = (z, e) => {
    const by = sizeOf(z, bits)
    return { m: z.map((v) => shift(v, -by)), e: e + by }
  }
  const first = trim(a, 0),
    long = k && longPower(first.m, k, bits)
  if (long) return trim(long.m, long.e + k * first.e)
  let whole = { m: [1n << BigInt(bits), 0n], e: 0 },
    square = first
  for (; k; k = Math.floor(k / 2)) {
    if (k % 2) whole = trim(times(whole.m, square.m, bits), whole.e + square.e)
    if (k > 1) square = trim(times(square.m, square.m, bits), 2 * square.e)
  }
  return whole
}

// c を決めたときの、z の多項式としての係数。整数の点での値の差分から求める。多項式でなければ null。most は、分かっている次数の上限。
export function coefficientsOf(step, c, bits, most = MAX_DEGREE + 2) {
  const one = 1n << BigInt(bits),
    at = (n) => step([BigInt(n) * one, 0n], c)
  const rows = [Array.from({ length: most + 1 }, (_, n) => at(n))]
  if (!rows[0].every(Boolean)) return null
  const tiny = (z) => z.every((v) => abs(v) < 1n << NOISE)
  while (rows.at(-1).length > 1)
    rows.push(
      rows
        .at(-1)
        .slice(1)
        .map((z, n) => sub(z, rows.at(-1)[n])),
    )
  let degree = rows.length - 1
  while (degree >= 0 && tiny(rows[degree][0])) degree--
  if (degree < 2 || degree > MAX_DEGREE) return null
  // 差分 Δ^k f(0) から、階乗冪 z(z-1)…(z-k+1)/k! の係数を冪の係数に直す。
  const found = Array.from({ length: degree + 1 }, () => [0n, 0n])
  let falling = [1n],
    factorial = 1n
  for (let k = 0; k <= degree; k++) {
    falling.forEach((by, i) => {
      found[i] = add(
        found[i],
        rows[k][0].map((v) => (v * by) / factorial),
      )
    })
    falling = [...falling.map((_, i) => (falling[i - 1] ?? 0n) - BigInt(k) * falling[i]), 1n]
    factorial *= BigInt(k + 1)
  }
  return found.map((z) =>
    z.map((v) => {
      const near = (v + (one >> 1n)) >> BigInt(bits)
      return abs(v - near * one) < 1n << NOISE ? near * one : v
    }),
  )
}

/** 長い桁の coefficientsOf。次数は短い桁で先に決め、長い計算の回数を減らす。 */
export function longCoefficients(tool, c, bits) {
  const few = coefficientsOf(tool.at(FEW_BITS).step, rescale(c, bits, FEW_BITS), FEW_BITS)
  return few && coefficientsOf(tool.at(bits).step, c, bits, few.length - 1)
}

/** 式が z の多項式なら true。虚部のある点でも、係数から求めた値と一致することを確かめる。 */
export function isPolynomial(tool, c, from) {
  const bits = FEW_BITS,
    { step } = tool.at(bits),
    at = rescale(c, from, bits),
    list = tool.analytic ? coefficientsOf(step, at, bits) : null
  return (
    !!list &&
    [
      [0.37, 0.53],
      [-1.61, 0.29],
    ].every((point) => {
      const z = point.map((v) => BigInt(Math.round(v * 2 ** 40)) << BigInt(bits - 40)),
        value = step(z, at)
      return value && sizeOf(sub(value, evaluate(list, z, bits)), bits) < 60 - bits
    })
  )
}
/**
 * 点 z のまわりで、一反復が z の正則な関数なら 1、共役 z̄ の正則な関数なら -1、どちらでもなければ 0。inC なら、c について調べる。
 */
function kindOf({ step }, z, c, inC = false) {
  const by = 1n << BigInt(FEW_BITS - KIND_STEP),
    base = step(z, c),
    [a, b] = [
      [by, 0n],
      [0n, by],
    ].map((move) => {
      const to = base && (inC ? step(z, add(c, move)) : step(add(z, move), c))
      return to && sub(to, base)
    })
  if (!a || !b) return 0
  const most = Math.max(sizeOf(a, FEW_BITS), sizeOf(b, FEW_BITS)) - KIND_SURE
  // 横の差分を i 倍か -i 倍すると、縦の差分になる。
  return [1, -1].find((side) => sizeOf(sub(b, [BigInt(-side) * a[1], BigInt(side) * a[0]]), FEW_BITS) <= most) ?? 0
}

const conjugate = (z) => [z[0], -z[1]]
const limbsConjugate = (x) => x.map((v, i) => (i % 2 ? -v : v))

/**
 * enter 反復後の点から周期 cycle の軌道を回る計算を、この式でまとめられるか。まとめられなければ null。
 * 返す cycle は、一周期の写像が正則になる周期で、共役が奇数回現れる軌道では二周ぶんになる。
 * list は多項式のときだけ true。flips は、共役の関数になる反復があるか。plain は、軌道が c についても正則か。
 */
export function passageKind(tool, c, from, enter, cycle) {
  if (isPolynomial(tool, c, from)) return { cycle, list: true, flips: false, plain: true }
  const at = tool.at(FEW_BITS),
    parameter = rescale(c, from, FEW_BITS)
  let z = at.start,
    flips = 0,
    turned = 0,
    plain = true
  for (let n = 0; n < enter + cycle; n++) {
    // 始点は臨界点なので、そこからのずれの向きは問わない。
    const kind = n ? kindOf(at, z, parameter) : 1
    if (!kind) return null
    if (kind < 0) {
      flips++
      if (n >= enter) turned++
    }
    plain &&= kindOf(at, z, parameter, true) > 0
    z = at.step(z, parameter)
    if (!z) return null
  }
  return { cycle: turned % 2 ? 2 * cycle : cycle, list: false, flips: flips > 0, plain: plain && !flips }
}

// 点 z（2^-wide が単位）からの一反復と、その z についての微分（2^-held が単位）。flip なら、ずれの共役に掛かる。
const widthFor = (held) => 2 * held + 2 * SLOPE_SPARE
function stepWithSlope(step, few, z, c, wide, held, flips) {
  const by = held + SLOPE_SPARE,
    next = step(z, c),
    near = step([z[0] + (1n << BigInt(wide - by)), z[1]], c),
    slope = sub(near, next).map((v) => shift(v, by + held - wide))
  return { next, slope, flip: flips && kindOf(few, rescale(z, wide, FEW_BITS), few.c) < 0 }
}

// 係数 list の多項式の値。整数のままの部分は、長い桁どうしの積にしない。
const evaluate = (list, z, bits) => {
  const by = BigInt(bits)
  return list.reduceRight((sum, a) => {
    const whole = !sum[1] && !BigInt.asUintN(bits, sum[0])
    return add(whole ? z.map((v) => v * (sum[0] >> by)) : times(sum, z, bits), a)
  }, [0n, 0n])
}
const slopeOf = (list) => list.slice(1).map((z, k) => z.map((v) => v * BigInt(k + 1)))

// 周期点と、一周期の写像の微分 λ。z は 2^-from が単位の近似値で、桁を倍にしながら求める。
// 多項式でなければ、list を渡さない。flips は、共役の関数になる反復があるか。
export function cyclePoint({ step, list, flips = false }, z, from, cycle, c, bits) {
  let now = Math.min(Math.max(256, from), bits)
  z = rescale(z, from, now)
  const few = list ? null : { step: step(FEW_BITS), c: rescale(c, bits, FEW_BITS) }
  const general = (last) => {
    const half = last ? now : Math.ceil(now / 2) + 32,
      wide = Math.max(now, widthFor(half)),
      parameter = rescale(c, bits, wide)
    let end = rescale(z, now, wide),
      slope = [1n << BigInt(half), 0n]
    for (let n = 0; n < cycle; n++) {
      const one = stepWithSlope(step(wide), few, end, parameter, wide, half, flips)
      slope = times(one.slope, one.flip ? conjugate(slope) : slope, half)
      end = one.next
    }
    return { end: rescale(end, wide, now), slope, half }
  }
  const around = (slopes, last) => {
    if (!slopes) return general(last)
    const half = last ? now : Math.ceil(now / 2) + 32,
      lines = slopes.map((v) => rescale(v, bits, half)),
      whole = list.map((v) => rescale(v, bits, now))
    let end = z,
      slope = [1n << BigInt(half), 0n]
    for (let n = 0; n < cycle; n++) {
      slope = times(slope, evaluate(lines, rescale(end, now, half), half), half)
      end = evaluate(whole, end, now)
    }
    return { end, slope, half }
  }
  const slopes = list && slopeOf(list)
  for (let k = 0; k < 80; k++) {
    const { end, slope, half } = around(slopes),
      gap = sub(end, z),
      size = gap.some(Boolean) ? sizeOf(gap, now) : -Infinity
    // gap は小さいので、微分と同じ桁数で割れば足りる。
    const move = over(gap, sub(slope, [1n << BigInt(half), 0n]), half)
    z = sub(z, move)
    if (size > -now / 2 + 40) continue
    if (now === bits) return { point: z, slope: around(slopes, true).slope }
    const next = Math.min(bits, 2 * now - 64)
    z = rescale(z, now, next)
    now = next
  }
  return null
}

// 係数を FFT の桁に直す。0 は null、小さい整数は数のまま、ほかは n 桁の値にする。
function termsOf(long, list, bits, n) {
  const one = 1n << BigInt(bits)
  return list.map((z) => {
    if (!z[0] && !z[1]) return null
    return !z[1] && z[0] % one === 0n && abs(z[0] / one) <= SMALL ? Number(z[0] / one) : long.fromBig(z, bits, n)
  })
}
const scaled = (long, x, by) => (by === 1 ? x : long.sum(x, x, by - 1))
const slopeTerms = (long, terms) =>
  terms.slice(1).map((a, k) => (a === null ? null : typeof a === 'number' ? a * (k + 1) : scaled(long, a, k + 1)))

// 係数 terms の多項式を計算する関数。小さい整数の係数は、そのまま掛ける。
// 足し算は、積を繰り上げるときに一緒に行う。桁の大きさがそろい、次の積の丸めに余裕が残る。
// size は、z の桁数の上限。計算の途中の値は、その場で記憶域を返す。
function longPolynomial(long, terms, size) {
  const whole = terms.map((a) => (a === null ? null : long.keep(typeof a === 'number' ? constant(a, size) : a)))
  // z の k 乗。kept には、求めた冪を番号で覚える。
  const powersOf = (kept, k, extra = null) => {
    if (kept[k] && !extra) return kept[k]
    const n = kept[1].length / 2,
      found = k % 2 ? long.mul(powersOf(kept, k - 1), kept[1], n, extra) : long.square(powersOf(kept, k / 2), n, extra)
    return extra ? found : (kept[k] = found)
  }
  return (z) => {
    const kept = [null, z],
      n = z.length / 2
    let degree = terms.length - 1,
      held = typeof terms[degree] === 'number' ? terms[degree] : whole[degree]
    const made = []
    for (let k = degree - 1; k >= 0; k--) {
      if (terms[k] === null && k) continue
      const by = degree - k
      if (held === 1 && by > 1) held = powersOf(kept, by, whole[k])
      else if (typeof held === 'number') {
        const many = scaled(long, powersOf(kept, by), held)
        made.push(many)
        held = whole[k] ? long.sum(many, whole[k]) : many
      } else held = long.mul(held, powersOf(kept, by), n, whole[k])
      made.push(held)
      degree = k
    }
    drop(...new Set([...kept.slice(2), ...made].filter((x) => x && x !== held && x !== z)))
    // 次数 0 の多項式（定数）。
    return typeof held === 'number' ? constant(held, n) : held
  }
}

// 係数 terms の多項式で、点を一反復ずつ進める。move は、進める前の点での微分 rate か、それを d に掛けた積 product を返す。
function polynomialWalk(long, terms, start, few) {
  const n = start.length / 2,
    value = longPolynomial(long, terms, n),
    slope = longPolynomial(long, slopeTerms(long, terms), few),
    scale = long.unit * (n - 1)
  let z = start
  // 二次式では、微分が z の一次式になる。z の上半分の変換を、二乗と微分で共有する。
  const [last, by, square] = terms,
    half = terms.length === 3 && last instanceof Float64Array && typeof square === 'number' && !by ? long.splitFor(n, few) : 0,
    extra = half && long.keep(last)
  if (half)
    return {
      digitsOfSlope: half,
      move(d) {
        const near = long.spectrum(long.top(z, half), half),
          spent = long.spectrum(d, half),
          product = long.products([[spent, near]], half, null, 2 * square, spent),
          next = long.squareWith(z, half, near, square, extra)
        drop(z)
        z = next
        return { product, flip: false }
      },
      digits: () => z,
      point: () => long.toBig(z, scale),
    }
  return {
    move() {
      const rate = slope(long.top(z, few)),
        next = value(z)
      drop(z)
      z = next
      return { rate, flip: false }
    },
    digits: () => z,
    point: () => long.toBig(z, scale),
  }
}

// 同じことを、式 formula を整数の桁で計算して行う。c は 2^-bits が単位。
function generalWalk(long, { formula, c, bits, flips }, start, few) {
  const n = start.length / 2,
    scale = long.unit * (n - 1),
    held = long.unit * (few - 1),
    wide = Math.max(scale, widthFor(held)),
    stepAt = (digits) => {
      const { evaluate } = fixedFormula(formula, digits, null, true)
      return (z, parameter) => evaluate({ z, c: parameter, n: 0, history: [] })
    },
    step = stepAt(wide),
    parameter = rescale(c, bits, wide),
    low = flips && { step: stepAt(FEW_BITS), c: rescale(c, bits, FEW_BITS) }
  let z = rescale(long.toBig(start, scale), scale, wide)
  return {
    move() {
      const { next, slope, flip } = stepWithSlope(step, low, z, parameter, wide, held, flips)
      z = next
      return { rate: long.fromBig(slope, held, few), flip }
    },
    digits: () => long.fromBig(rescale(z, wide, scale), scale, n),
    point: () => rescale(z, wide, scale),
  }
}

/**
 * start から laps 周ぶん軌道を進め、終点と、始点のずれに対する微分の逆数を返す。区間ごとに独立なので、別のスレッドで計算できる。
 * marks の周では途中の点と微分も返し、take があれば、通る点の外挿の和（makeElimination）も返す。
 * flip は、微分が始点のずれの共役に掛かることを表す。
 */
export function runSegment({ unit, terms, general, cycle, start, few, laps, marks, take }) {
  const n = start.length / 2
  reserve(n)
  const long = longComplex(unit),
    walk = general ? generalWalk(long, general, start, few) : polynomialWalk(long, terms, long.keep(start), few),
    held = unit * (few - 1),
    sums = take && makeElimination(long, take, n, few),
    noted = []
  // 始点のずれに対する微分。大きくなるので、桁ごとの指数を分けて持つ。
  let d = long.keep(constant(1, walk.digitsOfSlope ?? few)),
    lift = 0,
    flip = false
  sums?.take(start, d, lift)
  for (let lap = 1; lap <= laps; lap++) {
    for (let i = 0; i < cycle; i++) {
      const one = walk.move(d)
      if (one.flip) {
        const turned = limbsConjugate(d)
        drop(d)
        d = turned
        flip = !flip
      }
      const product = one.product ?? long.mul(d, one.rate, few)
      drop(d, one.rate)
      d = product
      if (Math.max(Math.abs(d.at(-1)), Math.abs(d.at(-2))) > 64) {
        // 一桁ぶん小さくする。
        d.copyWithin(0, 2)
        d.fill(0, d.length - 2)
        lift++
      }
    }
    if (marks.includes(lap)) noted.push({ lap, point: walk.point(), slope: long.toBig(d, held), lift, flip })
    if (lap < take?.count) sums.take(walk.digits(), d, lift)
  }
  return {
    end: walk.point(),
    inverse: over([1n << BigInt(held), 0n], long.toBig(d, held), held),
    lift,
    flip,
    noted,
    sums: sums?.end(),
  }
}

// reach 周を、計算量の近い区間に分ける。区間の境目の周を、両端を含めて返す。
function splitLaps(reach, parts, lap, extra, points) {
  const total = reach * lap + points * extra,
    cuts = new Set([0, reach])
  for (let k = 1; k < parts; k++) {
    const cost = (total * k) / parts,
      at = cost < points * (lap + extra) ? cost / (lap + extra) : points + (cost - points * (lap + extra)) / lap
    cuts.add(Math.min(reach - 1, Math.max(1, Math.round(at))))
  }
  return [...cuts].sort((a, b) => a - b)
}

/**
 * 一周期後に始点 target へ着く点の座標 x を求め、x·μ^T を 2^-bits の単位で返す。
 * seed は μ^T·x の近似値（仮数と 2 の指数）で、SEED_BITS 桁まで正しい。
 * 軌道は、前の段で求めた途中の点から始まる width 個の区間に分け、つなぎ目のずれを後ろから順に消す。区間の計算は呼び出し側に頼む。
 */
function* homeCoordinate(
  { list, general, point, inverse, bend, bits, cycle, gain },
  target,
  seed,
  { digits, reach, points, unit, width },
) {
  const long = longComplex(unit),
    full = long.digitsFor(bits),
    far = bits - digits,
    terms = list && termsOf(long, list, bits, full),
    center = long.fromBig(point, bits, full)
  const linear = rescale(seed.m, seed.bits, bits).map((v) => shift(v, seed.e)),
    square = times(linear, linear, bits)
  // 段ごとの桁数と区間。一段ごとに桁が倍になるので、最後の桁数から半分ずつ戻して決める。境目の点は、一つ前の段で求めておく。
  const goals = [digits]
  while (goals[0] > 2 * SEED_BITS) goals.unshift(Math.ceil(goals[0] / 2) + STEP_LOSS)
  const stages = []
  for (const next of goals) {
    const known = stages.length ? stages.at(-1).next - STEP_LOSS : SEED_BITS,
      last = next === digits,
      n = long.digitsFor(Math.min(bits, next + far)),
      few = Math.min(n, long.digitsFor(Math.min(next - known, known) + SPARE)),
      parts = stages.length && n >= (general ? LEAST_GENERAL_SPLIT : LEAST_SPLIT) ? width : 1
    stages.push({
      known,
      next,
      last,
      n,
      few,
      cuts: splitLaps(reach, parts, CHAIN_COST * cycle, last ? POINT_COST : 0, points),
    })
  }
  let starts = [{ point: add(point, add(linear, times(rescale(bend, BEND_BITS, bits), square, bits))), bits }]
  for (const [k, { known, last, n, few, cuts }] of stages.entries()) {
    const narrow = unit * (n - 1),
      held = unit * (few - 1),
      wanted = last ? [] : stages[k + 1].cuts.slice(1, -1),
      own = terms?.map((a) => (a instanceof Float64Array ? long.top(a, n) : a)),
      base = long.top(center, n),
      unitary = last && long.fromBig(inverse, bits, n)
    const jobs = starts.map(({ point: from, bits: scale }, i) => {
      const first = cuts[i],
        laps = cuts[i + 1] - first
      return {
        unit,
        terms: own,
        general,
        cycle,
        few,
        laps,
        start: long.fromBig(from, scale, n),
        marks: wanted.filter((lap) => lap > first && lap <= cuts[i + 1]).map((lap) => lap - first),
        take:
          last && first <= points
            ? {
                first,
                points,
                gain,
                center: base,
                inverse: unitary,
                count: Math.min(laps, points + 1 - first),
                more: cuts[i + 1] <= points,
              }
            : null,
      }
    })
    const parts = yield jobs
    // 境目のずれを、後ろから順に始点のずれへ直す。微分は few 桁しかないが、ずれも同じだけ小さいので、補正は next 桁まで正しい。
    const moves = []
    let move = [0n, 0n]
    for (let i = parts.length - 1; i >= 0; i--) {
      const goal = starts[i + 1] ?? { point: target, bits },
        gap = sub(parts[i].end, rescale(goal.point, goal.bits, narrow))
      if (gap.some(Boolean) && sizeOf(gap, narrow) > 16 - known) return null
      move = times(sub(move, gap), parts[i].inverse, held).map((v) => shift(v, -unit * parts[i].lift))
      moves[i] = move = parts[i].flip ? conjugate(move) : move
    }
    if (last) return joinSums(long, parts.map(({ sums }) => sums).filter(Boolean), moves, n, held, bits)
    starts = [{ point: add(rescale(starts[0].point, starts[0].bits, narrow), moves[0]), bits: narrow }]
    parts.forEach(({ noted }, i) => {
      for (const mark of noted)
        starts.push({
          point: add(
            mark.point,
            times(
              mark.slope,
              (mark.flip ? conjugate(moves[i]) : moves[i]).map((v) => shift(v, unit * mark.lift)),
              held,
            ),
          ),
          bits: narrow,
        })
    })
  }
}

// 区間ごとの外挿の和を、後ろから順に一つにまとめる。moves は、各区間の始点のずれ。
function joinSums(long, list, moves, n, held, bits) {
  reserve(n)
  const narrow = long.unit * (n - 1)
  let value = null,
    norm = null
  for (let i = list.length - 1; i >= 0; i--) {
    const { sum, slopes, weight, norm: own } = list[i],
      wide = long.keep(long.top(sum, n)),
      moved = slopes ? long.sum(wide, long.keep(long.fromBig(times(slopes, moves[i], held), narrow, n))) : wide
    if (!value) {
      value = moved
      norm = own
      continue
    }
    const [mine, now, rest, scale, other] = [moved, own, weight, value, norm].map((x) => long.spectrum(x, n))
    const last = value
    value = long.products(
      [
        [mine, other],
        [rest, scale],
      ],
      n,
    )
    const old = norm
    norm = long.products([[now, other]], n)
    release(mine, now, rest, scale, other)
    drop(...new Set([wide, moved, last, old]))
  }
  // 一次の項の係数は norm になり、値にも分母として norm が残っている。
  return over(long.toBig(value, bits), long.toBig(long.square(norm), bits), bits)
}

// FFT の丸めに余裕がなければ、一桁のビット数を減らしてやり直す。それでも足りなければ扱わない。
function* withUnit(unit, run) {
  for (const less of [0, 2]) {
    try {
      return yield* run(unit - less)
    } catch (error) {
      if (!(error instanceof RoundingError)) throw error
    }
  }
  return null
}

// 値が value の、n 桁の複素数。
function constant(value, n) {
  const out = new Float64Array(2 * n)
  out[2 * n - 2] = value
  return out
}

// 点 w_0, w_1, …（w_j は j 周後の、周期点からのずれ）の一次結合で、x の 2 乗から points + 1 乗までの項を消す。
// 係数は (-1)^j μ^(j(j+3)/2)·[points, j]_μ。分母 (1-μ)…(1-μ^j) は、和のほうに掛けておく。
// 扱うのは first 番目からの点で、その前の係数は 1 とみなす。more なら、続きの点の和に掛ける値 weight も返す。
// 係数は急に小さくなるので、後ろの点の和は少ない桁で足りる。ずれに対する微分の和 slopes は、さらに少ない桁で求める。
function makeElimination(long, { first, points, gain, more, ...given }, n, few) {
  const center = long.keep(given.center),
    inverse = long.keep(given.inverse)
  const fewer = (lead) => Math.floor((0.99 * gain * lead) / long.unit),
    m = Math.max(2, Math.min(n, n + 1 - fewer((first * (first + 3)) / 2))),
    thin = few + 1 - fewer((first * (first + 1)) / 2),
    slim = thin > 3 ? Math.min(few, thin) : 0
  const last = powerOf(long, inverse, points + 2),
    stride = long.spectrum(inverse, n),
    final = long.spectrum(last, m),
    same = m === n
  drop(last)
  // step は、次の点の番号を j として μ^j。
  let step = powerOf(long, inverse, first + 1),
    now = long.spectrum(step, n),
    near = same ? now : long.spectrum(step, m)
  let weight = null,
    heavy = null,
    sum = null,
    slopes = null,
    norm = null
  const advance = (w, d, lift) => {
    const next = long.products([[now, stride]], n),
      ahead = long.spectrum(next, n),
      close = same ? ahead : long.spectrum(next, m)
    heavy ??= long.spectrum(constant(1, m), m)
    drop(weight)
    weight = long.products(
      [
        [heavy, final],
        [heavy, close, -1],
      ],
      m,
    )
    release(heavy)
    heavy = w && long.spectrum(weight, m)
    // 点の数だけ足すので、そのたびに繰り上げて、桁の大きさを保つ。
    const terms = [[near, long.spectrum(sum, m), -1]]
    if (w) terms.push([heavy, long.spectrum(w, m)])
    sum = replace(sum, long.products(terms, m, sum, 1, terms.at(-1)[1]))
    const scale = long.spectrum(norm, n)
    norm = replace(norm, long.products([[now, scale]], n, norm, -1, scale))
    release(now, same ? null : near, w && terms[0][1])
    if (slim) {
      const rest = [[long.spectrum(step, slim), long.spectrum(slopes, slim), -1]]
      if (w) rest.push([long.spectrum(raise(weight, lift, slim), slim), long.spectrum(d, slim)])
      slopes = replace(slopes, long.products(rest, slim, slopes))
      release(...rest.flatMap(([a, b]) => [a, b]))
    }
    if (step !== inverse) drop(step)
    step = next
    now = ahead
    near = close
  }
  return {
    take(z, d, lift) {
      const held = long.keep(z),
        w = long.sum(long.top(held, m), center, -1)
      if (held !== z) drop(held)
      if (sum) {
        advance(w, d, lift)
        drop(w)
        return
      }
      sum = w
      norm = long.keep(constant(1, n))
      slopes = long.keep(long.top(d, slim).slice())
    },
    end() {
      if (more) advance(null)
      // 記憶域は次の計算で使い回すので、写して返す。
      return {
        sum: sum.slice(),
        norm: norm.slice(),
        weight: more ? weight.slice() : null,
        slopes: slim ? long.toBig(slopes, long.unit * (few - 1)) : null,
      }
    },
  }
}
const replace = (old, next) => {
  drop(old)
  return next
}
// x^k。k が 1 のときは、x をそのまま返す。
function powerOf(long, x, k) {
  const made = []
  let whole = null
  for (let square = x; k; k >>= 1) {
    if (k & 1) whole = whole ? long.mul(whole, square) : square
    if (k > 1) square = long.square(square)
    made.push(whole, square)
  }
  drop(...new Set(made.filter((value) => value && value !== x && value !== whole)))
  return whole
}
// x を 2^(unit·lift) 倍した値の、上から n 桁。
function raise(x, lift, n) {
  const end = x.length - 2 * lift,
    from = end - 2 * n,
    out = new Float64Array(2 * n)
  if (end > 0) out.set(x.subarray(Math.max(0, from), end), Math.max(0, -from))
  return out
}

// 一周期で log2|λ| = gain だけ離れるとき、digits 桁に要る周回の数 reach と、外挿に使う点の数。
function planFor(digits, gain, cycle, { list, flips }) {
  const area = digits / gain,
    each = ORBIT_COST * cycle * (list ? 1 : GENERAL_COST),
    points = Math.ceil(Math.min(Math.sqrt(2 * area), Math.sqrt((area * each) / (each / 2 + POINT_COST)))) + 1
  return { points, reach: Math.ceil(area / points + points / 2) + 2 + (flips ? Math.ceil(UNFOLDED / gain) : 0) }
}

/**
 * 核の c を求める。near は反発する周期へ落ちる c（2^-from が単位）、d は near から核までのずれで、goal 桁より十分に細かい。
 * home は始点、enter 反復後の点から cycle 反復ごとに count 周すると、始点に戻る。trail(back) は、始点へ戻る back 周前の点を返す。
 * 返す c は、2^-bits を単位として、核から 2^-(bits - SPARE) 以内にある。扱えない場合は null を返す。
 * kind は passageKind の結果で、cycle はその周期。
 * 長い計算は、runSegment に渡す条件の並びを yield して頼む。width は、同時に頼む数の目安。
 */
export function* passingHome(tool, { near, from, guess, enter, kind, count, digits, bits, trail }, width = 1) {
  const { start } = tool.at(bits),
    c = rescale(near, from, bits).map((v, i) => v + guess[i]),
    step = (scale) => tool.at(scale).step,
    { cycle, flips, plain } = kind
  const list = kind.list ? longCoefficients(tool, c, bits) : null
  if (kind.list && !list) return null
  const arrive = (parameter, lines) => {
    let z = start
    for (let n = 0; n < enter; n++) z = lines ? evaluate(lines, z, bits) : step(bits)(z, parameter)
    return z
  }
  const cycleOf = (parameter, lines, z, scale) => cyclePoint({ step, list: lines, flips }, z, scale, cycle, parameter, bits)
  const landed = arrive(c, list),
    around = cycleOf(
      c,
      list,
      landed.map((v) => shift(v, 256 - bits)),
      256,
    )
  if (!around) return null
  const gain = (() => {
    const [x, y] = rescale(around.slope, bits, 60).map(Number)
    return Math.log2(Math.hypot(x, y)) - 60
  })()
  if (!(gain > 0.05)) return null
  const plan = planFor(digits, gain, cycle, kind),
    far = Math.ceil(gain * plan.reach) + SPARE,
    wide = Math.min(bits, digits + far)
  if (count < plan.reach + 2 || digits + far > bits) return null
  // ψ(x) = x + bend·x² + … の係数。F(w) = λw + Bw² + … から、bend = B/(λ² - λ)。
  const bendAt = (scale) => {
    const [parameter, point, slope] = [c, around.point, around.slope].map((v) => rescale(v, bits, scale)),
      size = Math.floor(scale / 3),
      by = 1n << BigInt(scale - size),
      lines = list?.map((v) => rescale(v, bits, scale))
    const lap = (w) => {
      let z = add(point, w)
      for (let n = 0; n < cycle; n++) z = lines ? evaluate(lines, z, scale) : step(scale)(z, parameter)
      return sub(z, point)
    }
    const curve = add(lap([by, 0n]), lap([-by, 0n])).map((v) => shift(v, 2 * size - 1))
    return over(curve, sub(times(slope, slope, scale), slope), scale)
  }
  const fine = BEND_BITS,
    point = rescale(around.point, bits, fine),
    bend = bendAt(fine)
  // 始点の少し前の点の座標 x = w - bend·w² から、T 周前の座標を見積もる。
  const back = Math.ceil(SEED_DISTANCE / gain),
    passed = trail(back)
  if (!passed) return null
  const w = sub(rescale(passed.point, passed.bits, fine), point),
    inverse = over([1n << BigInt(wide), 0n], rescale(around.slope, bits, wide), wide),
    less = power(rescale(inverse, wide, fine), plan.reach - back, fine)
  const seed = { m: times(sub(w, times(bend, times(w, w, fine), fine)), less.m, fine), e: less.e, bits: fine }
  const local = {
    list: list?.map((z) => rescale(z, bits, wide)),
    general: list ? null : { formula: tool.formula, c: rescale(c, bits, wide), bits: wide, flips },
    point: rescale(around.point, bits, wide),
    inverse,
    bend,
    bits: wide,
    cycle,
    gain,
  }
  const x = yield* withUnit(digitBits(wide), (unit) =>
    homeCoordinate(local, rescale(start, bits, wide), seed, { ...plan, digits, unit, width }),
  )
  if (!x) return null
  // 一周目のずれ w は、x·μ^(count - T) の座標にある。
  const shrink = power(inverse, count - plan.reach, wide),
    product = times(x, shrink.m, wide),
    linear = product.map((v) => shift(v, bits - wide + shrink.e)),
    // 二次の項は、結果の桁に現れるところまで求める。
    exact = Math.min(bits, Math.max(fine, 3 * (bits + 2 * sizeOf(linear, bits) + SPARE))),
    target = add(linear, times(rescale(exact > fine ? bendAt(exact) : bend, exact, bits), times(linear, linear, bits), bits))
  // 周期点からのずれが target になる c へ、微分を使って一度で動かす。
  const nudge = 1n << BigInt(Math.max(1, bits + sizeOf(linear, bits) - SPARE)),
    gap = sub(landed, around.point)
  const rateFor = (moved) => {
    const lines = list && longCoefficients(tool, moved, bits),
      other = (lines || !list) && cycleOf(moved, lines, around.point, bits)
    return other && sub(sub(arrive(moved, lines), other.point), gap)
  }
  const rate = rateFor([c[0] + nudge, c[1]]),
    // c について正則でなければ、縦にも動かして、二元一次の式を解く。
    side = plain ? rate && [-rate[1], rate[0]] : rateFor([c[0], c[1] + nudge])
  if (!rate || !side) return null
  const size = rate[0] * side[1] - rate[1] * side[0],
    [x0, y0] = sub(target, gap)
  if (!size) return null
  // 割り算の端数は刻みの大きさだけ残るので、刻みを先に掛けて、最後の桁まで求める。
  const move = [((x0 * side[1] - y0 * side[0]) * nudge) / size, ((rate[0] * y0 - rate[1] * x0) * nudge) / size]
  return { c: add(c, move), bits, plan: { ...plan, gain, far } }
}

/** 頼まれた計算を、このスレッドで順に行う。 */
export function runHere(work) {
  let step = work.next()
  while (!step.done) {
    let results
    try {
      results = step.value.map(runSegment)
    } catch (error) {
      step = work.throw(error)
      continue
    }
    step = work.next(results)
  }
  return step.value
}

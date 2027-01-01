// 反発する周期軌道のそばを長く回ってから始点へ戻る核を、一反復ずつ進めずに求める。
// 周期点のまわりには、一周期の写像 F がちょうど λ 倍になる座標 x がある（z = ψ(x)、F(ψ(x)) = ψ(λx)）。核の条件は、
// 何百万周しても「一周目の x を λ^k 倍すると、始点の x になる」という一つの式で書ける。始点の x だけが、長い計算を要する。
// 始点の x は、始点へ着く軌道の最後の T 周から求める。j 周前の点は ψ(μ^j x)（μ = 1/λ）なので、T + 1 個の点の一次結合で
// x の二乗以上の項を順に消すと、誤差は 2^-(log2|λ|·T²/2) まで減る。必要な周回は、桁数の平方根で済む。
// z の多項式で書ける、正則な式だけを扱う。式は、値を計算する関数だけから読み取る。
import { digitBits, longComplex, release, reserve, RoundingError } from './longComplex.mjs'

// 式の形を調べる計算の桁数。
const FEW_BITS = 512
// 扱う多項式の次数の上限。
const MAX_DEGREE = 12
// 係数を整数とみなす丸めの幅（ビット）と、整数として扱う大きさの上限。
const NOISE = 24n,
  SMALL = 1024n
// ψ の二次の係数を求める計算の桁数と、差分の刻み（2 の冪）。
const BEND_BITS = 900,
  BEND_STEP = 300
// 丸めの誤差に残す桁。
const SPARE = 64
// 軌道を一周期ぶん進める計算と、外挿で点を一つ加える計算の重さ。周期一反復の二乗を 1 とする。
const ORBIT_COST = 2.75,
  POINT_COST = 5.75
// 最後の段だけで、軌道を一反復進める計算の重さと、軌道を区間に分ける桁数の下限。
const CHAIN_COST = 1.65,
  LEAST_SPLIT = 1500
// 初めの見積もりに使う点の、周期点からの距離（2 の冪）と、そこから分かる桁数。
const SEED_DISTANCE = 48,
  SEED_BITS = 70,
  // 桁を倍にするたびに、丸めなどで失う桁。
  STEP_LOSS = 8

const abs = (v) => (v < 0n ? -v : v)
const shift = (v, by) => (by >= 0 ? v << BigInt(by) : v >> BigInt(-by))
export const rescale = (z, from, to) => z.map((v) => shift(v, to - from))
export const add = (a, b) => [a[0] + b[0], a[1] + b[1]]
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1]]
export const times = ([a, b], [c, d], bits) => {
  const p = a * c,
    q = b * d,
    by = BigInt(bits)
  return [(p - q) >> by, ((a + b) * (c + d) - p - q) >> by]
}
export const over = ([a, b], [c, d], bits) => {
  const size = c * c + d * d,
    by = BigInt(bits)
  return [((a * c + b * d) << by) / size, ((b * c - a * d) << by) / size]
}
const bitLength = (v) => {
  const text = abs(v).toString(16)
  return v ? 4 * text.length - Math.clz32(parseInt(text[0], 16)) + 28 : 0
}
// 2^-bits を単位とする点の大きさ（log2 の切り上げ）。
export const sizeOf = (z, bits) => Math.max(...z.map(bitLength)) - bits

// (a·2^e)^k を、仮数と 2 の指数で返す。
export function power(a, k, bits) {
  const trim = (z, e) => {
    const by = sizeOf(z, bits)
    return { m: z.map((v) => shift(v, -by)), e: e + by }
  }
  let whole = { m: [1n << BigInt(bits), 0n], e: 0 },
    square = trim(a, 0)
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
const evaluate = (list, z, bits) => list.reduceRight((sum, a) => add(times(sum, z, bits), a), [0n, 0n])
const slopeOf = (list) => list.slice(1).map((z, k) => z.map((v) => v * BigInt(k + 1)))

// 周期点と、一周期の写像の微分 λ。z は 2^-from が単位の近似値で、桁を倍にしながら求める。
export function cyclePoint({ step, list }, z, from, cycle, c, bits) {
  let now = Math.min(Math.max(256, from), bits)
  z = rescale(z, from, now)
  const around = (slopes, last) => {
    const parameter = rescale(c, bits, now),
      half = last ? now : Math.ceil(now / 2) + 32,
      lines = slopes.map((v) => rescale(v, bits, half))
    let end = z,
      slope = [1n << BigInt(half), 0n]
    for (let n = 0; n < cycle; n++) {
      slope = times(slope, evaluate(lines, rescale(end, now, half), half), half)
      end = step(now)(end, parameter)
    }
    return { end, slope, half }
  }
  const slopes = slopeOf(list)
  for (let k = 0; k < 80; k++) {
    const { end, slope, half } = around(slopes),
      gap = sub(end, z),
      size = gap.some(Boolean) ? sizeOf(gap, now) : -Infinity
    const move = over(gap, rescale(sub(slope, [1n << BigInt(half), 0n]), half, now), now)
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
const scaled = (long, x, by) => (by === 1 ? x : long.carry(x.map((v) => v * by)))
const slopeTerms = (long, terms) =>
  terms.slice(1).map((a, k) => (a === null ? null : typeof a === 'number' ? a * (k + 1) : scaled(long, a, k + 1)))

// 係数 terms の多項式を計算する関数。小さい整数の係数は、そのまま掛ける。
// 足し算は、積を繰り上げるときに一緒に行う。桁の大きさがそろい、次の積の丸めに余裕が残る。
function longPolynomial(long, terms) {
  const whole = terms.map((a) => (typeof a === 'number' ? constant(a, 2) : a))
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
      held = terms[degree]
    for (let k = degree - 1; k >= 0; k--) {
      if (terms[k] === null && k) continue
      const by = degree - k
      if (held === 1 && by > 1) held = powersOf(kept, by, whole[k])
      else if (typeof held === 'number') held = plusCarried(long, scaled(long, powersOf(kept, by), held), whole[k])
      else held = long.mul(held, powersOf(kept, by), n, whole[k])
      degree = k
    }
    // 次数 0 の多項式（定数）。
    return typeof held === 'number' ? constant(held, n) : held
  }
}
const plusCarried = (long, x, a) => (a ? long.carry(long.add(x, long.top(a, x.length / 2))) : x)

/**
 * start から laps 周ぶん軌道を進め、終点と、始点のずれに対する微分の逆数を返す。区間ごとに独立なので、別のスレッドで計算できる。
 * marks の周では途中の点と微分も返し、take があれば、通る点の外挿の和（makeElimination）も返す。
 */
export function runSegment({ unit, terms, cycle, start, few, laps, marks, take }) {
  reserve(start.length / 2)
  const long = longComplex(unit),
    value = longPolynomial(long, terms),
    slope = longPolynomial(long, slopeTerms(long, terms)),
    n = start.length / 2,
    held = unit * (few - 1),
    sums = take && makeElimination(long, take, n, few),
    noted = []
  // 始点のずれに対する微分。大きくなるので、桁ごとの指数を分けて持つ。
  let z = start,
    d = constant(1, few),
    lift = 0
  sums?.take(z, d, lift)
  for (let lap = 1; lap <= laps; lap++) {
    for (let i = 0; i < cycle; i++) {
      d = long.mul(d, slope(long.top(z, few)), few)
      if (Math.max(Math.abs(d.at(-1)), Math.abs(d.at(-2))) > 64) {
        // 一桁ぶん小さくする。
        const less = new Float64Array(d.length)
        less.set(d.subarray(2))
        d = less
        lift++
      }
      z = value(z)
    }
    if (marks.includes(lap)) noted.push({ lap, point: long.toBig(z, unit * (n - 1)), slope: long.toBig(d, held), lift })
    if (lap < take?.count) sums.take(z, d, lift)
  }
  return {
    end: long.toBig(z, unit * (n - 1)),
    inverse: over([1n << BigInt(held), 0n], long.toBig(d, held), held),
    lift,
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
  { list, point, inverse, bend, bits, cycle, gain },
  target,
  seed,
  { digits, reach, points, unit, width },
) {
  const long = longComplex(unit),
    full = long.digitsFor(bits),
    far = bits - digits,
    terms = termsOf(long, list, bits, full),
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
      parts = stages.length && n >= LEAST_SPLIT ? width : 1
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
      own = terms.map((a) => (a instanceof Float64Array ? long.top(a, n) : a)),
      base = long.top(center, n),
      unitary = last && long.fromBig(inverse, bits, n)
    const jobs = starts.map(({ point: from, bits: scale }, i) => {
      const first = cuts[i],
        laps = cuts[i + 1] - first
      return {
        unit,
        terms: own,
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
      moves[i] = move = times(sub(move, gap), parts[i].inverse, held + unit * parts[i].lift)
    }
    if (last) return joinSums(long, parts.map(({ sums }) => sums).filter(Boolean), moves, n, held, bits)
    starts = [{ point: add(rescale(starts[0].point, starts[0].bits, narrow), moves[0]), bits: narrow }]
    parts.forEach(({ noted }, i) => {
      for (const mark of noted)
        starts.push({ point: add(mark.point, times(mark.slope, moves[i], held - unit * mark.lift)), bits: narrow })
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
      moved = slopes ? carried(long, sum, long.fromBig(times(slopes, moves[i], held), narrow, n), n) : long.top(sum, n)
    if (!value) {
      value = moved
      norm = own
      continue
    }
    const [mine, now, rest, scale, other] = [moved, own, weight, value, norm].map((x) => long.spectrum(x, n))
    value = long.products(
      [
        [mine, other],
        [rest, scale],
      ],
      n,
    )
    norm = long.products([[now, other]], n)
    release(mine, now, rest, scale, other)
  }
  // 一次の項の係数は norm になり、値にも分母として norm が残っている。
  return over(long.toBig(value, bits), long.toBig(long.square(norm), bits), bits)
}
const carried = (long, x, y, n) => long.carry(long.add(long.top(x, n), y))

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
function makeElimination(long, { first, points, gain, center, inverse, more }, n, few) {
  const fewer = (lead) => Math.floor((0.99 * gain * lead) / long.unit),
    m = Math.max(2, Math.min(n, n + 1 - fewer((first * (first + 3)) / 2))),
    thin = few + 1 - fewer((first * (first + 1)) / 2),
    slim = thin > 3 ? Math.min(few, thin) : 0
  const stride = long.spectrum(inverse, n),
    final = long.spectrum(powerOf(long, inverse, points + 2), m),
    same = m === n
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
    const terms = [[near, long.spectrum(sum, m), -1]],
      scale = long.spectrum(norm, n)
    if (w) terms.push([heavy, long.spectrum(w, m)])
    sum = long.carry(long.add(sum, long.products(terms, m)))
    norm = long.carry(long.add(norm, long.products([[now, scale]], n), -1))
    release(scale, now, same ? null : near, ...terms.map(([, value]) => value))
    if (slim) {
      const rest = [[long.spectrum(step, slim), long.spectrum(slopes, slim), -1]]
      if (w) rest.push([long.spectrum(raise(weight, lift, slim), slim), long.spectrum(d, slim)])
      slopes = long.carry(long.add(slopes, long.products(rest, slim)))
      release(...rest.flatMap(([a, b]) => [a, b]))
    }
    step = next
    now = ahead
    near = close
  }
  return {
    take(z, d, lift) {
      const w = long.carry(long.add(long.top(z, m), center, -1))
      if (sum) return advance(w, d, lift)
      sum = w
      norm = constant(1, n)
      slopes = long.top(d, slim).slice()
    },
    end() {
      if (more) advance(null)
      return {
        sum,
        norm,
        weight: more ? weight : null,
        slopes: slim ? long.toBig(slopes, long.unit * (few - 1)) : null,
      }
    },
  }
}
// x^k。
function powerOf(long, x, k) {
  let whole = null
  for (let square = x; k; k >>= 1) {
    if (k & 1) whole = whole ? long.mul(whole, square) : square
    if (k > 1) square = long.square(square)
  }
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
function planFor(digits, gain, cycle) {
  const area = digits / gain,
    each = ORBIT_COST * cycle,
    points = Math.ceil(Math.min(Math.sqrt(2 * area), Math.sqrt((area * each) / (each / 2 + POINT_COST)))) + 1
  return { points, reach: Math.ceil(area / points + points / 2) + 2 }
}

/**
 * 核の c を求める。near は反発する周期へ落ちる c（2^-from が単位）、d は near から核までのずれで、goal 桁より十分に細かい。
 * home は始点、enter 反復後の点から cycle 反復ごとに count 周すると、始点に戻る。trail(back) は、始点へ戻る back 周前の点を返す。
 * 返す c は、2^-bits を単位として、核から 2^-(bits - SPARE) 以内にある。扱えない場合は null を返す。
 * 長い計算は、runSegment に渡す条件の並びを yield して頼む。width は、同時に頼む数の目安。
 */
export function* passingHome(tool, { near, from, guess, enter, cycle, count, digits, bits, trail }, width = 1) {
  const { start } = tool.at(bits),
    c = rescale(near, from, bits).map((v, i) => v + guess[i]),
    step = (scale) => tool.at(scale).step
  const list = longCoefficients(tool, c, bits)
  if (!list) return null
  const arrive = (parameter) => {
    let z = start
    for (let n = 0; n < enter; n++) z = step(bits)(z, parameter)
    return z
  }
  const cycleOf = (parameter, lines, z, scale) => cyclePoint({ step, list: lines }, z, scale, cycle, parameter, bits)
  const landed = arrive(c),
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
  const plan = planFor(digits, gain, cycle),
    far = Math.ceil(gain * plan.reach) + SPARE,
    wide = Math.min(bits, digits + far)
  if (count < plan.reach + 2 || digits + far > bits) return null
  // ψ(x) = x + bend·x² + … の係数。F(w) = λw + Bw² + … から、bend = B/(λ² - λ)。
  const fine = BEND_BITS,
    few = list.map((z) => rescale(z, bits, fine)),
    point = rescale(around.point, bits, fine),
    slope = rescale(around.slope, bits, fine)
  const lap = (w) => {
    let z = add(point, w)
    for (let n = 0; n < cycle; n++) z = evaluate(few, z, fine)
    return sub(z, point)
  }
  const by = 1n << BigInt(fine - BEND_STEP),
    curve = add(lap([by, 0n]), lap([-by, 0n])).map((v) => shift(v, 2 * BEND_STEP - 1)),
    bend = over(curve, sub(times(slope, slope, fine), slope), fine)
  // 始点の少し前の点の座標 x = w - bend·w² から、T 周前の座標を見積もる。
  const back = Math.ceil(SEED_DISTANCE / gain),
    passed = trail(back)
  if (!passed) return null
  const w = sub(rescale(passed.point, passed.bits, fine), point),
    inverse = over([1n << BigInt(wide), 0n], rescale(around.slope, bits, wide), wide),
    less = power(rescale(inverse, wide, fine), plan.reach - back, fine)
  const seed = { m: times(sub(w, times(bend, times(w, w, fine), fine)), less.m, fine), e: less.e, bits: fine }
  const local = {
    list: list.map((z) => rescale(z, bits, wide)),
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
    target = add(linear, times(rescale(bend, fine, bits), times(linear, linear, bits), bits))
  // 周期点からのずれが target になる c へ、微分を使って一度で動かす。
  const nudge = 1n << BigInt(Math.max(1, bits + sizeOf(linear, bits) - SPARE)),
    moved = [c[0] + nudge, c[1]],
    lines = longCoefficients(tool, moved, bits),
    other = lines && cycleOf(moved, lines, around.point, bits)
  if (!other) return null
  const gap = sub(landed, around.point),
    rate = sub(sub(arrive(moved), other.point), gap),
    // 割り算の端数は刻みの大きさだけ残るので、刻みより細かい桁まで求める。
    move = over(sub(target, gap), rate, bits).map((v) => (v * nudge) >> BigInt(bits))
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

import { LEAST_LONG, longProduct, over, times, timesReal } from './longComplex.mjs'

// 円の内接・外接の正方形で分類し、境界帯だけ元の固定小数点の平方判定を使う。
export function fixedEscapeCheck(radius) {
  if (radius === null) return () => false
  // 桁が多いと半径の二乗にも時間がかかるので、境界帯の点が初めて来たときに求める。
  let limit
  const min = -radius
  const inner = (radius * 181n) >> 8n, innerMin = -inner // 2 * 181² < 256²
  return (x, y) => x < min || x > radius || y < min || y > radius ||
    ((x < innerMin || x > inner || y < innerMin || y > inner) && x * x + y * y > (limit ??= radius * radius))
}

// 絶対値などの折り目で、どちら側の式を使ったかを順に記録し、近くの点でも同じ側の式を使わせる。
// 折り目をまたぐ点も、同じ側の式を延ばした値になる。一つの側に留まる軌道は、折り目のない写像の軌道として扱える。
export function makeFolds() {
  const folds = { signs: [], values: [], at: 0, replay: false, side, start }
  // signs を渡すとその側の式を使い、渡さなければ実際の側を記録する。
  function start(signs = null) {
    folds.replay = !!signs
    folds.signs = signs ?? []
    folds.values = []
    folds.at = 0
  }
  function side(x) {
    const sign = folds.replay ? folds.signs[folds.at++] : x < 0n ? -1 : 1
    if (!folds.replay) folds.signs.push(sign)
    folds.values.push(sign < 0 ? -x : x)
    return sign
  }
  return folds
}

// 直前と同じ引数なら、求めた値をそのまま返す。sin と cos のように、同じ級数の組を続けて使う式のため。
function keepLast(evaluate) {
  let last = null, result
  return (x) => {
    if (x !== last) {
      result = evaluate(x)
      last = x
    }
    return result
  }
}

// 複素数の積を三回の掛け算で求める桁数。
const LONG = 1024
// 級数の引数を先に小さくし、二乗を二回の掛け算で求める桁数。これより短い桁では、得が小さい。
const REDUCED = 384

// 級数の項数と倍角の回数が釣り合うように、引数を 2 の何乗で割るか。
const halvingsFor = (bits) => Math.round(Math.sqrt(bits) * 0.8)

// 級数の冪を分けて掛け合わせる桁数。これより長い桁では、長い掛け算の回数が桁数の立方根に比例するまで減る。
const SPLIT = 2000
const splitHalvings = (bits) => Math.round(Math.cbrt(bits))

// s の級数 Σ s^k / (ratio(1)…ratio(k)) を、ratios に渡した式の数だけ求める。|s| < 2^-size。
// 冪は √項数 個だけ求めて使い回し、残りは小さい整数の割り算と、まとめて掛ける長い掛け算で済ませる（Smith の方法）。
function splitSeries(s, size, bits, ratios) {
  let count = 1
  for (let left = Number(bits); left > 0; count++) left -= size + Math.log2(Number(ratios[0](BigInt(count))))
  const width = Math.max(1, Math.round(Math.sqrt(ratios.length * count))), powers = [1n << bits, s]
  for (let k = 2; k <= width; k++) powers.push(k % 2 ? (powers[k - 1] * s) >> bits : (powers[k / 2] * powers[k / 2]) >> bits)
  return ratios.map((ratio) => {
    // 割り算は、除数の積が一語に収まる間はまとめる。
    let sum = 0n, under = 1n
    for (let k = count; k >= 0; k--) {
      const by = ratio(BigInt(k + 1))
      if (under * by >> 63n) {
        sum /= under
        under = 1n
      }
      under *= by
      sum += powers[k % width] * under
      if (k && k % width === 0) {
        sum = ((sum / under) * powers[width]) >> bits
        under = 1n
      }
    }
    return sum / under
  })
}

// w 桁の |r| < 1 の指数。引数を小さくして級数を短くし、二乗を繰り返して戻す。丸めは最後の数桁に収まる。
function shortExp(r, w) {
  if (w >= SPLIT) {
    const halvings = splitHalvings(w), extra = BigInt(halvings + 24), bits = BigInt(w) + extra, unit = 1n << bits
    let sum = splitSeries(r << (extra - BigInt(halvings)), halvings, bits, [(k) => k])[0] - unit
    for (let k = 0; k < halvings; k++) sum = (sum << 1n) + ((sum * sum) >> bits)
    return (unit + sum) >> extra
  }
  const halvings = halvingsFor(w), extra = BigInt(halvings + 16), bits = BigInt(w) + extra, unit = 1n << bits
  const x = r << (extra - BigInt(halvings))
  let term = x, sum = x
  for (let k = 2n; term > 1n || term < -1n; k++) {
    term = ((term * x) >> bits) / k
    sum += term
  }
  // 1 との差のまま二乗すると、足し算の桁落ちが起きない。
  for (let k = 0; k < halvings; k++) sum = (sum << 1n) + ((sum * sum) >> bits)
  return (unit + sum) >> extra
}

// w 桁の 0 <= r < 2 の余弦と正弦。
function shortSincos(r, w) {
  if (w >= SPLIT) {
    const halvings = splitHalvings(w), extra = BigInt(2 * halvings + 24), bits = BigInt(w) + extra, unit = 1n << bits
    const x = r << (extra - BigInt(halvings)), square = (x * x) >> bits
    const [odd, even] = splitSeries(-square, 2 * halvings - 2, bits, [(k) => 2n * k * (2n * k + 1n), (k) => (2n * k - 1n) * 2n * k])
    let sin = (x * odd) >> bits, less = unit - even
    for (let k = 0; k < halvings; k++) {
      sin = (sin * (unit - less)) >> (bits - 1n)
      less = (less * ((unit << 1n) - less)) >> (bits - 1n)
    }
    return [(unit - less) >> extra, sin >> extra]
  }
  const halvings = halvingsFor(w), extra = BigInt(2 * halvings + 16), bits = BigInt(w) + extra, unit = 1n << bits
  const x = r << (extra - BigInt(halvings)), square = (x * x) >> bits
  // 正弦と、1 から余弦を引いた値を求める。
  let term = x, sin = x
  for (let k = 2n; term > 1n || term < -1n; k += 2n) {
    term = -((term * square) >> bits) / (k * (k + 1n))
    sin += term
  }
  let less = square >> 1n
  term = less
  for (let k = 3n; term > 1n || term < -1n; k += 2n) {
    term = -((term * square) >> bits) / (k * (k + 1n))
    less += term
  }
  // 倍角：1 - cos 2x = 2(1 - cos x)(1 + cos x)、sin 2x = 2 sin x cos x。
  for (let k = 0; k < halvings; k++) {
    sin = (sin * (unit - less)) >> (bits - 1n)
    less = (less * ((unit << 1n) - less)) >> (bits - 1n)
  }
  return [(unit - less) >> extra, sin >> extra]
}

// 倍精度の近似値 start から始め、桁数を増やしながら直す。step は、w 桁の近似値を約 6.5 倍の桁まで合わせる。
function refine(start, w, step) {
  const widths = [w]
  while (widths[0] > 280) widths.unshift(Math.ceil(widths[0] / 6) + 24)
  let value = null, last = 0
  for (const next of widths) {
    value = value === null ? BigInt(Math.round(start * 2 ** 52)) << BigInt(next - 52) : value << BigInt(next - last)
    value = step(value, next)
    last = next
  }
  return value
}

// t の奇数次の級数 t + s t^3/3 + t^5/5 + …を、7 乗の手前まで足す。
function oddSeries(t, w, sign) {
  const bits = BigInt(w), square = (t * t) >> bits, cube = (t * square) >> bits
  return t + (sign * cube) / 3n + ((cube * square) >> bits) / 5n
}

// 1/d の逆双曲線正接（sign が -1n なら逆正接）を w 桁で求める。小さい整数で割るだけなので、余分の桁を持っても軽い。
function inverseSeries(d, w, sign) {
  if (w >= SPLIT) {
    // 長い桁では、項を二つずつ通分してまとめる。
    const square = d * d, count = Math.ceil((w + 40) / (2 * Math.log2(Number(d)))) + 1
    const gather = (from, to) => {
      if (to - from === 1) return { top: sign < 0n && from % 2 ? -1n : 1n, bottom: BigInt(2 * from + 1), power: 1n }
      const middle = (from + to) >> 1, a = gather(from, middle), b = gather(middle, to), step = b.power * square
      return { top: a.top * b.bottom * step + b.top * a.bottom, bottom: a.bottom * b.bottom, power: a.power * step }
    }
    const { top, bottom, power } = gather(0, count)
    return (top << BigInt(w + 32)) / (bottom * power * d)
  }
  let power = (1n << BigInt(w + 32)) / d, sum = power
  for (let k = 3n; power; k += 2n) {
    power = (sign * power) / (d * d)
    sum += power / k
  }
  return sum
}
const longLogTwo = keepLast((w) => (2n * inverseSeries(3n, w, 1n)) >> 32n)
const longPi = keepLast((w) => (16n * inverseSeries(5n, w, -1n) - 4n * inverseSeries(239n, w, -1n)) >> 32n)

const topNumber = (v, w) => Number(v >> BigInt(w - 52)) * 2 ** -52

// w 桁の 1 <= v < 2 の自然対数。
const shortLog = (v, w) => refine(Math.log(topNumber(v, w)), w, (y, p) => {
  const e = shortExp(y, p), x = v >> BigInt(w - p)
  return y + 2n * oddSeries(((x - e) << BigInt(p)) / (x + e), p, 1n)
})

// 0 <= y <= x の点 (x, y) の偏角。x は 2^w 以上に直しておく。
const shortArg = (x, y, w) => refine(Math.atan2(Number(y >> BigInt(w - 52)), Number(x >> BigInt(w - 52))), w, (angle, p) => {
  const drop = BigInt(w - p), u = x >> drop, v = y >> drop, [c, s] = shortSincos(angle < 0n ? 0n : angle, p), from = angle < 0n ? 0n : angle
  return from + oddSeries(((v * c - u * s) << BigInt(p)) / (u * c + v * s), p, -1n)
})

// 深いズーム用の固定小数点演算。乗算と除算のたびに小数部の桁をそろえる。
// quick を渡すと、長い桁では掛け算と級数の項を減らす。最後の数桁の丸めが変わるので、同じ丸めを GPU で再現する計算には使わない。
export function fixedMath(precision, folds = null, quick = false) {
  const bits = BigInt(precision), reduced = quick && precision >= REDUCED
  const unit = 1n << bits
  const zero = [0n, 0n],
    one = [unit, 0n]
  const abs = (x) => (x < 0n ? -x : x)
  const foldAbs = folds ? (x) => (folds.side(x) < 0 ? -x : x) : abs
  // 桁が多いときは、x² - y² と xy を一度に求める。直前の値を覚えておき、続けて求める積 xy と (2x)y に使う。
  const long = quick && precision >= LEAST_LONG
  let last = null
  const squares = (x, y) => {
    const found = longProduct([x, y], null, precision)
    if (!found) return ((x + y) * (x - y)) >> bits
    last = { x, y, double: x + x, product: found[1] >> 1n, twice: found[1] }
    return found[0]
  }
  const squareDifference = (x, y) => (long && x && y ? squares(x, y) : mul(x + y, x - y))
  const mul = long ? (a, b) => {
    if (last && ((a === last.x && b === last.y) || (a === last.y && b === last.x))) return last.product
    if (last && a === last.double && b === last.y) return last.twice
    return timesReal(a, b, precision) ?? (a * b) >> bits
  } : (a, b) => (a * b) >> bits
  // 級数は負の積もゼロ方向に丸める。2の冪の分は先に落として、残りの小さい整数だけで割る。
  const truncateProduct = (a, b) => {
    const n = a * b
    return n < 0n ? -((-n) >> bits) : n >> bits
  }
  const div = (a, b) => (a << bits) / b
  const integer = (n) => BigInt(n) * unit
  const real = (n) => [integer(n), 0n]
  function literal(value) {
    const [mantissa, exponent = '0'] = String(value).toLowerCase().split('e')
    const fraction = mantissa.split('.')[1]?.length ?? 0
    if (Number(value) === 0 || fraction - Number(exponent) > precision + mantissa.length) return 0n
    if (!Number.isFinite(Number(value))) throw new RangeError('literal')
    const scale = BigInt(fraction - Number(exponent))
    const digits = BigInt(mantissa.replace('.', '')) * unit
    return scale > 0 ? digits / 10n ** scale : digits * 10n ** -scale
  }
  const add = ([x, y], [u, v]) => [x + u, y + v]
  const sub = ([x, y], [u, v]) => [x - u, y - v]
  // 桁が多いときは、足し算を増やして掛け算を四回から三回に減らす方が速い。
  const product = !quick || precision < LONG ? ([x, y], [u, v]) => [mul(x, u) - mul(y, v), mul(x, v) + mul(y, u)] : (a, b) => {
    const [x, y] = a, [u, v] = b
    if (y && v && precision >= LEAST_LONG) return times(a, b, precision)
    const p = x * u, q = y * v
    if (!y || !v) return [p >> bits, (y ? y * u : x * v) >> bits]
    return [(p - q) >> bits, ((x + y) * (u + v) - p - q) >> bits]
  }
  // 二乗は、和と差の積にすると掛け算が二回で済む。
  const square = reduced ? (z) => {
    const [x, y] = z
    return (x && y && longProduct(z, null, precision)) || [((x + y) * (x - y)) >> bits, (x * y) >> (bits - 1n)]
  } : ([x, y]) => {
    const xy = mul(x, y)
    return [mul(x, x) - mul(y, y), xy + xy]
  }
  const norm = ([x, y]) => mul(x, x) + mul(y, y)
  const denominatorMin = literal(1e-12) << bits
  function divide([x, y], [u, v], guard = false) {
    let denominator = u * u + v * v
    if (guard && denominator < denominatorMin) denominator = denominatorMin
    else if (quick && precision >= LEAST_LONG) return over([x, y], [u, v], precision)
    return [div(x * u + y * v, denominator), div(y * u - x * v, denominator)]
  }
  function integerSqrt(value) {
    if (value === 0n) return 0n
    const size = value.toString(2).length
    if (size >= 4096) {
      // 上位半分の桁の平方根に、一度だけニュートン法を当てる。
      const low = BigInt(size >> 2), high = integerSqrt(value >> (2n * low))
      let root = ((high << low) + (value >> low) / high) >> 1n
      while (root * root > value) root--
      while ((root + 1n) * (root + 1n) <= value) root++
      return root
    }
    let root = 1n << BigInt(Math.ceil(size / 2))
    if (size >= 128 && value > 0n) {
      // 上位 51～52 ビットから初期値だけを求め、整数の平方で上界を検証する。
      const shift = BigInt(Math.ceil((size - 52) / 2))
      const top = Number(value >> (2n * shift))
      const estimate = BigInt(Math.floor(Math.sqrt(top)) + 1) << shift
      if (estimate * estimate >= value) root = estimate
    }
    for (;;) {
      const next = (root + value / root) / 2n
      if (next >= root) return root
      root = next
    }
  }
  const sqrt = (x) => integerSqrt(x * unit)
  // 自然対数は仮数を [1, 2) に収め、atanh の級数を使う。
  function series(x, alternating) {
    let term = x,
      sum = x
    const ratio = mul(x, x) * (alternating ? -1n : 1n)
    for (let k = 3; term < -1n || term > 1n; k += 2) {
      term = truncateProduct(term, ratio)
      sum += term / BigInt(k)
    }
    return sum
  }
  let logTwo, piValue
  function pi() {
    piValue ??= reduced ? longPi(precision) : 16n * series(unit / 5n, true) - 4n * series(unit / 239n, true)
    return piValue
  }
  const naturalTwo = () => (logTwo ??= reduced ? longLogTwo(precision) : 2n * series(unit / 3n, false))
  function log(x) {
    if (x === unit) return 0n
    if (x <= 0n) throw new RangeError('log')
    const e = BigInt(x.toString(2).length - 1) - bits
    const v = x >> e
    naturalTwo()
    if (reduced) return shortLog(v, precision) + e * logTwo
    return 2n * series(div(v - unit, v + unit), false) + e * logTwo
  }
  function exp(x) {
    if (x === 0n) return unit
    naturalTwo()
    const e = -logTwo < x && x < logTwo ? 0n : x / logTwo
    if (e > bits + 1024n) throw new RangeError('exp')
    if (e < -bits - 1n) return 0n
    const r = e === 0n ? x : x - e * logTwo
    if (reduced) return shortExp(r, precision) << e
    let term = unit,
      sum = unit
    for (let k = 1; term !== 0n; k++) {
      term = truncateProduct(term, r) / BigInt(k)
      sum += term
    }
    return sum << e
  }
  // ±x の指数を同時に求める。縮約と各項の除算はゼロ方向に丸めるため、
  // 符号を反転した級数と奇数次の項だけ符号が異なる。
  const hyperbolicPair = keepLast((x) => {
    if (x === 0n) return [unit, 0n]
    naturalTwo()
    const e = x / logTwo
    if (abs(e) > bits + 1024n) throw new RangeError('exp')
    const r = x - e * logTwo
    let term = unit, even = unit, odd = 0n
    if (reduced) {
      // 符号を変えた引数で、値の符号だけが変わるようにする。
      const p = shortExp(abs(r), precision), q = (unit << bits) / p
      even = (p + q) >> 1n
      odd = r < 0n ? -((p - q) >> 1n) : (p - q) >> 1n
    } else for (let k = 1; term !== 0n; k++) {
      term = truncateProduct(term, r) / BigInt(k)
      if (k & 1) odd += term
      else even += term
    }
    const p = e < -bits - 1n ? 0n : (even + odd) << e
    const q = e > bits + 1n ? 0n : (even - odd) >> e
    return [(p + q) / 2n, (p - q) / 2n]
  })
  const sincos = keepLast((x) => {
    if (x === 0n) return [unit, 0n]
    const half = pi() / 2n
    const turns = -half < x && x < half ? 0n : x / half
    const r = turns === 0n ? x : x - turns * half
    const quadrant = Number(turns & 3n)
    let sin = r,
      cos = unit,
      term = r
    if (reduced) {
      const pair = shortSincos(abs(r), precision)
      cos = pair[0]
      sin = r < 0n ? -pair[1] : pair[1]
    } else for (let k = 2; term !== 0n; k++) {
      term = truncateProduct(term, r) / BigInt(k)
      const signed = k & 2 ? -term : term
      if (!(k & 1)) cos += signed
      else sin += signed
    }
    return [
      [cos, sin],
      [-sin, cos],
      [-cos, -sin],
      [sin, -cos],
    ][quadrant]
  })
  function arg([x, y]) {
    if (y === 0n) return x < 0n ? pi() : 0n
    if (x === 0n) return y < 0n ? -pi() / 2n : pi() / 2n
    let angle
    if (reduced) {
      // 八分円に収めてから求める。
      const u = abs(x), v = abs(y), [large, small] = u < v ? [v, u] : [u, v], shift = BigInt(precision + 1 - large.toString(2).length)
      angle = shift > 0n ? shortArg(large << shift, small << shift, precision) : shortArg(large >> -shift, small >> -shift, precision)
      if (u < v) angle = pi() / 2n - angle
    } else {
      const r = integerSqrt(x * x + y * y), t = div(abs(y), abs(x) + r)
      angle = 4n * series(div(t, unit + sqrt(unit + mul(t, t))), true)
    }
    if (x < 0n) angle = pi() - angle
    return y < 0n ? -angle : angle
  }
  const magnitude = ([x, y]) => x === 0n ? abs(y) : y === 0n ? abs(x) : integerSqrt(x * x + y * y)
  const polar = (radius, angle) => sincos(angle).map((v) => mul(radius, v))
  const exponential = ([x, y]) => polar(exp(x), y)
  const logarithm = (z) => [log(magnitude(z)), arg(z)]
  const bound = unit << (bits + 1024n), minBound = -bound
  function check(z) {
    if (z[0] < minBound || z[0] > bound || z[1] < minBound || z[1] > bound) throw new RangeError('overflow')
    return z
  }
  function power(z, [x, y], guard) {
    if (y === 0n && x % unit === 0n && abs(x / unit) <= 16777216n) {
      let n = Number(abs(x / unit)),
        result = one
      while (n > 0) {
        if (n % 2) result = check(result === one ? z : product(result, z))
        n = Math.floor(n / 2)
        if (n) z = check(square(z))
      }
      return x < 0n ? divide(one, result, guard) : result
    }
    if (!z[0] && !z[1]) {
      if (!y && x < 0n) throw new RangeError('pole')
      return zero
    }
    return exponential(product([x, y], logarithm(z)))
  }
  function trig([x, y], cosine, hyperbolic, tangent = false) {
    if (hyperbolic) [x, y] = [y, x]
    const [c, s] = sincos(x)
    const [ch, sh] = hyperbolicPair(y)
    if (tangent) {
      // 分子・分母を同じ三角・双曲線成分から組み立て、固定小数点での丸め順は維持する。
      const numerator = hyperbolic ? [mul(c, sh), mul(s, ch)] : [mul(s, ch), mul(c, sh)]
      return divide(numerator, [mul(c, ch), mul(s, hyperbolic ? sh : -sh)], true)
    }
    if (cosine) return [mul(c, ch), mul(s, hyperbolic ? sh : -sh)]
    return hyperbolic ? [mul(c, sh), mul(s, ch)] : [mul(s, ch), mul(c, sh)]
  }
  const mod = (x, y) => (y === 0n ? 0n : x - y * (x / y + (x % y !== 0n && x < 0n !== y < 0n ? -1n : 0n)))
  const fold = folds
    ? (x, r) => (folds.side(x - r) > 0 ? 2n * r - x : folds.side(x + r) < 0 ? -2n * r - x : x)
    : (x, r) => (x > r ? 2n * r - x : x < -r ? -2n * r - x : x)
  const functions = {
    complexAdd: add,
    complexSubtract: sub,
    complexMultiply: product,
    complexDivide: (a, b) => divide(a, b, true),
    convergenceDivide: (a, b) => divide(a, b),
    complexPower: power,
    complexRe: (a) => a[0],
    complexIm: (a) => a[1],
    complexAbs: magnitude,
    complexAbs2: norm,
    complexArg: arg,
    complexConj: ([x, y]) => [x, -y],
    complexFold: (a) => a.map(foldAbs),
    complexBoxFold: (a, b) => a.map((x) => fold(x, foldAbs(b[0]))),
    complexFract: (a) => a.map((x) => mod(x, unit)),
    complexMod: (a, b) => a.map((v, i) => mod(v, b[i])),
    complexRotate: (a, [x, y]) => product(a, polar(exp(-y), x)),
    complexExp: exponential,
    complexLog: logarithm,
    complexLog10: (a) => logarithm(a).map((v) => div(v, log(integer(10)))),
    complexSin: (a) => trig(a, false, false),
    complexCos: (a) => trig(a, true, false),
    complexSinh: (a) => trig(a, false, true),
    complexCosh: (a) => trig(a, true, true),
    complexTan: (a) => trig(a, false, false, true),
    complexTanh: (a) => trig(a, false, true, true),
    complexSqrt: (a) => polar(sqrt(magnitude(a)), arg(a) / 2n),
    complexAtanSqrt: ([x, y]) => polar(sqrt(magnitude([x, y])), arg(x < 0n ? [-x, -y] : [x, y]) / 2n),
    abs: foldAbs,
    'Math.sin': (x) => sincos(x)[1],
    'Math.cos': (x) => sincos(x)[0],
    'Math.exp': exp,
    'Math.cosh': (x) => hyperbolicPair(x)[0],
    'Math.sinh': (x) => hyperbolicPair(x)[1],
  }
  return {
    unit,
    bits,
    reduced,
    squareDifference,
    zero,
    one,
    functions,
    literal,
    integer,
    real,
    pi,
    exp,
    sincos,
    add,
    sub,
    mul,
    product,
    square,
    divide,
    norm,
    magnitude,
    check,
    abs,
    log,
    power,
  }
}

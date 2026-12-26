// 円の内接・外接の正方形で分類し、境界帯だけ元の固定小数点の平方判定を使う。
export function fixedEscapeCheck(radius) {
  if (radius === null) return () => false
  const limit = radius * radius, min = -radius
  const inner = (radius * 181n) >> 8n, innerMin = -inner // 2 * 181² < 256²
  return (x, y) => x < min || x > radius || y < min || y > radius ||
    ((x < innerMin || x > inner || y < innerMin || y > inner) && x * x + y * y > limit)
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

// 深いズーム用の固定小数点演算。乗算と除算のたびに小数部の桁をそろえる。
export function fixedMath(precision, folds = null) {
  const bits = BigInt(precision)
  const unit = 1n << bits
  const zero = [0n, 0n],
    one = [unit, 0n]
  const abs = (x) => (x < 0n ? -x : x)
  const foldAbs = folds ? (x) => (folds.side(x) < 0 ? -x : x) : abs
  const mul = (a, b) => (a * b) >> bits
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
  const product = ([x, y], [u, v]) => [mul(x, u) - mul(y, v), mul(x, v) + mul(y, u)]
  const norm = ([x, y]) => mul(x, x) + mul(y, y)
  const denominatorMin = literal(1e-12) * unit
  function divide([x, y], [u, v], guard = false) {
    let denominator = u * u + v * v
    if (guard && denominator < denominatorMin) denominator = denominatorMin
    return [div(x * u + y * v, denominator), div(y * u - x * v, denominator)]
  }
  function integerSqrt(value) {
    if (value === 0n) return 0n
    const size = value.toString(2).length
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
    piValue ??= 16n * series(unit / 5n, true) - 4n * series(unit / 239n, true)
    return piValue
  }
  function log(x) {
    if (x === unit) return 0n
    if (x <= 0n) throw new RangeError('log')
    const e = BigInt(x.toString(2).length - 1) - bits
    const v = x >> e
    logTwo ??= 2n * series(unit / 3n, false)
    return 2n * series(div(v - unit, v + unit), false) + e * logTwo
  }
  function exp(x) {
    if (x === 0n) return unit
    logTwo ??= 2n * series(unit / 3n, false)
    const e = -logTwo < x && x < logTwo ? 0n : x / logTwo
    if (e > bits + 1024n) throw new RangeError('exp')
    if (e < -bits - 1n) return 0n
    const r = e === 0n ? x : x - e * logTwo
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
  function hyperbolicPair(x) {
    if (x === 0n) return [unit, 0n]
    logTwo ??= 2n * series(unit / 3n, false)
    const e = x / logTwo
    if (abs(e) > bits + 1024n) throw new RangeError('exp')
    const r = x - e * logTwo
    let term = unit, even = unit, odd = 0n
    for (let k = 1; term !== 0n; k++) {
      term = truncateProduct(term, r) / BigInt(k)
      if (k & 1) odd += term
      else even += term
    }
    const p = e < -bits - 1n ? 0n : (even + odd) << e
    const q = e > bits + 1n ? 0n : (even - odd) >> e
    return [(p + q) / 2n, (p - q) / 2n]
  }
  function sincos(x) {
    if (x === 0n) return [unit, 0n]
    const half = pi() / 2n
    const turns = -half < x && x < half ? 0n : x / half
    const r = turns === 0n ? x : x - turns * half
    const quadrant = Number(turns & 3n)
    let sin = r,
      cos = unit,
      term = r
    for (let k = 2; term !== 0n; k++) {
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
  }
  function arg([x, y]) {
    if (y === 0n) return x < 0n ? pi() : 0n
    if (x === 0n) return y < 0n ? -pi() / 2n : pi() / 2n
    const r = integerSqrt(x * x + y * y)
    const t = div(abs(y), abs(x) + r)
    let angle = 4n * series(div(t, unit + sqrt(unit + mul(t, t))), true)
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
        if (n % 2) result = check(product(result, z))
        n = Math.floor(n / 2)
        if (n) z = check(product(z, z))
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
    divide,
    norm,
    magnitude,
    check,
    abs,
    log,
    power,
  }
}

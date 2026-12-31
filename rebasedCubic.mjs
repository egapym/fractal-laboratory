// 数反復ぶんの写像を、差分の三次式としてまとめる。
// 一次式だけの区間より 2^14 倍ほど大きい差分まで飛ばせるので、参照から離れていく途中や、集合の内側をゆっくり回る軌道に効く。
// d の三次まで、δc の一次、d と δc の積を残し、省いた項の大きさから使える範囲を決める。
const TOLERANCE = 2 ** -22
// 四次以上の項をまとめて押さえられる差分の上限。
const RADIUS_LIMIT = 2 ** -6
export { RADIUS_LIMIT as CUBIC_LIMIT }
// 係数を求める演算の総量。長い参照では一次式の区間が十分長いので、前計算を増やさない。
const MAX_WORK = 2 ** 18
// 係数は 6 本の vec4f に入れ、最後の 2 要素で使える差分の範囲を表す。
export const CUBIC_STRIDE = 6
// 広い画面では、差分がすぐ三次式の範囲を越えるので、区間を選ぶ手間に見合わない。
const MIN_EXPONENT = 27
export const usesCubic = (program, length, exponent) =>
  !program.history && exponent >= MIN_EXPONENT && program.ops.length * length <= MAX_WORK

const norm = (values, at, count) => {
  let sum = 0
  for (let i = 0; i < count; i++) sum += values[at + i] ** 2
  return Math.sqrt(sum)
}

// どの向きの差分でも二次の項がこれより小さくならない係数。臨界点の近くでは、この項が写像の大きさを決める。
const DIRECTIONS = Float64Array.from({ length: 24 }, (_, i) => {
  const angle = Math.floor(i / 3) * Math.PI / 8, x = Math.cos(angle), y = Math.sin(angle)
  return [x * x, x * y, y * y][i % 3]
})
function leastBend(q, at) {
  const a = q[at], b = q[at + 1], c = q[at + 2], d = q[at + 3], e = q[at + 4], f = q[at + 5]
  let least = Infinity
  for (let i = 0; i < 24; i += 3) {
    const xx = DIRECTIONS[i], xy = DIRECTIONS[i + 1], yy = DIRECTIONS[i + 2]
    const re = a * xx + c * xy + e * yy, im = b * xx + d * xy + f * yy, size = re * re + im * im
    if (size < least) least = size
  }
  return Math.sqrt(least) * 0.9
}
// 省いた項が、一次の項か二次の項の大きい方に対して許容誤差に収まる差分の範囲を求める。
// 項が打ち消し合う点では微分が残るので、入力を同じ割合だけ動かした場合の変化に収まる。
// floors には、一次の項と二次の項のそれぞれから決まる下限を入れる。順に δc の二乗と一乗に比例する。
function validRange(radius, line, bend, fourth, mixed, square, floors) {
  const a = TOLERANCE * line, b = TOLERANCE * bend
  if (fourth > 0) radius = Math.min(radius, Math.max(Math.cbrt(a / fourth), Math.sqrt(b / fourth)))
  if (mixed > b) radius = Math.min(radius, a / mixed)
  floors[0] = square > 0 ? square / a : 0
  floors[1] = square > 0 ? Math.sqrt(square / b) : 0
  return [radius, Math.min(...floors)]
}

// 1 反復を打ち切ったべき級数で評価する。各値の係数は x y | u w | xx xy yy | xxx xxy xyy yyy | xu yu xw yw の順。
// 省いた四次の項、d² と δc の積、δc² の項は、大きさの上限だけを運ぶ。
const SIZE = 15
export function makeJets({ ops, output }, parameterOnly) {
  const count = ops.length + 4
  const v = new Float64Array(count), g = new Float64Array(count * SIZE)
  const fourth = new Float64Array(count), mixed = new Float64Array(count), square = new Float64Array(count)
  for (let i = 0; i < 4; i++) g[i * SIZE + i] = 1
  // 0 から SIZE までを x、その後を y として使う作業領域。
  const work = Array.from({ length: 4 }, () => new Float64Array(SIZE + 3))
  const sizes = (s, at) => [norm(s, at, 2), norm(s, at + 2, 2), norm(s, at + 4, 3), norm(s, at + 7, 4), norm(s, at + 11, 4)]
  // 定数項を除いた積。out の末尾 3 要素に、省いた項の上限を入れる。
  const product = (out, p, po, q, qo) => {
    const x = p[po], y = p[po + 1], u = p[po + 2], w = p[po + 3], X = q[qo], Y = q[qo + 1], U = q[qo + 2], W = q[qo + 3]
    out[0] = out[1] = out[2] = out[3] = 0
    out[4] = x * X
    out[5] = x * Y + y * X
    out[6] = y * Y
    const a = p[po + 4], b = p[po + 5], c = p[po + 6], A = q[qo + 4], B = q[qo + 5], C = q[qo + 6]
    out[7] = x * A + X * a
    out[8] = x * B + y * A + X * b + Y * a
    out[9] = x * C + y * B + X * c + Y * b
    out[10] = y * C + Y * c
    out[11] = x * U + X * u
    out[12] = y * U + Y * u
    out[13] = x * W + X * w
    out[14] = y * W + Y * w
    // 低い次数の係数が消える点では、さらに高い次数の項が主になる。差分の上限を掛けて同じ次数にそろえる。
    const [n, k, s, t, m] = sizes(p, po), [N, K, S, T, M] = sizes(q, qo), r = RADIUS_LIMIT
    out[15] = n * T + s * S + t * N + r * (s * T + t * S + r * t * T)
    out[16] = n * M + m * N + s * K + k * S + r * (s * M + m * S + t * K + k * T)
    out[17] = k * K
  }
  // 定数項を除いた値の大きさを、差分に対する比で押さえる。
  const slopeOf = (s, at) => norm(s, at, 2) + RADIUS_LIMIT * (norm(s, at + 4, 3) + RADIUS_LIMIT * norm(s, at + 7, 4))
  const scaled = (i, terms) => {
    // terms は [係数, 配列, 位置, 上限を持つ値] の一次結合。結果と同じ位置を読む項は先頭に置く。
    const at = i * SIZE
    let four = 0, mix = 0, flat = 0
    for (let j = 0; j < terms.length; j++) {
      const term = terms[j], f = term[0], s = term[1], o = term[2], own = term[3], size = Math.abs(f)
      four += size * (own === undefined ? s[SIZE] : fourth[own])
      mix += size * (own === undefined ? s[SIZE + 1] : mixed[own])
      flat += size * (own === undefined ? s[SIZE + 2] : square[own])
      if (j) for (let k = 0; k < SIZE; k++) g[at + k] += f * s[o + k]
      else for (let k = 0; k < SIZE; k++) g[at + k] = f * s[o + k]
    }
    fourth[i] = four
    mixed[i] = mix
    square[i] = flat
  }
  const entry = (f, i) => [f, g, i * SIZE, i]
  // 四則の大半を占める二項の一次結合。extra は残りの項を足した配列。
  const combine = (i, p, a, q, b, extra) => {
    const at = i * SIZE, x = a * SIZE, y = b * SIZE, s = Math.abs(p), t = Math.abs(q)
    for (let k = 0; k < SIZE; k++) g[at + k] = p * g[x + k] + q * g[y + k]
    fourth[i] = s * fourth[a] + t * fourth[b]
    mixed[i] = s * mixed[a] + t * mixed[b]
    square[i] = s * square[a] + t * square[b]
    if (!extra) return
    for (let k = 4; k < SIZE; k++) g[at + k] += extra[k]
    fourth[i] += extra[SIZE]
    mixed[i] += extra[SIZE + 1]
    square[i] += extra[SIZE + 2]
  }
  // f(v+δ) を δ の三次まで展開する。c1〜c3 はテイラー係数、c4 は四次の係数の上限。
  const compose = (i, a, c1, c2, c3, c4) => {
    const at = a * SIZE
    product(work[0], g, at, g, at)
    product(work[1], work[0], 0, g, at)
    const n = slopeOf(g, at)
    scaled(i, [entry(c1, a), [c2, work[0], 0], [c3, work[1], 0]])
    fourth[i] += c4 * n ** 4
  }
  // 複素数の対数。δ/(a+bi) の級数の実部か虚部を取る。
  const logarithm = (i, a, b, size, imaginary) => {
    const p = v[a] / size, q = v[b] / size, x = work[0], y = work[1]
    for (let k = 0; k < SIZE; k++) {
      x[k] = p * g[a * SIZE + k] + q * g[b * SIZE + k]
      y[k] = p * g[b * SIZE + k] - q * g[a * SIZE + k]
    }
    const r = 1 / Math.sqrt(size)
    for (let k = 0; k < 3; k++) {
      const s = [fourth, mixed, square][k]
      x[SIZE + k] = y[SIZE + k] = r * (s[a] + s[b])
    }
    const xx = work[2], xy = work[3], yy = new Float64Array(SIZE + 3), cube = new Float64Array(SIZE + 3), side = new Float64Array(SIZE + 3)
    product(xx, x, 0, x, 0)
    product(xy, x, 0, y, 0)
    product(yy, y, 0, y, 0)
    // w - w²/2 + w³/3
    if (imaginary) {
      product(cube, xx, 0, y, 0)
      product(side, yy, 0, y, 0)
      scaled(i, [[1, y, 0], [-1, xy, 0], [1, cube, 0], [-1 / 3, side, 0]])
    } else {
      product(cube, xx, 0, x, 0)
      product(side, yy, 0, x, 0)
      scaled(i, [[1, x, 0], [-0.5, xx, 0], [0.5, yy, 0], [1 / 3, cube, 0], [-1, side, 0]])
    }
    fourth[i] += Math.hypot(slopeOf(x, 0), slopeOf(y, 0)) ** 4 / 4
  }
  const constant = [], variable = []
  parameterOnly.forEach((fixed, j) => (fixed ? constant : variable).push(j))
  const evaluate = (indices, n) => {
    for (const j of indices) {
      const { kind, a, b } = ops[j], i = j + 4
      switch (kind) {
        case 'const':
          v[i] = a
          break
        // 参照と同じ番号のまま進めるので、反復番号は定数として扱える。
        case 'index':
          v[i] = n
          break
        case '+':
        case '-': {
          const sign = kind === '+' ? 1 : -1
          v[i] = v[a] + sign * v[b]
          combine(i, 1, a, sign, b)
          break
        }
        case '*':
          v[i] = v[a] * v[b]
          product(work[0], g, a * SIZE, g, b * SIZE)
          combine(i, v[b], a, v[a], b, work[0])
          break
        case '/': {
          // 商 q は q·b=a を満たす。逆数の級数を先に求めて掛ける。
          const r = 1 / v[b], top = v[a]
          compose(i, b, -r * r, r ** 3, -(r ** 4), Math.abs(r) ** 5)
          const inverse = work[2]
          inverse.set(g.subarray(i * SIZE, i * SIZE + SIZE))
          inverse[SIZE] = fourth[i]
          inverse[SIZE + 1] = mixed[i]
          inverse[SIZE + 2] = square[i]
          product(work[0], g, a * SIZE, inverse, 0)
          v[i] = top * r
          scaled(i, [entry(r, a), [top, inverse, 0], [1, work[0], 0]])
          break
        }
        case 'abs':
          v[i] = Math.abs(v[a])
          scaled(i, [entry(v[a] >= 0 ? 1 : -1, a)])
          break
        case 'max':
          v[i] = Math.max(v[a], v[b])
          scaled(i, [entry(v[a] >= v[b] ? 1 : 0, a)])
          break
        case 'fract':
          v[i] = v[a] - Math.floor(v[a])
          scaled(i, [entry(1, a)])
          break
        case 'test':
          v[i] = v[a]
          scaled(i, [entry(1, a)])
          break
        case 'choose':
        case 'merge': {
          const from = v[a] < 0 ? b[0] : b[1]
          v[i] = v[from]
          scaled(i, [entry(1, from)])
          break
        }
        case 'hypot': {
          // 絶対値は exp(Re log) と同じ級数になる。
          const size = v[a] ** 2 + v[b] ** 2, root = Math.sqrt(size)
          v[i] = root
          logarithm(i, a, b, size, false)
          compose(i, i, root, root / 2, root / 6, root / 24)
          break
        }
        case 'logr':
        case 'angle': {
          const size = v[a] ** 2 + v[b] ** 2
          v[i] = kind === 'logr' ? Math.log(size) / 2 : v[b] === 0 ? (v[a] < 0 ? Math.PI : 0) : Math.atan2(v[b], v[a])
          logarithm(i, a, b, size, kind === 'angle')
          break
        }
        case 'powr': {
          const value = Math.exp(v[a] * v[b])
          product(work[0], g, a * SIZE, g, b * SIZE)
          scaled(i, [entry(v[b], a), entry(v[a], b), [1, work[0], 0]])
          v[i] = value
          compose(i, i, value, value / 2, value / 6, value / 24)
          break
        }
        default: {
          const x = v[a], wide = kind.endsWith('h')
          const value = Math[kind](x)
          const slope = kind === 'exp' ? value : kind === 'sin' ? Math.cos(x) : kind === 'cos' ? -Math.sin(x) : kind === 'sinh' ? Math.cosh(x) : Math.sinh(x)
          const sign = kind === 'sin' || kind === 'cos' ? -1 : 1
          v[i] = value
          compose(i, a, slope, sign * value / 2, sign * slope / 6, (kind === 'exp' ? value : wide ? Math.cosh(x) : 1) / 24)
        }
      }
    }
  }
  let known = null
  const out = { q: new Float64Array(6), t: new Float64Array(8), m: new Float64Array(8), fourth: 0, mixed: 0, square: 0, floors: [0, 0] }
  return (zx, zy, cx, cy, n) => {
    v[0] = zx
    v[1] = zy
    v[2] = cx
    v[3] = cy
    if (known?.[0] !== cx || known[1] !== cy) {
      evaluate(constant)
      known = [cx, cy]
    }
    evaluate(variable, n)
    const [re, im] = output
    for (let k = 0; k < 2; k++) {
      const at = output[k] * SIZE
      for (let i = 0; i < 3; i++) out.q[2 * i + k] = g[at + 4 + i]
      for (let i = 0; i < 4; i++) out.t[2 * i + k] = g[at + 7 + i]
      // 行ごとに、δc の実部に掛かる 2 要素、虚部に掛かる 2 要素を並べる。
      for (let i = 0; i < 4; i++) out.m[4 * k + i] = g[at + 11 + i]
    }
    out.fourth = Math.hypot(fourth[re], fourth[im])
    out.mixed = Math.hypot(mixed[re], mixed[im])
    out.square = Math.hypot(square[re], square[im])
    return out
  }
}

// 1 反復ぶんの係数を、一次の係数の指数 2^ka を括り出した形で並べる。
// 位置は二次 0、三次 6、d と δc の積 14。使える差分の対数の上限と下限を 22・23 に置く。
export const CUBIC_VALUES = 24
export function cubicStep(jets, { reach, limit, room, large, exponent, unit, parameterFixed }, ka, target) {
  const scale = 2 ** -ka, dc = parameterFixed ? 0 : 2 ** (1 - exponent)
  const at = target.length
  for (const value of jets.q) target.push(value * scale)
  for (const value of jets.t) target.push(value * scale)
  for (const value of jets.m) target.push(parameterFixed ? 0 : value * scale * 2 ** -unit)
  const bend = leastBend(jets.q, 0)
  let [radius, floor] = validRange(Math.min(RADIUS_LIMIT, limit), reach, bend, jets.fourth, jets.mixed * dc, jets.square * dc * dc, jets.floors)
  const size = large + norm(jets.q, 0, 6) * radius + norm(jets.t, 0, 8) * radius * radius
  radius = Math.min(radius, room / (size + 1e-300))
  const usable = radius > 0 && Number.isFinite(jets.fourth + jets.mixed + jets.square) && floor < radius && ka > -300 && ka < 300 && target.slice(at).every(Number.isFinite)
  target.push(usable ? Math.log2(radius) : NONE, usable && floor > 0 ? Math.log2(floor) : NONE)
  // δc を何倍にしても、使える範囲の上限が変わらないか。
  return Math.min(jets.mixed ? (TOLERANCE * bend) / (jets.mixed * dc) : Infinity, apart(floor, radius))
}

// 下限が上限に届かずに、δc を何倍まで大きくできるか。
const apart = (floor, radius) => (floor > 0 ? Math.sqrt(radius / floor / 2) : Infinity)
// δc の項を足しても倍精度の値が変わらない大きさの比。
export const SETTLED = 2 ** -56

// 使えない区間の印。rebasedPerturbation.mjs の NEVER と同じ値にする。
const NONE = -(2 ** 28)
// 区間の写像を s(A d + Q(d,d) + T(d,d,d)) とみなし、出力の大きさと変化率の上限を求める。
export function describeMap(cubic, first, { m, x, ka, kb, exponent, narrow = 1, still }) {
  const radius = cubic[first + 22]
  if (radius <= NONE || Math.abs(ka) > 300) return null
  const scale = 2 ** ka, top = 2 ** radius, beta = still ? 0 : 2 ** (kb - ka - exponent)
  const a = norm(m, x, 4), q = norm(cubic, first, 6), t = norm(cubic, first + 6, 8), b = 2 * narrow * beta * norm(m, x + 4, 4)
  return {
    m, x, cubic, first, scale, top, beta, a, b, q, t, narrow, room: Infinity, floors: [0, 0],
    inner: scale * (a + q * top + t * top * top),
    steep: scale * (a + 2 * q * top + 3 * t * top * top),
    spent: scale * b,
  }
}
// 差分の下限から、省いた δc² の項の大きさを戻す。
const omitted = (floor, line, bend) => TOLERANCE * Math.max(line * floor, bend * floor * floor)
// 前半の写像 map に後半の区間を続ける。y は後半の一次の係数の位置、shift は合成後の一次の係数から括り出した指数。
export function mergeCubic(map, second, target, into, { y, reaches, shift }) {
  target[into + 22] = target[into + 23] = NONE
  const { m, x, cubic, first, scale: s, top, beta, a: a1, b: b1, q: q1, t: t1, inner, narrow } = map
  const r2 = cubic[second + 22], k = 2 ** -shift
  if (r2 <= NONE) return false
  const a2 = norm(m, y, 4), m1 = 2 * narrow * norm(cubic, first + 14, 8)
  const q2 = norm(cubic, second, 6), t2 = norm(cubic, second + 6, 8), m2 = 2 * narrow * norm(cubic, second + 14, 8)
  const a = m[x], b = m[x + 1], c = m[x + 2], d = m[x + 3]
  // 前半の出力 X, Y の一次と、一次と二次・δc の積。
  const u = [beta * m[x + 4], beta * m[x + 5]], w = [beta * m[x + 6], beta * m[x + 7]]
  const q = (i, j) => cubic[first + 2 * i + j]
  for (let r = 0; r < 2; r++) {
    const p0 = m[y + 2 * r], p1 = m[y + 2 * r + 1]
    const xx = s * cubic[second + r], xy = s * cubic[second + 2 + r], yy = s * cubic[second + 4 + r]
    const c0 = s * s * cubic[second + 6 + r], c1 = s * s * cubic[second + 8 + r]
    const c2 = s * s * cubic[second + 10 + r], c3 = s * s * cubic[second + 12 + r]
    target[into + r] = k * (p0 * q(0, 0) + p1 * q(0, 1) + xx * a * a + xy * a * c + yy * c * c)
    target[into + 2 + r] = k * (p0 * q(1, 0) + p1 * q(1, 1) + 2 * xx * a * b + xy * (a * d + b * c) + 2 * yy * c * d)
    target[into + 4 + r] = k * (p0 * q(2, 0) + p1 * q(2, 1) + xx * b * b + xy * b * d + yy * d * d)
    // 二次式の片方に前半の二次を入れた項は、X・Y ごとの重みで表せる。
    const fx = 2 * xx * a + xy * c, fy = 2 * xx * b + xy * d, gx = xy * a + 2 * yy * c, gy = xy * b + 2 * yy * d
    const third = (i) => p0 * cubic[first + 6 + 2 * i] + p1 * cubic[first + 7 + 2 * i]
    target[into + 6 + r] = k * (third(0) + fx * q(0, 0) + gx * q(0, 1) + c0 * a * a * a + c1 * a * a * c + c2 * a * c * c + c3 * c * c * c)
    target[into + 8 + r] = k * (third(1) + fx * q(1, 0) + fy * q(0, 0) + gx * q(1, 1) + gy * q(0, 1) +
      3 * c0 * a * a * b + c1 * (a * a * d + 2 * a * b * c) + c2 * (b * c * c + 2 * a * c * d) + 3 * c3 * c * c * d)
    target[into + 10 + r] = k * (third(2) + fx * q(2, 0) + fy * q(1, 0) + gx * q(2, 1) + gy * q(1, 1) +
      3 * c0 * a * b * b + c1 * (b * b * c + 2 * a * b * d) + c2 * (a * d * d + 2 * b * c * d) + 3 * c3 * c * d * d)
    target[into + 12 + r] = k * (third(3) + fy * q(2, 0) + gy * q(2, 1) + c0 * b * b * b + c1 * b * b * d + c2 * b * d * d + c3 * d * d * d)
    for (let i = 0; i < 2; i++) {
      const own = cubic[second + 14 + 4 * r + 2 * i], other = cubic[second + 15 + 4 * r + 2 * i]
      const from = first + 14 + 2 * i
      target[into + 14 + 4 * r + 2 * i] = k * (p0 * cubic[from] + p1 * cubic[from + 4] + fx * u[i] + gx * w[i] + own * a + other * c)
      target[into + 15 + 4 * r + 2 * i] = k * (p0 * cubic[from + 1] + p1 * cubic[from + 5] + fy * u[i] + gy * w[i] + own * b + other * d)
    }
  }
  // reaches は仮数に対する値なので、合成後の分は括り出す前の大きさに戻す。
  const [before, after, whole] = [reaches[0], reaches[1], reaches[2] / k]
  // 前後の区間で省いた δc² の項。使える差分の下限から戻す。
  const spare = (at, line) => (cubic[at + 23] <= NONE ? 0 : omitted(2 ** cubic[at + 23], line, leastBend(cubic, at)))
  const bend = leastBend(target, into) / k
  const square = a2 * spare(first, before) + spare(second, after) / s + s * q2 * b1 * b1 + m2 * b1
  // 省いた項は最高次まで数える。差分を r 以下に限ったときの大きさから、その範囲で確かに使える上限を返す。
  const within = (r) => {
    const curl = q1 + t1 * r, slope = a1 + curl * r
    const fourth = s * q2 * (q1 * q1 + 2 * a1 * t1 + t1 * r * (2 * q1 + t1 * r)) + s * s * t2 * curl * (slope * slope + slope * a1 + a1 * a1)
    const mixed = 2 * s * q2 * (curl * b1 + slope * m1) + 3 * s * s * t2 * slope * slope * (b1 + m1 * r) + m2 * curl
    const double = 2 * s * q2 * b1 * m1 + 3 * s * s * t2 * slope * b1 * b1 + m2 * m1
    // δc を何倍にしても、使える範囲が変わらないか。
    map.room = Math.min(map.room, (TOLERANCE * bend) / mixed || 0, Math.sqrt((TOLERANCE * whole) / double) || 0)
    if (double > TOLERANCE * whole) return [0, 0]
    return validRange(r, whole, bend, fourth, mixed, square, map.floors)
  }
  const most = Math.min(top, (2 ** r2 - s * b1) / inner)
  if (b1 > 0) map.room = (SETTLED * 2 ** r2) / (s * b1)
  let [radius, floor] = within(most)
  // 高次の項は狭い範囲で急に小さくなるので、少し広い範囲でも試す。
  for (const share of [16, 4]) radius = Math.max(radius, radius > 0 ? within(Math.min(most, share * radius))[0] : 0)
  map.room = Math.min(map.room, apart(floor, radius))
  if (!(radius > 0) || !(floor < radius)) return false
  target[into + 22] = Math.log2(radius)
  target[into + 23] = floor > 0 ? Math.log2(floor) : NONE
  return true
}

// 係数は区間によって f32 の範囲を越えるので、使える範囲の上限 2^unit を差分の単位にして書き込む。
// unit は、d と δc の積の係数に掛ける δc の単位。
export function writeCubic(cubic, from, radius, table, at, unit = 1) {
  const floor = cubic[from + 23], order = Math.ceil(radius), scale = 2 ** order
  if (!(radius > NONE)) return NONE
  for (let k = 0; k < CUBIC_VALUES - 2; k++) table[at + k] = cubic[from + k] * (k < 6 ? scale : k < 14 ? scale * scale : unit)
  for (let k = 0; k < CUBIC_VALUES - 2; k++) if (!Number.isFinite(table[at + k])) return table.fill(0, at, at + CUBIC_VALUES - 2) && NONE
  table[at + 23] = floor
  return order
}

// 差分 d*2^-e に三次式を施す。scale は差分を区間の単位で表す倍率。係数は一次の係数と同じ指数を括り出してある。
export const cubicShader = `
fn cubicMap(a:vec4f,at:u32,d:vec2f,dc:vec2f,scale:f32)->vec2f{
  let q=table[at];let r=table[at+1u];let s=table[at+2u];
  let t=table[at+3u];let u=table[at+4u];let v=table[at+5u];
  // q=(xx,xy) r=(yy,xxx) s=(xxy,xyy) t=(yyy,m0) u=(m1,m2) v=(m3,範囲)
  let D=d*scale;
  let slope=vec4f(t.z,t.w,u.z,u.w)*dc.x+vec4f(u.x,u.y,v.x,v.y)*dc.y;
  let row=a+slope;
  let bent=D.x*(q.xy+D.x*r.zw+D.y*s.xy)+D.y*(q.zw+D.y*s.zw);
  let rest=D.y*(r.xy+D.y*t.xy);
  return vec2f(dot(row.xy,d),dot(row.zw,d))+d.x*bent+d.y*rest;
}`

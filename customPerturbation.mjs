import { getParsedIteration } from './customFunctionParser.mjs'
import { parseExprFromString } from './wgslCompiler.mjs'

// 検証済みの式だけを実数の演算列に落とす。入力文字列をシェーダーへ埋め込まない。
let lastFormula
let lastProgram
export function perturbationProgram(formula) {
  if (formula !== lastFormula) {
    const parsed = getParsedIteration(formula)
    const program = parsed.seed ? null : lower(parseExprFromString(parsed.step))
    lastFormula = formula
    lastProgram = program
  }
  return lastProgram
}

// 対数・偏角・一般のべきや収束式も含む演算列。共通の深いズーム用カーネルと倍精度の差分計算で使う。
// 収束式では step に加え、初回の seed と収束判定の residual を別の演算列で持つ。
// terms はゼータ関数を展開する項数。虚部が大きい点ほど多く要る。
let lastRichFormula
const richPrograms = new Map()
export function deltaProgram(formula, terms = ZETA_TERMS) {
  const basic = perturbationProgram(formula)
  if (basic) return basic
  if (formula !== lastRichFormula) richPrograms.clear()
  lastRichFormula = formula
  if (!richPrograms.has(terms)) {
    const { seed, step, residual, tolerance, binding } = getParsedIteration(formula)
    const plainDivision = seed !== undefined && binding !== undefined
    const parse = (code) => parseExprFromString(code)
    const rich = (code, bound) => lower(parse(code), { plainDivision: plainDivision || /\bform/.test(code), bound, terms })
    let program = null
    if (seed === undefined) program = rich(step)
    else {
      const limit = constantMagnitude(parse(tolerance))
      program = limit > 0 ? rich(step, binding === undefined ? null : [binding, parse(residual)]) : null
      const parts = program && [rich(seed), rich(residual)]
      if (!parts?.every((part) => part && !part.history && !part.ops.some(({ kind }) => kind === 'index'))) program = null
      else program.converge = { seed: parts[0], residual: parts[1], tolerance: limit }
    }
    richPrograms.set(terms, program)
  }
  return richPrograms.get(terms)
}

// 収束の許容値が定数の場合だけ、参照側の余裕を反復前に求められる。
function constantMagnitude(node) {
  if (node.type === 'number') return Math.abs(Number(node.value))
  if (node.type === 'tuple' && node.items.every((v) => v.type === 'number')) return Math.hypot(...node.items.map((v) => Number(v.value)))
  return 0
}

// 反復番号だけで決まる添字には画素別の境界判定が不要。
export function spatialHistoryIndex(node) {
  if (node.type === 'ident') return ['cReal', 'cImag', 'zReal', 'zImag', 'z', 'c'].includes(node.name)
  if (node.name === 'complexZAt' || node.name === 'complexZDelay') return true
  return (node.args ?? node.items ?? [node.arg, node.left, node.right]).some(
    (child) => child && spatialHistoryIndex(child),
  )
}

// |z| とすべての履歴が R 以下のとき、次の点の絶対値を
// quadratic * R² + linear * R + parameter * |c| + offset で上から押さえる。
// 未記録の履歴は 0。添字の計算や複素べきなどを係数として解釈しない。
function historyBound(tree) {
  const bound = { quadratic: 0, linear: 0, parameter: 0, offset: 0 }
  let remaining = 32
  function visit(node, weight) {
    if (--remaining < 0 || !(weight >= 1e-6 && weight <= 64)) return false
    const [left, right] = node.args ?? node.items ?? []
    if (node.name === 'complexAdd' || node.name === 'complexSubtract') {
      return visit(left, weight) && visit(right, weight)
    }
    if (node.name === 'complexConj') return visit(left, weight)
    if (node.name === 'complexMultiply') {
      if (left.name === 'z' && right.name === 'z') bound.quadratic += weight
      else {
        const factor = left.type === 'tuple' && left.items[0].type === 'number' ? left : right
        if (factor.type !== 'tuple' || !factor.items.every((v) => v.type === 'number')) return false
        const scale = Math.hypot(...factor.items.map((v) => Number(v.value)))
        if (!(scale >= 1e-6 && scale <= 64)) return false
        return visit(factor === left ? right : left, weight * scale)
      }
    } else if (node.name === 'z' || node.name === 'complexZAt' || node.name === 'complexZDelay') {
      bound.linear += weight
    } else if (node.name === 'c' || (left?.name === 'cReal' && right?.name === 'cImag')) {
      bound.parameter += weight
    } else if (node.type === 'tuple' && node.items.every((v) => v.type === 'number')) {
      const value = Math.hypot(...node.items.map((v) => Number(v.value)))
      if (value > 64) return false
      bound.offset += weight * value
    } else return false
    return true
  }
  return visit(tree, 1) && bound.linear < 1 && bound.offset <= 64 ? bound : null
}

// 参照上のどの反復でも分岐が変わらず、変位が許容幅に収まるかを調べる。
// 初回の z が固定なら、比較値がちょうど 0 でも変位が 0 の場合だけ許す。
function branchInputLimit(deep, { orbit, c }, radius) {
  const { ops, output, comparisons } = deep.program
  const width = Math.min(radius / 4, 1e-8)
  const input = width / 32
  if (!orbit.tests || deep.bound > input || Math.max(...c.map(Math.abs)) > 4) return 0
  const margins = new Float64Array(comparisons).fill(Infinity)
  const extent = [0, 0]
  const safe = Math.sqrt(deep.bailout) * 0.999 - 4 * width
  for (let n = 0; n < orbit.length; n++) {
    const [x, y] = orbit[n]
    const length = Math.sqrt(x * x + y * y)
    if (!(length < safe) || (length > 0 && length < 4 * width)) return 0
    if (n === orbit.length - 1) break
    extent[0] = Math.max(extent[0], Math.abs(x))
    extent[1] = Math.max(extent[1], Math.abs(y))
    if (n > 0) {
      for (let i = 0; i < comparisons; i++) margins[i] = Math.min(margins[i], Math.abs(orbit.tests[n]?.[i]))
    }
  }
  // 各中間値の絶対値と変位を上から押さえる。積は二次の差分も含め、
  // どちらの枝を選んでも同じ幅に戻る場合だけ一括判定する。
  const magnitude = [...extent, ...c.map(Math.abs)]
  const delta = [width, width, input, input]
  const first = [deep.mask & 4 ? input : 0, deep.mask & 8 ? input : 0, input, input]
  for (const { kind, a, b } of ops) {
    let value, dx = 0, dy = 0
    if (kind === 'test') {
      const initial = Math.abs(orbit.tests[0]?.[b])
      if (!(initial === 0 && first[a] === 0) && !(initial > 4 * first[a] + 1e-12)) return 0
      if (!(margins[b] > 4 * delta[a] + 1e-12)) return 0
      value = 0
    } else if (kind === 'choose') {
      value = Math.max(magnitude[b[0]], magnitude[b[1]])
      magnitude.push(value)
      for (const d of [first, delta]) d.push(Math.max(d[b[0]], d[b[1]]))
      continue
    } else if (kind === 'const') value = Math.abs(a)
    else if (kind === 'index') value = orbit.length
    else if (kind === '+' || kind === '-') {
      value = magnitude[a] + magnitude[b]
      dx = dy = 1
    } else if (kind === '*') {
      dx = magnitude[b]
      dy = magnitude[a] + delta[a]
      value = magnitude[a] * magnitude[b]
    } else if (kind === 'sin' || kind === 'cos') value = dx = 1
    else {
      const x = magnitude[a] + delta[a]
      value = Math[kind](x)
      dx = kind === 'exp' ? value : kind === 'sinh' ? Math.cosh(x) : Math.sinh(x)
    }
    if (!(value < 1e6)) return 0
    magnitude.push(value * 1.00001)
    for (const d of [first, delta]) d.push(1.0001 * ((dx ? dx * d[a] : 0) + (dy ? dy * d[b] : 0)))
  }
  if (!output.every((i) => delta[i] < width)) return 0
  return Math.min(1e8, input * 2 ** Math.min(120, deep.exponent) / 2)
}

// 差分の長さを入力差分の何倍まで許せるか、参照上で一度だけ計算する。
// 二乗の変化は (2|z| + r)|δz| 以下。履歴は過去の最大値で押さえるため、
// 反復番号で決まる添字を画素ごとに再評価せずに済む。
export function boundedInputLimit(deep, ref, radius) {
  const disk = deep.program.disk
  const steps = ref.steps
  if (ref.result[0] !== 2 || ref.orbit.length !== deep.task.maxIter + 1 ||
      !(radius > 0 && radius <= 0.001 && deep.bailout <= 64 ** 2)) return 0
  if (!disk && !steps) return deep.program.branchBound ? branchInputLimit(deep, ref, radius) : 0
  if (steps) radius = Math.min(radius, ref.radius * 0.5)
  const safe = Math.sqrt(deep.bailout) * 0.999 - 2 * radius
  let current = 1, peak = 1
  for (let n = 0; n < ref.orbit.length; n++) {
    const [x, y] = ref.orbit[n]
    const length = Math.sqrt(x * x + y * y)
    if (!(length < safe)) return 0
    if (n === deep.task.maxIter) break
    if (steps) {
      // 局所モデルは GPU に送る行列の各行の絶対和で成分ごとの幅を進める。
      // 途中再開・収束・相殺の可能性がある点は元の反復で確認する。
      const m = steps[n]
      if (!m || (length > 0 && length < 4 * radius)) return 0
      current = 1.001 * Math.max(
        (Math.abs(m[0]) + Math.abs(m[1])) * current + Math.abs(m[2]) + Math.abs(m[3]),
        (Math.abs(m[4]) + Math.abs(m[5])) * current + Math.abs(m[6]) + Math.abs(m[7]),
      )
    } else {
      current = 1.001 * (disk.quadratic * (2 * length + radius) * current + disk.linear * peak + disk.parameter)
    }
    peak = Math.max(peak, current)
    if (!(peak < 1e12)) return 0
  }
  // GPU の判定は成分ごと。√2 と f32 の丸めを含めて半分にし、再正規化の手前に制限する。
  return Math.min(1e8, radius * 2 ** Math.min(120, deep.exponent) / 2) / peak
}

// rich を渡すと、対数・偏角・べきと、回数が定数の級数も実数の演算へ展開する。
const RICH_LIMIT = 2048
// 項数を増やしたゼータ関数は同じ形の繰り返しなので、シェーダーではループに戻る。その分だけ長い演算列を許す。
export const richLimit = (terms = 0) => RICH_LIMIT * Math.max(1, terms / ZETA_TERMS)
// ゼータ関数の和の項数。虚部がこの倍程度までなら、差分の係数に f32 の桁が残る。
const ZETA_TERMS = 24
// GSL specfunc/gamma.c の Lanczos 係数（g = 7）と、DLMF 25.2.9 のベルヌーイ補正 B₂ₖ/(2k)!。
const LANCZOS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
  12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
]
const BERNOULLI = [1 / 12, -1 / 720, 1 / 30240, -1 / 1209600, 1 / 47900160, -691 / 1307674368000]
// 項数を増やす画角では、補正も増やす方が和だけを延ばすより軽い。B₂ₖ/(2k)! = 2(-1)^(k+1)·ζ(2k)/(2π)^(2k)。
const LONG_SUM = 96, LONG_CORRECTION = 18
const bernoulli = (k) => BERNOULLI[k - 1] ?? (k % 2 ? 2 : -2) * (1 + 2 ** (-2 * k) + 3 ** (-2 * k) + 4 ** (-2 * k)) / (2 * Math.PI) ** (2 * k)
function lower(tree, rich = null) {
  const ops = []
  const locals = new Map()
  // 反復番号だけで決まる履歴の添字。演算の read から引く。
  const reads = []
  let comparisons = 0
  // 定数だけで決まる中間値。0 の判定に使う。
  const known = []
  let expanded = 0
  const op = (kind, a, b) => {
    const x = known[a], y = known[b]
    const value = kind === 'const' ? a : x === undefined || y === undefined ? undefined
      : kind === '+' ? x + y : kind === '-' ? x - y : kind === '*' ? x * y : kind === '/' && y ? x / y : kind === 'max' ? Math.max(x, y) : undefined
    if (rich && kind !== 'const') {
      // 展開した級数の係数は倍精度で先にまとめる。式に直接書かれた分岐の境界は丸めないよう、整数だけを畳み込む。
      if (value !== undefined && (expanded || (Number.isSafeInteger(value) && Number.isSafeInteger(x) && Number.isSafeInteger(y)))) return constant(value)
      if (kind === '*' && (x === 0 || y === 0)) return constant(0)
      if (kind === '*' && x === 1) return b
      if ((kind === '*' || kind === '/') && y === 1) return a
      if ((kind === '+' || kind === '-') && y === 0) return a
      if (kind === '+' && x === 0) return b
      if (kind === '/' && x === 0) return constant(0)
    }
    const i = ops.push({ kind, a, b }) + 3
    known[i] = value
    return i
  }
  const constants = new Map()
  const constant = (value) => {
    if (!rich) return op('const', value)
    const key = Object.is(value, -0) ? 0 : value
    if (!constants.has(key)) constants.set(key, op('const', key))
    return constants.get(key)
  }
  const zero = constant(0)
  const one = constant(1)
  const plus = (a, b) => op('+', a, b)
  const sub = (a, b) => op('-', a, b)
  const mul = (a, b) => op('*', a, b)
  const abs = (a) => op('abs', a)
  const square = ([x, y]) => plus(mul(x, x), mul(y, y))
  function product([x, y], [u, v]) {
    return [sub(mul(x, u), mul(y, v)), plus(mul(x, v), mul(y, u))]
  }
  // 級数の係数にある定数の除算は、逆数を掛ける形にまとめる。
  function reciprocal([x, y], floor) {
    const [u, v] = [known[x], known[y]]
    if (!expanded || u === undefined || v === undefined) return null
    const size = Math.max(u * u + v * v, floor)
    return size > 0 ? [constant(u / size), constant(-v / size)] : null
  }
  function divide(a, [x, y]) {
    const inverse = reciprocal([x, y], 1e-12)
    if (inverse) return product(a, inverse)
    const denominator = op('max', square([x, y]), constant(1e-12))
    return product(a, [x, sub(zero, y)]).map((i) => op('/', i, denominator))
  }
  // 収束式の除算は分母の下限を設けない。
  function plainDivide(a, [x, y]) {
    const inverse = reciprocal([x, y], 0)
    if (inverse) return product(a, inverse)
    const denominator = square([x, y])
    return product(a, [x, sub(zero, y)]).map((i) => op('/', i, denominator))
  }
  // ゼータ関数の値は左半平面で 1e154 を越え、二乗が倍精度の範囲に収まらない。長さで割ってから商を求める。
  function scaledDivide(a, b) {
    const size = op('hypot', ...b), [x, y] = b.map((i) => op('/', i, size))
    return product(a.map((i) => op('/', i, size)), [x, sub(zero, y)])
  }
  function power(base, n) {
    if (!Number.isSafeInteger(n) || Math.abs(n) > 256) return null
    if (n < 0) return divide([one, zero], power(base, -n))
    if (n === 0) return [one, zero]
    if (n === 1) return base
    const half = power(base, Math.floor(n / 2))
    const pair = product(half, half)
    return n % 2 ? product(pair, base) : pair
  }
  function trig([x, y], cosine, hyperbolic) {
    if (hyperbolic) [x, y] = [y, x]
    const sin = op('sin', x),
      cos = op('cos', x)
    const sh = op('sinh', y),
      ch = op('cosh', y)
    if (cosine) return [mul(cos, ch), mul(sin, hyperbolic ? sh : sub(zero, sh))]
    return hyperbolic ? [mul(cos, sh), mul(sin, ch)] : [mul(sin, ch), mul(cos, sh)]
  }
  // z^w は |z|^Re(w)·exp(-Im(w)·arg z) と偏角に分ける。0 のべきは 0 とする。
  // logr は ln|z|（0 では 0 と定める）、angle は偏角、powr は |z| の実数べき。
  const isZero = (i) => known[i] === 0
  const logarithm = ([x, y]) => [op('logr', x, y), op('angle', x, y)]
  function rotated(radius, angle) {
    return [mul(radius, op('cos', angle)), mul(radius, op('sin', angle))]
  }
  function generalPower(base, [re, im]) {
    const [size, angle] = logarithm(base)
    const radius = op('powr', size, re)
    if (isZero(im)) return rotated(radius, mul(re, angle))
    return rotated(mul(radius, op('exp', sub(zero, mul(im, angle)))), plus(mul(re, angle), mul(im, size)))
  }
  const scaled = (k, value) => value.map((v) => mul(constant(k), v))
  const complexExp = ([x, y]) => rotated(op('exp', x), y)
  const complexSine = ([x, y]) => trig([x, y], false, false)
  // どちらの枝も同じ関数を表す分岐。境界をまたいでも値は跳ばないので、参照と同じ枝の差分を使う。
  const merge = (test, yes, no) => yes.map((v, i) => op('merge', test, [v, no[i]]))
  // 参照軌道の値は固定小数点の評価器が求める。ここでの近似は差分の係数だけに使われる。
  // z! は Lanczos 近似。左半平面では z! = πz / (sin(πz)·(-z)!) を使う。
  let special = false, terms = 0
  function factorial(z) {
    special = true
    const left = plus(z[0], constant(0.5))
    const [exponent, sum] = lanczos(merge(left, z.map((v) => sub(zero, v)), z))
    const value = product(complexExp(exponent), sum)
    const turn = scaled(Math.PI, z)
    return merge(left, plainDivide(turn, product(complexSine(turn), value)), value)
  }
  // 実部が -1/2 以上の w! を、対数の部分と残りの積に分けて返す。
  function lanczos(w) {
    // 各項 c/(w+k) は共役を掛けて分母を実数にし、実部と虚部で一つの除算を共有する。
    let sum = constant(LANCZOS[0]), weight = zero
    const height = mul(w[1], w[1])
    for (let k = 1; k < LANCZOS.length; k++) {
      const x = plus(w[0], constant(k)), share = op('/', constant(LANCZOS[k]), plus(mul(x, x), height))
      sum = plus(sum, mul(x, share))
      weight = plus(weight, share)
    }
    sum = [sum, sub(zero, mul(w[1], weight))]
    const t = [plus(w[0], constant(7.5)), w[1]]
    const exponent = product([plus(w[0], constant(0.5)), w[1]], logarithm(t)).map((v, i) => sub(v, t[i]))
    return [exponent, scaled(Math.sqrt(2 * Math.PI), sum)]
  }
  // Σ k^(-s) (k = 1..count)。(2k)^(-s) = 2^(-s)·k^(-s) なので、奇数の項だけを指数関数で求め、
  // 偶数の項は、途中までの和に 2^(-s) を掛けて足す。
  function powerSum(term, count) {
    const partial = [], add = (x, y) => x.map((v, i) => plus(v, y[i]))
    let sum = [one, zero]
    for (let k = 1; k <= count; k++) {
      if (k > 1 && k % 2) sum = add(sum, term(k))
      partial[k] = sum
    }
    const half = term(2)
    const upTo = (limit) => (limit < 2 ? partial[limit] : add(partial[limit], product(half, upTo(limit >> 1))))
    return upTo(count)
  }
  // 右半平面は Euler–Maclaurin 展開、左半平面は反射公式。
  function zeta(s) {
    special = true
    terms = rich.terms
    const left = s[0], reflected = [sub(one, s[0]), sub(zero, s[1])]
    const w = merge(left, reflected, s)
    const term = (k) => complexExp(scaled(-Math.log(k), w))
    const sum = powerSum(term, terms - 1)
    const n = constant(1 / terms)
    let rising = [mul(w[0], n), mul(w[1], n)], correction = [zero, zero]
    const depth = terms >= LONG_SUM ? LONG_CORRECTION : BERNOULLI.length
    for (let k = 0; k < depth; k++) {
      correction = scaled(bernoulli(k + 1), rising).map((v, i) => plus(correction[i], v))
      const step = (j) => [mul(plus(w[0], constant(2 * k + j)), n), mul(w[1], n)]
      if (k + 1 < depth) rising = product(product(rising, step(1)), step(2))
    }
    const tail = plainDivide([constant(terms), zero], [sub(w[0], one), w[1]])
    const factor = [plus(plus(constant(0.5), tail[0]), correction[0]), plus(tail[1], correction[1])]
    const value = product(term(terms), factor).map((v, i) => plus(sum[i], v))
    // 2sin(πs/2) = ±i·exp(∓iπs/2)·(1-exp(±iπs))。虚部が大きいと正弦とガンマ関数の一方が極端に大きく他方が小さいので、
    // 対数のまま打ち消してから戻す。
    const flip = (v) => op('merge', s[1], [sub(zero, v), v])
    const turned = [flip(scaled(Math.PI, s)[1]), flip(scaled(Math.PI, s)[0])]
    // 使わない側の点でも、分母が 0 に近づかない引数を渡す。
    const [exponent, rest] = lanczos(merge(left, s.map((v) => sub(zero, v)), s))
    const scale = scaled(Math.log(2 * Math.PI), reflected)
    const phase = [mul(turned[0], constant(0.5)), sub(flip(constant(Math.PI / 2)), mul(turned[1], constant(0.5)))]
    const wave = complexExp([sub(zero, turned[0]), turned[1]])
    const outer = complexExp(exponent.map((v, i) => plus(sub(v, scale[i]), phase[i])))
    const mirror = product(product(product(outer, rest), [sub(one, wave[0]), sub(zero, wave[1])]), value)
    return merge(left, mirror, value)
  }
  const integerValue = (t) => {
    const value = t?.type === 'tuple' && t.items[1]?.value === '0' ? t.items[0] : t
    return value?.type === 'number' && Number.isInteger(Number(value.value)) ? Number(value.value) : null
  }
  // 局所変数・多項式・回数が定数の総和、総積、級数は、固定した演算の並びに展開できる。
  function form(name, args) {
    expanded++
    const result = expandForm(name, args)
    expanded--
    return result
  }
  function expandForm(name, args) {
    const bound = (slot, value, body) => {
      const previous = locals.get(slot)
      locals.set(slot, value)
      const result = visit(body)
      locals.set(slot, previous)
      return result
    }
    if (name === 'let') {
      const value = visit(args[1])
      return Array.isArray(value) ? bound(Number(args[0].items[0].value), value, args[2]) : null
    }
    if (name === 'poly') {
      const [x, ...rest] = args.slice(1).map(visit)
      if (![x, ...rest].every(Array.isArray)) return null
      return rest.reduceRight((sum, value) => (sum ? product(sum, x).map((v, i) => plus(v, value[i])) : value), null)
    }
    const slot = Number(args[0].items[0].value)
    const real = (k) => [constant(k), zero]
    if (name === 'sum' || name === 'prod') {
      const first = integerValue(args[1]), last = integerValue(args[2])
      if (first === null || last === null || last - first > 64) return null
      let total = name === 'sum' ? [zero, zero] : [one, zero]
      for (let k = first; k <= last; k++) {
        const value = ops.length < RICH_LIMIT ? bound(slot, real(k), args[3]) : null
        if (!Array.isArray(value)) return null
        total = name === 'sum' ? total.map((v, i) => plus(v, value[i])) : product(total, value)
      }
      return total
    }
    if (name === 'series') {
      const x = visit(args[1]), count = integerValue(args[2])
      if (!Array.isArray(x) || count === null || count > 64) return null
      let term = [one, zero], total = term
      for (let k = 1; k <= count; k++) {
        const value = ops.length < RICH_LIMIT ? bound(slot, real(k), args[3]) : null
        if (!Array.isArray(value)) return null
        term = product(product(term, x), value)
        total = total.map((v, i) => plus(v, term[i]))
      }
      return total
    }
    return null
  }
  function visit(t) {
    if (t.type === 'number') return constant(Number(t.value))
    if (t.type === 'ident' && t.name.startsWith('formlocal')) return locals.get(Number(t.name.slice(9))) ?? null
    if (t.type === 'ident' && t.name === 'iterIndex') return op('index')
    if (t.type === 'ident' && t.name === 'Math.PI') return constant(Math.PI)
    if (t.type === 'ident' && t.name === 'Math.E') return constant(Math.E)
    if (t.type === 'ident') return { z: [0, 1], c: [2, 3], zReal: 0, zImag: 1, cReal: 2, cImag: 3 }[t.name] ?? null
    if (t.type === 'tuple') {
      const pair = t.items.map(visit)
      return pair.every(Number.isInteger) ? pair : null
    }
    if (t.type === 'unary') {
      const value = visit(t.arg)
      return Number.isInteger(value) ? sub(zero, value) : null
    }
    if (t.type === 'binary') {
      const a = visit(t.left),
        b = visit(t.right)
      return Number.isInteger(a) && Number.isInteger(b) && ['+', '-', '*'].includes(t.op) ? op(t.op, a, b) : null
    }
    if (t.type !== 'call') return null
    if (t.name === 'complexZAt' || t.name === 'complexZDelay') {
      const [k, im] = t.args[0].items ?? []
      const n = Number(k?.value)
      const kind = t.name === 'complexZAt' ? 'at' : 'delay'
      if (!Number.isInteger(n) || n < 0 || n > 1024 || Number(im?.value) !== 0) {
        const index = visit(t.args[0])
        if (!Array.isArray(index)) return null
        let step = index[0]
        const spatial = spatialHistoryIndex(t.args[0])
        if (spatial) {
          const distance = op('test', step, comparisons++)
          step = op('historyIndex', step, distance)
        }
        const pair = [0, 1].map((axis) => op(kind === 'at' ? 'lookup' : 'lag', step, axis))
        if (!spatial && !/"formlocal/.test(JSON.stringify(t.args[0]))) {
          for (const i of pair) ops[i - 4].read = reads.length
          reads.push({ node: t.args[0], lag: kind === 'delay' })
        }
        return pair
      }
      return [op(kind, n, 0), op(kind, n, 1)]
    }
    if (t.name === 'formiflt') {
      const [lhs, rhs, yes, no] = t.args.map(visit)
      if (![lhs, rhs, yes, no].every(Array.isArray)) return null
      const test = op('test', sub(lhs[0], rhs[0]), comparisons++)
      return yes.map((v, i) => op('choose', test, [v, no[i]]))
    }
    if (rich && t.name.startsWith('form')) return form(t.name.slice(4), t.args)
    const a = visit(t.args[0])
    if (['Math.sin', 'Math.cos', 'Math.exp', 'Math.sinh', 'Math.cosh'].includes(t.name) && Number.isInteger(a))
      return op(t.name.slice(5), a)
    if (t.name === 'abs' && Number.isInteger(a)) return abs(a)
    if (!Array.isArray(a)) return null
    switch (t.name) {
      case 'complexSin':
        return trig(a, false, false)
      case 'complexCos':
        return trig(a, true, false)
      case 'complexSinh':
        return trig(a, false, true)
      case 'complexCosh':
        return trig(a, true, true)
      case 'complexTan':
        return divide(trig(a, false, false), trig(a, true, false))
      case 'complexTanh':
        return divide(trig(a, false, true), trig(a, true, true))
      case 'complexExp': {
        const r = op('exp', a[0])
        return [mul(r, op('cos', a[1])), mul(r, op('sin', a[1]))]
      }
      case 'complexRe':
        return a[0]
      case 'complexIm':
        return a[1]
      case 'complexConj':
        return [a[0], sub(zero, a[1])]
      case 'complexFract':
        return a.map((v) => op('fract', v))
      case 'complexFold':
        return a.map(abs)
      case 'complexAbs2':
        return square(a)
      case 'complexAbs':
        return a[1] === zero || (ops[a[1] - 4]?.kind === 'const' && ops[a[1] - 4].a === 0)
          ? abs(a[0])
          : op('hypot', a[0], a[1])
      case 'complexPower': {
        const direct = t.args[1].type === 'number' ? power(a, Number(t.args[1].value)) : null
        if (direct || !rich) return direct
        let w = visit(t.args[1])
        if (Number.isInteger(w)) w = [w, zero]
        return Array.isArray(w) ? generalPower(a, w) : null
      }
    }
    if (rich) {
      switch (t.name) {
        case 'complexLog':
          return logarithm(a)
        case 'complexLog10':
          return logarithm(a).map((v) => mul(v, constant(Math.LOG10E)))
        case 'complexArg':
          return op('angle', a[0], a[1])
        case 'complexFactorial':
          return factorial(a)
        case 'complexZeta':
          return zeta(a)
        case 'complexSqrt':
          return generalPower(a, [constant(0.5), zero])
        case 'complexAtanSqrt': {
          // 偏角の代わりに atan(y/x) を使う。左半平面では z を反転したときの偏角と等しい。
          const left = op('test', a[0], 0)
          return generalPower(a.map((v) => op('choose', left, [sub(zero, v), v])), [constant(0.5), zero])
        }
      }
    }
    if (!t.args[1]) return null
    const b = visit(t.args[1])
    if (!Array.isArray(b)) return null
    switch (t.name) {
      case 'complexRotate': {
        const r = op('exp', sub(zero, b[1]))
        return product(a, [mul(r, op('cos', b[0])), mul(r, op('sin', b[0]))])
      }
      case 'complexAdd':
        return a.map((v, i) => plus(v, b[i]))
      case 'complexSubtract':
        return a.map((v, i) => sub(v, b[i]))
      case 'complexMultiply':
        return product(a, b)
      case 'complexDivide':
        return rich?.plainDivision ? (terms ? scaledDivide : plainDivide)(a, b) : divide(a, b)
      case 'convergenceDivide':
        return rich ? (terms ? scaledDivide : plainDivide)(a, b) : null
      case 'complexMod':
        return rich ? a.map((v, i) => (isZero(b[i]) ? zero : mul(b[i], op('fract', op('/', v, b[i]))))) : null
      case 'complexBoxFold': {
        const r = abs(b[0])
        return a.map((v) => sub(sub(abs(plus(v, r)), abs(sub(v, r))), v))
      }
      default:
        return null
    }
  }
  let bound = null
  if (rich?.bound) {
    bound = visit(rich.bound[1])
    if (!Array.isArray(bound)) return null
    locals.set(rich.bound[0], bound)
  }
  let output = visit(tree)
  if (!Array.isArray(output) || ops.length > (rich ? richLimit(terms) : 512)) return null
  if (rich) {
    // 収束式が次の点を求める途中で残差も計算していれば、その番号を残す。
    ;[output, bound] = compact(ops, output, bound)
    // 展開した比較は固定小数点の評価器と番号が対応しないので、演算列の順に振り直す。
    comparisons = 0
    for (const item of ops) if (item.kind === 'test') item.b = comparisons++
  }
  const dynamic = ops.some((o) => o.kind === 'lookup' || o.kind === 'lag')
  const history = dynamic || ops.some((o) => o.kind === 'at' || o.kind === 'delay')
  // z² + g(c) なら g の差分は反復中に変わらない。履歴・反復番号への依存を除外する。
  const squareZ = node => node?.type === 'call' && node.args[0]?.name === 'z' &&
    ((node.name === 'complexPower' && node.args[1]?.value === '2') ||
     (node.name === 'complexMultiply' && node.args[1]?.name === 'z'))
  function quadraticTerm(node) {
    if (node.type === 'ident') return ['z', 'zReal', 'zImag', 'iterIndex'].includes(node.name) ? NaN : 0
    if (node.type === 'call') {
      const [a, b] = node.args
      if (squareZ(node)) return 1
      if (node.name === 'complexAdd') return quadraticTerm(a) + quadraticTerm(b)
      if (node.name === 'complexSubtract') return quadraticTerm(a) - quadraticTerm(b)
    }
    const children = node.args ?? node.items ?? [node.arg, node.left, node.right]
    return children.every((child) => !child || quadraticTerm(child) === 0) ? 0 : NaN
  }
  const parameterQuadratic = !rich && !history && quadraticTerm(tree) === 1
  // 固定小数点 GPU で定数項の各桁を整数倍できる形だけを認識する。他の g(c) は従来どおり。
  let parameterMultiple = 0
  if (parameterQuadratic && ['complexAdd', 'complexSubtract'].includes(tree.name)) {
    const [a, b] = tree.args
    const term = squareZ(a) ? b : tree.name === 'complexAdd' && squareZ(b) ? a : null
    if (term?.name === 'complexMultiply') {
      const isC = t => t?.type === 'tuple' && t.items[0]?.name === 'cReal' && t.items[1]?.name === 'cImag'
      const [l, r] = term.args
      const factor = isC(l) ? r : isC(r) ? l : null
      if (factor?.type === 'tuple' && factor.items[0]?.type === 'number' && factor.items[1]?.value === '0') {
        const k = Number(factor.items[0].value) * (tree.name === 'complexSubtract' ? -1 : 1)
        if (Number.isInteger(k) && Math.abs(k) >= 2 && Math.abs(k) <= 8) parameterMultiple = k
      }
    }
  }
  // 級数の展開は、単精度の絶対座標で続けると桁が大きく落ちる。
  special ||= !!rich && /"form/.test(JSON.stringify(tree))
  const disk = !rich && history && !comparisons ? historyBound(tree) : null
  // 分母、折り返し、履歴や座標に依存する添字は従来の標本別判定に任せる。
  const branchBound = !rich && !history && comparisons > 0 && ops.length <= 128 &&
    ops.every(({ kind }) => ['const', 'index', '+', '-', '*', 'sin', 'cos', 'sinh', 'cosh', 'exp', 'test', 'choose'].includes(kind))
  return { ops, output, history, dynamic, comparisons, parameterQuadratic, parameterMultiple, disk, branchBound, reads, ...(rich ? { rich: true, special, terms, ...(bound && { bound }) } : {}) }
}

// 展開で生じた定数だけの演算と重複、使われない演算を除く。extra は、残った演算で求まる場合だけ番号を返す値。
function compact(ops, output, extra = null) {
  const kept = [], renamed = [0, 1, 2, 3], known = new Map()
  const fold = { '+': (x, y) => x + y, '-': (x, y) => x - y, '*': (x, y) => x * y }
  for (const { kind, a, b, read } of ops) {
    const add = (op) => {
      const key = JSON.stringify([op.kind, Object.is(op.a, -0) ? '-0' : op.a, op.b])
      if (!known.has(key)) known.set(key, kept.push(op) + 3)
      return known.get(key)
    }
    if (['const', 'index', 'at', 'delay', 'read'].includes(kind)) {
      renamed.push(add({ kind, a, b }))
      continue
    }
    const pair = ['+', '-', '*', '/', 'max', 'hypot', 'logr', 'angle', 'powr'].includes(kind)
    const picks = kind === 'choose' || kind === 'merge'
    const x = renamed[a], y = pair ? renamed[b] : picks ? b.map((v) => renamed[v]) : b
    const p = kept[x - 4], q = pair ? kept[y - 4] : null
    const value = (node) => (node?.kind === 'const' ? node.a : null)
    let same = null
    if (fold[kind] && value(p) !== null && value(q) !== null) {
      const exact = fold[kind](p.a, q.a)
      // 丸めが生じる畳み込みは、固定小数点の参照値とずれるため行わない。
      if (Number.isSafeInteger(exact) && Number.isSafeInteger(p.a) && Number.isSafeInteger(q.a)) same = add({ kind: 'const', a: exact })
    }
    if (same === null && kind === '*') {
      if (value(p) === 0 || value(q) === 0) same = add({ kind: 'const', a: 0 })
      else if (value(p) === 1) same = y
      else if (value(q) === 1) same = x
    }
    if (same === null && (kind === '+' || kind === '-') && value(q) === 0) same = x
    if (same === null && kind === '+' && value(p) === 0) same = y
    renamed.push(same ?? add({ kind, a: x, b: y, ...(read !== undefined && { read }) }))
  }
  // 出力から逆にたどり、必要な演算だけに番号を付け直す。
  const used = new Set(output.map((i) => renamed[i]).filter((i) => i > 3))
  const inputs = ({ kind, a, b }) => {
    if (['const', 'index', 'at', 'delay', 'read'].includes(kind)) return []
    if (kind === 'choose' || kind === 'merge') return [a, ...b]
    // べきの底が 0 かどうかは、対数の入力から調べる。
    return ['+', '-', '*', '/', 'max', 'hypot', 'logr', 'angle', 'powr', 'historyIndex'].includes(kind) ? [a, b] : [a]
  }
  for (let i = kept.length - 1; i >= 0; i--) if (used.has(i + 4)) for (const v of inputs(kept[i])) if (v > 3) used.add(v)
  const final = [0, 1, 2, 3], result = []
  kept.forEach((op, i) => {
    if (!used.has(i + 4)) {
      final.push(-1)
      return
    }
    const next = { ...op }
    const from = inputs(op)
    if (op.kind === 'choose' || op.kind === 'merge') {
      next.a = final[op.a]
      next.b = op.b.map((v) => final[v])
    } else if (from.length) {
      next.a = final[op.a]
      if (from.length > 1) next.b = final[op.b]
    }
    final.push(result.push(next) + 3)
  })
  const place = (i) => final[renamed[i]]
  ops.splice(0, ops.length, ...result)
  return [output.map(place), extra?.every((i) => place(i) >= 0) ? extra.map(place) : null]
}

// 参照と同じ反復番号で進めるカーネルでは、番号だけで決まる添字の点を全画素が同時に読む。
// 添字の計算を演算列から外し、何番目の読み出しかだけを残す。長い定数の遅延も同じ形にそろえる。
export const MAX_FIXED_DELAY = 64
const kernels = new WeakMap()
export function kernelProgram(program) {
  if (!program?.history || program.converge) return program
  let kernel = kernels.get(program)
  if (!kernel) {
    const reads = [...program.reads]
    const ops = program.ops.map(({ kind, a, b, read }) => {
      if (read !== undefined) return { kind: 'read', a: read, b }
      if (kind !== 'delay' || a < MAX_FIXED_DELAY) return { kind, a, b }
      let i = reads.findIndex(({ steps }) => steps === a)
      if (i < 0) i = reads.push({ steps: a, lag: true }) - 1
      return { kind: 'read', a: i, b }
    })
    // 添字が座標に依存する読み出しが残る式は、共通カーネルでは描けない。
    if (!reads.length || ops.some(({ kind }) => kind === 'lookup' || kind === 'lag')) kernel = program
    else {
      const [output] = compact(ops, program.output)
      kernel = { ...program, ops, output, reads, dynamic: false }
    }
    kernels.set(program, kernel)
  }
  return kernel
}

// 参照値と有限差分を同じ演算列で伝播。積の差分には二次項も残す。
export function makeDelta({ ops, output, history }) {
  const v = new Float64Array(4 + ops.length)
  const d = new Float64Array(v.length)
  const past = history ? [] : null
  // 定数と c だけで決まる演算は、c とその差分が変わったときだけ求め直す。
  const still = [false, false, true, true], once = [], each = []
  ops.forEach(({ kind, a, b }, k) => {
    const inputs = kind === 'const' ? [] : Array.isArray(b) ? [a, ...b] : b === undefined ? [a] : [a, b]
    still.push(!['index', 'at', 'delay', 'test'].includes(kind) && inputs.every((i) => still[i]))
    ;(still[k + 4] ? once : each).push(k)
  })
  let ready = false
  const run = (list, index, orbit) => {
    for (let n = 0; n < list.length; n++) {
      const k = list[n]
      const { kind, a, b } = ops[k]
      const i = k + 4
      switch (kind) {
        case 'test':
          v[i] = orbit?.tests?.[index]?.[b] ?? v[a]
          d[i] = d[a]
          break
        case 'choose': {
          const base = v[a] < 0 ? b[0] : b[1]
          const next = (v[a] === 0 ? d[a] : v[a] + d[a]) < 0 ? b[0] : b[1]
          v[i] = v[base]
          d[i] = base === next ? d[base] : v[next] - v[base] + d[next]
          break
        }
        case 'merge': {
          const from = v[a] < 0 ? b[0] : b[1]
          v[i] = v[from]
          d[i] = d[from]
          break
        }
        case 'historyIndex': {
          const nearest = Math.round(v[a])
          if (nearest > 0 && Math.abs(v[a] - nearest) < 0.25) {
            const below = v[b] < 0
            v[i] = nearest - Number(below)
            // 別の履歴を読むと元の差分式が使えないため、この標本だけ再計算する。
            d[i] = Math.abs(d[a]) < 0.25 && below === v[b] + d[a] < 0 ? 0 : NaN
          } else {
            v[i] = v[a]
            d[i] = d[a]
          }
          break
        }
        case 'lookup':
        case 'lag': {
          const step = Math.max(0, Math.trunc(v[a]))
          const n = kind === 'lookup' ? step : index - step
          v[i] = n >= 0 && n <= index ? (orbit?.[n]?.[b] ?? 0) : 0
          d[i] = step !== Math.max(0, Math.trunc(v[a] + d[a])) ? NaN : n >= 0 && n <= index ? (past[n]?.[b] ?? 0) : 0
          break
        }
        case 'at':
        case 'delay': {
          const n = kind === 'at' ? a : index - a
          v[i] = n >= 0 && n <= index ? (orbit?.[n]?.[b] ?? 0) : 0
          d[i] = n >= 0 && n <= index ? (past[n]?.[b] ?? 0) : 0
          break
        }
        case 'index':
          v[i] = index
          d[i] = 0
          break
        case 'sin':
        case 'cos':
        case 'sinh':
        case 'cosh': {
          // 和積公式で近接した二つの関数値の引き算を避ける。
          const half = d[a] * 0.5
          const mid = v[a] + half
          v[i] = Math[kind](v[a])
          if (kind === 'sin') d[i] = 2 * Math.sin(half) * Math.cos(mid)
          if (kind === 'cos') d[i] = -2 * Math.sin(half) * Math.sin(mid)
          if (kind === 'sinh') d[i] = 2 * Math.sinh(half) * Math.cosh(mid)
          if (kind === 'cosh') d[i] = 2 * Math.sinh(half) * Math.sinh(mid)
          break
        }
        case 'exp':
          v[i] = Math.exp(v[a])
          d[i] = v[i] * Math.expm1(d[a])
          break
        case 'const':
          v[i] = a
          d[i] = 0
          break
        case '+':
          v[i] = v[a] + v[b]
          d[i] = d[a] + d[b]
          break
        case '-':
          v[i] = v[a] - v[b]
          d[i] = d[a] - d[b]
          break
        case '*':
          v[i] = v[a] * v[b]
          d[i] = v[a] * d[b] + (v[b] + d[b]) * d[a]
          break
        case 'hypot': {
          // |z + dz| - |z| の分子を有理化する。原点では差分の長さを直接使う。
          // 値の二乗が倍精度の範囲を越えないよう、長さの和で先に割る。
          const r = Math.hypot(v[a], v[b]), sum = r + Math.hypot(v[a] + d[a], v[b] + d[b])
          v[i] = r
          d[i] = r === 0 ? Math.hypot(d[a], d[b]) : ((2 * v[a] + d[a]) / sum) * d[a] + ((2 * v[b] + d[b]) / sum) * d[b]
          break
        }
        case 'fract': {
          const f = v[a] - Math.floor(v[a])
          v[i] = f
          const next = f + d[a]
          const close = Math.min(f, 1 - f, Math.abs(next - Math.round(next))) <= 1e-14
          d[i] = d[a] && close ? NaN : d[a] - Math.floor(next)
          break
        }
        case 'abs':
          v[i] = Math.abs(v[a])
          d[i] = diffAbs(v[a], d[a])
          break
        case 'max':
          v[i] = Math.max(v[a], v[b])
          d[i] = (d[a] + diffAbs(v[a] - v[b], d[a])) / 2
          break
        case '/':
          v[i] = v[a] / v[b]
          d[i] = (d[a] - v[i] * d[b]) / (v[b] + d[b])
          break
        case 'logr':
          ;[v[i], d[i]] = logDelta(v[a], v[b], d[a], d[b])
          break
        case 'angle':
          ;[v[i], d[i]] = angleDelta(v[a], v[b], d[a], d[b])
          break
        case 'powr': {
          const { a: p, b: q } = ops[a - 4]
          const base = v[p] || v[q], next = v[p] + d[p] || v[q] + d[q]
          const change = (v[b] + d[b]) * d[a] + d[b] * v[a]
          v[i] = base ? Math.exp(v[b] * v[a]) : Number(v[b] === 0)
          d[i] = !next ? Number(v[b] + d[b] === 0) - v[i] : base ? v[i] * Math.expm1(change) : Math.exp(change) - v[i]
          break
        }
      }
    }
  }
  const delta = (z, c, dz, dc, index, orbit) => {
    if (past) past[index] = dz
    v[0] = z[0]
    v[1] = z[1]
    d[0] = dz[0]
    d[1] = dz[1]
    if (!ready || v[2] !== c[0] || v[3] !== c[1] || d[2] !== dc[0] || d[3] !== dc[1]) {
      ready = true
      v[2] = c[0]
      v[3] = c[1]
      d[2] = dc[0]
      d[3] = dc[1]
      run(once, index, orbit)
    }
    run(each, index, orbit)
    return [d[output[0]], d[output[1]]]
  }
  // 直前に渡した点での、式そのものの値。
  delta.value = () => [v[output[0]], v[output[1]]]
  return delta
}

// makeDelta と同じ計算を、同じ参照点から始まる複数の点についてまとめて行う。dz・dc と戻り値は、成分ごとの配列。
// 参照値は一度だけ求め、演算の種類による分岐も点の数だけ繰り返さない。一点だけなら makeDelta の方が速い。
export function makeDeltas({ ops, output, history }, lanes) {
  const v = new Float64Array(4 + ops.length)
  const d = new Float64Array(v.length * lanes)
  const past = history ? [] : null
  // 式ごとに形の違う演算を直接読むと、多くの式を描いた後に遅くなる。項目ごとの配列に分けておく。
  const kinds = ops.map(({ kind }) => kind), left = ops.map(({ a }) => a), right = ops.map(({ b }) => b)
  // 定数と c だけで決まる演算は、c とその差分が変わったときだけ求め直す。
  const still = [false, false, true, true], once = [], each = []
  ops.forEach(({ kind, a, b }, k) => {
    const inputs = kind === 'const' ? [] : Array.isArray(b) ? [a, ...b] : b === undefined ? [a] : [a, b]
    still.push(!['index', 'at', 'delay', 'test'].includes(kind) && inputs.every((i) => still[i]))
    ;(still[k + 4] ? once : each).push(k)
  })
  let shift = null
  // 履歴に残した差分。まだない点は 0 とみなす。
  const recall = (i, n, index, part) => {
    const from = n >= 0 && n <= index ? past[n]?.[part] : undefined
    if (from) d.set(from, i)
    else d.fill(0, i, i + lanes)
  }
  const run = (list, index, orbit) => {
    for (let n = 0; n < list.length; n++) {
      const k = list[n], kind = kinds[k], a = left[k], b = right[k], o = k + 4
      // 差分は演算ごとに lanes 個並ぶ。p と q は入力、i は結果の先頭。
      const i = o * lanes, p = a * lanes, q = b * lanes, end = i + lanes
      switch (kind) {
        case 'test':
          v[o] = orbit?.tests?.[index]?.[b] ?? v[a]
          for (let j = 0; j < lanes; j++) d[i + j] = d[p + j]
          break
        case 'choose': {
          const base = v[a] < 0 ? b[0] : b[1]
          v[o] = v[base]
          for (let j = 0; j < lanes; j++) {
            const next = (v[a] === 0 ? d[p + j] : v[a] + d[p + j]) < 0 ? b[0] : b[1]
            d[i + j] = base === next ? d[base * lanes + j] : v[next] - v[base] + d[next * lanes + j]
          }
          break
        }
        case 'merge': {
          const from = v[a] < 0 ? b[0] : b[1]
          v[o] = v[from]
          for (let j = 0; j < lanes; j++) d[i + j] = d[from * lanes + j]
          break
        }
        case 'historyIndex': {
          const nearest = Math.round(v[a])
          if (nearest > 0 && Math.abs(v[a] - nearest) < 0.25) {
            const below = v[b] < 0
            v[o] = nearest - Number(below)
            // 別の履歴を読むと元の差分式が使えないため、この標本だけ再計算する。
            for (let j = 0; j < lanes; j++) d[i + j] = Math.abs(d[p + j]) < 0.25 && below === v[b] + d[q + j] < 0 ? 0 : NaN
          } else {
            v[o] = v[a]
            for (let j = 0; j < lanes; j++) d[i + j] = d[p + j]
          }
          break
        }
        case 'lookup':
        case 'lag': {
          const step = Math.max(0, Math.trunc(v[a]))
          const n = kind === 'lookup' ? step : index - step
          v[o] = n >= 0 && n <= index ? (orbit?.[n]?.[b] ?? 0) : 0
          recall(i, n, index, b)
          for (let j = 0; j < lanes; j++) if (step !== Math.max(0, Math.trunc(v[a] + d[p + j]))) d[i + j] = NaN
          break
        }
        case 'at':
        case 'delay': {
          const n = kind === 'at' ? a : index - a
          v[o] = n >= 0 && n <= index ? (orbit?.[n]?.[b] ?? 0) : 0
          recall(i, n, index, b)
          break
        }
        case 'index':
          v[o] = index
          d.fill(0, i, end)
          break
        case 'sin':
        case 'cos':
        case 'sinh':
        case 'cosh':
          // 和積公式で近接した二つの関数値の引き算を避ける。
          v[o] = Math[kind](v[a])
          for (let j = 0; j < lanes; j++) {
            const half = d[p + j] * 0.5
            const mid = v[a] + half
            if (kind === 'sin') d[i + j] = 2 * Math.sin(half) * Math.cos(mid)
            if (kind === 'cos') d[i + j] = -2 * Math.sin(half) * Math.sin(mid)
            if (kind === 'sinh') d[i + j] = 2 * Math.sinh(half) * Math.cosh(mid)
            if (kind === 'cosh') d[i + j] = 2 * Math.sinh(half) * Math.sinh(mid)
          }
          break
        case 'exp':
          v[o] = Math.exp(v[a])
          for (let j = 0; j < lanes; j++) d[i + j] = v[o] * Math.expm1(d[p + j])
          break
        case 'const':
          v[o] = a
          d.fill(0, i, end)
          break
        case '+':
          v[o] = v[a] + v[b]
          for (let j = 0; j < lanes; j++) d[i + j] = d[p + j] + d[q + j]
          break
        case '-':
          v[o] = v[a] - v[b]
          for (let j = 0; j < lanes; j++) d[i + j] = d[p + j] - d[q + j]
          break
        case '*':
          v[o] = v[a] * v[b]
          for (let j = 0; j < lanes; j++) d[i + j] = v[a] * d[q + j] + (v[b] + d[q + j]) * d[p + j]
          break
        case 'hypot': {
          // |z + dz| - |z| の分子を有理化する。原点では差分の長さを直接使う。
          // 値の二乗が倍精度の範囲を越えないよう、長さの和で先に割る。
          const r = Math.hypot(v[a], v[b])
          v[o] = r
          for (let j = 0; j < lanes; j++) {
            const x = d[p + j], y = d[q + j], sum = r + Math.hypot(v[a] + x, v[b] + y)
            d[i + j] = r === 0 ? Math.hypot(x, y) : ((2 * v[a] + x) / sum) * x + ((2 * v[b] + y) / sum) * y
          }
          break
        }
        case 'fract': {
          const f = v[a] - Math.floor(v[a])
          v[o] = f
          for (let j = 0; j < lanes; j++) {
            const x = d[p + j], next = f + x
            const close = Math.min(f, 1 - f, Math.abs(next - Math.round(next))) <= 1e-14
            d[i + j] = x && close ? NaN : x - Math.floor(next)
          }
          break
        }
        case 'abs':
          v[o] = Math.abs(v[a])
          for (let j = 0; j < lanes; j++) d[i + j] = diffAbs(v[a], d[p + j])
          break
        case 'max':
          v[o] = Math.max(v[a], v[b])
          for (let j = 0; j < lanes; j++) d[i + j] = (d[p + j] + diffAbs(v[a] - v[b], d[p + j])) / 2
          break
        case '/':
          v[o] = v[a] / v[b]
          for (let j = 0; j < lanes; j++) d[i + j] = (d[p + j] - v[o] * d[q + j]) / (v[b] + d[q + j])
          break
        case 'logr':
          for (let j = 0; j < lanes; j++) [v[o], d[i + j]] = logDelta(v[a], v[b], d[p + j], d[q + j])
          break
        case 'angle':
          for (let j = 0; j < lanes; j++) [v[o], d[i + j]] = angleDelta(v[a], v[b], d[p + j], d[q + j])
          break
        case 'powr': {
          const x = left[a - 4], y = right[a - 4]
          const base = v[x] || v[y]
          v[o] = base ? Math.exp(v[b] * v[a]) : Number(v[b] === 0)
          for (let j = 0; j < lanes; j++) {
            const next = v[x] + d[x * lanes + j] || v[y] + d[y * lanes + j]
            const change = (v[b] + d[q + j]) * d[p + j] + d[q + j] * v[a]
            d[i + j] = !next ? Number(v[b] + d[q + j] === 0) - v[o] : base ? v[o] * Math.expm1(change) : Math.exp(change) - v[o]
          }
          break
        }
      }
    }
  }
  const [re, im] = output.map((part) => part * lanes)
  // dc は、同じ配列を渡す間は変わらないものとする。into を渡すと、その配列へ書いて返す。
  return (z, c, dz, dc, index, orbit, into = null) => {
    if (past) past[index] = dz
    v[0] = z[0]
    v[1] = z[1]
    // 数十個の要素では、TypedArray の set と slice の呼び出しの方が、演算より時間がかかる。
    const [x, y] = dz
    for (let j = 0; j < lanes; j++) {
      d[j] = x[j]
      d[lanes + j] = y[j]
    }
    if (shift !== dc || v[2] !== c[0] || v[3] !== c[1]) {
      shift = dc
      v[2] = c[0]
      v[3] = c[1]
      d.set(dc[0], 2 * lanes)
      d.set(dc[1], 3 * lanes)
      run(once, index, orbit)
    }
    run(each, index, orbit)
    const next = into ?? [new Float64Array(lanes), new Float64Array(lanes)], [u, w] = next
    for (let j = 0; j < lanes; j++) {
      u[j] = d[re + j]
      w[j] = d[im + j]
    }
    return next
  }
}

// ln|z| とその差。|z|=0 の対数は 0 と定め、べきの計算側で底が 0 の場合を分ける。
function logDelta(x, y, dx, dy) {
  const size = x * x + y * y, u = x + dx, w = y + dy
  const next = u * u + w * w
  const value = size ? Math.log(size) / 2 : 0
  if (!size) return [0, next ? Math.log(next) / 2 : 0]
  if (!next) return [value, -value]
  const change = (dx * (x + u) + dy * (y + w)) / size
  return [value, (Math.abs(change) < 0.5 ? Math.log1p(change) : Math.log(next / size)) / 2]
}

// 偏角は (-π, π] に取る。負の実軸をまたぐと 2π 跳ぶ。
function angleDelta(x, y, dx, dy) {
  const value = y === 0 ? (x < 0 ? Math.PI : 0) : Math.atan2(y, x)
  const u = x + dx, w = y + dy
  if (!x && !y) return [0, w === 0 ? (u < 0 ? Math.PI : 0) : Math.atan2(w, u)]
  const turn = Math.atan2(x * dy - y * dx, x * u + y * w)
  const sum = value + turn
  const jump = Math.abs(sum) > 2 && sum < 0 !== w < 0 ? -2 * Math.PI * Math.sign(sum) : 0
  return [value, turn + jump]
}

function diffAbs(x, d) {
  if (x >= 0) return x + d >= 0 ? d : -2 * x - d
  return x + d < 0 ? -d : 2 * x + d
}

// 前進モードの自動微分。各行は実部・虚部に関する偏微分で、共役も扱える。
// 各中間値の変動幅と一次近似からの剰余を別々に伝播し、相殺を過信しない。
function makeJacobian({ ops, output: [re, im] }, guarded = false) {
  const size = 4 + ops.length
  // 一つの参照軌道では同じ作業領域を再利用する。合成後も残る行列は呼び出しごとに確保する。
  const values = new Float64Array(size), widths = new Float64Array(size), errors = new Float64Array(size)
  const gradients = new Float64Array(size * 4)
  for (let i = 0; i < 4; i++) gradients[i * 4 + i] = 1
  return (z, c, radius, bound, index) => {
    values[0] = z[0]
    values[1] = z[1]
    values[2] = c[0]
    values[3] = c[1]
    if (guarded && !(Math.max(Math.abs(z[0]), Math.abs(z[1]), Math.abs(c[0]), Math.abs(c[1])) <= 64)) return null
    widths[0] = widths[1] = radius
    widths[2] = widths[3] = bound
    for (let k = 0; k < ops.length; k++) {
      const { kind, a, b } = ops[k]
      const i = k + 4, g = i * 4
      if (kind === 'const' || kind === 'index') {
        values[i] = kind === 'index' ? index : a
        if (guarded && !(Math.abs(values[i]) <= 8192)) return null
        widths[i] = errors[i] = 0
        gradients[g] = gradients[g + 1] = gradients[g + 2] = gradients[g + 3] = 0
        continue
      }
      // 分岐がある区間は固定小数点で求めた比較結果を毎回使う。対数・偏角・べきは共通カーネルだけで区間をまとめる。
      if (kind === 'test' || kind === 'merge' || kind === 'logr' || kind === 'angle' || kind === 'powr') return null
      let value,
        dx,
        dy = 0,
        remainder = 0
      if (kind === 'fract') {
        value = values[a] - Math.floor(values[a])
        if (Math.min(value, 1 - value) <= widths[a] + 1e-14) return null
        dx = 1
      } else if (kind === 'abs' || kind === 'max') {
        // 折り返し・分母の下限をまたぐ区間には線形近似を適用しない。
        const threshold = kind === 'abs' ? 0 : values[b]
        if (Math.abs(values[a] - threshold) <= widths[a]) return null
        dx = values[a] > threshold ? 1 : kind === 'abs' ? -1 : 0
        value = dx ? dx * values[a] : threshold
      } else if (kind === 'hypot') {
        value = Math.hypot(values[a], values[b])
        const span = Math.hypot(widths[a], widths[b])
        if (value <= span) return null
        dx = values[a] / value
        dy = values[b] / value
        remainder = (span * span) / (2 * (value - span))
      } else if (kind === '*') {
        value = values[a] * values[b]
        dx = values[b]
        dy = values[a]
        remainder = widths[a] * widths[b]
      } else if (kind === '/') {
        if (values[b] <= widths[b]) return null
        value = values[a] / values[b]
        dx = 1 / values[b]
        dy = -value / values[b]
        remainder = ((widths[a] + Math.abs(value) * widths[b]) * widths[b]) / (values[b] * (values[b] - widths[b]))
      } else if (kind === '+' || kind === '-') {
        dx = 1
        dy = kind === '+' ? 1 : -1
        value = values[a] + dy * values[b]
      } else {
        value = Math[kind](values[a])
        if (kind === 'sin') dx = Math.cos(values[a])
        if (kind === 'cos') dx = -Math.sin(values[a])
        if (kind === 'sinh') dx = Math.cosh(values[a])
        if (kind === 'cosh') dx = Math.sinh(values[a])
        if (kind === 'exp') dx = value
        const curvature = kind === 'sin' || kind === 'cos' ? 1 : Math.exp(Math.abs(values[a]) + widths[a])
        remainder = 0.5 * curvature * widths[a] * widths[a]
      }
      values[i] = value
      for (let j = 0; j < 4; j++) gradients[g + j] = dx * gradients[4 * a + j] + (dy ? dy * gradients[4 * b + j] : 0)
      widths[i] = Math.abs(dx) * widths[a] + (dy ? Math.abs(dy) * widths[b] : 0) + remainder
      errors[i] = Math.abs(dx) * errors[a] + (dy ? Math.abs(dy) * errors[b] : 0) + remainder
      if (guarded) {
        // 巨大中間値の相殺を除外し、各演算の丸め分も剰余に積む。
        const scale = 1 + Math.abs(value) + widths[i] + Math.abs(dx * values[a]) + (dy ? Math.abs(dy * values[b]) : 0)
        if (!(scale <= 8192)) return null
        const slack = scale * 1e-13
        errors[i] += slack
        widths[i] += slack
      }
    }
    const matrix = new Array(8)
    for (let j = 0; j < 4; j++) {
      matrix[j] = gradients[4 * re + j]
      matrix[4 + j] = gradients[4 * im + j]
    }
    return { matrix, error: Math.max(errors[re], errors[im]), width: Math.max(widths[re], widths[im]) }
  }
}

// 2×4 のヤコビ行列から z または c に関する 2×2 部分の最大特異値を求める。
function maxSingularValue(m, j) {
  const a = m[j], b = m[j + 1], c = m[j + 4], d = m[j + 5]
  return 0.5 * (Math.hypot(a + d, b - c) + Math.hypot(a - d, b + c))
}

const insideOps = new Set(['const', 'index', '+', '-', '*', 'sin', 'cos', 'sinh', 'cosh', 'exp'])
const insideCache = new WeakMap()

// 全反復で脱出円と配色用の許容幅の両方に余裕がある場合だけ、画素別の反復を省く。
// 参照軌道は式・精度・初期値・反復数・脱出条件が変われば別オブジェクトになる。
export function orbitStaysInside(deep, ref, limit = 0.001, span = deep.bound) {
  const { program, mask, task } = deep
  const { orbit, result, c } = ref
  const bound = 2 * Math.max(span, 1e-240)
  if (
    !program?.ops || program.history || program.comparisons || program.ops.length > 128 ||
    result[0] !== 2 || orbit.length !== task.maxIter + 1 || !(deep.bailout <= 4096) ||
    !(limit > 2e-13 && bound < limit / 2)
  ) return false
  const cached = insideCache.get(orbit)
  if (cached && cached.limit === limit && cached.mask === mask && cached.bound === bound) return cached.inside
  if (!deep.quadratic && program.ops.some((op) => !insideOps.has(op.kind))) return false
  const derive = deep.quadratic ? null : makeJacobian(program, true)
  let radius = mask & 12 ? bound : 0
  const dc = (mask & 3) === 3 ? 0 : bound
  const safe = Math.sqrt(deep.bailout) * 0.999
  let inside = false
  for (let n = 0; n < orbit.length; n++) {
    if (!(n & 127) && deep.stopped()) return false
    const z = orbit[n], length = Math.hypot(z[0], z[1])
    if (!(radius < limit / 2 && length + radius < safe)) break
    if (n === task.maxIter) {
      inside = true
      break
    }
    if (deep.quadratic) {
      // 共役と絶対値は軸をまたいでも距離を増やさない。
      radius = (2 * length + radius) * radius + dc
    } else {
      const step = derive(z, c, radius, dc, n)
      if (!step) break
      const { matrix, error } = step
      radius = maxSingularValue(matrix, 0) * radius + maxSingularValue(matrix, 2) * dc + Math.SQRT2 * error
    }
    radius = 1.0001 * radius + bound * 1e-10 + 1e-13
  }
  insideCache.set(orbit, { bound, limit, mask, inside })
  return inside
}

// 差分の二次以上の項を省いても、f32 の丸めと同程度しか変わらないかを調べる。
// limit は、GPU が標本を CPU へ戻すまでに許す差分の幅。
export function orbitStaysLinear(deep, ref, limit) {
  const { program, mask } = deep
  const { orbit, c } = ref
  if (!program?.ops || program.history || program.comparisons) return false
  const derive = deep.quadratic ? null : makeJacobian(program)
  const bound = Math.max(deep.bound, 1e-240)
  const dc = (mask & 3) === 3 ? 0 : bound
  let radius = mask & 12 ? bound : 0
  for (let n = 0; n < orbit.length - 1; n++) {
    let width, error
    if (deep.quadratic) {
      // 共役と絶対値は軸をまたいでも距離を増やさない。
      width = 2 * Math.hypot(...orbit[n]) * radius + dc
      error = radius * radius
    } else {
      const step = derive(orbit[n], c, radius, dc, n)
      if (!step) return false
      width = maxSingularValue(step.matrix, 0) * radius + maxSingularValue(step.matrix, 2) * dc
      error = step.error
    }
    if (!(error <= width * 2 ** -20)) return false
    radius = Math.min(limit, width)
  }
  return true
}

function compose(first, second) {
  return second.map((value, i) => {
    const k = i % 4,
      row = i - k
    return second[row] * first[k] + second[row + 1] * first[k + 4] + (k >= 2 ? value : 0)
  })
}

export function transform(m, [x, y], [u, v]) {
  return [m[0] * x + m[1] * y + m[2] * u + m[3] * v, m[4] * x + m[5] * y + m[6] * u + m[7] * v]
}

// 一次近似を二分木状に合成し、区間内のどのステップでも未脱出と判断できる範囲を返す。
function linearBlock(derive, orbit, c, bound, bailout, start, inputRadius, maxRadius = 1e-12) {
  const stack = []
  let radius = inputRadius,
    error = 0,
    length = 0
  for (let n = start; n < orbit.length - 1; n++) {
    const next = derive(orbit[n], c, radius, bound, n)
    if (!next) break
    let matrix = next.matrix
    const gain = Math.max(Math.abs(matrix[0]) + Math.abs(matrix[1]), Math.abs(matrix[4]) + Math.abs(matrix[5]))
    error = error * gain + next.error
    radius = Math.max(bound, next.width)
    const norm = Math.hypot(...orbit[n + 1])
    if (!(error <= radius * 1e-16 && radius < maxRadius && norm + 2 * radius < Math.sqrt(bailout))) break
    let size = 1
    while (stack.at(-1)?.size === size) {
      matrix = compose(stack.pop().matrix, matrix)
      size *= 2
    }
    stack.push({ size, matrix })
    length++
  }
  if (length < 8) return null
  const matrix = stack.map((item) => item.matrix).reduce(compose)
  return matrix.every(Number.isFinite) ? { length, matrix, radius: inputRadius } : null
}

// 先頭区間は全画素が共有できる。その後も差分が十分小さい点は途中の区間から再開できる。
export function buildBla(program, orbit, c, bound, bailout) {
  if (program.history || program.comparisons || !(bound > 0 && bound < 1e-16) || orbit.length < 9) return null
  const derive = makeJacobian(program)
  const first = linearBlock(derive, orbit, c, bound, bailout, 0, bound)
  const follow = () => {
    const blocks = []
    const radius = Math.max(bound, 1e-24)
    for (let i = Math.max(8, Math.ceil((first?.length ?? 0) / 8) * 8); i + 8 < orbit.length; ) {
      const block = linearBlock(derive, orbit, c, bound, bailout, i, radius)
      if (block) blocks[i / 8] = block
      i += block ? Math.ceil(block.length / 8) * 8 : 8
    }
    return blocks
  }
  let blocks = first ? null : follow()
  // 参照の先頭へ戻せる式の描画は、続きの区間を使わない。長い参照では重いので、読まれたときに求める。
  return first || blocks.length ? { length: 0, ...first, get blocks() { return (blocks ??= follow()) } } : null
}

// 軌道配色では途中の点も必要。全反復にわたって差分が十分小さい区間だけ共有する。
export function canShareTrajectory(program, orbit, c, bound, bailout) {
  if (!program || program.history || !(bound > 0 && bound < 1e-16)) return false
  if (!(Math.hypot(...orbit[0]) + 2 * bound < Math.sqrt(bailout))) return false
  return linearBlock(makeJacobian(program), orbit, c, bound, bailout, 0, bound, 1e-15)?.length === orbit.length - 1
}

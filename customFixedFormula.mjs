import { fixedMath } from './customFixedMath.mjs'
import { getParsedIteration, usesIterationHistory } from './customFunctionParser.mjs'
import { spatialHistoryIndex } from './customPerturbation.mjs'
import {
  FORMULA_FORMS,
  FORMULA_INDEX_LIMIT,
  FORMULA_LOOP_LIMIT,
  FORMULA_QUADRATURE,
  FORMULA_QUADRATURE_24,
  FORMULA_WORK_LIMIT,
} from './formulaForms.mjs'
import { isParameterOnlyAst, parseExprFromString } from './wgslCompiler.mjs'

// Brent–Harvey の三項漸化式。正接数には描画精度が混ざっていないため、小さい表は式をまたいで再利用する。
const TANGENT_CACHE_LIMIT = 384
let tangentCache = [0n, 1n]
function tangentNumbers(order) {
  if (order < tangentCache.length) return tangentCache
  const tangent = [0n, 1n]
  for (let k = 2; k <= order; k++) tangent.push(tangent[k - 1] * BigInt(k - 1))
  for (let k = 2; k <= order; k++) {
    tangent[k] *= 2n
    for (let j = k + 1, offset = 1n; j <= order; j++, offset++)
      tangent[j] = offset * tangent[j - 1] + (offset + 2n) * tangent[j]
  }
  if (order <= TANGENT_CACHE_LIMIT) tangentCache = tangent
  return tangent
}

// 特殊関数は参照精度に応じて項数を増やす。ベルヌーイ係数の丸め方は旧実装と同じ。
export function fixedSpecialCoefficients(m) {
  const { unit, real } = m
  const order = Math.ceil(Number(m.bits) / 5) + 4
  const tangent = tangentNumbers(order)
  const coefficients = []
  let factorial = 1n
  for (let k = 1; k <= order; k++) {
    const n = BigInt(2 * k)
    factorial *= n * (n - 1n)
    const two = 1n << n
    const bernoulli = ((k % 2 ? 1n : -1n) * unit * n * tangent[k]) / (two * (two - 1n))
    coefficients.push({
      gamma: bernoulli / (n * (n - 1n)), bernoulli, divisor: unit * factorial,
      odd: real(2 * k - 1), even: real(2 * k),
    })
  }
  return { order, coefficients }
}

const factors = []
// 最小の素因数。1 と素数では自分自身を返す。
function smallestFactor(k) {
  if (factors[k]) return factors[k]
  let factor = 2
  while (factor * factor <= k && k % factor) factor++
  return (factors[k] = factor * factor <= k ? factor : k)
}

function specialFunctions(m) {
  const { unit, real, one, functions: f, add, sub, product, divide, integer, abs, log, pi, check } = m
  const { order, coefficients } = fixedSpecialCoefficients(m)
  const logs = []
  const logInt = (k) => (logs[k] ??= log(integer(k)))
  let logTwoPi
  function gamma(z) {
    if (z[0] < 0n) {
      const angle = product(z, [pi(), 0n])
      return divide([pi(), 0n], product(f.complexSin(angle), gamma(sub(one, z))))
    }
    return f.complexExp(logGamma(z))
  }
  // 実部が 0 以上の点で使う。
  function logGamma(z) {
    let scale = one
    while (z[0] < integer(order)) {
      scale = product(scale, z)
      z = add(z, one)
    }
    const value = sub(product(sub(z, [unit / 2n, 0n]), f.complexLog(z)), z)
    value[0] += (logTwoPi ??= log(2n * pi())) / 2n
    let correction = m.zero
    const square = product(z, z)
    for (let i = order - 1; i >= 0; i--) {
      correction = add([coefficients[i].gamma, 0n], divide(correction, square))
    }
    // 大きな中間値で指数が飽和しないよう、対数のまま補正する。
    return sub(add(value, divide(correction, z)), f.complexLog(scale))
  }
  // 中心差分の実軸・虚軸の探査で片方の座標だけが変わる。
  // k^(-s) の絶対値と角度を別々に、固定小数点の座標が一致する間だけ再利用する。
  // (jk)^(-s) = j^(-s)·k^(-s) なので、指数関数と三角関数は素数の項だけで求め、残りは combine で掛け合わせる。
  function termCache(evaluate, combine) {
    const rows = []
    return (coordinate) => {
      let row = rows.find((item) => item.coordinate === coordinate)
      if (!row) {
        row = { coordinate, terms: [] }
        rows.unshift(row)
        if (rows.length > 3) rows.pop()
      }
      const term = (k) => {
        const factor = smallestFactor(k)
        return (row.terms[k] ??= factor === k ? evaluate(m.mul(coordinate, -logInt(k))) : combine(term(factor), term(k / factor)))
      }
      return term
    }
  }
  const magnitudes = termCache(m.exp, m.mul)
  const angles = termCache(m.sincos, product)
  // 虚部が大きいと、正弦は指数関数的に大きく、ガンマ関数は同じ割合で小さくなり、別々に求めると桁が残らない。
  // 2sin(πs/2) = ±i·exp(∓iπs/2)·(1-exp(±iπs)) と分け、大きさを対数のまま打ち消してから戻す。
  function mirroredZeta(s) {
    const side = s[1] > 0n ? 1n : -1n, w = sub(one, s), half = side * pi() / 2n
    const phase = [m.mul(half, s[1]), half - m.mul(half, s[0])]
    const size = product(w, [-(logTwoPi ??= log(2n * pi())), 0n])
    const factor = f.complexExp(add(add(size, logGamma(w)), phase))
    const wave = f.complexExp([-m.mul(2n * half, s[1]), m.mul(2n * half, s[0])])
    return product(product(factor, sub(one, wave)), zeta(w))
  }
  function zeta(s) {
    if (s[0] < 0n) {
      if (!s[1] && s[0] % (2n * unit) === 0n) return m.zero
      if (abs(s[1]) > 4n * unit) return mirroredZeta(s)
      const factor = f.complexExp(product(s, [logTwoPi ??= log(2n * pi()), 0n]))
      const sine = f.complexSin(product(s, [pi() / 2n, 0n]))
      return divide(product(product(factor, sine), product(gamma(sub(one, s)), zeta(sub(one, s)))), [pi(), 0n])
    }
    const count = Math.min(2048, order + Number(abs(s[1]) / unit))
    // 256 項付近で軸の再利用を一斉に捨てない。各軸 3 行の各成分は最大で約 2^19 ビット分まで。
    const cache = count <= 512 && count * Number(m.bits) <= 2 ** 19
    const magnitude = cache && magnitudes(s[0]), angle = cache && angles(s[1])
    const terms = []
    const term = (k) => {
      if (!cache) {
        const factor = smallestFactor(k)
        return (terms[k] ??= factor === k ? f.complexExp(product(s, [-logInt(k), 0n])) : product(term(factor), term(k / factor)))
      }
      const radius = magnitude(k)
      const [cos, sin] = angle(k)
      return [m.mul(radius, cos), m.mul(radius, sin)]
    }
    let sum = m.zero
    for (let k = 1; k < count; k++) sum = add(sum, term(k))
    let tail = add([unit / 2n, 0n], divide(real(count), sub(s, one)))
    // 分母が正の実整数なら、固定小数点の各成分をそのまま整数除算できる。
    const countInt = BigInt(count), squared = countInt * countInt
    let rising = [s[0] / countInt, s[1] / countInt]
    for (let k = 0; k < order; k++) {
      const { bernoulli, divisor, odd, even } = coefficients[k]
      tail = add(
        tail,
        rising.map((x) => (x * bernoulli) / divisor),
      )
      const next = product(product(rising, add(s, odd)), add(s, even))
      rising = check([next[0] / squared, next[1] / squared])
    }
    return add(sum, product(term(count), tail))
  }
  return { complexFactorial: (z) => gamma(add(z, one)), complexZeta: zeta }
}

const expensiveFixed = new Set([
  'complexExp', 'complexLog', 'complexLog10', 'complexSqrt', 'complexAtanSqrt', 'complexArg', 'complexRotate',
  'complexSin', 'complexCos', 'complexTan', 'complexSinh', 'complexCosh', 'complexTanh',
  'Math.sin', 'Math.cos', 'Math.exp', 'Math.sinh', 'Math.cosh',
])

// 中心差分は同じ 5 通り程度の c を順不同で使う。固定小数点が一致した結果だけを再利用する。
function memoParameter(evaluate) {
  const recent = []
  let last
  return (frame) => {
    const [x, y] = frame.c
    if (last?.x === x && last.y === y) return last.result
    for (const entry of recent) {
      if (entry.x === x && entry.y === y) {
        last = entry
        return entry.result
      }
    }
    const result = evaluate(frame)
    last = { x, y, result }
    recent.unshift(last)
    if (recent.length > 8) recent.pop()
    return result
  }
}

// 同じ式どうしの積。
const isSquare = (t) => t.type === 'binary' && t.op === '*' && JSON.stringify(t.left) === JSON.stringify(t.right)

// 一反復の中に二度以上現れる、長い掛け算を含む関数の呼び出し。
// 繰り返しの中では変数が変わり、履歴と分岐は現れた場所ごとに記録するので、どちらも除く。
function repeatedCalls(tree) {
  const seen = new Set(), repeated = new Set()
  const visit = (t) => {
    if (!t || typeof t !== 'object') return
    if (t.args && !/^(?:form|complex(?:Add|Subtract|Conj|Re|Im|ZAt|ZDelay)$)/.test(t.name)) {
      const key = JSON.stringify(t)
      if (seen.has(key)) {
        if (!/"form|complexZ(?:At|Delay)/.test(key)) repeated.add(key)
        return
      }
      seen.add(key)
    }
    for (const child of Object.values(t)) Array.isArray(child) ? child.forEach(visit) : visit(child)
  }
  visit(tree)
  return repeated
}

// folds を渡すと、折り目のどちら側の式を使ったかを記録し、同じ側の式で計算し直せる。
// quick は fixedMath と同じ。深いズームの参照と、それを確かめる計算だけが使う。
export function fixedFormula(formula, precision, folds = null, quick = false) {
  const m = fixedMath(precision, folds, quick)
  const { unit, zero, one, add, sub, product, divide, real, check, functions, abs } = m
  const parsed = getParsedIteration(formula)
  let forms
  const history = usesIterationHistory(formula)
  const pole = [m.integer(1e20), 0n]
  if (/complex(?:Factorial|Zeta)/.test(JSON.stringify(parsed))) Object.assign(functions, specialFunctions(m))
  const locals = [], shared = {}
  let comparisons = 0
  let budget, e, round = 0, repeated = null
  function spend(cost) {
    budget -= cost
    if (budget < 0) throw new RangeError('formula budget')
  }
  function index([x, y]) {
    if (y || x % unit || abs(x) > m.integer(FORMULA_INDEX_LIMIT)) throw new RangeError('index')
    return Number(x / unit)
  }
  function form(name, nodes) {
    const args = nodes.map(compile)
    if (name === 'poly')
      return (frame) => {
        spend(args.length - 3)
        const x = args[1](frame)
        let result = args.at(-1)(frame)
        for (let i = args.length - 2; i >= 2; i--) result = check(add(product(result, x), args[i](frame)))
        return result
      }
    const slots = nodes.slice(0, FORMULA_FORMS[name][0]).map((t) => Number(t.items[0].value))
    const [a, b, c, d] = args.slice(slots.length)
    const body = args.at(-1)
    const comparison = name === 'iflt' ? comparisons++ : -1
    return (frame) => {
      const first = a(frame)
      if (name === 'let') {
        locals[slots[0]] = first
        return body(frame)
      }
      const second = b(frame)
      if (name === 'iflt') {
        frame.recordTest?.(comparison, first[0] - second[0])
        const below = first[0] < second[0]
        if (frame.path !== undefined) frame.path += below ? 'L' : 'R'
        return below ? c(frame) : body(frame)
      }
      const iterate = name === 'iterate' || name === 'iterateuntil'
      const range = name === 'sum' || name === 'prod'
      const start = range ? index(first) : 0
      const count = range
        ? Math.max(0, index(second) - start + 1)
        : name === 'integral'
          ? index(c(frame))
          : index(name === 'series' ? second : first)
      if (frame.path !== undefined) frame.path += `(${start},${count})`
      if (count < 0 || count > FORMULA_LOOP_LIMIT) throw new RangeError('count')
      if (name === 'integral') {
        const points = index(d(frame))
        if (!count || ![4, 24].includes(points)) throw new RangeError('quadrature')
        spend(count * points)
        const step = divide(sub(second, first), real(count))
        let sum = zero
        for (let k = 0; k < count; k++)
          for (const [node, weight] of points === 4 ? FORMULA_QUADRATURE : FORMULA_QUADRATURE_24) {
            locals[slots[0]] = add(first, product(step, [m.integer(k) + m.literal(node), 0n]))
            sum = add(sum, product(body(frame), [m.literal(weight), 0n]))
          }
        return product(sum, step)
      }
      spend(count)
      let term = name === 'seriesslope' ? second : one
      let result = iterate ? second : name === 'sum' ? zero : name === 'seriesslope' ? c(frame) : one
      let slope = result
      const tolerance = name === 'iterateuntil' ? m.magnitude(c(frame)) : null
      for (let k = 0; k < count; k++) {
        locals[slots[0]] = real(k + start + (range || iterate ? 0 : 1))
        if (iterate) locals[slots[1]] = result
        const value = body(frame)
        if (iterate) {
          if (frame.path !== undefined) frame.path += 'i'
          const previous = result
          result = value
          if (tolerance !== null && m.magnitude(sub(result, previous)) <= m.mul(tolerance, unit + m.magnitude(result)))
            break
        } else if (name === 'series') {
          term = check(product(product(term, first), value))
          result = add(result, term)
        } else if (name === 'seriesslope') {
          const ratio = d(frame)
          slope = check(add(product(slope, ratio), product(term, value)))
          term = check(product(term, ratio))
          result = add(result, slope)
        } else result = name === 'sum' ? add(result, value) : check(product(result, value))
      }
      return result
    }
  }
  function compile(t) {
    const evaluate = compileNode(t)
    if (!t.args || !repeated?.has(JSON.stringify(t))) return evaluate
    // 同じ反復の中では、先に求めた値を使う。
    const key = JSON.stringify(t), slot = (shared[key] ??= { round: -1, value: null })
    return (f) => {
      if (slot.round !== round) {
        slot.value = evaluate(f)
        slot.round = round
      }
      return slot.value
    }
  }
  function compileNode(t) {
    if (t.type === 'number') {
      const n = m.literal(t.value)
      return () => n
    }
    if (t.type === 'ident') {
      if (t.name.startsWith('formlocal')) return () => locals[Number(t.name.slice(9))]
      if (t.name === 'Math.PI') return m.pi
      if (t.name === 'Math.E') return () => (e ??= m.exp(unit))
      return {
        z: (f) => f.z,
        c: (f) => f.c,
        zReal: (f) => f.z[0],
        zImag: (f) => f.z[1],
        cReal: (f) => f.c[0],
        cImag: (f) => f.c[1],
        iterIndex: (f) => m.integer(f.n),
      }[t.name]
    }
    if (t.type === 'tuple') {
      if (t.items[0].name === 'cReal' && t.items[1].name === 'cImag') return (f) => f.c
      const [x, y] = t.items.map(compile)
      return (f) => [x(f), y(f)]
    }
    if (t.type === 'unary') {
      const operand = compile(t.arg)
      return (f) => -operand(f)
    }
    if (t.type === 'binary') {
      if (m.reduced && t.op === '-' && isSquare(t.left) && isSquare(t.right)) {
        // 二乗の差は、和と差の積にすると掛け算が一回で済む。
        const a = compile(t.left.left), b = compile(t.right.left)
        return (f) => {
          const x = a(f), y = b(f)
          return m.squareDifference(x, y)
        }
      }
      const a = compile(t.left),
        b = compile(t.right)
      if (t.op === '+') return (f) => a(f) + b(f)
      if (t.op === '-') return (f) => a(f) - b(f)
      // 整数との積は、長い桁どうしの掛け算にしない。
      const [factor, other] = t.left.type === 'number' ? [m.literal(t.left.value), b] : t.right.type === 'number' ? [m.literal(t.right.value), a] : [1n, null]
      if (other && factor % unit === 0n) {
        const count = factor / unit
        return (f) => count * other(f)
      }
      return (f) => m.mul(a(f), b(f))
    }
    if (t.name.startsWith('form')) return form(t.name.slice(4), t.args)
    const [a, b] = t.args.map(compile)
    if (t.name === 'complexZAt' || t.name === 'complexZDelay') {
      const slot = spatialHistoryIndex(t.args[0]) ? comparisons++ : -1
      return (f) => {
        const x = a(f)[0]
        // 正の整数の手前で切り捨て先が変わる。丸める前に最寄りの整数との差を記録する。
        if (slot >= 0 && f.recordTest) f.recordTest(slot, x - ((x + unit / 2n) / unit) * unit)
        const k = Math.max(0, Number(x / unit))
        return f.history[t.name === 'complexZAt' ? k : f.n - k] ?? zero
      }
    }
    if (t.name === 'complexFactorial' || t.name === 'complexZeta') {
      // 同じ引数の再評価を避ける。特に c だけに依存する項は画素ごとに一度で済む。
      // 局所モデルでは中心と前後の差分用の引数が交互に現れる。
      const recent = []
      return (f) => {
        const argument = a(f)
        for (const entry of recent) {
          if (entry.x === argument[0] && entry.y === argument[1]) return entry.result
        }
        const result = check(functions[t.name](argument))
        recent.unshift({ x: argument[0], y: argument[1], result })
        if (recent.length > 8) recent.pop()
        return result
      }
    }
    if (t.name === 'complexPower') {
      if (t.args[1].type === 'number' && t.args[1].value === '2') {
        return (f) => check(m.square(a(f)))
      }
      const guard = !forms
      return (f) => {
        const exponent = b(f)
        const base = a(f)
        if (typeof exponent === 'bigint') return m.power(base, [exponent, 0n], guard)
        return m.power(base, exponent, false)
      }
    }
    // 実数の絶対値は、折り目として扱う。
    if (folds && t.name === 'complexAbs' && t.args[0].type === 'tuple' && t.args[0].items[1].type === 'number' && !Number(t.args[0].items[1].value))
      return (f) => functions.abs(a(f)[0])
    const operation = forms && t.name === 'complexDivide' ? functions.convergenceDivide : functions[t.name]
    if (!operation) throw new Error(`Unsupported fixed-point operation: ${t.name}`)
    const evaluate = (f) => {
      const result = operation(a(f), b?.(f))
      return Array.isArray(result) ? check(result) : result
    }
    return expensiveFixed.has(t.name) && t.args.every(node => isParameterOnlyAst(node)) ? memoParameter(evaluate) : evaluate
  }
  function build(code, binding = false) {
    forms = binding || /\bform/.test(code)
    return code && compile(parseExprFromString(code))
  }
  repeated = repeatedCalls(parseExprFromString(parsed.step))
  const step = build(parsed.step, parsed.binding !== undefined)
  repeated = null
  const seed = build(parsed.seed),
    residual = build(parsed.residual),
    tolerance = build(parsed.tolerance)
  function evaluate(frame) {
    budget = FORMULA_WORK_LIMIT
    round++
    if (history) frame.history[frame.n] = frame.z
    try {
      if (seed) {
        if (!frame.n) return seed(frame)
        const value = residual(frame)
        if (parsed.binding !== undefined) locals[parsed.binding] = value
        const [x, y] = tolerance(frame)
        if (value[0] ** 2n + value[1] ** 2n <= x * x + y * y) return null
      }
      return step(frame)
    } catch (error) {
      if (error instanceof RangeError) return pole
      throw error
    }
  }
  // 反復番号だけで決まる履歴の添字を、evaluate と同じ丸めで求める。
  function historyIndex(node) {
    const value = compile(node)
    return (n) => Math.max(0, Number(value({ z: zero, c: zero, n, history: [] })[0] / unit))
  }
  return { evaluate, math: m, convergence: !!seed, historyIndex }
}

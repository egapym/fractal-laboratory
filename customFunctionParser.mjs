/**
 * Based on bertbaron/mandelbrot by Bert Baron
 * This file is part of the Mandelbrot Formula Explorer project.
 * Licensed under GPL-3.0.
 */

import { complexFactorial } from './complexFactorial.mjs'

// ============================================================================
// 定数
// ============================================================================

const CACHE_CONFIG = {
  MAX_SIZE: 100,
}

const NUMBER_LITERAL_PATTERN = /^-?(?:\d+\.\d*|\d*\.\d+|\d+)(?:[eE][+-]?\d+)?$/

// 式の生成には標準の綴りを使う。delayZ などの別名は読み取り時だけ認める。
export const ITERATION_FUNCTION_GENERATION_CATALOG = {
  leaves: ['z', 'c', 'n', 'i', 'pi', 'e', 'number'].map((id) => ({ id })),
  unaryFunctions: [
    'abs',
    'Re',
    'Im',
    'arg',
    'abs2',
    'conj',
    'exp',
    'sin',
    'tan',
    'cos',
    'sinh',
    'cosh',
    'tanh',
    'sqrt',
    'atanSqrt',
    'zAt',
    'zDelay',
    'zeta',
    'fract',
    'fold',
    'log',
    'ln',
  ].map((id) => ({ id })),
  binaryFunctions: ['mod', 'rotate', 'boxFold'].map((id) => ({ id })),
  operators: ['+', '-', '*', '/', '^'],
}

const SAFE_EPS = 1e-12
const MAX_FORMULA_LENGTH = 2048
const MAX_FORMULA_DEPTH = 64
const MAX_GPU_HISTORY_DELAY = 1024

const complexAdd = (a, b) => [a[0] + b[0], a[1] + b[1]]
const complexSubtract = (a, b) => [a[0] - b[0], a[1] - b[1]]
const complexMultiply = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
const complexDivide = (a, b) => {
  const denom = Math.max(b[0] * b[0] + b[1] * b[1], SAFE_EPS)
  return [(a[0] * b[0] + a[1] * b[1]) / denom, (a[1] * b[0] - a[0] * b[1]) / denom]
}

const convergenceDivide = (a, b) => {
  // 分母を丸めず、正規化して積の桁あふれを防ぐ。極では軌道を終了する。
  const scale = Math.max(Math.abs(b[0]), Math.abs(b[1]))
  if (!(scale > 0) || !Number.isFinite(scale)) return [NaN, NaN]
  const bx = b[0] / scale
  const by = b[1] / scale
  const denominator = bx * bx + by * by
  const ax = a[0] / scale / denominator
  const ay = a[1] / scale / denominator
  return [ax * bx + ay * by, ay * bx - ax * by]
}

const complexPower = (a, n) => {
  if (typeof n === 'number' && Number.isInteger(n)) {
    if (n === 2) return complexMultiply(a, a)
    if (n === 0) return [1, 0]
    if (n === 1) return a
    if (n === 3) {
      const a2 = complexMultiply(a, a)
      return complexMultiply(a, a2)
    }
    if (n === 4) {
      const a2 = complexMultiply(a, a)
      return complexMultiply(a2, a2)
    }
    if (n > 0) {
      let result = [1, 0]
      let base = a
      let exp = n
      while (exp > 0) {
        if (exp % 2 === 1) result = complexMultiply(result, base)
        exp = Math.floor(exp / 2)
        if (exp > 0) base = complexMultiply(base, base)
      }
      return result
    }
    if (n < 0) {
      const pos = complexPower(a, -n)
      const denomRaw = pos[0] * pos[0] + pos[1] * pos[1]
      const denom = Math.max(denomRaw, SAFE_EPS)
      return [pos[0] / denom, -pos[1] / denom]
    }
  }
  // 分数乗で log(0) が起きないよう、底 0 の場合を個別に扱う
  if (a[0] === 0 && a[1] === 0) {
    if (typeof n === 'number') {
      if (n > 0) return [0, 0]
      if (n === 0) return [1, 0]
      // 0 の負べきは発散扱いにする
      return [1e20, 0]
    }
    if (Array.isArray(n) && n[1] === 0) {
      if (n[0] > 0) return [0, 0]
      if (n[0] === 0) return [1, 0]
      return [1e20, 0]
    }
    // 一般的な複素指数のフォールバック
    return [0, 0]
  }
  const complexLog = (x) => {
    // Math.hypot でオーバーフローを防ぎ、r≈1 では log1p を使う
    const r = Math.hypot(x[0], x[1])
    const theta = r === 0 ? 0 : Math.atan2(x[1], x[0])
    return [r === 0 ? -Infinity : Math.abs(r - 1) < 0.5 ? Math.log1p(r - 1) : Math.log(r), theta]
  }
  let b = typeof n === 'number' ? [n, 0] : n
  if (b[1] === 0 && Number.isFinite(b[0]) && Number.isInteger(b[0])) {
    const intN = b[0]
    if (intN === 0) return [1, 0]
    if (intN === 1) return a
    if (intN === 2) return complexMultiply(a, a)
    if (Math.abs(intN) > 64) return complexPower(a, intN)
    if (intN < 0) {
      let result = [1, 0]
      for (let i = 0; i < Math.abs(intN); i++) result = complexMultiply(result, a)
      const denom = result[0] * result[0] + result[1] * result[1]
      return [result[0] / denom, -result[1] / denom]
    }
    let result = [1, 0]
    for (let i = 0; i < intN; i++) result = complexMultiply(result, a)
    return result
  }
  const loga = complexLog(a)
  const mul = complexMultiply(b, loga)
  return complexExp(mul)
}

const complexPowerOptimized = (a, n) => {
  if (typeof n === 'number' && Number.isInteger(n) && n >= 0 && n <= 4) {
    if (n === 0) return [1, 0]
    if (n === 1) return a
    if (n === 2) return complexMultiply(a, a)
    if (n === 3) {
      const a2 = complexMultiply(a, a)
      return complexMultiply(a, a2)
    }
    if (n === 4) {
      const a2 = complexMultiply(a, a)
      return complexMultiply(a2, a2)
    }
  }
  // 分数乗 / 複素指数の場合、底が 0 のときは特別扱い
  if (a[0] === 0 && a[1] === 0) {
    if (typeof n === 'number') {
      if (n > 0) return [0, 0]
      if (n === 0) return [1, 0]
      return [1e20, 0]
    }
    if (Array.isArray(n) && n[1] === 0) {
      if (n[0] > 0) return [0, 0]
      if (n[0] === 0) return [1, 0]
      return [1e20, 0]
    }
    return [0, 0]
  }
  // 複雑なケースのフォールバック
  const complexLog = (x) => {
    const r = Math.hypot(x[0], x[1])
    const theta = r === 0 ? 0 : Math.atan2(x[1], x[0])
    // r≈1 のとき log1p(r-1) で情報落ちを抑える
    return [r === 0 ? -Infinity : Math.abs(r - 1) < 0.5 ? Math.log1p(r - 1) : Math.log(r), theta]
  }
  const complexExp = (x) => {
    const expReal = Math.exp(x[0])
    return [expReal * Math.cos(x[1]), expReal * Math.sin(x[1])]
  }
  const loga = complexLog(a)
  const mul = complexMultiply(typeof n === 'number' ? [n, 0] : n, loga)
  return complexExp(mul)
}

// Math.hypot を使って大きい値でも安全に絶対値を求める
const complexAbs = (a) => Math.hypot(a[0], a[1])
const complexSqrt = (a) => {
  const r = Math.sqrt(complexAbs(a))
  const theta = r === 0 ? 0 : Math.atan2(a[1], a[0]) / 2
  return [r * Math.cos(theta), r * Math.sin(theta)]
}
const complexAtanSqrt = (a) => {
  const r = Math.sqrt(complexAbs(a))
  const theta = a[0] === 0 && a[1] === 0 ? 0 : Math.atan(a[1] / a[0]) / 2
  return [r * Math.cos(theta), r * Math.sin(theta)]
}
const complexLog = (a) => {
  const r = complexAbs(a)
  const theta = r === 0 ? 0 : Math.atan2(a[1], a[0])
  // r≈1 のときは log1p(r-1) で精度低下を抑える
  return [r === 0 ? -Infinity : Math.abs(r - 1) < 0.5 ? Math.log1p(r - 1) : Math.log(r), theta]
}
const complexLog10 = (a) => {
  const logNat = complexLog(a)
  const log10 = Math.log(10)
  return [logNat[0] / log10, logNat[1] / log10]
}
const complexConj = (a) => [a[0], -a[1]]
const complexRe = (a) => a[0]
const complexIm = (a) => a[1]
const complexExp = (a) => {
  const expReal = Math.exp(a[0])
  return [expReal * Math.cos(a[1]), expReal * Math.sin(a[1])]
}
const complexSin = (a) => [Math.sin(a[0]) * Math.cosh(a[1]), Math.cos(a[0]) * Math.sinh(a[1])]
const complexCos = (a) => [Math.cos(a[0]) * Math.cosh(a[1]), -Math.sin(a[0]) * Math.sinh(a[1])]
const complexTan = (a) => complexDivide(complexSin(a), complexCos(a))
const complexSinh = (a) => [Math.sinh(a[0]) * Math.cos(a[1]), Math.cosh(a[0]) * Math.sin(a[1])]
const complexCosh = (a) => [Math.cosh(a[0]) * Math.cos(a[1]), Math.sinh(a[0]) * Math.sin(a[1])]
const complexTanh = (a) => complexDivide(complexSinh(a), complexCosh(a))
const complexScalar = (a) => (Array.isArray(a) || a instanceof Float64Array ? a[0] : a)
const complexArg = (a) => Math.atan2(a[1] ?? 0, a[0] ?? a)
const complexAbs2 = (a) => {
  const x = Array.isArray(a) || a instanceof Float64Array ? a[0] : a
  const y = Array.isArray(a) || a instanceof Float64Array ? a[1] : 0
  return x * x + y * y
}
const complexFract = (a) => [a[0] - Math.floor(a[0]), a[1] - Math.floor(a[1])]
const safeMod = (x, y) => (y === 0 ? 0 : x - y * Math.floor(x / y))
const complexMod = (a, b) => {
  const bx = Array.isArray(b) || b instanceof Float64Array ? b[0] : b
  const by = Array.isArray(b) || b instanceof Float64Array ? b[1] : bx
  return [safeMod(a[0], bx), safeMod(a[1], by)]
}
const complexRotate = (a, angle) => {
  const theta = complexScalar(angle)
  const imaginaryAngle = Array.isArray(angle) || angle instanceof Float64Array ? angle[1] : 0
  const scale = imaginaryAngle === 0 ? 1 : Math.exp(-imaginaryAngle)
  return rotateWithCoefficients(a, Math.cos(theta), Math.sin(theta), scale)
}
const rotateWithCoefficients = (a, cos, sin, scale) => [
  (a[0] * cos - a[1] * sin) * scale,
  (a[0] * sin + a[1] * cos) * scale,
]
const complexFold = (a) => [Math.abs(a[0]), Math.abs(a[1])]
const complexBoxFold = (a, radius) => {
  const r = Math.abs(complexScalar(radius))
  const foldValue = (v) => (v > r ? 2 * r - v : v < -r ? -2 * r - v : v)
  return [foldValue(a[0]), foldValue(a[1])]
}

const complexZeta = (s) => {
  // ベルヌーイ数による補正を使い、オイラー・マクローリン公式で解析接続する。
  if (Math.hypot(s[0] - 1, s[1]) < 1e-12) return [1e20, 0]
  const terms = 12
  const coefficients = [1 / 12, -1 / 720, 1 / 30240, -1 / 1209600, 1 / 47900160, -691 / 1307674368000]
  const powPositiveBase = (base, exponent) => {
    const logBase = Math.log(base)
    const magnitude = Math.exp(exponent[0] * logBase)
    const angle = exponent[1] * logBase
    return [magnitude * Math.cos(angle), magnitude * Math.sin(angle)]
  }

  let result = [0, 0]
  for (let k = 1; k < terms; k++) {
    const term = powPositiveBase(k, [-s[0], -s[1]])
    result[0] += term[0]
    result[1] += term[1]
  }

  const tail = complexDivide(powPositiveBase(terms, [1 - s[0], -s[1]]), [s[0] - 1, s[1]])
  const halfTerm = powPositiveBase(terms, [-s[0], -s[1]])
  result[0] += tail[0] + 0.5 * halfTerm[0]
  result[1] += tail[1] + 0.5 * halfTerm[1]

  let rising = [s[0], s[1]]
  for (let r = 1; r <= coefficients.length; r++) {
    if (r > 1) {
      rising = complexMultiply(rising, [s[0] + 2 * r - 3, s[1]])
      rising = complexMultiply(rising, [s[0] + 2 * r - 2, s[1]])
    }
    const power = powPositiveBase(terms, [-s[0] - 2 * r + 1, -s[1]])
    const correction = complexMultiply(rising, power)
    result[0] += coefficients[r - 1] * correction[0]
    result[1] += coefficients[r - 1] * correction[1]
  }
  return result
}

const formulaNames = new Set([
  ...Object.values(ITERATION_FUNCTION_GENERATION_CATALOG)
    .flat()
    .map((entry) => (entry.id ?? '').toLowerCase()),
  'delayz',
  'floor',
  'min',
  'max',
  'clamp',
  'factorial',
  'converge',
])

function normalizeFormulaInput(input) {
  if (typeof input !== 'string' || input.length > MAX_FORMULA_LENGTH || !input.trim()) {
    throw new Error('Invalid iteration function length')
  }
  const expr = input.trim()
  let depth = 0
  for (const [token] of expr.matchAll(/\s+|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[a-z][a-z0-9]*|[^\s]/gi)) {
    if (token === '(' && ++depth > MAX_FORMULA_DEPTH) throw new Error('Iteration function is nested too deeply')
    if (token === ')' && --depth < 0) throw new Error('Unbalanced parentheses')
    if (/^[a-z]/i.test(token)) {
      if (!formulaNames.has(token.toLowerCase())) throw new Error(`Unsupported function or variable: ${token}`)
    } else if (!/^(?:[\s()+*/^,!|\-]+|\d|\.\d)/.test(token)) {
      throw new Error('Unsupported character in iteration function')
    }
  }
  if (depth !== 0) throw new Error('Unbalanced parentheses')
  return expr.toLowerCase().replace(/\b([a-z][a-z0-9]*)\s+(?=\()/g, '$1')
}

const formulaOperations = new Map(
  Object.entries({
    complexAbs,
    complexAbs2,
    complexAdd,
    complexArg,
    complexAtanSqrt,
    complexBoxFold,
    complexConj,
    complexCos,
    complexCosh,
    complexDivide,
    convergenceDivide,
    complexExp,
    complexFactorial,
    complexFold,
    complexFract,
    complexIm,
    complexLog,
    complexLog10,
    complexMod,
    complexMultiply,
    complexPower,
    complexRe,
    complexRotate,
    complexSin,
    complexSinh,
    complexSqrt,
    complexSubtract,
    complexTan,
    complexTanh,
    complexZeta,
  }),
)

const formulaValues = new Map([
  ['z', (frame) => frame.z],
  ['c', (frame) => frame.c],
  ['cReal', (frame) => frame.c[0]],
  ['cImag', (frame) => frame.c[1]],
  ['iterIndex', (frame) => frame.index],
])

// CPU と WGSL で共有する変換済みの式を、数値・ペア・許可関数だけの文法で検証する。
function parseFormulaEvaluation(code, optimized = false) {
  if (code.length > 16 * MAX_FORMULA_LENGTH) throw new Error('Iteration function is too complex')
  const tokens = code.matchAll(/\s+|Math\.(?:PI|E)\b|-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[a-z][a-z0-9]*|[^\s]/gi)
  const constantPairs = new WeakSet()
  function constant(value) {
    if (Array.isArray(value)) constantPairs.add(value)
    return Object.assign(() => value, { constant: value })
  }
  let token
  function advance() {
    do {
      token = tokens.next().value?.[0]
    } while (token && /^\s/.test(token))
  }
  function expect(expected) {
    if (token !== expected) throw new Error(`Expected ${expected} in iteration function`)
    advance()
  }
  function read(depth = 0) {
    if (!token || depth > 2 * MAX_FORMULA_DEPTH) throw new Error('Invalid or overly complex iteration function')
    const name = token
    advance()
    if (NUMBER_LITERAL_PATTERN.test(name)) {
      const value = Number(name)
      if (!Number.isFinite(value)) throw new Error('Iteration function number must be finite')
      return constant(value)
    }
    if (name === 'Math.PI') return constant(Math.PI)
    if (name === 'Math.E') return constant(Math.E)
    if (name === '[') {
      const real = read(depth + 1)
      expect(',')
      const imaginary = read(depth + 1)
      expect(']')
      if (real.constant !== undefined && imaginary.constant !== undefined) return constant([real.constant, imaginary.constant])
      const pair = (frame) => [real(frame), imaginary(frame)]
      if (imaginary.constant === 0) pair.real = real
      return pair
    }
    const variable = formulaValues.get(name)
    if (variable) return variable
    if (name === 'complexZAt' || name === 'complexZDelay') {
      expect('(')
      const argument = read(depth + 1)
      expect(')')
      return (frame) => {
        const step = Math.max(0, Math.trunc(complexScalar(argument(frame))))
        return frame.history?.[name === 'complexZAt' ? step : frame.index - step] || [0, 0]
      }
    }
    const operation = name === 'complexPower' && optimized ? complexPowerOptimized : formulaOperations.get(name)
    if (!operation) throw new Error(`Unsupported term in iteration function: ${name}`)
    expect('(')
    const left = read(depth + 1)
    if (operation.length === 1) {
      expect(')')
      if (left.constant !== undefined) return constant(operation(left.constant))
      return (frame) => operation(left(frame))
    }
    expect(',')
    const right = read(depth + 1)
    expect(')')
    if (left.constant !== undefined && right.constant !== undefined) return constant(operation(left.constant, right.constant))
    if (name === 'complexMultiply' && left === right) {
      return (frame) => {
        const value = left(frame)
        return complexMultiply(value, value)
      }
    }
    if (name === 'complexRotate' && right.constant !== undefined) {
      const angle = right.constant
      const theta = complexScalar(angle)
      const cos = Math.cos(theta)
      const sin = Math.sin(theta)
      const scale = Math.exp(-(Array.isArray(angle) ? angle[1] : 0))
      return (frame) => rotateWithCoefficients(left(frame), cos, sin, scale)
    }
    if (name === 'complexRotate' && right.real) {
      const angle = right.real
      return (frame) => {
        const value = left(frame)
        const theta = angle(frame)
        return rotateWithCoefficients(value, Math.cos(theta), Math.sin(theta), 1)
      }
    }
    return (frame) => operation(left(frame), right(frame))
  }
  advance()
  const evaluate = read()
  if (token !== undefined) throw new Error('Unexpected input after iteration function')
  return { evaluate, constantPairs }
}

function compileFormulaEvaluation(code, optimized, usesHistory, convergence = null) {
  const { evaluate, constantPairs } = parseFormulaEvaluation(code, optimized)
  const seed = convergence && parseFormulaEvaluation(convergence.seed, optimized).evaluate
  const residual = convergence && parseFormulaEvaluation(convergence.residual, optimized).evaluate
  const tolerance = convergence && parseFormulaEvaluation(convergence.tolerance, optimized).evaluate
  const constantLimit = Array.isArray(tolerance?.constant) ? Math.hypot(...tolerance.constant) : undefined
  const evaluateStep = convergence
    ? (frame) => {
        if (frame.index === 0) {
          const value = seed(frame)
          return [value[0], value[1]]
        }
        const error = Math.hypot(...residual(frame))
        const limit = constantLimit ?? Math.hypot(...tolerance(frame))
        // 第3要素で、軌道を進めず現在の z で収束したことを伝える。
        return Number.isFinite(limit) && error <= limit ? [...frame.z, true] : evaluate(frame)
      }
    : evaluate
  const frame = { z: [0, 0], c: [0, 0], index: 0, history: null }
  const compiled = (zReal, zImag, cReal, cImag, n, history) => {
    frame.c[0] = cReal
    frame.c[1] = cImag
    frame.index = Number.isFinite(n) ? n : 0
    if (usesHistory) {
      frame.history = history?.z ?? []
      frame.z = [zReal, zImag]
      frame.history[frame.index] = frame.z
    } else {
      frame.z[0] = zReal
      frame.z[1] = zImag
    }
    const result = evaluateStep(frame)
    frame.history = null
    // 呼び出し先が保持する結果を次の反復で上書きしない。
    if ((!usesHistory && result === frame.z) || result === frame.c || constantPairs.has(result)) {
      return [result[0], result[1]]
    }
    return result
  }
  const result = compiled(0, 0, 0, 0)
  if (!Array.isArray(result) || result.length !== 2 || result.some((value) => typeof value !== 'number')) {
    throw new Error('Iteration function must return two numbers')
  }
  return compiled
}

// 再コンパイルを避けるためのキャッシュ
export const functionCache = new Map()

/**
 * 軌道履歴を必要とする式か判定する。履歴はピクセルごとに保持する必要があるため、
 * GPU の直接描画では添字が固定のときに履歴を事前確保する。
 */
export function usesIterationHistory(functionStr) {
  return /\b(?:zAt|zDelay|delayZ)\s*\(/i.test(functionStr || '')
}

/** GPU で確保する軌道履歴を抽出する。GPU は静的な非負整数の添字だけを扱う。 */
export function getIterationHistoryRequirements(functionStr) {
  const requirements = { zAt: [], zDelay: [], supportedOnGpu: true }
  const callPattern = /\b(zAt|zDelay|delayZ)\s*\(([^)]*)\)/gi
  let match
  while ((match = callPattern.exec(functionStr || ''))) {
    const indexText = match[2].trim()
    if (!NUMBER_LITERAL_PATTERN.test(indexText)) {
      requirements.supportedOnGpu = false
      continue
    }
    const index = Number(indexText)
    const isDelay = match[1].toLowerCase() !== 'zat'
    if (!Number.isInteger(index) || index < 0 || index > (isDelay ? MAX_GPU_HISTORY_DELAY : 0x7fffffff)) {
      requirements.supportedOnGpu = false
      continue
    }
    const target = isDelay ? requirements.zDelay : requirements.zAt
    if (!target.includes(index)) target.push(index)
  }
  requirements.zAt.sort((a, b) => a - b)
  requirements.zDelay.sort((a, b) => a - b)
  return requirements
}

function splitTopLevelArgs(s) {
  const args = []
  let depth = 0
  let start = 0
  for (let i = 0; i < s.length; i++) {
    const ch = s[i]
    if (ch === '(' || ch === '[') depth++
    else if (ch === ')' || ch === ']') depth--
    else if (ch === ',' && depth === 0) {
      args.push(s.substring(start, i).trim())
      start = i + 1
    }
  }
  args.push(s.substring(start).trim())
  return args
}

function buildScalarFunctionCall(functionName, converted) {
  return `[${functionName}(${converted}), 0]`
}

// 高速判定用のパターン対応表
const patternMap = new Map([
  ['z^2+c', 'mandelbrot'],
  ['z*z+c', 'mandelbrot'],
  ['(|re(z)|+i*|im(z)|)^2+c', 'burning_ship'],
  ['fold(z)^2+c', 'burning_ship'],
  ['fold(z)*fold(z)+c', 'burning_ship'],
  ['(|re(z)|-i*|im(z)|)^2+c', 'burning_ship_conjugate'],
  ['conj(fold(z))^2+c', 'burning_ship_conjugate'],
  ['sin(z)+c', 'sin'],
  ['cos(z)+c', 'cos'],
  ['exp(z)+c', 'exp'],
  ['conj(z)+c', 'conj'],
])

/**
 * 数式を許可された演算のクロージャへ変換する。
 */
export function compileIterationFunction(functionStr) {
  if (functionCache.has(functionStr)) return functionCache.get(functionStr)

  const expr = normalizeFormulaInput(functionStr)
  const convergence = parseConvergence(expr)
  const normalized = expr.toLowerCase().replace(/\s+/g, '')
  const optimized = matchAndCompilePattern(normalized)
  const compiled =
    optimized ??
    compileFormulaEvaluation(
      convergence?.step ?? parseExpression(expr),
      analyzeComplexity(expr) <= 10,
      usesIterationHistory(expr),
      convergence,
    )
  compiled.isQuadratic = isQuadraticIteration(normalized)
  compiled.autonomous = isAutonomousIteration(expr)
  compiled.orbitVariant = getQuadraticOrbitVariant(normalized) ?? (normalized === 'sin(z)+c' ? 'sin' : null)
  if (functionCache.size >= CACHE_CONFIG.MAX_SIZE) {
    functionCache.delete(functionCache.keys().next().value)
  }
  functionCache.set(functionStr, compiled)
  return compiled
}

export function isQuadraticIteration(expr) {
  return typeof expr === 'string' && patternMap.get(expr.toLowerCase().replace(/\s+/g, '')) === 'mandelbrot'
}

export function getQuadraticOrbitVariant(expr) {
  const normalized = (expr ?? '').toLowerCase().replace(/\s+/g, '')
  const pattern = patternMap.get(normalized)
  if (pattern === 'mandelbrot' || pattern === 'burning_ship' || pattern === 'burning_ship_conjugate') return pattern
  if (normalized === 'conj(z)^2+c') return 'tricorn'
  return null
}

// 同じ z と c だけで次の値が決まる式に限り、軌道の完全一致から未脱出を確定できる。
export function isAutonomousIteration(expr) {
  return !/\bn\b/i.test(expr) && !usesIterationHistory(expr) && !isConvergenceIteration(expr)
}

export function isConvergenceIteration(expr) {
  return getConvergenceExpression(expr) !== null
}

function getConvergenceExpression(expr) {
  if (!/^\s*(?:\(\s*)*converge\s*\(/i.test(expr ?? '')) return null
  const unwrapped = stripOuterParentheses(expr)
  return /^converge\s*\(/i.test(unwrapped) ? unwrapped : null
}

// 収束は軌道全体の設定なので、式の最外部でのみ指定できる。
function parseConvergence(expr) {
  expr = getConvergenceExpression(expr)
  if (expr === null) return null
  if (!expr.endsWith(')')) throw new Error('converge must wrap the entire iteration function')
  const args = splitTopLevelArgs(expr.slice(expr.indexOf('(') + 1, -1))
  if (args.length !== 4 || args.some((arg) => !arg)) {
    throw new Error('Expected converge(seed, step, residual, tolerance)')
  }
  const [seed, step, residual, tolerance] = args.map((arg, index) => {
    // 収束式の z^2・z^3 は積に展開し、係数を含めて積を左から評価する。
    const code = parseExpression(arg)
      .replace(/\bcomplexMultiply\((\[[-+.\deE]+, 0\]), complexPower\(z, 2\)\)/g, (_, coefficient) =>
        `complexMultiply(complexMultiply(${coefficient}, z), z)`,
      )
      .replace(/\bcomplexPower\(z, ([23])\)/g, (_, exponent) => {
        const square = 'complexMultiply(z, z)'
        return exponent === '2' ? square : `complexMultiply(${square}, z)`
      })
      // 整数の分数を実数リテラルにそろえ、WebGPU で小数表記と同じ演算を生成する。
      .replace(/\bcomplexDivide\(\[(-?[1-9]\d*), 0\], \[([1-9]\d*), 0\]\)/g, (expression, numerator, denominator) => {
        const a = Number(numerator)
        const b = Number(denominator)
        if (!Number.isSafeInteger(a) || !Number.isSafeInteger(b)) return expression
        const [value] = complexDivide([a, 0], [b, 0])
        return `[${value}, 0]`
      })
    // 更新式の除算では、小さい導関数でもニュートン写像を変形しない。
    const result = index === 1 ? code.replace(/\bcomplexDivide\(/g, 'convergenceDivide(') : code
    parseFormulaEvaluation(result)
    return result
  })
  return { seed, step, residual, tolerance }
}

export function getParsedIteration(functionStr) {
  return isConvergenceIteration(functionStr)
    ? parseConvergence(normalizeFormulaInput(functionStr))
    : { step: getParsedExpression(functionStr) }
}

/**
 * 内部パーサーが生成した右辺式文字列を返す。
 * これは WGSL コンパイラが GPU 用コードを作るときに使う。
 *
 * @param {string} functionStr
 * @returns {string} 次段の変換で使える式文字列
 */
export function getParsedExpression(functionStr) {
  // compileIterationFunction と同様に入力を正規化する
  const expr = normalizeFormulaInput(functionStr)
  const normalized = expr.toLowerCase().replace(/\s+/g, '')
  // まずは既知パターンに当てる
  if (patternMap.has(normalized)) {
    // よくある式は簡単な生成ロジックで返す
    switch (patternMap.get(normalized)) {
      case 'mandelbrot':
        return '[zReal*zReal - zImag*zImag + cReal, 2*zReal*zImag + cImag]'
      case 'burning_ship':
        return '[abs(zReal)*abs(zReal) - abs(zImag)*abs(zImag) + cReal, 2*abs(zReal)*abs(zImag) + cImag]'
      case 'burning_ship_conjugate':
        return '[abs(zReal)*abs(zReal) - abs(zImag)*abs(zImag) + cReal, cImag - 2*abs(zReal)*abs(zImag)]'
      case 'sin':
        return '[Math.sin(zReal) * Math.cosh(zImag) + cReal, Math.cos(zReal) * Math.sinh(zImag) + cImag]'
      case 'cos':
        return '[Math.cos(zReal) * Math.cosh(zImag) + cReal, -Math.sin(zReal) * Math.sinh(zImag) + cImag]'
      case 'exp':
        return '[Math.exp(zReal) * Math.cos(zImag) + cReal, Math.exp(zReal) * Math.sin(zImag) + cImag]'
      case 'conj':
        return '[zReal + cReal, -zImag + cImag]'
      default:
        break
    }
  }

  const code = parseExpression(expr)
  parseFormulaEvaluation(code)
  return code
}

/**
 * 式の複雑度を解析する
 * @param {string} expr - 解析対象の式
 * @returns {number} - 複雑度スコア
 */
function analyzeComplexity(expr) {
  let complexity = 0

  // 関数呼び出しを数える。
  const funcMatches = expr.match(
    /\b(sin|cos|tan|sinh|cosh|tanh|exp|log|ln|sqrt|atanSqrt|zeta|conj|Re|Im|abs|arg|abs2|fract|mod|rotate|fold|boxFold)\s*\(/g,
  )
  if (funcMatches) complexity += funcMatches.length * 2

  // 演算子をカウント
  const opMatches = expr.match(/[+\-*/]/g)
  if (opMatches) complexity += opMatches.length

  // べき乗演算子をカウント
  const powerMatches = expr.match(/\^/g)
  if (powerMatches) complexity += powerMatches.length * 3

  return complexity
}

// 演算子の解析前に後置階乗を変換し、べき乗や単項マイナスより先に一つのオペランドに結び付ける。指数表記の数値は分割しない。
function rewritePostfixFactorials(expr) {
  const parts = []
  const groups = []
  let operand = -1
  let identifier = false
  for (const [token] of expr.matchAll(/(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[a-z_]\w*|\s+|./gi)) {
    if (/^\s/.test(token)) {
      parts.push(token)
      continue
    }
    const group = groups.at(-1)
    if (token === '!') {
      if (operand < 0) throw new Error('Factorial (!) requires a preceding operand. Use (x!)! to repeat it.')
      const argument = parts.splice(operand).join('').trimEnd()
      parts.push(`factorial(${argument})`)
      operand = -1
      identifier = false
      continue
    }
    if (token === ')' || (token === '|' && group?.closer === '|')) {
      operand = group?.closer === token ? groups.pop().start : -1
    } else if (token === '(' || token === '|') {
      groups.push({ closer: token === '(' ? ')' : '|', start: token === '(' && identifier ? operand : parts.length })
      operand = -1
    } else {
      operand = /^[\w.]/.test(token) ? parts.length : -1
    }
    identifier = /^[a-z_]/i.test(token)
    parts.push(token)
  }
  return parts.join('')
}

// 絶対値の縦棒を、入れ子も扱える関数呼び出しにそろえる。
function rewriteMagnitudeBars(expr) {
  const groups = []
  let expectsOperand = true
  const rewritten = expr.replace(/(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?|[a-z][a-z0-9]*|[^\s]/g, (token) => {
    if (token === '|') {
      if (expectsOperand) {
        groups.push('|')
        return 'abs('
      }
      if (groups.pop() !== '|') throw new Error('Unexpected absolute value delimiter')
      return ')'
    }
    if (token === '(') groups.push('(')
    if (token === ')' && groups.pop() !== '(') throw new Error('Unbalanced absolute value delimiters')
    expectsOperand = /^[,(+*/^-]$/.test(token)
    return token
  })
  if (groups.length) throw new Error('Unbalanced absolute value delimiters')
  return rewritten
}

/**
 * 式をパースして JavaScript コードに変換する
 */
function parseExpression(expr) {
  const removedFunctionMatch = expr.match(/\b(?:floor|min|max|clamp|factorial)\s*\(/i)
  if (removedFunctionMatch) {
    const functionName = removedFunctionMatch[0].replace(/\s*\($/, '')
    throw new Error(`Unsupported function: ${functionName}`)
  }

  // 数学関数と演算子を置換する
  // 虚数リテラルを一つの項にする。指数表記の符号も係数の一部として扱う。
  let code = expr.includes('|') ? rewriteMagnitudeBars(expr) : expr
  code = code.replace(/(?<![\w.])((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*i\b/g, '([0, $1])')
  code = code.includes('!') ? rewritePostfixFactorials(code) : code
  // 先に pi, e を処理して分割時の誤判定を避ける
  code = code.replace(/\bpi\b/g, '[Math.PI, 0]')
  code = code.replace(/\be\b/g, '[Math.E, 0]')

  // 単独の i は複素数 [0,1] として扱う
  // これを早めに処理することで exp(i) などが complexExp([0,1]) になる
  code = code.replace(/\bi\b/g, '[0, 1]')
  code = code.replace(/\bn\b/g, '[iterIndex, 0]')

  // power 処理は convertGenericExpression 側で行う
  code = code.replace(/\bc\b/g, '[cReal, cImag]')

  // 新しい関数: sqrt, log, ln を扱う
  // ネストした括弧や引数を正しく処理するためにスキャナベースの置換器を使う
  // これにより正規表現だけでは対応できないケースを避ける

  // 複素関数を扱う（ネストした括弧をサポート）
  const replaceNamedFunction = (str, name, replacer, arity = 1) => {
    let i = 0
    const lname = name.toLowerCase()
    while (i < str.length) {
      const searchIn = str.toLowerCase()
      const idx = searchIn.indexOf(lname + '(', i)
      if (idx === -1) break
      // 文字列の一部ではなく完全な識別子か確認する（例: 'complexSin' を誤検出しない）
      const prevChar = idx - 1 >= 0 ? str[idx - 1] : null
      if (prevChar && /[A-Za-z0-9_.]/.test(prevChar)) {
        i = idx + 1
        continue
      }
      // 対応する閉じ括弧を探す
      let depth = 0
      const start = idx + name.length + 1
      let end = -1
      for (let k = start; k < str.length; k++) {
        if (str[k] === '(') depth++
        else if (str[k] === ')') {
          if (depth === 0) {
            end = k
            break
          } else {
            depth--
          }
        }
      }
      if (end === -1) {
        // 対応する括弧がない場合はスキップ
        i = idx + 1
        continue
      }
      const inner = str.substring(start, end).trim()
      const args = splitTopLevelArgs(inner)
      if (args.length !== arity || args.some((arg) => !arg)) {
        throw new Error(`Expected ${arity} argument(s) for ${name}`)
      }
      const replacement = replacer(...args.map(convertGenericExpression))
      str = str.substring(0, idx) + replacement + str.substring(end + 1)
      i = idx + replacement.length
    }
    return str
  }

  // ネーム付き関数の置換を安定するまで繰り返して、
  // ネストした関数呼び出しも完全に変換する。
  // 無限ループを避けるため繰り返し回数に上限を設ける。
  // Re/Im は実数スカラーとして扱う。
  // 例: Re(z) + i*Im(z) が元の z と同じ向きになるようにする。
  const fnReplacers = [
    ['abs', (converted) => buildScalarFunctionCall('complexAbs', converted)],
    ['Re', (converted) => buildScalarFunctionCall('complexRe', converted)],
    ['Im', (converted) => buildScalarFunctionCall('complexIm', converted)],
    ['arg', (converted) => buildScalarFunctionCall('complexArg', converted)],
    ['abs2', (converted) => buildScalarFunctionCall('complexAbs2', converted)],
    ['conj', (converted) => `complexConj(${converted})`],
    ['exp', (converted) => `complexExp(${converted})`],
    ['sin', (converted) => `complexSin(${converted})`],
    ['tan', (converted) => `complexTan(${converted})`],
    ['cos', (converted) => `complexCos(${converted})`],
    ['sinh', (converted) => `complexSinh(${converted})`],
    ['cosh', (converted) => `complexCosh(${converted})`],
    ['tanh', (converted) => `complexTanh(${converted})`],
    ['sqrt', (converted) => `complexSqrt(${converted})`],
    ['atanSqrt', (converted) => `complexAtanSqrt(${converted})`],
    ['zAt', (converted) => `complexZAt(${converted})`],
    ['zDelay', (converted) => `complexZDelay(${converted})`],
    // 初期提案時の表記を保存 URL でも壊さないための互換別名。
    ['delayZ', (converted) => `complexZDelay(${converted})`],
    ['zeta', (converted) => `complexZeta(${converted})`],
    ['fract', (converted) => `complexFract(${converted})`],
    ['mod', (value, divisor) => `complexMod(${value}, ${divisor})`, 2],
    ['rotate', (value, angle) => `complexRotate(${value}, ${angle})`, 2],
    ['boxFold', (value, radius) => `complexBoxFold(${value}, ${radius})`, 2],
    ['fold', (converted) => `complexFold(${converted})`],
    ['log', (converted) => `complexLog10(${converted})`],
    ['ln', (converted) => `complexLog(${converted})`],
  ]

  let prevCode
  let iter = 0
  do {
    prevCode = code
    for (const [name, replacer, arity] of fnReplacers) {
      code = replaceNamedFunction(code, name, replacer, arity)
    }
    iter++
    if (iter > 20) break
  } while (code !== prevCode)
  // 三角関数 / 指数関数の置換が完了した

  // 名前付き関数の変換後に後置階乗の引数を変換する。
  for (let i = 0; i < 20; i++) {
    const updated = replaceNamedFunction(code, 'factorial', (converted) => `complexFactorial(${converted})`)
    if (updated === code) break
    code = updated
  }

  // 関数呼び出しの数値引数を複素数へ変換する
  // 補足: 以前の汎用引数 regex は削除した。
  // named-function 置換ですでに変換されるため、
  // 入れ子や既に置換済みの呼び出しを誤変換してしまうからだ。

  // 演算子は汎用式パーサーで扱う
  code = convertGenericExpression(code)

  return code
}

function isExponentSign(expr, at) {
  return /[eE]/.test(expr[at - 1] ?? '') && /\d/.test(expr[at + 1] ?? '') &&
    /(?:^|[^\w.])(?:\d+\.?\d*|\.\d+)[eE]$/.test(expr.slice(0, at))
}

function stripOuterParentheses(expr) {
  expr = expr.trim()

  // 式全体を包んでいる外側の括弧を削除
  while (expr.startsWith('(') && expr.endsWith(')')) {
    let depth = 0
    let isOuterParen = true
    for (let i = 0; i < expr.length; i++) {
      if (expr[i] === '(') depth++
      else if (expr[i] === ')') depth--
      // 末尾まで到達する前に depth が 0 になったら、外側の括弧は式全体を包んでいない
      if (depth === 0 && i < expr.length - 1) {
        isOuterParen = false
        break
      }
    }
    if (isOuterParen) {
      expr = expr.substring(1, expr.length - 1).trim()
    } else {
      break
    }
  }

  return expr
}

/**
 * 再帰的パースで汎用式を変換するコンバータ
 */
function convertGenericExpression(expr) {
  expr = stripOuterParentheses(expr)
  if (NUMBER_LITERAL_PATTERN.test(expr)) {
    return `[${expr}, 0]`
  }

  // まずべき乗演算子を処理する（ネストした関数呼び出しや括弧を含む場合も対応）
  // 以前の正規表現方式は Math.abs(...) のようなネストに対応できなかった
  // トップレベルの '^' を走査し、X^2 を complexPower(X, 2) に置き換える
  // ここでは数値の整数べき乗のみ対応する（例: ^2）
  {
    let s = expr
    let i = 0
    let scanIterations = 0
    // '^' を左から右へ走査し、トップレベルの演算を見つける
    while (i < s.length) {
      if (++scanIterations > 200000) {
        throw new Error(
          'parseExpression power-scan exceeded iteration limit; possible infinite loop. context=' +
            s.substring(Math.max(0, i - 40), Math.min(s.length, i + 40)),
        )
      }
      if (s[i] === '^') {
        // ここまでのネスト深度を確認
        let depth = 0
        // デバッグ用ログ
        // console.log('[parseExpression] found ^ at', i, 'snippet:', s.substring(Math.max(0, i-20), Math.min(s.length, i+20)))
        for (let j = 0; j < i; j++) {
          if (s[j] === '(' || s[j] === '[') depth++
          else if (s[j] === ')' || s[j] === ']') depth--
        }
        if (depth === 0) {
          // '^' の左側から底の式を抜き出す
          let baseEnd = i - 1
          // 末尾の空白を後方からスキップ
          while (baseEnd >= 0 && /\s/.test(s[baseEnd])) baseEnd--
          if (baseEnd < 0) {
            i += 2
            continue
          }
          let baseStart = baseEnd
          if (s[baseEnd] === ')') {
            // 対応する '(' を探す
            let d = 0
            for (let k = baseEnd; k >= 0; k--) {
              if (s[k] === ')') d++
              else if (s[k] === '(') d--
              if (d === 0) {
                baseStart = k
                break
              }
            }
            // 関数名があれば '(' の直前まで含める
            // 例: complexConj(z) -> complexConj(
            let nameStart = baseStart
            while (nameStart - 1 >= 0 && /[A-Za-z0-9_.]/.test(s[nameStart - 1])) {
              nameStart--
            }
            baseStart = nameStart
          } else if (s[baseEnd] === ']') {
            let d = 0
            for (let k = baseEnd; k >= 0; k--) {
              if (s[k] === ']') d++
              else if (s[k] === '[') d--
              if (d === 0) {
                baseStart = k
                break
              }
            }
          } else {
            while (baseStart - 1 >= 0 && /[\w.\]]/.test(s[baseStart - 1])) baseStart--
          }
          const base = s.substring(baseStart, baseEnd + 1).trim()

          // 右側の指数を抜き出す（括弧・関数呼び出し・小数・複雑式に対応）
          let expStart = i + 1
          while (expStart < s.length && /\s/.test(s[expStart])) expStart++
          if (expStart >= s.length) {
            i += 1
            continue
          }
          let expEnd = expStart
          if (s[expStart] === '(') {
            // 対応する ')' を探す
            let d = 0
            for (let k = expStart; k < s.length; k++) {
              if (s[k] === '(') d++
              else if (s[k] === ')') d--
              if (d === 0) {
                expEnd = k + 1
                break
              }
            }
          } else if (s[expStart] === '[') {
            let d = 0
            for (let k = expStart; k < s.length; k++) {
              if (s[k] === '[') d++
              else if (s[k] === ']') d--
              if (d === 0) {
                expEnd = k + 1
                break
              }
            }
          } else {
            // 括弧なしの識別子・数値・関数呼び出し
            let k = expStart
            // 先頭の符号 +/ - を指数トークンに含める
            if (s[k] === '+' || s[k] === '-') {
              k++
            }
            while (k < s.length) {
              const ch = s[k]
              if (ch === '(') {
                // 関数呼び出し引数を含める
                let d = 0
                for (let m = k; m < s.length; m++) {
                  if (s[m] === '(') d++
                  else if (s[m] === ')') d--
                  if (d === 0) {
                    k = m + 1
                    break
                  }
                }
                continue
              }
              // トップレベルの区切り文字で終了する
              // 先頭の符号の後に別の + や - が現れたら外側の演算子とみなす
              if (/\s|\+|-|\*|\/|\)|\]|,/.test(ch) && !isExponentSign(s, k)) break
              k++
            }
            expEnd = k
          }
          const exponentRaw = s.substring(expStart, expEnd).trim()
          if (!exponentRaw) {
            i += 1
            continue
          }

          // base^exponent を complexPower(convertedBase, convertedExponent) に置き換える
          const convertedBase = convertGenericExpression(base)
          // 指数が単純な数値リテラルか確認
          let convertedExponent
          if (NUMBER_LITERAL_PATTERN.test(exponentRaw)) {
            // 単純な数値ならそのまま渡して最適化
            convertedExponent = exponentRaw
          } else {
            // 複雑式なら複素数に変換
            convertedExponent = convertGenericExpression(exponentRaw)
          }
          s = s.substring(0, baseStart) + `complexPower(${convertedBase}, ${convertedExponent})` + s.substring(expEnd)
          // 複数のべき乗に対応するため先頭から再走査する
          i = 0
          continue
        }
      }
      i++
    }
    expr = s
  }

  // 括弧や関数の外側にある右端の + または - を探す
  let depth = 0
  let mainOpIndex = -1
  let mainOp = null

  for (let i = expr.length - 1; i >= 0; i--) {
    const char = expr[i]
    if (char === ')' || char === ']') {
      depth++
    } else if (char === '(' || char === '[') {
      depth--
    } else if (depth === 0 && (char === '+' || char === '-')) {
      if (isExponentSign(expr, i)) continue
      let j = i - 1
      while (j >= 0 && /\s/.test(expr[j])) j--
      if (j < 0 || '+-*/(['.includes(expr[j])) continue
      mainOpIndex = i
      mainOp = char
      break
    }
  }

  if (mainOpIndex !== -1) {
    // + または - を見つけたら分割して変換
    const left = expr.substring(0, mainOpIndex).trim()
    const right = expr.substring(mainOpIndex + 1).trim()
    return convertBinaryOp(convertGenericExpression(left), mainOp, convertGenericExpression(right))
  }

  // 乗除算子を探す
  depth = 0
  for (let i = expr.length - 1; i >= 0; i--) {
    const char = expr[i]
    if (char === ')' || char === ']') {
      depth++
    } else if (char === '(' || char === '[') {
      depth--
    } else if (depth === 0 && (char === '*' || char === '/')) {
      const left = expr.substring(0, i).trim()
      const right = expr.substring(i + 1).trim()
      return convertBinaryOp(convertGenericExpression(left), char, convertGenericExpression(right))
    }
  }

  // 括弧同士の省略乗算は、明示的な乗除算より強く結合する。
  // (a)(b)/(c)(d) は ((a)*(b))/((c)*(d)) として評価する。
  depth = 0
  for (let i = expr.length - 1; i >= 0; i--) {
    const char = expr[i]
    if (char === ')' || char === ']') {
      if (depth === 0 && char === ')') {
        let next = i + 1
        while (/\s/.test(expr[next] ?? '')) next++
        if (expr[next] === '(') {
          const left = convertGenericExpression(expr.slice(0, i + 1))
          const right = convertGenericExpression(expr.slice(next))
          return convertBinaryOp(left, '*', right)
        }
      }
      depth++
    } else if (char === '(' || char === '[') {
      depth--
    }
  }

  // 単項の正負記号を処理
  if (expr.startsWith('+')) return convertGenericExpression(expr.substring(1))
  if (expr.startsWith('-')) {
    const inner = expr.substring(1).trim()
    return `complexMultiply([-1, 0], ${convertGenericExpression(inner)})`
  }

  // 基本ケース: z, c, complexSin(z) のような項をそのまま返す
  return expr
}

/**
 * 2 項演算を複素数演算に変換する
 */
function convertBinaryOp(left, op, right) {
  switch (op) {
    case '+':
      return `complexAdd(${left}, ${right})`
    case '-':
      return `complexSubtract(${left}, ${right})`
    case '*':
      return `complexMultiply(${left}, ${right})`
    case '/':
      return `complexDivide(${left}, ${right})`
    default:
      throw new Error(`Unsupported binary operator: ${op}`)
  }
}

/**
 * 効率的なルックアップでパターンを判定し、コンパイル済み関数を返す
 * @param {string} normalized - 正規化済みの式
 * @returns {Function|null} - コンパイル済み関数、または null
 */
function matchAndCompilePattern(normalized) {
  const patternType = patternMap.get(normalized)
  if (!patternType) {
    return null
  }

  switch (patternType) {
    case 'mandelbrot':
      return (() => {
        const _p = [new Float64Array(2), new Float64Array(2)]
        let _pi = 0
        return (zReal, zImag, cReal, cImag) => {
          _pi = (_pi + 1) % _p.length
          const out = _p[_pi]
          out[0] = zReal * zReal - zImag * zImag + cReal
          out[1] = 2 * zReal * zImag + cImag
          return out
        }
      })()

    case 'burning_ship':
    case 'burning_ship_conjugate':
      return (() => {
        const _p = [new Float64Array(2), new Float64Array(2)]
        const imagFactor = patternType === 'burning_ship_conjugate' ? -2 : 2
        let _pi = 0
        return (zReal, zImag, cReal, cImag) => {
          const ar = Math.abs(zReal)
          const ai = Math.abs(zImag)
          _pi = (_pi + 1) % _p.length
          const out = _p[_pi]
          out[0] = ar * ar - ai * ai + cReal
          out[1] = imagFactor * ar * ai + cImag
          return out
        }
      })()

    case 'sin':
      return (() => {
        const _p = [new Float64Array(2), new Float64Array(2)]
        let _pi = 0
        return (zReal, zImag, cReal, cImag) => {
          _pi = (_pi + 1) % _p.length
          const out = _p[_pi]
          out[0] = Math.sin(zReal) * Math.cosh(zImag) + cReal
          out[1] = Math.cos(zReal) * Math.sinh(zImag) + cImag
          return out
        }
      })()

    case 'cos':
      return (() => {
        const _p = [new Float64Array(2), new Float64Array(2)]
        let _pi = 0
        return (zReal, zImag, cReal, cImag) => {
          _pi = (_pi + 1) % _p.length
          const out = _p[_pi]
          out[0] = Math.cos(zReal) * Math.cosh(zImag) + cReal
          out[1] = -Math.sin(zReal) * Math.sinh(zImag) + cImag
          return out
        }
      })()

    case 'exp':
      return (() => {
        const _p = [new Float64Array(2), new Float64Array(2)]
        let _pi = 0
        return (zReal, zImag, cReal, cImag) => {
          const expReal = Math.exp(zReal)
          _pi = (_pi + 1) % _p.length
          const out = _p[_pi]
          out[0] = expReal * Math.cos(zImag) + cReal
          out[1] = expReal * Math.sin(zImag) + cImag
          return out
        }
      })()

    case 'conj':
      return (() => {
        const _p = [new Float64Array(2), new Float64Array(2)]
        let _pi = 0
        return (zReal, zImag, cReal, cImag) => {
          _pi = (_pi + 1) % _p.length
          const out = _p[_pi]
          out[0] = zReal + cReal
          out[1] = -zImag + cImag
          return out
        }
      })()

    default:
      return null
  }
}

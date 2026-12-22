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

function lower(tree) {
  const ops = []
  let comparisons = 0
  const op = (kind, a, b) => ops.push({ kind, a, b }) + 3
  const constant = (value) => op('const', value)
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
  function divide(a, [x, y]) {
    const denominator = op('max', square([x, y]), constant(1e-12))
    return product(a, [x, sub(zero, y)]).map((i) => op('/', i, denominator))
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
  function visit(t) {
    if (t.type === 'number') return constant(Number(t.value))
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
        if (spatialHistoryIndex(t.args[0])) {
          const distance = op('test', step, comparisons++)
          step = op('historyIndex', step, distance)
        }
        return [0, 1].map((axis) => op(kind === 'at' ? 'lookup' : 'lag', step, axis))
      }
      return [op(kind, n, 0), op(kind, n, 1)]
    }
    if (t.name === 'formiflt') {
      const [lhs, rhs, yes, no] = t.args.map(visit)
      if (![lhs, rhs, yes, no].every(Array.isArray)) return null
      const test = op('test', sub(lhs[0], rhs[0]), comparisons++)
      return yes.map((v, i) => op('choose', test, [v, no[i]]))
    }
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
      case 'complexPower':
        return power(a, Number(t.args[1].value))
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
        return divide(a, b)
      case 'complexBoxFold': {
        const r = abs(b[0])
        return a.map((v) => sub(sub(abs(plus(v, r)), abs(sub(v, r))), v))
      }
      default:
        return null
    }
  }
  const output = visit(tree)
  if (!Array.isArray(output) || ops.length > 512) return null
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
  const parameterQuadratic = !history && quadraticTerm(tree) === 1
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
  const disk = history && !comparisons ? historyBound(tree) : null
  // 分母、折り返し、履歴や座標に依存する添字は従来の標本別判定に任せる。
  const branchBound = !history && comparisons > 0 && ops.length <= 128 &&
    ops.every(({ kind }) => ['const', 'index', '+', '-', '*', 'sin', 'cos', 'sinh', 'cosh', 'exp', 'test', 'choose'].includes(kind))
  return { ops, output, history, dynamic, comparisons, parameterQuadratic, parameterMultiple, disk, branchBound }
}

// 参照値と有限差分を同じ演算列で伝播。積の差分には二次項も残す。
export function makeDelta({ ops, output, history }) {
  const v = new Float64Array(4 + ops.length)
  const d = new Float64Array(v.length)
  const past = history ? [] : null
  return (z, c, dz, dc, index, orbit) => {
    if (past) past[index] = dz
    v[0] = z[0]
    v[1] = z[1]
    v[2] = c[0]
    v[3] = c[1]
    d[0] = dz[0]
    d[1] = dz[1]
    d[2] = dc[0]
    d[3] = dc[1]
    for (let k = 0; k < ops.length; k++) {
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
          const r = Math.hypot(v[a], v[b])
          v[i] = r
          d[i] =
            r === 0
              ? Math.hypot(d[a], d[b])
              : ((2 * v[a] + d[a]) * d[a] + (2 * v[b] + d[b]) * d[b]) / (r + Math.hypot(v[a] + d[a], v[b] + d[b]))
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
      }
    }
    return [d[output[0]], d[output[1]]]
  }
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
      // 分岐がある区間は固定小数点で求めた比較結果を毎回使う。
      if (kind === 'test') return null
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
  const blocks = []
  const radius = Math.max(bound, 1e-24)
  for (let i = Math.max(8, Math.ceil((first?.length ?? 0) / 8) * 8); i + 8 < orbit.length; ) {
    const block = linearBlock(derive, orbit, c, bound, bailout, i, radius)
    if (block) blocks[i / 8] = block
    i += block ? Math.ceil(block.length / 8) * 8 : 8
  }
  return first || blocks.length ? { length: 0, ...first, blocks } : null
}

// 軌道配色では途中の点も必要。全反復にわたって差分が十分小さい区間だけ共有する。
export function canShareTrajectory(program, orbit, c, bound, bailout) {
  if (!program || program.history || !(bound > 0 && bound < 1e-16)) return false
  if (!(Math.hypot(...orbit[0]) + 2 * bound < Math.sqrt(bailout))) return false
  return linearBlock(makeJacobian(program), orbit, c, bound, bailout, 0, bound, 1e-15)?.length === orbit.length - 1
}

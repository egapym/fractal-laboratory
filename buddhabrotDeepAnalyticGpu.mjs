import { getParsedIteration } from './customFunctionParser.mjs'
import { parseExprFromString } from './wgslCompiler.mjs'

const RADIUS = 1 / 16
const zero = [0, 0]
const add = (a, b, sign = 1) => [a[0] + sign * b[0], a[1] + sign * b[1]]
const multiply = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
const norm = a => Math.hypot(...a)
const coefOk = a => a.every(x => Math.abs(x) <= 16 && Number.isInteger(x * 65536))
const scalar = n => Number.isInteger(n) ? n + '.0' : String(n)

function literal(node) {
  if (node.type === 'unary' && (node.op === '+' || node.op === '-')) {
    const value = literal(node.arg)
    return value === null ? null : node.op === '-' ? -value : value
  }
  if (node.type !== 'number') return null
  const value = Number(node.value)
  if (!coefOk([value])) return null
  // 倍精度への変換で消える10進の微小項を認めない。
  const [m, e = '0'] = node.value.toLowerCase().split('e')
  const p = (m.split('.')[1]?.length ?? 0) - Number(e)
  if (m.length > 64 || Math.abs(p) > 128 || !Number.isInteger(p)) return null
  const d = BigInt(m.replace('.', '')) * 65536n, u = BigInt(value * 65536)
  return (p < 0 ? d * 10n ** BigInt(-p) === u : d === u * 10n ** BigInt(p)) ? value : null
}

function onlyParameter(node) {
  switch (node?.type) {
    case 'number': return true
    case 'ident': return ['c', 'cReal', 'cImag', 'Math.PI', 'Math.E'].includes(node.name)
    case 'tuple': return node.items.every(onlyParameter)
    case 'unary': return onlyParameter(node.arg)
    case 'binary': return onlyParameter(node.left) && onlyParameter(node.right)
    case 'call': return !/^(?:form|complexZAt$|complexZDelay$)/.test(node.name) && node.args.every(onlyParameter)
    default: return false
  }
}

const ANALYTIC = new Map([
  ['complexSin', ['bsin', 1, 0]], ['complexSinh', ['bsinh', 1, 0]],
  ['complexCos', ['bcos', 0, 1]], ['complexExp', ['bexp', 1, 1]],
])

// t=max(|δz|,|δc|)≤1/16 で F=k+aδz+bδc+E, |E|≤rt² を構文木から囲う。
function seriesModel(node, centers) {
  const code = []
  let nodes = 0, stableResidual = false
  const ball = p => 'Ball(vec2f(' + p.map(scalar).join(',') + '),0.0)'
  // 差分だけの偶奇。2 は恒等的に0、-1 は不明。絶対座標の定数部分は区別する。
  const sumParity = (a, b) => a === 2 ? b : b === 2 || a === b ? a : -1
  const productParity = (a, b) => a === 2 || b === 2 ? 2 : a < 0 || b < 0 ? -1 : a ^ b
  function make(k, a, b, r, q, operation, parity, differenceParity) {
    if (!coefOk(k) || !coefOk(a) || !coefOk(b) || !(r >= 0 && r <= 4096) || !(q >= 0 && q <= 2 ** 30)) return null
    const id = 'b' + code.length
    code.push('let ' + id + '=' + operation + ';')
    const slope = norm(a) + norm(b)
    return { k, a, b, r, q, id, parity, differenceParity, slope, bound: norm(k) + slope * RADIUS + r * RADIUS * RADIUS }
  }
  const constant = p => make(p, zero, zero, 0, 0, ball(centers ? zero : p), 0, 2)
  function product(a, b) {
    if (!a || !b) return null
    const u = a.slope, v = b.slope
    const r = u * v + (norm(a.k) + u * RADIUS) * b.r + (norm(b.k) + v * RADIUS) * a.r +
      a.r * b.r * RADIUS * RADIUS
    // (k+δa)(l+δb)-kl = kδb+lδa+δaδb。近接した絶対値を引かない。
    let operation = (centers ? 'bcmul(' : 'bmul(') + a.id + ',' + b.id + ')'
    if (centers && a.k.some(Boolean)) operation = 'bcadd(' + operation + ',bcmul(' + ball(a.k) + ',' + b.id + '),1.0)'
    if (centers && b.k.some(Boolean)) operation = 'bcadd(' + operation + ',bcmul(' + ball(b.k) + ',' + a.id + '),1.0)'
    const slope = key => add(multiply(a[key], b.k), multiply(a.k, b[key]))
    const differenceParity = sumParity(sumParity(a.k.some(Boolean) ? b.differenceParity : 2,
      b.k.some(Boolean) ? a.differenceParity : 2), productParity(a.differenceParity, b.differenceParity))
    return make(multiply(a.k, b.k), slope('a'), slope('b'), r,
      2 * (a.bound * b.q + b.bound * a.q) + 8, operation, a.parity < 0 || b.parity < 0 ? -1 : a.parity ^ b.parity, differenceParity)
  }
  // exp(u)-1-u のような消える一次項を構文木で認識する。式全体やプリセット名には依存しない。
  const same = (a,b) => JSON.stringify(a)===JSON.stringify(b)
  const isOne = n => n?.type==='tuple' && n.items.length===2 && literal(n.items[0])===1 && literal(n.items[1])===0
  const binary = (n,name) => n?.type==='call' && n.name===name && n.args.length===2
  const expArg = n => n?.type==='call'&&n.name==='complexExp'&&n.args.length===1?n.args[0]:null
  function expResidual(n) {
    if(!binary(n,'complexSubtract'))return null
    const [a,b]=n.args
    if(binary(a,'complexSubtract')) {
      const [l,r]=a.args, u=expArg(l)
      if(u&&(isOne(r)&&same(u,b)||isOne(b)&&same(u,r)))return u
    }
    const u=expArg(a)
    if(u&&binary(b,'complexAdd')&&(isOne(b.args[0])&&same(u,b.args[1])||isOne(b.args[1])&&same(u,b.args[0])))return u
    return null
  }
  function visit(n) {
    if (!n || ++nodes > 32) return null
    const residual=centers&&expResidual(n)
    if(residual) {
      const a=visit(residual)
      if(!a||a.k.some(Boolean)||!(a.bound<=0.5))return null
      stableResidual=true
      // |exp(u)-1-u|≤exp(1/2)|u|²/2<|u|²。固定小数点の元の評価順の誤差は変更しない。
      return make(zero,zero,zero,(a.slope+a.r*RADIUS)**2,8*a.q+2**20,
        'bexp2('+a.id+')',-1,-1)
    }
    const parameter = centers && n.type === 'tuple' && n.items.length === 2 &&
      n.items[0].name === 'cReal' && n.items[1].name === 'cImag'
    if (parameter || n.type === 'ident' && n.name === 'z') {
      const k = centers?.[Number(Boolean(parameter))] ?? zero, one = [1, 0]
      return { k, a: parameter ? zero : one, b: parameter ? one : zero, r: 0, q: 0,
        id: parameter ? 'parameter' : 'value', parity: k.some(Boolean) ? -1 : 1, differenceParity: 1, slope: 1, bound: norm(k) + RADIUS }
    }
    if (n.type === 'tuple' && n.items.length === 2) {
      const p = n.items.map(literal)
      return p.every(x => x !== null) ? constant(p) : null
    }
    if (n.type === 'number' || n.type === 'unary') {
      const p = literal(n)
      return p === null ? null : constant([p, 0])
    }
    if (n.type !== 'call') return null
    const a = visit(n.args[0])
    if (!a) return null
    if (n.name === 'complexPower' && n.args.length === 2) {
      const power = literal(n.args[1])
      if (power !== 2 && power !== 3 && power !== 4) return null
      const b = product(a, a)
      return power === 2 ? b : power === 3 ? product(a, b) : product(b, b)
    }
    if (ANALYTIC.has(n.name) && n.args.length === 1) {
      // 内部の定数が厳密に 0 の場合だけ、超越関数の値と導関数 (0/1) が厳密に求まる。
      if (a.k.some(Boolean) || a.bound > 0.5) return null
      const [op, derivative, value] = ANALYTIC.get(n.name), linear = a.slope + a.r * RADIUS
      // 単位円内の二階導関数の上界は e<3。固定小数点の級数打ち切りも別に覆う。
      const evaluate = centers && value ? op + 'm1' : op
      const dp = a.differenceParity
      const differenceParity = dp === 2 ? 2 : value === 0 ? dp : (op === 'bcos' && dp >= 0 || dp === 0) ? 0 : -1
      return make([value, 0], a.a.map(x => x * derivative), a.b.map(x => x * derivative), derivative * a.r + 1.5 * linear * linear,
        4 * a.q + 4096, evaluate + '(' + a.id + ')', op === 'bcos' ? (a.parity < 0 ? -1 : 0) : value === 0 ? a.parity : a.parity === 0 ? 0 : -1,
        differenceParity)
    }
    if (n.args.length !== 2) return null
    const b = visit(n.args[1])
    if (!b) return null
    if (n.name === 'complexMultiply') return product(a, b)
    if (n.name === 'complexAdd' || n.name === 'complexSubtract') {
      const sign = n.name === 'complexAdd' ? 1 : -1
      return make(add(a.k, b.k, sign), add(a.a, b.a, sign), add(a.b, b.b, sign), a.r + b.r, a.q + b.q,
        (centers ? 'bcadd(' : 'badd(') + a.id + ',' + b.id + ',' + sign + '.0)', a.parity === b.parity ? a.parity : -1, sumParity(a.differenceParity, b.differenceParity))
    }
    return null
  }
  const a = visit(node)
  if (!a || a.k.some((v, i) => v !== (centers?.[0][i] ?? 0)) || norm(a.a) <= 1.01 || !(a.r > 0)) return null
  return { ...a, stableResidual, code: code.join('\n') }
}

export function getBuddhabrotAnalyticModel(formula) {
  const { seed, step } = getParsedIteration(formula)
  if (seed !== undefined || step.length > 4096) return null
  const node = parseExprFromString(step)
  if (node?.type !== 'call' || !['complexAdd', 'complexSubtract'].includes(node.name) || node.args.length !== 2) return null
  for (let i = 0; i < 2; i++) {
    const forcing = node.args[1 - i]
    if (!onlyParameter(forcing)) continue
    const model = seriesModel(node.args[i])
    if (!model) continue
    const sign = i === 1 && node.name === 'complexSubtract' ? -1 : 1
    const [r, j] = model.a.map(x => sign * x)
    const result = sign < 0 ? 'bneg(' + model.id + ')' : model.id
    return {
      rows: [[r, -j, 1, 0], [j, r, 0, 1]],
      // 奇関数では (F(z)-az)/z³ の最大値原理から、円周の二次上界を三次へ変換できる。
      cubicRemainder: model.parity === 1,
      remainder: model.r * 1.00002 / (model.parity === 1 ? RADIUS : 1),
      parameterSign: forcing.type === 'tuple' && forcing.items.map(x => x.name).join(',') === 'cReal,cImag' ?
        i === 0 && node.name === 'complexSubtract' ? -1 : 1 : 0,
      roundingBits: Math.ceil(Math.log2(Math.max(1, model.q))),
      code: 'fn model(value:Ball)->Ball{\n' + model.code + '\nreturn ' + result + ';\n}',
    }
  }
  return null
}

// ちょうど固定点である B と C を用い、F(B+δz,C+δc)-B を直接評価する。
export function getBuddhabrotCenteredAnalyticModel(formula, centers) {
  const { seed, step } = getParsedIteration(formula)
  if (seed !== undefined || step.length > 4096 || !centers.every(coefOk)) return null
  const model = seriesModel(parseExprFromString(step), centers)
  if (!model) return null
  const [r, i] = model.a, [s, j] = model.b
  return {
    centered: true, stableResidual: model.stableResidual,
    // 一次の c 項が消えると、c の桁と F(B,c)-B の桁は大きく離れる。
    zeroParameterDerivative: s === 0 && j === 0,
    quadraticRemainder: model.r * 1.00002,
    oddDifference: model.differenceParity === 1,
    rows: [[r, -i, s, -j], [i, r, j, s]],
    cubicRemainder: model.parity === 1,
    remainder: model.r * 1.00002 / (model.parity === 1 ? RADIUS : 1),
    roundingBits: Math.ceil(Math.log2(Math.max(1, model.q))),
    code: 'fn model(value:Ball,parameter:Ball)->Ball{\n' + model.code + '\nreturn ' + model.id + ';\n}',
  }
}

function shiftedBallMath() {
  const padding = 1.0000000000001
  const guard = 32 * Number.EPSILON
  const ball = (z, r = 0) => ({ z, r })
  const size = b => norm(b.z) + b.r
  const rounded = (z, r = 0) => ball(z, (r + guard * norm(z) + 1e-300) * padding)
  const plus = (a, b, sign = 1) => ball(add(a.z, b.z, sign),
    (a.r + b.r + guard * (size(a) + size(b)) + 1e-300) * padding)
  const times = (a, b) => ball(multiply(a.z, b.z),
    (size(a) * b.r + norm(b.z) * a.r + guard * size(a) * size(b) + 1e-300) * padding)
  const empty = ball(zero)
  return { padding, ball, size, rounded, plus, times, empty }
}

// 元の10進リテラルは Number と固定小数点の両方で丸められる。後者は q に1量子を加える。
function boundedLiteral(n) {
  if (n.type === 'unary' && (n.op === '+' || n.op === '-')) {
    const x = boundedLiteral(n.arg)
    return x === null ? null : n.op === '-' ? -x : x
  }
  if (n.type !== 'number' || n.value.length > 64) return null
  const e = Number(n.value.toLowerCase().split('e')[1] ?? 0)
  const x = Number(n.value)
  return Math.abs(e) <= 128 && Number.isFinite(x) && Math.abs(x) <= 16 ? x : null
}

// B は固定点である必要はない。F(B+d,c) の d の多項式係数を、標本域全体の c を含む球で囲う。
// 定数項はCPUで F(B,c)-B を厳密に求めるため、GPUで近い絶対座標同士を引かない。
export function getBuddhabrotPolynomialModel(formula, center, parameter, parameterRadius, escapeRadius) {
  const { seed, step } = getParsedIteration(formula)
  if (seed !== undefined || step.length > 4096 || ![...center, ...parameter, parameterRadius, escapeRadius].every(Number.isFinite))
    return null
  const { padding, ball, size, rounded, plus, times, empty } = shiftedBallMath()
  const centerBall = rounded(center)
  const parameterBall = rounded(parameter, parameterRadius)
  const cBound = size(parameterBall) * padding
  const zSmall = size(centerBall) + 0.002
  const zFull = Math.max(zSmall, escapeRadius + 0.002)
  if (!(cBound <= 16 && zFull <= 65 && parameterRadius >= 0 && parameterRadius < 0.01)) return null
  // 固定小数点の切り捨てを別に評価する。実際の絶対座標の範囲で q * 2^-precision を上から囲う。
  const checked = (coefficients, small, full) =>
    coefficients.length <= 9 && coefficients.every(b => size(b) < 2 ** 48) &&
    [small, full].every(([m, q]) => m < 2 ** 48 && q < 2 ** 80) ? { coefficients, small, full } : null
  const combineBounds = (a, b, product) => {
    const [m, q] = a, [n, r] = b
    return product ? [m * n * padding, (2 * (m * r + n * q) + 8) * padding] :
      [(m + n) * padding, (q + r) * padding]
  }
  function combine(a, b, product, sign = 1) {
    if (!a || !b) return null
    const x = a.coefficients, y = b.coefficients
    const length = product ? x.length + y.length - 1 : Math.max(x.length, y.length)
    if (length > 9) return null
    const coefficients = Array.from({ length }, () => empty)
    if (product) {
      for (let i = 0; i < x.length; i++)
        for (let j = 0; j < y.length; j++) coefficients[i + j] = plus(coefficients[i + j], times(x[i], y[j]))
    } else {
      for (let i = 0; i < length; i++) coefficients[i] = plus(x[i] ?? empty, y[i] ?? empty, sign)
    }
    return checked(coefficients, combineBounds(a.small, b.small, product), combineBounds(a.full, b.full, product))
  }
  const constant = z => {
    const a = rounded(z)
    const m = size(a)
    return checked([a], [m, 2], [m, 2])
  }
  let nodes = 0
  function visit(n) {
    if (!n || ++nodes > 48) return null
    if (n.type === 'ident' && n.name === 'z') return checked([centerBall, ball([1, 0])], [zSmall, 0], [zFull, 0])
    if (n.type === 'tuple' && n.items.length === 2) {
      if (n.items[0].name === 'cReal' && n.items[1].name === 'cImag')
        return checked([parameterBall], [cBound, 0], [cBound, 0])
      const z = n.items.map(boundedLiteral)
      return z.every(x => x !== null) ? constant(z) : null
    }
    if (n.type === 'number' || n.type === 'unary') {
      const x = boundedLiteral(n)
      return x === null ? null : constant([x, 0])
    }
    if (n.type !== 'call' || n.args.length !== 2) return null
    const a = visit(n.args[0])
    if (!a) return null
    if (n.name === 'complexPower') {
      const power = literal(n.args[1])
      if (power !== 2 && power !== 3 && power !== 4) return null
      const b = combine(a, a, true)
      return power === 2 ? b : power === 3 ? combine(a, b, true) : combine(b, b, true)
    }
    const b = visit(n.args[1])
    if (n.name === 'complexMultiply') return combine(a, b, true)
    if (n.name === 'complexAdd' || n.name === 'complexSubtract')
      return combine(a, b, false, n.name === 'complexAdd' ? 1 : -1)
    return null
  }
  const model = visit(parseExprFromString(step))
  if (!model || model.coefficients.length < 2) return null
  // GPU の係数自身の f32 丸めも区間に含める。非常に小さい係数は半径を切り上げる。
  const coefficients = model.coefficients.slice(1).map(b => {
    const [x, y] = b.z.map(Math.fround)
    const r = (b.r + Math.hypot(x - b.z[0], y - b.z[1]) + 1e-28) * 1.00002
    return [x, y, r, 0]
  })
  const [r, i, uncertainty] = coefficients[0]
  if (!(Math.hypot(r, i) - uncertainty > 1.01 && uncertainty < 1e-3)) return null
  const remainder = coefficients.slice(1).reduce((sum, b, k) => sum + (Math.hypot(b[0], b[1]) + b[2]) * 0.002 ** k, 0)
  if (!(remainder < 4096)) return null
  return {
    polynomial: true, coefficients,
    rows: [[r, -i, 1, 0], [i, r, 0, 1]],
    remainder: remainder * 1.00002,
    roundingBits: Math.ceil(Math.log2(Math.max(1, model.small[1]))) + 1,
  }
}

// 非固定点の解析式でも F(B,c) を固定小数点で求め、残りの差分を原点に移して評価する。
// 係数球は c の標本域全体を覆う。加法公式により近い超越関数の値同士を引かない。
export function getBuddhabrotShiftedAnalyticModel(formula, center, parameter, parameterRadius, escapeRadius) {
  const { seed, step } = getParsedIteration(formula)
  if (seed !== undefined || step.length > 4096 || ![...center, ...parameter, parameterRadius, escapeRadius].every(Number.isFinite))
    return null
  const { padding, ball, size, rounded, plus, times, empty } = shiftedBallMath()
  const rho = 0.002
  const one = ball([1, 0])
  const centerBall = rounded(center), parameterBall = rounded(parameter, parameterRadius)
  if (!(size(parameterBall) <= 16 && parameterRadius >= 0 && parameterRadius < 0.01 && escapeRadius <= 64)) return null
  const coefficients = [null], code = []
  const coefficient = b => {
    const index = coefficients.length
    coefficients.push(b)
    return 'bcoef(' + index + 'u)'
  }
  function make(k, a, r, q, full, operation) {
    if (!(size(k) < 2 ** 48 && size(a) < 4096 && r >= 0 && r < 4096 && q >= 0 && q < 2 ** 80 &&
      full[0] < 2 ** 48 && full[1] < 2 ** 80)) return null
    const id = operation === 'zeroDelta' || operation === 'value' ? operation : 'd' + code.length
    if (id !== operation) code.push('let ' + id + '=' + operation + ';')
    return { k, a, r, q, full, id, bound: (size(k) + size(a)*rho + r*rho*rho)*padding }
  }
  const constant = z => {
    const k = rounded(z)
    return make(k, empty, 0, 2, [size(k), 2], 'zeroDelta')
  }
  function combine(a, b, product, sign = 1) {
    if (!a || !b) return null
    const [m, q] = a.full, [n, t] = b.full
    if (!product) return make(plus(a.k,b.k,sign), plus(a.a,b.a,sign), (a.r+b.r)*padding, (a.q+b.q)*padding,
      [(m+n)*padding,(q+t)*padding], a.id === 'zeroDelta' && b.id === 'zeroDelta' ? 'zeroDelta' :
        'bcadd('+a.id+','+b.id+','+sign+'.0)')
    const u = size(a.a), v = size(b.a)
    const remainder = u*v + (size(a.k)+u*rho)*b.r + (size(b.k)+v*rho)*a.r + a.r*b.r*rho*rho
    let operation = 'zeroDelta'
    if (a.id !== 'zeroDelta') operation = 'bcmul('+coefficient(b.k)+','+a.id+')'
    if (b.id !== 'zeroDelta') {
      const term = 'bcmul('+coefficient(a.k)+','+b.id+')'
      operation = operation === 'zeroDelta' ? term : 'bcadd(bcadd('+operation+','+term+',1.0),bcmul('+a.id+','+b.id+'),1.0)'
    }
    return make(times(a.k,b.k), plus(times(a.a,b.k),times(a.k,b.a)), remainder*padding,
      (2*(a.bound*b.q+b.bound*a.q)+8)*padding, [m*n*padding,(2*(m*t+n*q)+8)*padding], operation)
  }
  // |k|≤4。40次までの冪級数を球で評価する。残りは e^4 * 4^41 / 41! < 1e-20。
  function series(k, circular) {
    if (!(size(k) <= 4)) return null
    let even = one, odd = empty, term = one
    for (let n = 1; n <= 40; n++) {
      term = times(times(term,k), rounded([1/n,0]))
      const sign = circular && (n & 2) ? -1 : 1
      if (n & 1) odd = plus(odd,term,sign)
      else even = plus(even,term,sign)
    }
    return [ball(even.z,even.r+1e-20), ball(odd.z,odd.r+1e-20)]
  }
  let nodes = 0, transcendentals = 0
  function visit(n) {
    if (!n || ++nodes > 40) return null
    if (n.type === 'ident' && n.name === 'z')
      return make(centerBall, one, 0, 0, [Math.max(size(centerBall)+rho,escapeRadius+rho),0], 'value')
    if (n.type === 'tuple' && n.items.length === 2) {
      if (n.items[0].name === 'cReal' && n.items[1].name === 'cImag')
        return make(parameterBall,empty,0,0,[size(parameterBall),0], 'zeroDelta')
      const z = n.items.map(boundedLiteral)
      return z.every(x=>x!==null) ? constant(z) : null
    }
    if (n.type === 'number' || n.type === 'unary') {
      const x = boundedLiteral(n)
      return x===null ? null : constant([x,0])
    }
    if (n.type !== 'call') return null
    const a = visit(n.args[0])
    if (!a) return null
    if (n.name === 'complexPower' && n.args.length === 2) {
      const power = literal(n.args[1])
      if (power!==2 && power!==3 && power!==4) return null
      const b = combine(a,a,true)
      return power===2 ? b : power===3 ? combine(a,b,true) : combine(b,b,true)
    }
    if (n.args.length===1 && ['complexSin','complexCos','complexSinh','complexCosh','complexExp'].includes(n.name)) {
      if (++transcendentals > 8 || !(a.bound <= 4)) return null
      const circular = n.name==='complexSin' || n.name==='complexCos'
      const pair = series(a.k,circular)
      if (!pair) return null
      const [even,odd] = pair
      const exp = n.name==='complexExp', cosine = n.name==='complexCos' || n.name==='complexCosh'
      const k = exp ? plus(even,odd) : cosine ? even : odd
      const deriv = exp ? k : cosine ? circular ? times(odd,ball([-1,0])) : odd : even
      const lipschitz = 2 ** Math.ceil(2*(a.bound+0.001))
      const second = !exp && !cosine ? Math.min(1,a.bound+0.001)*lipschitz : lipschitz
      const slope = size(a.a) + rho*a.r
      // 固定小数点の級数・縮約の打ち切りも囲う。小さい入力では縮約不要。
      const q = (lipschitz*a.q + (a.bound<0.5 ? 2**20 : 2**44))*padding
      // 全軌道側では元の引数が各成分 ±8 以内のときだけ差分を採る。
      const full = [8192,(8192*a.full[1]+2**48)*padding]
      const fn = exp ? 'bexpdiff' : circular ? cosine ? 'bcosdiff' : 'bsindiff' : cosine ? 'bcoshdiff' : 'bsinhdiff'
      const operation = a.id === 'zeroDelta' ? 'zeroDelta' : fn+'('+coefficient(a.k)+','+coefficient(k)+','+
        (exp ? '' : coefficient(deriv)+',')+a.id+')'
      return make(k,times(deriv,a.a),(size(deriv)*a.r+0.5*second*slope*slope)*padding,q,full,operation)
    }
    if (n.args.length!==2) return null
    const b = visit(n.args[1])
    if (n.name==='complexMultiply') return combine(a,b,true)
    if (n.name==='complexAdd'||n.name==='complexSubtract') return combine(a,b,false,n.name==='complexAdd'?1:-1)
    return null
  }
  const model = visit(parseExprFromString(step))
  if (!model || !transcendentals || model.id==='zeroDelta') return null
  coefficients[0] = model.a
  const gpuCoefficients = coefficients.map(b => {
    const [x,y] = b.z.map(Math.fround)
    return [x,y,(b.r+Math.hypot(x-b.z[0],y-b.z[1])+1e-28)*1.00002,0]
  })
  const [r,i,uncertainty] = gpuCoefficients[0]
  if (!(Math.hypot(r,i)-uncertainty>1.01 && uncertainty<1e-3)) return null
  return {
    shiftedAnalytic: true, coefficients: gpuCoefficients,
    rows: [[r,-i,1,0],[i,r,0,1]],
    remainder: model.r*1.00002, roundingBits: Math.ceil(Math.log2(Math.max(1,model.q)))+1,
    code: 'fn model(value:Ball)->Ball{\nlet zeroDelta=Ball(vec2f(0),0);\n'+code.join('\n')+'\nreturn '+model.id+';\n}',
  }
}

// sin/cos の WGSL 組み込みの絶対誤差では、ほぼ原点からの反復を十分に確定できない。
// 小さな区間に縮約し、多項式の剰余と f32 の演算誤差を含む幅を伝播する。
export const BUDDHA_ANALYTIC_WGSL = /* wgsl */ `
struct Ball { z:vec2f, r:f32 }
fn bneg(a:Ball)->Ball { return Ball(-a.z,a.r); }
fn badd(a:Ball,b:Ball,sign:f32)->Ball {
  return Ball(a.z+sign*b.z,(a.r+b.r+6e-7*(length(a.z)+length(b.z))+1e-28)*1.00001);
}
fn bmul(a:Ball,b:Ball)->Ball {
  let m=length(a.z); let n=length(b.z);
  return Ball(vec2f(a.z.x*b.z.x-a.z.y*b.z.y,a.z.x*b.z.y+a.z.y*b.z.x),
    (m*b.r+n*a.r+a.r*b.r+8e-7*m*n+1e-28)*1.00001);
}
fn ex(x:f32)->f32 {
  let n=round(x*1.4426950408889634);
  let r=(x-n*0.693145751953125)-n*0.0000014286068203094172;
  return pow2(i32(n))*(1.0+r*(1.0+r*(0.5+r*(0.1666666666667+r*(0.0416666666667
    +r*(0.0083333333333+r*(0.0013888888889+r*(0.0001984126984+r*0.0000248015873))))))));
}
fn sc(x:f32)->vec2f {
  let i=round(x*0.63661977236758134);
  let r=(x-i*1.5703125)-i*0.00048382679489661923; let t=r*r;
  let s=r*(1.0+t*(-0.1666666666667+t*(0.0083333333333+t*(-0.0001984126984+t*(0.0000027557319-t*0.0000000250521)))));
  let c=1.0+t*(-0.5+t*(0.0416666666667+t*(-0.0013888888889+t*(0.0000248015873-t*0.0000002755732))));
  let quadrant=i32(i)&3;
  if(quadrant==1){return vec2f(c,-s);}
  if(quadrant==2){return vec2f(-s,-c);}
  if(quadrant==3){return vec2f(-c,s);}
  return vec2f(s,c);
}
fn shch(y:f32)->vec2f {
  if(abs(y)<=0.75){
    let t=y*y;
    let s=y*(1.0+t*(0.1666666666667+t*(0.0083333333333+t*(0.0001984126984+t*0.0000027557319))));
    let c=1.0+t*(0.5+t*(0.0416666666667+t*(0.0013888888889+t*(0.0000248015873+t*0.0000002755732))));
    return vec2f(s,c);
  }
  let p=ex(y); let q=ex(-y);
  return vec2f(0.5*(p-q),0.5*(p+q));
}
fn btrig(a:Ball,cosine:bool,hyperbolic:bool)->Ball {
  if(!(max(abs(a.z.x),abs(a.z.y))+a.r<=8.0)){return Ball(vec2f(0),1e20);}
  let v=select(a.z,a.z.yx,hyperbolic);
  let s=sc(v.x); let h=shch(v.y);
  let z=select(select(vec2f(s.x*h.y,s.y*h.x),vec2f(s.y*h.y,-s.x*h.x),cosine),
    vec2f(s.y*h.x,s.x*h.y),hyperbolic);
  let bound=ex(abs(v.y)+a.r)*1.00002;
  let err=select(1.2e-5*bound,1.2e-5*bound*length(a.z),!cosine && max(abs(v.x),abs(v.y))<=0.75);
  return Ball(z,(a.r*bound+err+1e-26)*1.00002);
}
fn bsin(a:Ball)->Ball { return btrig(a,false,false); }
fn bcos(a:Ball)->Ball { return btrig(a,true,false); }
fn bsinh(a:Ball)->Ball { return btrig(a,false,true); }
fn bexp(a:Ball)->Ball {
  if(!(max(abs(a.z.x),abs(a.z.y))+a.r<=8.0)){return Ball(vec2f(0),1e20);}
  let m=ex(a.z.x); let s=sc(a.z.y);
  return Ball(m*s.yx,(a.r*ex(a.z.x+a.r)*1.00002+1.2e-5*m+1e-26)*1.00002);
}
// 精度を保証できない大きな中間値を、それ以降の演算がオーバーフローする前に棄却する。
fn safeBall(a:Ball)->bool {
  return max(max(abs(a.z.x),abs(a.z.y)),a.r)<=1e8;
}
fn bcadd(a:Ball,b:Ball,sign:f32)->Ball {
  if(!safeBall(a)||!safeBall(b)){return Ball(vec2f(0),1e20);}
  return badd(a,b,sign);
}
fn bcmul(a:Ball,b:Ball)->Ball {
  if(!safeBall(a)||!safeBall(b)){return Ball(vec2f(0),1e20);}
  return bmul(a,b);
}

fn bcosm1(a:Ball)->Ball {
  if(!(max(abs(a.z.x),abs(a.z.y))+a.r<=8.0)){return Ball(vec2f(0),1e20);}
  let sine=bsin(Ball(a.z*0.5,a.r*0.5+1e-28));
  return bmul(Ball(vec2f(-2.0,0),0),bmul(sine,sine));
}
fn bexpm1(a:Ball)->Ball { return badd(bexp(a),Ball(vec2f(1.0,0),0),-1.0); }
fn bexp2(a:Ball)->Ball {
  let extent=length(a.z)+a.r;
  if(!(extent<=0.75)){return bcadd(bexpm1(a),a,-1.0);}
  // 2次以上だけをホーナー法で評価する。剰余 e^.75 |a|^13/13! は 2e-10 |a|² 未満。
  let coefficients=array<f32,11>(0.5,0.1666666666666667,0.0416666666666667,0.008333333333333333,
    0.001388888888888889,0.0001984126984126984,0.0000248015873015873,0.000002755731922398589,
    0.0000002755731922398589,0.00000002505210838544172,0.00000000208767569878681);
  var value=Ball(vec2f(coefficients[10],0.0),2e-7*coefficients[10]);
  for(var k=10u;k>0u;k--){
    let c=coefficients[k-1u];
    value=badd(bmul(value,a),Ball(vec2f(c,0.0),2e-7*c),1.0);
  }
  let result=bmul(bmul(a,a),value);
  return Ball(result.z,(result.r+2e-10*extent*extent)*1.00002);
}

fn shiftedArgument(k:Ball,d:Ball)->bool {
  let a=bcadd(k,d,1.0);
  return max(abs(a.z.x),abs(a.z.y))+a.r<=7.99;
}
fn bcoshm1(a:Ball)->Ball {
  if(!(max(abs(a.z.x),abs(a.z.y))+a.r<=8.0)){return Ball(vec2f(0),1e20);}
  let sine=bsinh(Ball(a.z*0.5,a.r*0.5+1e-28));
  return bcmul(Ball(vec2f(2.0,0),0),bcmul(sine,sine));
}
fn bsindiff(k:Ball,v:Ball,a:Ball,d:Ball)->Ball {
  if(!shiftedArgument(k,d)){return Ball(vec2f(0),1e20);}
  return bcadd(bcmul(v,bcosm1(d)),bcmul(a,bsin(d)),1.0);
}
fn bcosdiff(k:Ball,v:Ball,a:Ball,d:Ball)->Ball {
  if(!shiftedArgument(k,d)){return Ball(vec2f(0),1e20);}
  return bcadd(bcmul(v,bcosm1(d)),bcmul(a,bsin(d)),1.0);
}
fn bsinhdiff(k:Ball,v:Ball,a:Ball,d:Ball)->Ball {
  if(!shiftedArgument(k,d)){return Ball(vec2f(0),1e20);}
  return bcadd(bcmul(v,bcoshm1(d)),bcmul(a,bsinh(d)),1.0);
}
fn bcoshdiff(k:Ball,v:Ball,a:Ball,d:Ball)->Ball {
  if(!shiftedArgument(k,d)){return Ball(vec2f(0),1e20);}
  return bcadd(bcmul(v,bcoshm1(d)),bcmul(a,bsinh(d)),1.0);
}
fn bexpdiff(k:Ball,v:Ball,d:Ball)->Ball {
  if(!shiftedArgument(k,d)||!(max(abs(d.z.x),abs(d.z.y))+d.r<=8.0)){return Ball(vec2f(0),1e20);}
  // exp(d)-1 = 2 exp(d/2) sinh(d/2) として、微小な差分の桁落ちを避ける。
  let half=Ball(d.z*0.5,d.r*0.5+1e-28);
  return bcmul(v,bcmul(Ball(vec2f(2.0,0),0),bcmul(bexp(half),bsinh(half))));
}
`

// 反復式の演算列から、絶対座標の軌道をまとめて進める WebAssembly を作る。一反復ごとの配列の確保と関数の呼び出しがなくなる。
// 式の形によらず同じ手順で生成し、扱えない演算や実行できない環境では null を返して従来の JS に任せる。
import { parameterOperations } from './rebasedPerturbation.mjs'

export const ORBIT = { X: 0, Y: 1, RE: 2, IM: 3, BAILOUT: 4, START_X: 5, START_Y: 6, HOME: 7, MARK_X: 8, MARK_Y: 9, CLOSEST: 10, CLOSEST_AT: 11, SINCE: 12, STATE: 13, SLOPE: 14, GATE_X: 18, GATE_Y: 19, GATE: 20 }
// 進めた後の状態。0 は指定した回数まで進んだ。
export const RESTED = 1, ESCAPED = 2, RETURNED = 3
const WORDS = 21
const F64 = 0x7c, I32 = 0x7f, VOID = 0x40

export const leb = (n) => {
  const out = []
  for (; n > 127; n >>>= 7) out.push((n & 127) | 128)
  return [...out, n]
}
export const section = (id, items) => {
  const data = [...leb(items.length), ...items.flat()]
  return [id, ...leb(data.length), ...data]
}
export const named = (name) => [name.length, ...[...name].map((c) => c.charCodeAt(0))]
export const number = (v) => [0x44, ...new Uint8Array(new Float64Array([v]).buffer)]
const get = (n) => [0x20, ...leb(n)], set = (n) => [0x21, ...leb(n)], tee = (n) => [0x22, ...leb(n)]
const [equal, less, lessEqual] = [0x61, 0x63, 0x65]
const [abs, floor, sqrt, add, subtract, multiply, divide, maximum] = [0x99, 0x9c, 0x9f, 0xa0, 0xa1, 0xa2, 0xa3, 0xa5]
const negate = 0x9a, both = 0x71, select = 0x1b, end = 0x0b

// 引数の数ごとにまとめた、JS から渡す関数。
const outside = {
  sin: Math.sin, cos: Math.cos, sinh: Math.sinh, cosh: Math.cosh, exp: Math.exp,
  logr: (x, y) => {
    const size = x * x + y * y
    return size === 0 ? 0 : Math.log(size) / 2
  },
  angle: (x, y) => (y === 0 ? (x < 0 ? Math.PI : 0) : Math.atan2(y, x)),
}
const imports = Object.keys(outside), arity = (name) => outside[name].length

// 三角関数と指数関数は、一反復に何度も現れる。JS を呼ぶ代わりに、同じ桁まで合う多項式で WebAssembly の中で求める。
// 引数の範囲を縮める計算が桁を保てないほど大きい値だけ、JS の関数に任せる。
const nearest = 0x9e, toInteger = [0xfc, 6], bits = 0xbf
export const PIECES = [1.5707963267341256, 6.077100506303966e-11, 2.0222662487959506e-21]
export const SIN = [-1 / 6, 8.33333333332248946124e-3, -1.98412698298579493134e-4, 2.75573137070700676789e-6, -2.50507602534068634195e-8, 1.58969099521155010221e-10]
export const COS = [-0.5, 4.16666666666666019037e-2, -1.38888888888741095749e-3, 2.48015872894767294178e-5, -2.75573143513906633035e-7, 2.08757232129817482790e-9, -1.13596475577881948265e-11]
const factorial = (n) => (n < 2 ? 1 : n * factorial(n - 1))
export const EXP = Array.from({ length: 14 }, (_, k) => 1 / factorial(k))
export const SINH = Array.from({ length: 9 }, (_, k) => 1 / factorial(2 * k + 1))
// v の多項式。係数は低い次数から並べる。半分ずつに分けて求めると、前の積を待つ時間が次数の対数で済む。
// powers には v の 2・4・8 乗を置く局所変数を、最後の引数には定数・読み出し・書き込み・積・和の命令を渡す。
export function polynomial(list, v, powers, { constant, read, write, times, plus }) {
  const parts = [v, ...powers], size = Math.ceil(Math.log2(list.length))
  const evaluate = (part) => {
    if (part.length === 1) return constant(part[0])
    const k = Math.ceil(Math.log2(part.length)) - 1
    return [...evaluate(part.slice(0, 2 ** k)), ...evaluate(part.slice(2 ** k)), ...read(parts[k]), ...times, ...plus]
  }
  return [...Array.from({ length: size - 1 }, (_, k) => [...read(parts[k]), ...read(parts[k]), ...times, ...write(parts[k + 1])]).flat(), ...evaluate(list)]
}
const scalar = { constant: number, read: get, write: set, times: [multiply], plus: [add] }
const native = {
  // 引数を π/2 の整数倍との差 r に直し、象限に応じて sin r か cos r を返す。
  ...Object.fromEntries(['sin', 'cos'].map((name, shift) => {
    const [x, turns, r, square, quadrant] = [0, 1, 2, 3, 6]
    return [name, [2, 5, F64, 1, I32,
      ...get(x), abs, ...number(1e5), less, 0x45, 0x04, VOID, ...get(x), 0x10, imports.indexOf(name), 0x0f, end,
      ...get(x), ...number(2 / Math.PI), multiply, nearest, ...set(turns),
      ...get(x), ...PIECES.flatMap((part) => [...get(turns), ...number(part), multiply, subtract]), ...tee(r), ...get(r), multiply, ...set(square),
      ...get(turns), ...toInteger, 0xa7, 0x41, shift, 0x6a, ...tee(quadrant), 0x41, 1, 0x71, 0x04, F64,
      ...polynomial([1, ...COS], square, [4, 5], scalar), 0x05, ...polynomial([1, ...SIN], square, [4, 5], scalar), ...get(r), multiply, end,
      ...get(quadrant), 0x41, 2, 0x71, 0x04, F64, ...number(-1), 0x05, ...number(1), end, multiply, end,
    ]]
  })),
  // 2 の整数乗を指数部に直接書き、残りを冪級数で求める。
  exp: (() => {
    const [x, turns, r] = [0, 1, 2]
    return [1, 5, F64,
      ...get(x), abs, ...number(700), less, 0x45, 0x04, VOID, ...get(x), 0x10, imports.indexOf('exp'), 0x0f, end,
      ...get(x), ...number(Math.LOG2E), multiply, nearest, ...set(turns),
      ...get(x), ...get(turns), ...number(0.6931471803691238), multiply, subtract, ...get(turns), ...number(1.9082149292705877e-10), multiply, subtract, ...set(r),
      ...polynomial(EXP, r, [3, 4, 5], scalar), ...get(turns), ...number(1023), add, ...toInteger, 0x42, 52, 0x86, bits, multiply, end]
  })(),
  cosh: [1, 1, F64, ...get(0), ...calling('exp'), ...tee(1), ...number(1), ...get(1), divide, add, ...number(0.5), multiply, end],
  // 0 の近くでは、指数関数の差で桁が落ちる。
  sinh: [1, 4, F64, ...get(0), abs, ...number(1), less, 0x04, F64,
    ...get(0), ...get(0), multiply, ...set(1), ...polynomial(SINH, 1, [2, 3, 4], scalar), ...get(0), multiply, 0x05,
    ...get(0), ...calling('exp'), ...tee(1), ...number(1), ...get(1), divide, subtract, ...number(0.5), multiply, end, end],
}
// 関数の番号は、JS から渡す関数、反復、一周期の微分、上の関数の順に並ぶ。
function calling(name) {
  const at = ['sin', 'cos', 'exp', 'cosh', 'sinh'].indexOf(name)
  return [0x10, at < 0 ? imports.indexOf(name) : imports.length + 2 + at]
}

// 演算の値をスタックに積む。at は値を置いた局所変数の番号。
function operation({ kind, a, b }, ops, at) {
  const pair = (code) => [...get(at(a)), ...get(at(b)), code]
  switch (kind) {
    case 'const': return number(a)
    case '+': return pair(add)
    case '-': return pair(subtract)
    case '*': return pair(multiply)
    case '/': return pair(divide)
    case 'max': return pair(maximum)
    case 'abs': return [...get(at(a)), abs]
    case 'test': return get(at(a))
    case 'choose':
    case 'merge': return [...get(at(b[0])), ...get(at(b[1])), ...get(at(a)), ...number(0), less, select]
    case 'hypot': return [...get(at(a)), ...get(at(a)), multiply, ...get(at(b)), ...get(at(b)), multiply, add, sqrt]
    case 'fract': return [...get(at(a)), ...get(at(a)), floor, subtract]
    case 'logr':
    case 'angle': return [...get(at(a)), ...get(at(b)), ...calling(kind)]
    case 'powr': {
      // 底が 0 のときの対数は 0 と置かれているので、べきの値はここで決める。
      const base = ops[a - 4]
      return [
        ...get(at(b)), ...number(0), equal, 0xb7,
        ...get(at(a)), ...get(at(b)), multiply, ...calling('exp'),
        ...get(at(base.a)), ...number(0), equal, ...get(at(base.b)), ...number(0), equal, both, select,
      ]
    }
    default: return imports.includes(kind) && arity(kind) === 1 ? [...get(at(a)), ...calling(kind)] : null
  }
}

// 演算の結果を引数で微分した値。px・py に入れる命令の組を返す。値はすでに at(i) にある。
function partials({ kind, a, b }, i, ops, at) {
  const [A, B, V] = [a, b, i].map((k) => (typeof k === 'number' ? get(at(k)) : null)), one = number(1)
  // 0 での値を 0 と置いた演算は、微分も 0 とする。
  const unlessZero = (test, code) => [...number(0), ...code, ...test, ...number(0), equal, select]
  const size = () => [...A, ...A, multiply, ...B, ...B, multiply, add]
  switch (kind) {
    case '+': return [one, one]
    case '-': return [one, number(-1)]
    case '*': return [B, A]
    case '/': return [[...one, ...B, divide], [...V, ...B, divide, negate]]
    case 'max': return [[...one, ...number(0), ...B, ...A, lessEqual, select], [...number(0), ...one, ...B, ...A, lessEqual, select]]
    case 'abs': return [[...one, ...number(-1), ...number(0), ...A, lessEqual, select]]
    case 'test':
    case 'fract': return [one]
    case 'hypot': return [unlessZero(V, [...A, ...V, divide]), unlessZero(V, [...B, ...V, divide])]
    case 'logr': return [unlessZero(size(), [...A, ...size(), divide]), unlessZero(size(), [...B, ...size(), divide])]
    case 'angle': return [unlessZero(size(), [...B, ...size(), divide, negate]), unlessZero(size(), [...A, ...size(), divide])]
    case 'powr': {
      const base = ops[a - 4], zero = [...get(at(base.a)), abs, ...get(at(base.b)), abs, maximum]
      return [unlessZero(zero, [...V, ...B, multiply]), unlessZero(zero, [...V, ...A, multiply])]
    }
    case 'sin': return [[...A, ...calling('cos')]]
    case 'cos': return [[...A, ...calling('sin'), negate]]
    case 'sinh': return [[...A, ...calling('cosh')]]
    case 'cosh': return [[...A, ...calling('sinh')]]
    case 'exp': return [V]
    default: return null
  }
}

// 一周期の間、点と、始めの点による微分を一緒に進める。途中で脱出すれば 0 を返す。
function buildTurn({ ops, output }, load, store) {
  const steps = 0, first = 1, count = ops.length
  const [x, y, re, im, bailout, px, py] = Array.from({ length: 7 }, (_, i) => first + i), base = first + 7, slopes = base + count
  const at = (i) => (i < 4 ? [x, y, re, im][i] : base + i - 4), tangent = (i, k) => slopes + 2 * (i < 2 ? i : i - 2) + k
  const spare = slopes + 2 * (count + 2)
  const parameters = parameterOperations(ops), still = (i) => i === 2 || i === 3 || (i > 3 && parameters[i - 4])
  const fixed = [], moving = []
  for (let j = 0; j < count; j++) {
    const op = ops[j], i = j + 4, code = [...operation(op, ops, at), ...set(at(i))]
    if (parameters[j]) {
      fixed.push(...code)
      continue
    }
    moving.push(...code)
    if (op.kind === 'const') continue
    const slope = (n, k) => (still(n) || ops[n - 4]?.kind === 'const' ? number(0) : get(tangent(n, k)))
    if (op.kind === 'choose' || op.kind === 'merge') {
      for (let k = 0; k < 2; k++) moving.push(...slope(op.b[0], k), ...slope(op.b[1], k), ...get(at(op.a)), ...number(0), less, select, ...set(tangent(i, k)))
      continue
    }
    const parts = partials(op, i, ops, at)
    if (!parts) return null
    moving.push(...parts[0], ...set(px), ...(parts[1] ? [...parts[1], ...set(py)] : []))
    for (let k = 0; k < 2; k++) moving.push(...get(px), ...slope(op.a, k), multiply, ...(parts[1] ? [...get(py), ...slope(op.b, k), multiply, add] : []), ...set(tangent(i, k)))
  }
  const result = output.flatMap((i) => [0, 1].flatMap((k) => (still(i) ? number(0) : get(tangent(i, k)))))
  const body = [
    ...load(x, ORBIT.X), ...load(y, ORBIT.Y), ...load(re, ORBIT.RE), ...load(im, ORBIT.IM), ...load(bailout, ORBIT.BAILOUT),
    ...number(1), ...set(tangent(0, 0)), ...number(1), ...set(tangent(1, 1)),
    ...fixed,
    0x02, VOID, 0x03, VOID,
    ...moving, ...result, ...set(tangent(1, 1)), ...set(tangent(1, 0)), ...set(tangent(0, 1)), ...set(tangent(0, 0)),
    ...get(at(output[0])), ...get(at(output[1])), ...set(y), ...set(x),
    ...get(x), ...get(x), multiply, ...get(y), ...get(y), multiply, add, ...get(bailout), lessEqual, 0x45, 0x04, VOID, 0x41, 0, 0x0f, end,
    ...get(steps), 0x41, 1, 0x6b, ...tee(steps), 0x0d, 0, end, end,
    ...store(ORBIT.X, get(x)), ...store(ORBIT.Y, get(y)),
    ...[tangent(0, 0), tangent(0, 1), tangent(1, 0), tangent(1, 1)].flatMap((local, k) => store(ORBIT.SLOPE + k, get(local))),
    0x41, 1, end,
  ]
  return [1, ...leb(spare - first), F64, ...body]
}

function build({ ops, output }) {
  // 0 は進める回数、1 は進めた回数。続けて、固定の値、軌道の点、作業用の値、演算の値を置く。
  const steps = 0, count = 1, first = 2
  const [x, y, re, im, bailout, startX, startY, home, markX, markY, closest, closestAt, since, nextX, nextY, size, gateX, gateY, gate] = Array.from({ length: 19 }, (_, i) => first + i)
  const base = first + 19, at = (i) => (i < 4 ? [x, y, re, im][i] : base + i - 4)
  const load = (local, word) => [0x41, 0, 0x2b, 3, ...leb(8 * word), ...set(local)]
  const store = (word, value) => [0x41, 0, ...value, 0x39, 3, ...leb(8 * word)]
  const leave = (state) => [...store(ORBIT.STATE, number(state)), 0x0c]
  const fixed = [], moving = []
  const parameters = parameterOperations(ops)
  for (let i = 0; i < ops.length; i++) {
    const code = operation(ops[i], ops, at)
    if (!code) return null
    ;(parameters[i] ? fixed : moving).push(...code, ...set(at(i + 4)))
  }
  const far = (local, from) => [...get(local), ...get(from), subtract, abs]
  const body = [
    ...load(x, ORBIT.X), ...load(y, ORBIT.Y), ...load(re, ORBIT.RE), ...load(im, ORBIT.IM), ...load(bailout, ORBIT.BAILOUT),
    ...load(startX, ORBIT.START_X), ...load(startY, ORBIT.START_Y), ...load(home, ORBIT.HOME),
    ...load(markX, ORBIT.MARK_X), ...load(markY, ORBIT.MARK_Y), ...load(closest, ORBIT.CLOSEST), ...load(closestAt, ORBIT.CLOSEST_AT), ...load(since, ORBIT.SINCE),
    ...load(gateX, ORBIT.GATE_X), ...load(gateY, ORBIT.GATE_Y), ...load(gate, ORBIT.GATE),
    ...store(ORBIT.STATE, number(0)),
    ...fixed,
    0x02, VOID, 0x03, VOID, // block / loop
    ...moving, ...get(at(output[0])), ...set(nextX), ...get(at(output[1])), ...set(nextY),
    // 同じ点に留まった。
    ...get(nextX), ...get(x), equal, ...get(nextY), ...get(y), equal, both, 0x04, VOID, ...leave(RESTED), 2, end,
    ...get(nextX), ...set(x), ...get(nextY), ...set(y),
    ...get(count), 0x41, 1, 0x6a, ...set(count),
    ...get(since), ...number(1), add, ...set(since),
    // 非数も脱出とみなす。
    ...get(x), ...get(x), multiply, ...get(y), ...get(y), multiply, add, ...get(bailout), lessEqual, 0x45, 0x04, VOID, ...leave(ESCAPED), 2, end,
    // 目印に最も近づいたときの反復数を残す。
    ...far(x, markX), ...far(y, markY), maximum, ...tee(size), ...get(closest), less, 0x04, VOID,
    ...get(size), ...number(0.5), multiply, ...set(closest), ...get(since), ...set(closestAt), end,
    ...far(x, startX), ...get(home), less, ...far(y, startY), ...get(home), less, both, 0x04, VOID, ...leave(RETURNED), 2, end,
    ...far(x, gateX), ...get(gate), less, ...far(y, gateY), ...get(gate), less, both, 0x04, VOID, ...leave(RETURNED), 2, end,
    ...get(count), ...get(steps), 0x48, 0x0d, 0, end, end,
    ...store(ORBIT.X, get(x)), ...store(ORBIT.Y, get(y)), ...store(ORBIT.CLOSEST, get(closest)), ...store(ORBIT.CLOSEST_AT, get(closestAt)), ...store(ORBIT.SINCE, get(since)),
    ...get(count), end,
  ]
  const turn = buildTurn({ ops, output }, load, store)
  if (!turn) return null
  const code = [2, 1, I32, ...leb(base - first + ops.length), F64, ...body]
  return Uint8Array.from([
    0, 97, 115, 109, 1, 0, 0, 0,
    ...section(1, [[0x60, 1, I32, 1, I32], [0x60, 1, F64, 1, F64], [0x60, 2, F64, F64, 1, F64]]),
    ...section(2, imports.map((name) => [...named('f'), ...named(name), 0, arity(name)])),
    ...section(3, [[0], [0], ...Object.keys(native).map(() => [1])]),
    ...section(5, [[0, 1]]),
    ...section(7, [[...named('m'), 2, 0], [...named('p'), 0, imports.length], [...named('t'), 0, imports.length + 1], ...Object.keys(native).map((name, k) => [...named(name), 0, imports.length + 2 + k])]),
    ...section(10, [code, turn, ...Object.values(native)].map((data) => [...leb(data.length), ...data])),
  ])
}

// 作り直すと実行環境の最適化も始めからになるので、同じ演算列には同じものを返す。続けて使えるのは一つの軌道だけ。
const compiled = new WeakMap()
export function compileOrbit(program) {
  if (!compiled.has(program)) compiled.set(program, compile(program))
  return compiled.get(program)
}

// 特殊関数の級数は参照の近くでしか合わないので、軌道そのものは進められない。
const codeOf = (program) => (program.special || program.converge ? null : build(program))
// 実際には作らずに、式がこの方法に合うかどうかだけを調べる。公開ページの本体では WebAssembly を作れないが、Worker では作れる。
export function canCompileOrbit(program) {
  try {
    return !!codeOf(program)
  } catch {
    return false
  }
}

// 一反復の重さの目安。z²+c を 1 とする。
export const orbitWeight = ({ ops }) => Math.max(1, ops.length / 10) + 2 * ops.filter(({ kind }) => imports.includes(kind)).length

function compile(program) {
  try {
    const code = codeOf(program)
    if (!code) return null
    const { m, p, t, ...functions } = new WebAssembly.Instance(new WebAssembly.Module(code), { f: outside }).exports
    return { words: new Float64Array(m.buffer, 0, WORDS), run: p, turn: t, functions, weight: orbitWeight(program) }
  } catch {
    return null
  }
}

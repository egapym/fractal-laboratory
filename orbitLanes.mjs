// 反復式の演算列から、複数の軌道を同時に進める WebAssembly（SIMD）を作る。一本の軌道は前の値を待つ時間が大半なので、
// 並べて進めると、一本分とほぼ同じ時間で済む。扱えない演算や実行できない環境では null を返す。
import { COS, EXP, leb, named, number, PIECES, polynomial, section, SIN, SINH } from './orbitWasm.mjs'
import { parameterOperations } from './rebasedPerturbation.mjs'

const GROUPS = 4
export const LANES = 2 * GROUPS
const V128 = 0x7b, I32 = 0x7f, VOID = 0x40, end = 0x0b
const get = (n) => [0x20, ...leb(n)], set = (n) => [0x21, ...leb(n)]
const simd = (code) => [0xfd, ...leb(code)]
const [equal, less, lessEqual, atLeast] = [71, 73, 75, 76].map(simd), [not, and, or, exclusiveOr, choose] = [77, 78, 80, 81, 82].map(simd)
const [floor, nearest, absolute, negate, sqrt, add, subtract, multiply, divide, maximum] = [117, 148, 236, 237, 239, 240, 241, 242, 243, 245].map(simd)
const shift = simd(203)
const fill = (v) => [...number(v), ...simd(20)]
const vector = { constant: fill, read: get, write: set, times: multiply, plus: add }
// これより大きい引数では、範囲を縮める計算の桁が足りない。その軌道は一本ずつの計算に任せる。
const TURN_LIMIT = 1e5, POWER_LIMIT = 700

// 一組の軌道の演算を並べる。同じ引数の三角関数や指数関数では、範囲を縮めた値を使い回す。
function translate(ops, at, spare, doubt) {
  const reduced = new Map(), fresh = () => spare.next++
  const once = (key, build) => {
    if (!reduced.has(key)) reduced.set(key, build())
    return reduced.get(key)
  }
  const watch = (a, limit) => [...get(doubt), ...get(at(a)), ...absolute, ...fill(limit), ...less, ...not, ...or, ...set(doubt)]
  const angle = (a, code) => once(`turn${a}`, () => {
    const [turns, r, square, quarter, sine, cosine] = Array.from({ length: 6 }, fresh), powers = [fresh(), fresh()]
    code.push(...watch(a, TURN_LIMIT),
      ...get(at(a)), ...fill(2 / Math.PI), ...multiply, ...nearest, ...set(turns),
      ...get(at(a)), ...PIECES.flatMap((part) => [...get(turns), ...fill(part), ...multiply, ...subtract]), ...set(r),
      ...get(r), ...get(r), ...multiply, ...set(square),
      ...get(turns), ...get(turns), ...fill(0.25), ...multiply, ...floor, ...fill(4), ...multiply, ...subtract, ...set(quarter),
      ...polynomial([1, ...SIN], square, powers, vector), ...get(r), ...multiply, ...set(sine), ...polynomial([1, ...COS], square, powers, vector), ...set(cosine))
    return { quarter, sine, cosine }
  })
  const power = (a, code) => once(`power${a}`, () => {
    const [turns, r, value] = Array.from({ length: 3 }, fresh), powers = [fresh(), fresh(), fresh()]
    code.push(...watch(a, POWER_LIMIT),
      ...get(at(a)), ...fill(Math.LOG2E), ...multiply, ...nearest, ...set(turns),
      ...get(at(a)), ...get(turns), ...fill(0.6931471803691238), ...multiply, ...subtract, ...get(turns), ...fill(1.9082149292705877e-10), ...multiply, ...subtract, ...set(r),
      // 整数を仮数の末尾に置いてから、指数部へ移す。
      ...polynomial(EXP, r, powers, vector), ...get(turns), ...fill(2 ** 52 * 1.5 + 1023), ...add, 0x41, 52, ...shift, ...multiply, ...set(value))
    return value
  })
  const sign = [...fill(-0)]
  return ({ kind, a, b }, i) => {
    const code = [], pair = (op) => [...get(at(a)), ...get(at(b)), ...op]
    const value = (() => {
      switch (kind) {
        case 'const': return fill(a)
        case '+': return pair(add)
        case '-': return pair(subtract)
        case '*': return pair(multiply)
        case '/': return pair(divide)
        case 'max': return pair(maximum)
        case 'abs': return [...get(at(a)), ...absolute]
        case 'test': return get(at(a))
        case 'choose':
        case 'merge': return [...get(at(b[0])), ...get(at(b[1])), ...get(at(a)), ...fill(0), ...less, ...choose]
        case 'hypot': return [...get(at(a)), ...get(at(a)), ...multiply, ...get(at(b)), ...get(at(b)), ...multiply, ...add, ...sqrt]
        case 'fract': return [...get(at(a)), ...get(at(a)), ...floor, ...subtract]
        case 'sin':
        case 'cos': {
          const { quarter, sine, cosine } = angle(a, code), shifted = kind === 'cos'
          // 象限が奇数なら正弦と余弦を入れ替え、後半の象限では符号を変える。
          const odd = [...get(quarter), ...fill(1), ...equal, ...get(quarter), ...fill(3), ...equal, ...or]
          const minus = shifted ? [...get(quarter), ...fill(1), ...equal, ...get(quarter), ...fill(2), ...equal, ...or] : [...get(quarter), ...fill(2), ...atLeast]
          return [...get(shifted ? sine : cosine), ...get(shifted ? cosine : sine), ...odd, ...choose, ...minus, ...sign, ...and, ...exclusiveOr]
        }
        case 'exp': return get(power(a, code))
        case 'cosh':
        case 'sinh': {
          const e = power(a, code), wide = [...get(e), ...fill(1), ...get(e), ...divide, ...(kind === 'cosh' ? add : subtract), ...fill(0.5), ...multiply]
          if (kind === 'cosh') return wide
          const square = fresh(), powers = [fresh(), fresh(), fresh()]
          code.push(...get(at(a)), ...get(at(a)), ...multiply, ...set(square))
          return [...polynomial(SINH, square, powers, vector), ...get(at(a)), ...multiply, ...wide, ...get(at(a)), ...absolute, ...fill(1), ...less, ...choose]
        }
        default: return null
      }
    })()
    return value && [...code, ...value, ...set(at(i))]
  }
}

function build({ ops, output }, groups) {
  const steps = 0, bailout = 1, spare = { next: 2 }
  const parameters = parameterOperations(ops), fixed = [], moving = [], before = [], after = []
  for (let g = 0; g < groups; g++) {
    const [x, y, re, im, doubt] = Array.from({ length: 5 }, () => spare.next++), base = spare.next
    spare.next += ops.length
    const at = (i) => (i < 4 ? [x, y, re, im][i] : base + i - 4), emit = translate(ops, at, spare, doubt)
    ;[x, y, re, im].forEach((local, k) => before.push(0x41, 0, ...simd(0), 3, ...leb(8 * (LANES * k + 2 * g)), ...set(local)))
    // 定数の項の計算で桁が足りない軌道は、始めから印が付く。
    for (let j = 0; j < ops.length; j++) {
      const code = emit(ops[j], j + 4)
      if (!code) return null
      ;(parameters[j] ? fixed : moving).push(...code)
    }
    const swap = spare.next++
    moving.push(...get(at(output[0])), ...set(swap), ...get(at(output[1])), ...set(y), ...get(swap), ...set(x),
      ...get(doubt), ...get(x), ...get(x), ...multiply, ...get(y), ...get(y), ...multiply, ...add, ...get(bailout), ...lessEqual, ...not, ...or, ...set(doubt))
    ;[x, y].forEach((local, k) => after.push(0x41, 0, ...get(local), ...simd(11), 3, ...leb(8 * (LANES * k + 2 * g))))
    after.push(0x41, 0, ...get(doubt), ...simd(11), 3, ...leb(8 * (LANES * 4 + 2 * g)))
  }
  const body = [
    0x41, 0, ...simd(10), 3, ...leb(8 * LANES * 5), ...set(bailout), ...before, ...fixed,
    0x03, VOID, ...moving, ...get(steps), 0x41, 1, 0x6b, 0x22, steps, 0x0d, 0, end, ...after, end,
  ]
  const code = [1, ...leb(spare.next - 1), V128, ...body]
  return Uint8Array.from([
    0, 97, 115, 109, 1, 0, 0, 0,
    ...section(1, [[0x60, 1, I32, 0]]), ...section(3, [[0]]), ...section(5, [[0, 1]]),
    ...section(7, [[...named('m'), 2, 0], [...named('p'), 0, 0]]), ...section(10, [[...leb(code.length), ...code]]),
  ])
}

const compiled = [new WeakMap(), new WeakMap()]
// run(steps) は、置かれた LANES 本の軌道を steps 反復進める。途中で一度でも範囲を出た軌道には doubt に印が付く。
// single では始めの一組だけを進める。軌道が一本だけ残ったときは、この方が待ち時間が短い。
export function compileLanes(program, single = false) {
  const cache = compiled[Number(single)]
  if (!cache.has(program)) cache.set(program, compile(program, single ? 1 : GROUPS))
  return cache.get(program)
}

function compile(program, groups) {
  try {
    const code = program.special || program.converge ? null : build(program, groups)
    if (!code) return null
    const { m, p } = new WebAssembly.Instance(new WebAssembly.Module(code)).exports
    const words = (k, length = LANES) => new Float64Array(m.buffer, 8 * LANES * k, length)
    return { x: words(0), y: words(1), re: words(2), im: words(3), doubt: new Uint32Array(m.buffer, 8 * LANES * 4, 2 * LANES), bailout: words(5, 1), run: p }
  } catch {
    return null
  }
}

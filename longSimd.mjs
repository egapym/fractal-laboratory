// 長い桁の乗算に使う FFT（longComplex.mjs）を、WebAssembly の SIMD で二つの複素数ずつ進める。
// WebAssembly を作れない環境では null を返し、呼び出し側は同じ計算を JavaScript で行う。
import { leb, named, section } from './orbitWasm.mjs'

const I32 = 0x7f,
  V128 = 0x7b,
  VOID = 0x40,
  end = 0x0b
const get = (n) => [0x20, ...leb(n)],
  set = (n) => [0x21, ...leb(n)],
  tee = (n) => [0x22, ...leb(n)]
const simd = (code) => [0xfd, ...leb(code)]
const two = (code) => (a, b) => [...a, ...b, ...simd(code)]
const plus = two(240),
  minus = two(241),
  times = two(242)
// 積和を一つの命令で行う。丸めが一度で済む。対応しない環境では、別々に計算する。
let fused = true
const plusTimes = (a, b, c) => (fused ? [...a, ...b, ...c, ...simd(263)] : plus(times(a, b), c)),
  minusTimes = (a, b, c) => (fused ? [...a, ...b, ...c, ...simd(264)] : minus(c, times(a, b)))
const nearest = (a) => [...a, ...simd(148)],
  larger = two(245),
  opposite = (a) => [...a, ...simd(237)],
  magnitude = (a) => [...a, ...simd(236)]
const half = (v) => [...simd(12), ...new Uint8Array(new Float64Array([v, v]).buffer)]
// 二つの v128 から、四つの f64 の番号で二つを選ぶ。
const pick = (a, b, i, j) => [
  ...a,
  ...b,
  ...simd(13),
  ...[i, j].flatMap((k) => Array.from({ length: 8 }, (_, n) => 8 * k + n)),
]
const load = (at, offset) => [...get(at), ...simd(0), 3, ...leb(offset)]
const store = (at, offset, value) => [...get(at), ...value, ...simd(11), 3, ...leb(offset)]
const step = (at, by) => [...get(at), 0x41, ...signed(by), 0x6a, ...set(at)]
const sum = (a, b) => [...get(a), ...get(b), 0x6a]
// i32.const の符号つきの値。
const signed = (v) => {
  const out = []
  for (; v > 63; v >>= 7) out.push((v & 127) | 128)
  return [...out, v]
}

// 名前でローカル変数を割り当てる。初めの引数は i32 で、そのほかは初めて使ったときに v128 として加える。
function makeLocals(names, integers) {
  const all = [...names, ...integers],
    first = all.length
  const id = (name) => {
    if (!all.includes(name)) all.push(name)
    return all.indexOf(name)
  }
  const code = (body) => {
    const bytes = [2, ...leb(integers.length), I32, ...leb(all.length - first), V128, ...body, end]
    return [...leb(bytes.length), ...bytes]
  }
  return { id, code, v: (name) => get(id(name)), put: (name, value) => [...value, ...set(id(name))] }
}
// 変換の途中では、隣り合う二つの複素数を、実部の組と虚部の組に分けたまま置く。
const read = (L, at, re, im) => [...load(at, 0), ...set(L.id(re)), ...load(at, 16), ...set(L.id(im))]
const write = (L, at, re, im) => [...L.put('u', re), ...store(at, 16, im), ...store(at, 0, L.v('u'))]
// 実部と虚部を交互に並べた列との読み書き。
const readPairs = (L, at, re, im) => [
  ...load(at, 0),
  ...set(L.id('u')),
  ...load(at, 16),
  ...set(L.id('w')),
  ...pick(L.v('u'), L.v('w'), 0, 2),
  ...set(L.id(re)),
  ...pick(L.v('u'), L.v('w'), 1, 3),
  ...set(L.id(im)),
]
const writePairs = (L, at, re, im) => [
  ...L.put('u', re),
  ...L.put('w', im),
  ...store(at, 0, pick(L.v('u'), L.v('w'), 0, 2)),
  ...store(at, 16, pick(L.v('u'), L.v('w'), 1, 3)),
]
const loop = (body, at, limit) => [0x03, VOID, ...body, ...get(at), ...get(limit), 0x49, 0x0d, 0, end]

// (re, im)·(c, s)。inverse なら、その共役を掛ける。
const turned = (re, im, c, s, inverse) =>
  inverse
    ? [plusTimes(im, s, times(re, c)), minusTimes(re, s, times(im, c))]
    : [minusTimes(im, s, times(re, c)), plusTimes(re, s, times(im, c))]

// 区画ごとに、四分の一ずつ離れた四点をまとめて進める。p から limit までの区画を続けて処理する。last なら、元の並びに戻して書く。
// columns なら、一つの区画の p から limit までの列だけを進める。upper なら、さらに後ろの半分だけを書く。
function pass(inverse, { last = false, columns = false, upper = false } = {}) {
  const L = makeLocals(['p', 'limit', 's', 'table'], ['edge', 't', 'p1', 'p2', 'p3']),
    { v, put, id } = L
  const [p, p1, p2, p3, t] = ['p', 'p1', 'p2', 'p3', 't'].map(id)
  const factor = (k) => [load(t, 32 * k), load(t, 32 * k + 16)]
  // 順変換では (re, im)·(c, s)、逆変換では、その共役を掛ける。
  const turn = (re, im, k) => {
    const [c, s] = factor(k)
    return turned(re, im, c, s, inverse)
  }
  const both = (names, values) => names.flatMap((name, k) => put(name, values[k]))
  const inputs = [
    ...read(L, p, 'ar', 'ai'),
    ...read(L, p1, 'br', 'bi'),
    ...read(L, p2, 'cr', 'ci'),
    ...read(L, p3, 'dr', 'di'),
  ]
  const place = last ? writePairs : write
  const around = (e, g, k, m) => [
    // e ± k と、g ± i·m の四つ。
    ...(upper ? [] : place(L, p, plus(v(e + 'r'), v(k + 'r')), plus(v(e + 'i'), v(k + 'i')))),
    ...place(L, p2, minus(v(e + 'r'), v(k + 'r')), minus(v(e + 'i'), v(k + 'i'))),
    ...(upper ? [] : place(L, p1, minus(v(g + 'r'), v(m + 'i')), plus(v(g + 'i'), v(m + 'r')))),
    ...place(L, p3, plus(v(g + 'r'), v(m + 'i')), minus(v(g + 'i'), v(m + 'r'))),
  ]
  const pairUp = (x, y, a, b) =>
    ['r', 'i'].flatMap((k) => [...put(x + k, plus(v(a + k), v(b + k))), ...put(y + k, minus(v(a + k), v(b + k)))])
  const body = inverse
    ? [
        ...both(['xr', 'xi'], turn(v('br'), v('bi'), 1)),
        ...both(['yr', 'yi'], turn(v('cr'), v('ci'), 0)),
        ...both(['zr', 'zi'], turn(v('dr'), v('di'), 2)),
        ...pairUp('e', 'g', 'a', 'x'),
        ...pairUp('k', 'm', 'y', 'z'),
        ...around('e', 'g', 'k', 'm'),
      ]
    : [
        ...pairUp('e', 'g', 'a', 'c'),
        ...pairUp('k', 'm', 'b', 'd'),
        ...write(L, p, plus(v('er'), v('kr')), plus(v('ei'), v('ki'))),
        ...both(['xr', 'xi'], [minus(v('er'), v('kr')), minus(v('ei'), v('ki'))]),
        ...write(L, p1, ...turn(v('xr'), v('xi'), 1)),
        ...both(['yr', 'yi'], [plus(v('gr'), v('mi')), minus(v('gi'), v('mr'))]),
        ...write(L, p2, ...turn(v('yr'), v('yi'), 0)),
        ...both(['zr', 'zi'], [minus(v('gr'), v('mi')), plus(v('gi'), v('mr'))]),
        ...write(L, p3, ...turn(v('zr'), v('zi'), 2)),
      ]
  const s = id('s'),
    edge = id('edge')
  const block = [
    ...sum(p, s),
    ...(columns ? [] : tee(edge)),
    ...tee(p1),
    ...get(s),
    0x6a,
    ...tee(p2),
    ...get(s),
    0x6a,
    ...set(p3),
    ...get(id('table')),
    ...set(t),
    ...loop([...inputs, ...body, ...[p, p1, p2, p3].flatMap((at) => step(at, 32)), ...step(t, 96)], p, columns ? id('limit') : edge),
  ]
  return L.code(columns ? block : loop([...block, ...get(p3), ...set(p)], p, id('limit')))
}

// 長さ 4 と 2 の区画。回転の係数が要らない。
function shortPass(kind) {
  const L = makeLocals(['p', 'limit'], []),
    { v, put, id } = L,
    p = id('p'),
    signs = [...simd(12), ...new Uint8Array(new Float64Array([1, -1]).buffer)]
  // x の初めの値に、y の次の値を足したものと、引いたものの組。
  const ends = (x, y = x) => plusTimes(pick(v(y), v(y), 1, 1), signs, pick(v(x), v(x), 0, 0)),
    turnedEnds = (x, y) => minusTimes(pick(v(y), v(y), 1, 1), signs, pick(v(x), v(x), 0, 0))
  const body = {
    pairs: () => [...read(L, p, 'ar', 'ai'), ...write(L, p, ends('ar'), ends('ai')), ...step(p, 32)],
    forward: () => [
      ...read(L, p, 'ar', 'ai'),
      ...load(p, 32),
      ...set(id('br')),
      ...load(p, 48),
      ...set(id('bi')),
      ...['r', 'i'].flatMap((k) => [...put('s' + k, plus(v('a' + k), v('b' + k))), ...put('d' + k, minus(v('a' + k), v('b' + k)))]),
      ...write(L, p, ends('sr'), ends('si')),
      ...store(p, 32, ends('dr', 'di')),
      ...store(p, 48, turnedEnds('di', 'dr')),
      ...step(p, 64),
    ],
    inverse: () => [
      ...read(L, p, 'ar', 'ai'),
      ...load(p, 32),
      ...set(id('br')),
      ...load(p, 48),
      ...set(id('bi')),
      ...['ar', 'ai', 'br', 'bi'].flatMap((name) => put('e' + name, ends(name))),
      // 二つ目の値だけに i を掛ける。
      ...put('kr', pick(v('ebr'), opposite(v('ebi')), 0, 3)),
      ...put('ki', pick(v('ebi'), v('ebr'), 0, 3)),
      ...write(L, p, plus(v('ear'), v('kr')), plus(v('eai'), v('ki'))),
      ...store(p, 32, minus(v('ear'), v('kr'))),
      ...store(p, 48, minus(v('eai'), v('ki'))),
      ...step(p, 64),
    ],
  }[kind]()
  return L.code(loop(body, p, id('limit')))
}

// 長さが 3 の倍数のときだけ、初め（逆変換では最後）に一度行う。順変換では、後ろの三分の一が 0 の列 from を読む。
// p から limit までの列を進める。upper なら、前の三分の一を書かない。
function thirdPass(inverse, upper = false) {
  const L = makeLocals(['from', 'p', 's', 'table', 'limit'], ['p1', 'p2', 'from1']),
    { v, put, id } = L,
    [from, p, p1, p2, t, s, from1] = ['from', 'p', 'p1', 'p2', 'table', 's', 'from1'].map(id)
  const factor = (k) => [load(t, 32 * k), load(t, 32 * k + 16)],
    parts = ['r', 'i']
  const turn = (name, k) => {
    const [c, q] = factor(k)
    return turned(v(name + 'r'), v(name + 'i'), c, q, inverse)
  }
  const spun = (from, to, k) => turn(from, k).flatMap((value, i) => put(to + parts[i], value))
  const mix = parts.flatMap((k) => [
    ...put('s' + k, plus(v('x' + k), v('y' + k))),
    ...put('d' + k, times(minus(v('x' + k), v('y' + k)), half(Math.sqrt(3) / 2))),
    ...put('h' + k, minusTimes(v('s' + k), half(0.5), v('a' + k))),
  ])
  const first = [plus(v('ar'), v('sr')), plus(v('ai'), v('si'))]
  // h ∓ i·d。
  const low = [plus(v('hr'), v('di')), minus(v('hi'), v('dr'))],
    high = [minus(v('hr'), v('di')), plus(v('hi'), v('dr'))]
  const body = inverse
    ? [
        ...read(L, p, 'ar', 'ai'),
        ...read(L, p1, 'br', 'bi'),
        ...read(L, p2, 'cr', 'ci'),
        ...spun('b', 'x', 0),
        ...spun('c', 'y', 1),
        ...mix,
        ...(upper ? [] : writePairs(L, p, ...first)),
        ...writePairs(L, p1, ...high),
        ...writePairs(L, p2, ...low),
      ]
    : [
        ...readPairs(L, from, 'ar', 'ai'),
        ...readPairs(L, from1, 'sr', 'si'),
        ...parts.flatMap((k) => [
          ...put('d' + k, times(v('s' + k), half(Math.sqrt(3) / 2))),
          ...put('h' + k, minusTimes(v('s' + k), half(0.5), v('a' + k))),
        ]),
        ...write(L, p, ...first),
        ...low.flatMap((value, i) => put('b' + parts[i], value)),
        ...high.flatMap((value, i) => put('c' + parts[i], value)),
        ...write(L, p1, ...turn('b', 0)),
        ...write(L, p2, ...turn('c', 1)),
        ...step(from, 32),
        ...step(from1, 32),
      ]
  return L.code([
    ...sum(from, s),
    ...set(from1),
    ...sum(p, s),
    ...tee(p1),
    ...get(s),
    0x6a,
    ...set(p2),
    ...loop(
      [...body, ...[p, p1, p2].flatMap((at) => step(at, 32)), ...step(t, 64)],
      p,
      id('limit'),
    ),
  ])
}

// 変換した値の積 a·b を、out に書くか、足すか、引く。
function product(kind) {
  const L = makeLocals(['out', 'a', 'b', 'limit'], []),
    { v, put, id } = L,
    [out, a, b] = ['out', 'a', 'b'].map(id)
  const join = kind === 'add' ? plus : minus
  const held = kind === 'set' ? [] : read(L, out, 'or', 'oi')
  const result = (name, value) => (kind === 'set' ? value : join(v(name), value))
  return L.code(
    loop(
      [
        ...read(L, a, 'ar', 'ai'),
        ...read(L, b, 'br', 'bi'),
        ...held,
        ...put('pr', minusTimes(v('ai'), v('bi'), times(v('ar'), v('br')))),
        ...put('pi', plusTimes(v('ai'), v('br'), times(v('ar'), v('bi')))),
        ...write(L, out, result('or', v('pr')), result('oi', v('pi'))),
        ...[out, a, b].flatMap((at) => step(at, 32)),
      ],
      out,
      id('limit'),
    ),
  )
}

// 後ろの半分が 0 の列 from を変換する、初めの一回。四分の一ずつ離れた四点のうち、二点だけを読む。
function openingPass() {
  const L = makeLocals(['from', 'p', 's', 'table', 'limit'], ['from1', 'p1', 'p2', 'p3']),
    { v, put, id } = L,
    [from, p, s, t, from1, p1, p2, p3] = ['from', 'p', 's', 'table', 'from1', 'p1', 'p2', 'p3'].map(id)
  const factor = (k) => [load(t, 32 * k), load(t, 32 * k + 16)]
  const turn = (re, im, k) => turned(...[re, im].map(v), ...factor(k), false)
  return L.code([
    ...sum(from, s),
    ...set(from1),
    ...sum(p, s),
    ...tee(p1),
    ...get(s),
    0x6a,
    ...tee(p2),
    ...get(s),
    0x6a,
    ...set(p3),
    ...loop(
      [
        ...readPairs(L, from, 'ar', 'ai'),
        ...readPairs(L, from1, 'br', 'bi'),
        ...write(L, p, plus(v('ar'), v('br')), plus(v('ai'), v('bi'))),
        ...put('xr', minus(v('ar'), v('br'))),
        ...put('xi', minus(v('ai'), v('bi'))),
        ...write(L, p1, ...turn('xr', 'xi', 1)),
        ...put('yr', plus(v('ar'), v('bi'))),
        ...put('yi', minus(v('ai'), v('br'))),
        ...write(L, p2, ...turn('yr', 'yi', 0)),
        ...put('zr', minus(v('ar'), v('bi'))),
        ...put('zi', plus(v('ai'), v('br'))),
        ...write(L, p3, ...turn('zr', 'zi', 2)),
        ...[from, from1, p, p1, p2, p3].flatMap((at) => step(at, 32)),
        ...step(t, 96),
      ],
      p,
      id('limit'),
    ),
  ])
}

// 桁を繰り上げるときに使う値の、box からの位置。初めの四つは設定、残りは途中の状態。
export const BOX = { scale: 0, per: 16, base: 32, by: 48, worst: 64, middle: 80, high: 96, higher: 112, carried: 128, size: 144 }
// 逆変換した値を整数へ丸め、桁に直す。一つの値を三桁に分けて隣の桁へ足すので、繰り上がりの連鎖を待たない。
// 桁は、符号つきの範囲を高々 2 だけ越える。最も上の桁は含めない。extra があれば、その桁も足す。
function settling(extra) {
  const L = makeLocals(['from', 'to', 'limit', 'box', 'extra'], []),
    { v, put, id } = L,
    [from, to, box, more] = ['from', 'to', 'box', 'extra'].map(id),
    states = ['worst', 'middle', 'high', 'higher', 'carried']
  return L.code([
    ...['scale', 'per', 'base', 'by', ...states].flatMap((name) => put(name, load(box, BOX[name]))),
    ...loop(
      [
        ...put('a', times(load(from, 0), v('scale'))),
        ...put('r', nearest(v('a'))),
        ...put('worst', larger(v('worst'), magnitude(minus(v('a'), v('r'))))),
        ...put('r', times(v('r'), v('by'))),
        ...(extra ? put('r', plus(v('r'), load(more, 0))) : []),
        ...put('q', nearest(times(v('r'), v('per')))),
        ...put('s', plus(plus(minusTimes(v('q'), v('base'), v('r')), v('middle')), v('higher'))),
        ...put('higher', v('high')),
        ...put('high', nearest(times(v('q'), v('per')))),
        ...put('middle', minusTimes(v('high'), v('base'), v('q'))),
        ...put('c', nearest(times(v('s'), v('per')))),
        ...store(to, 0, plus(minusTimes(v('c'), v('base'), v('s')), v('carried'))),
        ...put('carried', v('c')),
        ...[from, to, ...(extra ? [more] : [])].flatMap((at) => step(at, 16)),
      ],
      from,
      id('limit'),
    ),
    ...states.flatMap((name) => store(box, BOX[name], v(name))),
  ])
}

// 桁ごとの和 a + by·b を、繰り上げながら to に書く。
function adding() {
  const L = makeLocals(['a', 'to', 'limit', 'box', 'b'], []),
    { v, put, id } = L,
    [a, to, box, b] = ['a', 'to', 'box', 'b'].map(id)
  return L.code([
    ...['per', 'base', 'by', 'carried'].flatMap((name) => put(name, load(box, BOX[name]))),
    ...loop(
      [
        ...put('s', plusTimes(load(b, 0), v('by'), load(a, 0))),
        ...put('c', nearest(times(v('s'), v('per')))),
        ...store(to, 0, plus(minusTimes(v('c'), v('base'), v('s')), v('carried'))),
        ...put('carried', v('c')),
        ...[a, to, b].flatMap((at) => step(at, 16)),
      ],
      a,
      id('limit'),
    ),
    ...store(box, BOX.carried, v('carried')),
  ])
}

const KERNELS = [
  ['f', 4, () => pass(false)],
  ['i', 4, () => pass(true)],
  ['k', 4, () => pass(false, { columns: true })],
  ['l', 4, () => pass(true, { columns: true })],
  ['w', 4, () => pass(true, { last: true, columns: true })],
  ['x', 4, () => pass(true, { last: true, columns: true, upper: true })],
  ['g', 2, () => shortPass('forward')],
  ['j', 2, () => shortPass('inverse')],
  ['t', 2, () => shortPass('pairs')],
  ['u', 5, () => thirdPass(false)],
  ['v', 5, () => thirdPass(true)],
  ['y', 5, () => thirdPass(true, true)],
  ['q', 4, () => product('set')],
  ['a', 4, () => product('add')],
  ['s', 4, () => product('subtract')],
  ['h', 5, openingPass],
  ['z', 5, () => settling(false)],
  ['e', 5, () => settling(true)],
  ['c', 5, adding],
]
const COUNTS = [2, 4, 5]
let compiled
function kernelModule() {
  const type = (count) => [0x60, ...leb(count), ...Array(count).fill(I32), 0]
  return new WebAssembly.Module(
    Uint8Array.from([
      0,
      97,
      115,
      109,
      1,
      0,
      0,
      0,
      ...section(1, COUNTS.map(type)),
      ...section(2, [[...named('e'), ...named('m'), 2, 0, 1]]),
      ...section(
        3,
        KERNELS.map(([, count]) => [COUNTS.indexOf(count)]),
      ),
      ...section(
        7,
        KERNELS.map(([name], i) => [...named(name), 0, i]),
      ),
      ...section(
        10,
        KERNELS.map(([, , build]) => build()),
      ),
    ]),
  )
}

function compile() {
  try {
    return kernelModule()
  } catch {
    fused = false
    return kernelModule()
  }
}

const PAGE = 2 ** 16
/** 大きさが size バイトの記憶域を持つ計算の道具。 */
export function createKernels(size) {
  try {
    compiled ??= compile()
    const memory = new WebAssembly.Memory({ initial: Math.ceil(size / PAGE) })
    return { buffer: memory.buffer, ...new WebAssembly.Instance(compiled, { e: { m: memory } }).exports }
  } catch {
    return null
  }
}

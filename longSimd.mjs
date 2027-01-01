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
// 隣り合う二つの複素数を、実部の組と虚部の組に分けて読む。書くときは元の並びに戻す。
const read = (L, at, re, im) => [
  ...load(at, 0),
  ...set(L.id('u')),
  ...load(at, 16),
  ...set(L.id('w')),
  ...pick(L.v('u'), L.v('w'), 0, 2),
  ...set(L.id(re)),
  ...pick(L.v('u'), L.v('w'), 1, 3),
  ...set(L.id(im)),
]
const write = (L, at, re, im) => [
  ...L.put('u', re),
  ...L.put('w', im),
  ...store(at, 0, pick(L.v('u'), L.v('w'), 0, 2)),
  ...store(at, 16, pick(L.v('u'), L.v('w'), 1, 3)),
]
const loop = (body, at, limit) => [0x03, VOID, ...body, ...get(at), ...get(limit), 0x49, 0x0d, 0, end]

// 区画ごとに、四分の一ずつ離れた四点をまとめて進める。p から limit までの区画を続けて処理する。
function pass(inverse) {
  const L = makeLocals(['p', 'limit', 's', 'table'], ['edge', 't', 'p1', 'p2', 'p3']),
    { v, put, id } = L
  const [p, p1, p2, p3, t] = ['p', 'p1', 'p2', 'p3', 't'].map(id)
  const factor = (k) => [load(t, 32 * k), load(t, 32 * k + 16)]
  // 順変換では (re, im)·(c, s)、逆変換では、その共役を掛ける。
  const turn = (re, im, k) => {
    const [c, s] = factor(k),
      one = [times(re, c), times(im, s)],
      other = [times(im, c), times(re, s)]
    return inverse ? [plus(...one), minus(...other)] : [minus(...one), plus(...other)]
  }
  const both = (names, values) => names.flatMap((name, k) => put(name, values[k]))
  const inputs = [
    ...read(L, p, 'ar', 'ai'),
    ...read(L, p1, 'br', 'bi'),
    ...read(L, p2, 'cr', 'ci'),
    ...read(L, p3, 'dr', 'di'),
  ]
  const around = (e, g, k, m) => [
    // e ± k と、g ± i·m の四つ。
    ...write(L, p, plus(v(e + 'r'), v(k + 'r')), plus(v(e + 'i'), v(k + 'i'))),
    ...write(L, p2, minus(v(e + 'r'), v(k + 'r')), minus(v(e + 'i'), v(k + 'i'))),
    ...write(L, p1, minus(v(g + 'r'), v(m + 'i')), plus(v(g + 'i'), v(m + 'r'))),
    ...write(L, p3, plus(v(g + 'r'), v(m + 'i')), minus(v(g + 'i'), v(m + 'r'))),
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
  return L.code(
    loop(
      [
        ...sum(p, s),
        ...tee(edge),
        ...tee(p1),
        ...get(s),
        0x6a,
        ...tee(p2),
        ...get(s),
        0x6a,
        ...set(p3),
        ...get(id('table')),
        ...set(t),
        ...loop([...inputs, ...body, ...[p, p1, p2, p3].flatMap((at) => step(at, 32)), ...step(t, 96)], p, edge),
        ...get(p3),
        ...set(p),
      ],
      p,
      id('limit'),
    ),
  )
}

// 長さ 4 と 2 の区画。回転の係数が要らないので、複素数を一つずつ進める。
function shortPass(kind) {
  const L = makeLocals(['p', 'limit'], []),
    { v, put, id } = L,
    p = id('p')
  if (kind === 'pairs') {
    return L.code(
      loop(
        [
          ...put('a', load(p, 0)),
          ...put('b', load(p, 16)),
          ...store(p, 0, plus(v('a'), v('b'))),
          ...store(p, 16, minus(v('a'), v('b'))),
          ...step(p, 32),
        ],
        p,
        id('limit'),
      ),
    )
  }
  const inverse = kind === 'inverse',
    [second, third] = inverse ? [1, 2] : [2, 1]
  // i·m は (-m.im, m.re)。
  const turned = times(pick(v('m'), v('m'), 1, 0), [...simd(12), ...new Uint8Array(new Float64Array([-1, 1]).buffer)])
  const ends = [plus(v('e'), v('k')), minus(v('e'), v('k'))],
    sides = [minus(v('g'), v('t')), plus(v('g'), v('t'))]
  const outputs = inverse ? [ends[0], sides[1], ends[1], sides[0]] : [ends[0], ends[1], sides[0], sides[1]]
  return L.code(
    loop(
      [
        ...put('a', load(p, 0)),
        ...put('b', load(p, 16 * second)),
        ...put('c', load(p, 16 * third)),
        ...put('d', load(p, 48)),
        ...put('e', plus(v('a'), v('b'))),
        ...put('g', minus(v('a'), v('b'))),
        ...put('k', plus(v('c'), v('d'))),
        ...put('m', minus(v('c'), v('d'))),
        ...put('t', turned),
        ...outputs.flatMap((value, k) => store(p, 16 * k, value)),
        ...step(p, 64),
      ],
      p,
      id('limit'),
    ),
  )
}

// 長さが 3 の倍数のときだけ、初め（逆変換では最後）に一度行う。
function thirdPass(inverse) {
  const L = makeLocals(['p', 'limit', 's', 'table'], ['p1', 'p2']),
    { v, put, id } = L,
    [p, p1, p2, t, s] = ['p', 'p1', 'p2', 'table', 's'].map(id)
  const factor = (k) => [load(t, 32 * k), load(t, 32 * k + 16)],
    parts = ['r', 'i']
  const turn = (name, k) => {
    const [c, q] = factor(k),
      re = v(name + 'r'),
      im = v(name + 'i'),
      one = [times(re, c), times(im, q)],
      other = [times(im, c), times(re, q)]
    return inverse ? [plus(...one), minus(...other)] : [minus(...one), plus(...other)]
  }
  const spun = (from, to, k) => turn(from, k).flatMap((value, i) => put(to + parts[i], value))
  const mix = parts.flatMap((k) => [
    ...put('s' + k, plus(v('x' + k), v('y' + k))),
    ...put('d' + k, times(minus(v('x' + k), v('y' + k)), half(Math.sqrt(3) / 2))),
    ...put('h' + k, minus(v('a' + k), times(v('s' + k), half(0.5)))),
  ])
  const first = [plus(v('ar'), v('sr')), plus(v('ai'), v('si'))]
  // h ∓ i·d。
  const lower = [plus(v('hr'), v('di')), minus(v('hi'), v('dr'))],
    upper = [minus(v('hr'), v('di')), plus(v('hi'), v('dr'))]
  const body = inverse
    ? [
        ...read(L, p1, 'br', 'bi'),
        ...read(L, p2, 'cr', 'ci'),
        ...spun('b', 'x', 0),
        ...spun('c', 'y', 1),
        ...mix,
        ...write(L, p, ...first),
        ...write(L, p1, ...upper),
        ...write(L, p2, ...lower),
      ]
    : [
        ...read(L, p1, 'xr', 'xi'),
        ...read(L, p2, 'yr', 'yi'),
        ...mix,
        ...write(L, p, ...first),
        ...lower.flatMap((value, i) => put('b' + parts[i], value)),
        ...upper.flatMap((value, i) => put('c' + parts[i], value)),
        ...write(L, p1, ...turn('b', 0)),
        ...write(L, p2, ...turn('c', 1)),
      ]
  return L.code([
    ...sum(p, s),
    ...tee(p1),
    ...get(s),
    0x6a,
    ...set(p2),
    ...loop(
      [...read(L, p, 'ar', 'ai'), ...body, ...[p, p1, p2].flatMap((at) => step(at, 32)), ...step(t, 64)],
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
        ...put('pr', minus(times(v('ar'), v('br')), times(v('ai'), v('bi')))),
        ...put('pi', plus(times(v('ar'), v('bi')), times(v('ai'), v('br')))),
        ...write(L, out, result('or', v('pr')), result('oi', v('pi'))),
        ...[out, a, b].flatMap((at) => step(at, 32)),
      ],
      out,
      id('limit'),
    ),
  )
}

const KERNELS = [
  ['f', 4, () => pass(false)],
  ['i', 4, () => pass(true)],
  ['g', 2, () => shortPass('forward')],
  ['j', 2, () => shortPass('inverse')],
  ['t', 2, () => shortPass('pairs')],
  ['u', 4, () => thirdPass(false)],
  ['v', 4, () => thirdPass(true)],
  ['q', 4, () => product('set')],
  ['a', 4, () => product('add')],
  ['s', 4, () => product('subtract')],
]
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
      ...section(1, [type(2), type(4)]),
      ...section(2, [[...named('e'), ...named('m'), 2, 0, 1]]),
      ...section(
        3,
        KERNELS.map(([, count]) => [count === 4 ? 1 : 0]),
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

const PAGE = 2 ** 16
/** tables バイトの係数の表と、size バイトの記憶域 slots 個を持つ計算の道具。 */
export function createKernels(size, slots, tables) {
  try {
    compiled ??= kernelModule()
    const memory = new WebAssembly.Memory({ initial: Math.ceil((tables + size * slots) / PAGE) })
    return { buffer: memory.buffer, ...new WebAssembly.Instance(compiled, { e: { m: memory } }).exports }
  } catch {
    return null
  }
}

// 数万桁から数百万桁の固定小数点の複素数を、倍精度の FFT で掛ける。複素数のまま変換するので、二乗は往復二回の変換で済む。
// BigInt の掛け算を実部と虚部に分けて行うより、二倍から四倍速い。
import { BOX, createKernels } from './longSimd.mjs'

// 変換の途中で、キャッシュに収まる長さ。これより長い変換は分けて進める。
const LEAF = 2 ** 12
// 丸める前の値と整数とのずれの上限。0.5 に近いと、隣の整数へ丸めてしまう。
const ROUNDING = 0.3
// 必要な桁より下で、繰り上がりのためだけに計算する桁の数。
const SPARE = 3

/** FFT の丸めで、整数を正しく読み取れなくなった。 */
export class RoundingError extends Error {}

// 使い終えた変換の記憶域。長い配列は確保のたびに全体が 0 で埋められるので、同じ長さのものを使い回す。
const MAX_SPARE = 12
let spare = []
const borrow = (size) => {
  const slot = arena && size <= arena.size && arena.free.pop()
  if (slot) return new Float64Array(arena.buffer, slot, size)
  const at = spare.findLastIndex(({ length }) => length === size)
  return at < 0 ? new Float64Array(size) : spare.splice(at, 1)[0]
}
/** もう使わない変換の記憶域を返す。 */
export function release(...list) {
  for (const a of list) {
    if (!a) continue
    if (a.buffer === arena?.buffer) arena.free.push(a.byteOffset)
    // 前の arena の記憶域は、使い回さない。
    else if (a.byteLength === a.buffer.byteLength) spare.push(a)
  }
  if (spare.length > MAX_SPARE) spare = spare.slice(-MAX_SPARE)
}

// SIMD の計算の道具と、その記憶域。変換した値を SLOTS 個、桁の並びを VALUES 個まで置く。free と values は空いている場所。
// 足りなければ、通常の配列と JavaScript の計算を使う。
const SLOTS = 20,
  VALUES = 20
// 二乗を上下の半分に分ける桁数の下限。
const LEAST_SPLIT_SQUARE = 64
// 桁の並びの手前に空ける桁。繰り上がりのためだけに計算する桁を、そのまま書ける。
const HEAD = 4
// キャッシュに収まる大きさ（バイト）。変換と積と逆変換を、この大きさごとに続けて行う。
const BLOCK = 2 ** 20
// それより長い変換の上の二段は、この大きさ（バイト）の列ごとに続けて行う。メモリーを往復する回数が減る。
const COLUMN = 2 ** 13
let arena = null
// 長さ n の変換で、初めの一回に読む桁の並びの長さ。残りは 0 とみなす。
const readLength = (n) => (n % 3 ? n / 2 : (n / 3) * 2)
/** これから count 桁までの乗算を続けて行うときに、SIMD の記憶域を用意する。前に用意した記憶域の値は、使えなくなる。 */
export function reserve(count, slots = SLOTS, rooms = VALUES) {
  const length = lengthFor(2 * count),
    size = 2 * length,
    bytes = 8 * size
  if (arena?.size === size) {
    // 前の計算の値は、もう使わない。途中で終わった計算が返さなかった場所も、ここで戻す。
    Object.assign(arena, arena.places())
    return
  }
  // 係数の表は、変換の長さごとに一つ分の記憶域に収まる。
  const tables = 4 * bytes,
    room = 16 * (HEAD + readLength(length)),
    start = tables + BOX.size,
    first = start + slots * bytes,
    kernels = createKernels(first + rooms * room),
    places = () => ({
      free: Array.from({ length: slots }, (_, i) => start + bytes * i).reverse(),
      values: Array.from({ length: rooms }, (_, i) => first + room * i).reverse(),
    })
  arena = kernels && {
    ...kernels,
    size,
    ...places(),
    places,
    first,
    room,
    box: new Float64Array(kernels.buffer, tables, BOX.size / 8),
    tables: new Map(),
    used: 0,
    limit: tables,
  }
  spare = []
}
/** 用意した記憶域を手放す。 */
export function dismiss() {
  arena = null
  aside = null
  spare = []
  text = new Uint16Array(0)
  bytes = new Uint8Array(0)
}
// 桁の多い BigInt の複素数どうしの積。用意してある記憶域とは別の場所で計算する。
// BigInt の積より速くなる桁数（ビット）、かつ SIMD を使えるときだけ求め、ほかは null を返す。最後の桁は 1 だけ違うことがある。
export const LEAST_LONG = 2 ** 18
const LEAST_PARTS = 2n ** BigInt(LEAST_LONG / 2)
const wideEnough = ([a, b]) => a > LEAST_PARTS || b > LEAST_PARTS || a < -LEAST_PARTS || b < -LEAST_PARTS
let aside = null
// bits ビットの計算 run を、別の記憶域で行う。SIMD を使えないときや、丸めに余裕がないときは null を返す。
function apart(bits, run) {
  const held = arena,
    long = longComplex(digitBits(bits)),
    n = long.digitsFor(bits) + 1
  arena = aside
  try {
    // 前より短い計算は、同じ記憶域で行う。
    if (arena?.size >= 2 * lengthFor(2 * n)) Object.assign(arena, arena.places())
    else reserve(n, 3, 8)
    return arena && run(long, n)
  } catch (error) {
    if (error instanceof RoundingError) return null
    throw error
  } finally {
    aside = arena
    arena = held
  }
}
/** 複素数の積。b が null なら a の二乗。FFT で計算できないときは null を返す。 */
export function longProduct(a, b, bits) {
  if (bits < LEAST_LONG || !wideEnough(a) || (b && !wideEnough(b))) return null
  // 1 よりずっと大きい値は、桁を増やして 1 以下の値とみなす。積は変わらない。
  const wide = [a, b ?? a].findIndex((z) => z.some((v) => ![0n, -1n].includes(v >> BigInt(bits + 12))))
  if (wide >= 0) {
    const [x, y] = wide ? [b, a] : [a, b ?? a],
      size = sizeOf(x, bits)
    return size > bits || sizeOf(y, bits) > bits ? null : longProduct(x, y.map((v) => shift(v, size)), bits + size)
  }
  return apart(bits, (long, n) => {
    const x = long.fromBig(a, bits, n, long.blank(n)),
      y = !b || a === b ? null : long.fromBig(b, bits, n, long.blank(n))
    return long.toBig(y ? long.mul(x, y) : long.square(x), bits)
  })
}
const inside = (a) => !!arena && a.buffer === arena.buffer
// n 桁の並びを置く場所。中身は決まっていない。上の桁の先は、変換で読む範囲を 0 にしておく。
function fresh(n) {
  const length = lengthFor(2 * n),
    slot = arena && length >= 32 && 16 * (HEAD + readLength(length)) <= arena.room && arena.values.pop()
  if (!slot) return new Float64Array(2 * n)
  new Float64Array(arena.buffer, slot + 16 * (HEAD + n), 2 * (readLength(length) - n)).fill(0)
  return new Float64Array(arena.buffer, slot + 16 * HEAD, 2 * n)
}
/** もう使わない桁の並びの記憶域を返す。返さなくても、通常の配列で計算を続けられる。 */
export function drop(...list) {
  for (const a of list) if (a && inside(a) && a.byteOffset >= arena.first) arena.values.push(arena.first + Math.floor((a.byteOffset - arena.first) / arena.room) * arena.room)
}

// 長さ n の変換の係数を、二つずつまとめて読める並びで記憶域に置く。場所がなければ null。
function tablesFor(n) {
  if (arena.tables.has(n)) return arena.tables.get(n)
  const { tables, third, whole } = planFor(n),
    lists = third ? [third, ...tables] : tables
  const place = (table, powers) => {
    const at = arena.used
    if (at + 8 * table.length > arena.limit) return null
    const out = new Float64Array(arena.buffer, at, table.length)
    for (let i = 0; i < table.length; i += 4 * powers)
      for (let m = 0; m < 2 * powers; m++) {
        const to = i + 4 * (m >> 1) + 2 * (m & 1)
        out[to] = table[i + m]
        out[to + 1] = table[i + m + 2 * powers]
      }
    arena.used += 8 * table.length
    return at
  }
  // 長さ 4 の変換の係数は 1 なので置かない。
  const places = lists.map((table, i) => (table.length < 12 ? 0 : place(table, third && !i ? 2 : 3)))
  const ready = places.includes(null) ? null : { whole, third: third ? places.shift() : null, tables: places }
  arena.tables.set(n, ready)
  return ready
}

// キャッシュに収まる長さの変換。長さと順序は、JavaScript の forward と inverse に合わせる。
function forwardLeaf(at, limit, bytes, tables, depth) {
  for (; bytes >= 128; bytes >>= 2, depth++) arena.f(at, limit, bytes >> 2, tables[depth])
  if (bytes === 64) arena.g(at, limit)
  else arena.t(at, limit)
}
function inverseLeaf(at, limit, bytes, tables, depth) {
  let size = bytes,
    deepest = depth
  for (; size >= 128; size >>= 2) deepest++
  if (size === 64) arena.j(at, limit)
  else arena.t(at, limit)
  for (size *= 4, deepest--; size <= bytes; size *= 4, deepest--) arena.i(at, limit, size >> 2, tables[deepest])
}
// 番地 at から bytes バイトの変換。
function forwardSimd(at, bytes, tables, depth) {
  const part = bytes >> 2
  if (bytes <= 16 * LEAF) return forwardLeaf(at, at + bytes, bytes, tables, depth)
  arena.f(at, at + bytes, part, tables[depth])
  for (let i = 0; i < 4; i++) forwardSimd(at + part * i, part, tables, depth + 1)
}
function inverseSimd(at, bytes, tables, depth) {
  const part = bytes >> 2
  if (bytes <= 16 * LEAF) return inverseLeaf(at, at + bytes, bytes, tables, depth)
  for (let i = 0; i < 4; i++) inverseSimd(at + part * i, part, tables, depth + 1)
  arena.i(at, at + bytes, part, tables[depth])
}
const readyFor = (a) => (inside(a) && a.length >= 64 ? tablesFor(a.length / 2) : null)
// 変換の途中の値。キャッシュに収まる長さから先は、積を求めるときに続ける。
const pending = new WeakSet()
// 初めに進める段。一段目は stride ずつ離れた lanes 個の点をまとめる。inner があれば、その間隔の二段目も続けて進める。
// 残りは、depth 段目からの、長さ bytes バイトの count 個の変換になる。
function frontOf({ whole, third }) {
  const part = 16 * whole,
    triple = third !== null,
    stride = triple ? part : part >> 2,
    lanes = triple ? 3 : 4,
    depth = triple ? 0 : 1
  return stride > BLOCK
    ? { stride, lanes, inner: stride >> 2, bytes: stride >> 2, count: 4 * lanes, depth: depth + 1 }
    : { stride, lanes, inner: 0, bytes: stride, count: lanes, depth }
}
// digits の変換を始める。続きを後に回せなければ false を返す。alone なら、digits の先は 0 とみなさない。
function openSimd(a, digits, alone = false) {
  const ready = readyFor(a)
  if (!ready) return false
  const { whole, third, tables } = ready,
    at = a.byteOffset,
    part = 16 * whole,
    { byteOffset: from } = digits,
    direct = !alone && inside(digits) && from >= arena.first && knownZeros(digits, a.length / 2)
  // 後ろの 0 は読まない。読む範囲に 0 の続きがなければ、写して補う。
  if (!direct) {
    a.set(digits)
    a.fill(0, digits.length, 2 * readLength(a.length / 2))
  }
  const source = direct ? from : at,
    { stride, inner, lanes, depth } = frontOf(ready)
  const open = (off, size) =>
    third !== null
      ? arena.u(source + off, at + off, stride, third + 2 * off, at + off + size)
      : arena.h(source + off, at + off, stride, tables[0] + 3 * off, at + off + size)
  if (!inner) open(0, stride)
  else
    for (let off = 0; off < inner; off += COLUMN) {
      for (let k = 0; k < 4; k++) open(off + inner * k, COLUMN)
      for (let k = 0; k < lanes; k++) arena.k(at + stride * k + off, at + stride * k + off + COLUMN, inner, tables[depth - 1] + 3 * off)
    }
  pending.add(a)
  return true
}
// 桁の並びの先で 0 にしてあるのは、自分の桁数の変換で読む範囲だけ。
function knownZeros(digits, length) {
  const offset = (digits.byteOffset - arena.first) % arena.room,
    whole = offset / 16 - HEAD + digits.length / 2
  return offset / 16 - HEAD + readLength(length) <= readLength(lengthFor(2 * whole))
}
// 変換した値の積の和を out に求め、逆変換まで進める。キャッシュに収まる塊ごとに、変換の残り、積、逆変換を続けて行う。
// 結果は least 番目からの値だけを使う。
function combineSimd(out, terms, least) {
  const ready = readyFor(out)
  if (!ready || !terms.every(([a, b]) => inside(a) && (!b || inside(b)))) return false
  const { third, tables } = ready,
    at = out.byteOffset,
    { stride, inner, lanes, bytes, count, depth } = frontOf(ready),
    late = [...new Set(terms.flatMap(([a, b]) => (b ? [a, b] : [a])))].filter((a) => pending.has(a)),
    moves = late.map((a) => a.byteOffset - at),
    list = terms.map(([a, b, by = 1], k) => [k ? (by < 0 ? arena.s : arena.a) : arena.q, a.byteOffset - at, (b ?? a).byteOffset - at])
  const node = (p, bytes, depth) => {
    if (bytes > BLOCK) {
      const next = bytes >> 2
      for (const move of moves) arena.f(p + move, p + move + bytes, next, tables[depth])
      for (let i = 0; i < 4; i++) node(p + next * i, next, depth + 1)
      arena.i(p, p + bytes, next, tables[depth])
      return
    }
    for (const move of moves) forwardSimd(p + move, bytes, tables, depth)
    for (const [run, a, b] of list) run(p, p + a, p + b, p + bytes)
    inverseSimd(p, bytes, tables, depth)
  }
  for (let i = 0; i < count; i++) node(at + bytes * i, bytes, depth)
  // 使わない値だけになる列は、書かずに済ませる。
  const unused = 16 * least - (third === null ? stride : 0)
  const close = (off, size) => {
    const spare = off + size <= unused
    if (third !== null) (spare ? arena.y : arena.v)(0, at + off, stride, third + 2 * off, at + off + size)
    else (spare ? arena.x : arena.w)(at + off, at + off + size, stride, tables[0] + 3 * off)
  }
  if (!inner) {
    const split = Math.min(stride, Math.max(0, unused - (unused % 32)))
    if (split) close(0, split)
    if (split < stride) close(split, stride - split)
  } else
    for (let off = 0; off < inner; off += COLUMN) {
      for (let k = 0; k < lanes; k++) arena.l(at + stride * k + off, at + stride * k + off + COLUMN, inner, tables[depth - 1] + 3 * off)
      for (let k = 0; k < 4; k++) close(off + inner * k, COLUMN)
    }
  for (const a of late) pending.delete(a)
  return true
}
// SIMD で変換した値を、JavaScript の変換と同じ並びの配列に写す。
function plain(a) {
  const ready = a && readyFor(a)
  if (!ready) return a
  const { bytes, count, depth } = frontOf(ready)
  if (pending.delete(a)) for (let i = 0; i < count; i++) forwardSimd(a.byteOffset + bytes * i, bytes, ready.tables, depth)
  const out = new Float64Array(a.length)
  for (let i = 0; i < a.length; i += 4) {
    out[i] = a[i]
    out[i + 1] = a[i + 2]
    out[i + 2] = a[i + 1]
    out[i + 3] = a[i + 3]
  }
  return out
}

const plans = new Map()

// 長さ n（2 の冪か、その 3 倍）の変換。順変換は周波数間引き、逆変換は時間間引きにして、並べ替えを省く。
function planFor(n) {
  let plan = plans.get(n)
  if (plan) return plan
  const triple = n % 3 === 0,
    whole = triple ? n / 3 : n,
    tables = []
  const roots = (length, count, powers) => {
    const table = new Float64Array(2 * powers * count)
    for (let i = 0; i < count; i++)
      for (let m = 1; m <= powers; m++) {
        const angle = (-2 * Math.PI * m * i) / length,
          at = 2 * (powers * i + m - 1)
        table[at] = Math.cos(angle)
        table[at + 1] = Math.sin(angle)
      }
    return table
  }
  for (let length = whole; length >= 4; length >>= 2) tables.push(roots(length, length >> 2, 3))
  plan = { n, whole, tables, third: triple ? roots(n, whole, 2) : null }
  plans.set(n, plan)
  if (plans.size > 12) plans.delete(plans.keys().next().value)
  return plan
}

function forwardPass(a, from, length, t) {
  const s = length >> 1
  for (let p = from, end = from + s, w = 0; p < end; p += 2, w += 6) {
    const p1 = p + s,
      p2 = p1 + s,
      p3 = p2 + s
    const ar = a[p],
      ai = a[p + 1],
      br = a[p1],
      bi = a[p1 + 1],
      cr = a[p2],
      ci = a[p2 + 1],
      dr = a[p3],
      di = a[p3 + 1]
    const e = ar + cr,
      f = ai + ci,
      g = ar - cr,
      h = ai - ci,
      k = br + dr,
      l = bi + di,
      m = br - dr,
      r = bi - di
    const xr = e - k,
      xi = f - l,
      yr = g + r,
      yi = h - m,
      zr = g - r,
      zi = h + m
    const c1 = t[w],
      s1 = t[w + 1],
      c2 = t[w + 2],
      s2 = t[w + 3],
      c3 = t[w + 4],
      s3 = t[w + 5]
    a[p] = e + k
    a[p + 1] = f + l
    a[p1] = xr * c2 - xi * s2
    a[p1 + 1] = xr * s2 + xi * c2
    a[p2] = yr * c1 - yi * s1
    a[p2 + 1] = yr * s1 + yi * c1
    a[p3] = zr * c3 - zi * s3
    a[p3 + 1] = zr * s3 + zi * c3
  }
}

function inversePass(a, from, length, t) {
  const s = length >> 1
  for (let p = from, end = from + s, w = 0; p < end; p += 2, w += 6) {
    const p1 = p + s,
      p2 = p1 + s,
      p3 = p2 + s
    const c1 = t[w],
      s1 = t[w + 1],
      c2 = t[w + 2],
      s2 = t[w + 3],
      c3 = t[w + 4],
      s3 = t[w + 5]
    const ar = a[p],
      ai = a[p + 1],
      ur = a[p1],
      ui = a[p1 + 1],
      vr = a[p2],
      vi = a[p2 + 1],
      tr = a[p3],
      ti = a[p3 + 1]
    const xr = ur * c2 + ui * s2,
      xi = ui * c2 - ur * s2
    const yr = vr * c1 + vi * s1,
      yi = vi * c1 - vr * s1
    const zr = tr * c3 + ti * s3,
      zi = ti * c3 - tr * s3
    const e = ar + xr,
      f = ai + xi,
      k = ar - xr,
      l = ai - xi,
      g = yr + zr,
      h = yi + zi,
      m = yr - zr,
      r = yi - zi
    a[p] = e + g
    a[p + 1] = f + h
    a[p2] = e - g
    a[p2 + 1] = f - h
    a[p1] = k - r
    a[p1 + 1] = l + m
    a[p3] = k + r
    a[p3 + 1] = l - m
  }
}

function pairs(a, from, end) {
  for (let p = from; p < end; p += 4) {
    const r = a[p + 2],
      i = a[p + 3]
    a[p + 2] = a[p] - r
    a[p + 3] = a[p + 1] - i
    a[p] += r
    a[p + 1] += i
  }
}

function forward(a, from, length, tables, depth) {
  const end = from + 2 * length
  if (length > LEAF) {
    forwardPass(a, from, length, tables[depth])
    const quarter = length >> 2
    for (let i = 0; i < 4; i++) forward(a, from + 2 * quarter * i, quarter, tables, depth + 1)
    return
  }
  for (; length >= 4; length >>= 2, depth++)
    for (let p = from; p < end; p += 2 * length) forwardPass(a, p, length, tables[depth])
  if (length === 2) pairs(a, from, end)
}

function inverse(a, from, length, tables, depth) {
  const end = from + 2 * length
  if (length > LEAF) {
    const quarter = length >> 2
    for (let i = 0; i < 4; i++) inverse(a, from + 2 * quarter * i, quarter, tables, depth + 1)
    inversePass(a, from, length, tables[depth])
    return
  }
  let size = length,
    deepest = depth
  for (; size >= 4; size >>= 2) deepest++
  if (size === 2) pairs(a, from, end)
  for (size *= 4, deepest--; size <= length; size *= 4, deepest--)
    for (let p = from; p < end; p += 2 * size) inversePass(a, p, size, tables[deepest])
}

const HALF = Math.sqrt(3) / 2

function forwardThird(a, n, t) {
  const s = 2 * n
  for (let p = 0, w = 0; p < s; p += 2, w += 4) {
    const p1 = p + s,
      p2 = p1 + s
    const ar = a[p],
      ai = a[p + 1],
      sr = a[p1] + a[p2],
      si = a[p1 + 1] + a[p2 + 1]
    const dr = HALF * (a[p1] - a[p2]),
      di = HALF * (a[p1 + 1] - a[p2 + 1]),
      hr = ar - sr / 2,
      hi = ai - si / 2
    const xr = hr + di,
      xi = hi - dr,
      yr = hr - di,
      yi = hi + dr
    a[p] = ar + sr
    a[p + 1] = ai + si
    a[p1] = xr * t[w] - xi * t[w + 1]
    a[p1 + 1] = xr * t[w + 1] + xi * t[w]
    a[p2] = yr * t[w + 2] - yi * t[w + 3]
    a[p2 + 1] = yr * t[w + 3] + yi * t[w + 2]
  }
}

function inverseThird(a, n, t) {
  const s = 2 * n
  for (let p = 0, w = 0; p < s; p += 2, w += 4) {
    const p1 = p + s,
      p2 = p1 + s
    const xr = a[p1] * t[w] + a[p1 + 1] * t[w + 1],
      xi = a[p1 + 1] * t[w] - a[p1] * t[w + 1]
    const yr = a[p2] * t[w + 2] + a[p2 + 1] * t[w + 3],
      yi = a[p2 + 1] * t[w + 2] - a[p2] * t[w + 3]
    const ar = a[p],
      ai = a[p + 1],
      sr = xr + yr,
      si = xi + yi,
      dr = HALF * (xr - yr),
      di = HALF * (xi - yi)
    const hr = ar - sr / 2,
      hi = ai - si / 2
    a[p] = ar + sr
    a[p + 1] = ai + si
    a[p1] = hr - di
    a[p1 + 1] = hi + dr
    a[p2] = hr + di
    a[p2 + 1] = hi - dr
  }
}

/** 複素数の列 a（実部と虚部を交互に並べる）を、その場で変換する。 */
export function transform(a) {
  const { whole, tables, third } = planFor(a.length / 2)
  if (third) forwardThird(a, whole, third)
  for (let p = 0; p < a.length; p += 2 * whole) forward(a, p, whole, tables, 0)
}
/** transform の逆。長さを掛けた値になる。 */
export function restore(a) {
  const { whole, tables, third } = planFor(a.length / 2)
  for (let p = 0; p < a.length; p += 2 * whole) inverse(a, p, whole, tables, 0)
  if (third) inverseThird(a, whole, third)
}

/** count 個の複素数を入れられる、最も短い変換の長さ。 */
export function lengthFor(count) {
  const power = 2 ** Math.ceil(Math.log2(Math.max(4, count)))
  return power >= 16 && (power / 4) * 3 >= count ? (power / 4) * 3 : power
}

/** 積の丸めが十分に小さくなる、一桁のビット数。 */
// BigInt との間の変換。十六進の文字列は、桁数に比例する時間で作れて、読める。二文字ずつ、一バイトとの対応表で直す。
const encoder = new TextEncoder(),
  decoder = new TextDecoder()
let hexPairs = null,
  text = new Uint16Array(0),
  bytes = new Uint8Array(0)
// 長さ count バイトの変換に使う作業領域を用意する。
function roomFor(count) {
  if (!hexPairs) {
    hexPairs = { toByte: new Uint8Array(2 ** 16), toText: new Uint16Array(256) }
    const word = new Uint16Array(1)
    for (let i = 0; i < 256; i++) {
      encoder.encodeInto(i.toString(16).padStart(2, '0'), new Uint8Array(word.buffer))
      hexPairs.toText[i] = word[0]
      hexPairs.toByte[word[0]] = i
    }
  }
  if (bytes.length >= count + 8) return
  text = new Uint16Array(Math.ceil(count * 1.1) + 8)
  bytes = new Uint8Array(text.length)
}
// 負でない整数を、低いほうから並べたバイトにして bytes に置き、その数を返す。
function toBytes(size) {
  const hex = size.toString(16),
    even = hex.length % 2 ? `0${hex}` : hex,
    count = even.length / 2
  roomFor(count)
  encoder.encodeInto(even, new Uint8Array(text.buffer))
  for (let i = 0; i < count; i++) bytes[count - 1 - i] = hexPairs.toByte[text[i]]
  bytes.fill(0, count, count + 8)
  return count
}
// 低いほうから並べた bytes の、初めの count 個を整数にする。
function fromBytes(count) {
  for (let i = 0; i < count; i++) text[i + 1] = hexPairs.toText[bytes[count - 1 - i]]
  // 先頭の二文字は「0x」。
  text[0] = 0x7830
  return BigInt(decoder.decode(new Uint8Array(text.buffer, 0, 2 * count + 2)))
}

export const digitBits = (bits) => (bits > 2 ** 22 ? 18 : bits > 2 ** 19 ? 19 : 20)

/**
 * 一桁 unit ビットの固定小数点の複素数を扱う道具。値は、-2^(unit-1) から 2^(unit-1) までの整数を低い桁から並べた
 * Float64Array（実部と虚部を交互に置く）で、最後の桁が整数部になる。桁数の違う値は、上の桁をそろえて扱う。
 */
export function longComplex(unit) {
  const base = 2 ** unit,
    per = 2 ** -unit,
    mask = (1n << BigInt(unit)) - 1n,
    half = 2 ** (unit - 1)
  // bits ビットの小数部を持つのに要る桁数。
  const digitsFor = (bits) => Math.ceil(bits / unit) + 1
  const countOf = (x) => x.length / 2
  // 上から n 桁。元の値と記憶域を共有する。足りない桁は 0 で埋める。
  const top = (x, n) => {
    const from = x.length - 2 * n
    if (from >= 0) return from ? x.subarray(from) : x
    const wide = new Float64Array(2 * n)
    wide.set(x, -from)
    return wide
  }

  // 固定小数点の整数（2^-bits が単位）の組から n 桁の値を作る。out を渡すときは、0 で埋めておく。
  function fromBig(value, bits, n, out = new Float64Array(2 * n)) {
    const scale = unit * (n - 1)
    value.forEach((v, k) => {
      const shifted = scale >= bits ? v << BigInt(scale - bits) : v >> BigInt(bits - scale)
      writeDigits(shifted < 0n ? -shifted : shifted, shifted < 0n ? -1 : 1, out, k, n)
    })
    return out
  }
  function writeDigits(size, sign, out, k, n) {
    const end = 8 * toBytes(size),
      words = new DataView(bytes.buffer),
      low = base - 1
    let carry = 0
    for (let at = 0, bit = 0; at < n && (bit < end || carry); at++, bit += unit) {
      let digit = carry + (bit < end ? (words.getUint32(bit >> 3, true) >>> (bit & 7)) & low : 0)
      carry = digit > half ? 1 : 0
      digit -= carry * base
      out[2 * at + k] = sign * digit
    }
  }
  function toBig(x, bits) {
    const n = countOf(x),
      scale = unit * (n - 1)
    return [0, 1].map((k) => {
      const value = join(x, k, n)
      return bits >= scale ? value << BigInt(bits - scale) : value >> BigInt(scale - bits)
    })
  }
  // n 桁を整数にまとめる。最も上の桁のほかは、負でない桁に直して並べる。
  function join(x, k, n) {
    roomFor(Math.ceil((unit * (n - 1)) / 8) + 1)
    let held = 0,
      ready = 0,
      carry = 0,
      at = 0
    for (let i = 0; i < n - 1; i++) {
      const sum = x[2 * i + k] + carry
      carry = Math.floor(sum * per)
      held |= (sum - carry * base) << ready
      for (ready += unit; ready >= 8; ready -= 8) {
        bytes[at++] = held
        held >>>= 8
      }
    }
    if (ready) bytes[at++] = held
    return (at ? fromBytes(at) : 0n) + (BigInt(x[2 * n - 2 + k] + carry) << BigInt(unit * (n - 1)))
  }

  // 桁ごとの和 x + by·y。繰り上げないので、続けて使うのは数回までにする。
  function add(x, y, by = 1) {
    const n = Math.min(countOf(x), countOf(y)),
      a = top(x, n),
      b = top(y, n),
      out = new Float64Array(2 * n)
    for (let i = 0; i < out.length; i++) out[i] = a[i] + by * b[i]
    return out
  }

  // 足し合わせて大きくなった桁を繰り上げて、その場で元の範囲へ戻す。
  function carry(x) {
    let p = 0,
      q = 0
    for (let i = 0; i < x.length - 2; i += 2) {
      const u = x[i] + p,
        v = x[i + 1] + q
      p = Math.round(u * per)
      q = Math.round(v * per)
      x[i] = u - p * base
      x[i + 1] = v - q * base
    }
    x[x.length - 2] += p
    x[x.length - 1] += q
    return x
  }

  // x + by·y を繰り上げた値。
  function sum(x, y, by = 1) {
    const n = Math.min(countOf(x), countOf(y)),
      a = top(x, n),
      b = top(y, n)
    if (n < 2 || !inside(a) || !inside(b)) return carry(add(x, y, by))
    const out = fresh(n)
    if (!inside(out)) return carry(add(x, y, by))
    setBox(1, by)
    arena.c(a.byteOffset, out.byteOffset, a.byteOffset + 16 * (n - 1), arena.box.byteOffset, b.byteOffset)
    for (const k of [0, 1]) out[2 * n - 2 + k] = a[2 * n - 2 + k] + by * b[2 * n - 2 + k] + arena.box[BOX.carried / 8 + k]
    return out
  }
  function setBox(scale, by) {
    const { box } = arena
    box.fill(0)
    for (const k of [0, 1]) {
      box[BOX.scale / 8 + k] = scale
      box[BOX.per / 8 + k] = per
      box[BOX.base / 8 + k] = base
      box[BOX.by / 8 + k] = by
    }
  }
  // 続けて使う値を、SIMD の記憶域に移す。
  function keep(x) {
    if (!arena || inside(x)) return x
    const out = fresh(countOf(x))
    clearHead(out)
    out.set(x)
    return out
  }
  const clearHead = (out) => inside(out) && new Float64Array(arena.buffer, out.byteOffset - 16 * HEAD, 2 * HEAD).fill(0)
  // 何も入っていない n 桁の値。
  function blank(n) {
    const out = fresh(n)
    clearHead(out)
    return out.fill(0)
  }

  // n 桁に切った値の変換。同じ n の積だけで使える。
  function spectrum(x, n) {
    const size = 2 * lengthFor(2 * n),
      a = borrow(size),
      digits = top(x, n)
    if (openSimd(a, digits)) return a
    a.set(digits)
    a.fill(0, digits.length)
    transform(a)
    return a
  }
  // z² と微分の計算で上半分の変換を共有するときの、上半分の桁数。共有しないときは 0。few は微分の桁数。
  function splitFor(n, few) {
    const half = Math.max(few, Math.ceil(n / 2) + 1)
    return arena && n >= LEAST_SPLIT_SQUARE && 2 * lengthFor(2 * half) <= lengthFor(2 * n) ? half : 0
  }
  // by·z² + extra。near は z の上から half 桁の変換で、この計算で使い終える。
  // z を H と L に分けると、z² の上半分は H² と 2HL だけで決まる。どちらも、半分の長さの変換で求まる。
  function squareWith(z, half, near, by, extra) {
    const n = countOf(z),
      low = borrow(near.length),
      sides = fresh(n),
      out = fresh(n)
    if (!openSimd(low, z.subarray(0, 2 * (n - half)), true) || ![sides, out, extra].every(inside)) throw new Error('No room for the product')
    combineSimd(low, [[low, near]], half - 1 - SPARE)
    const over = settleRange(low, half - 1 - SPARE, 2 * half - 1, sides, -SPARE, 2 * by, extra)
    release(low)
    // 2HL は下の half 桁にだけある。その上は extra と、繰り上がり。
    sides.set(extra.subarray(2 * half), 2 * half)
    over.forEach((digit, i) => {
      if (half + (i >> 1) < n) sides[2 * half + i] += digit
    })
    const from = Math.max(0, 2 * half - n - 1 - SPARE)
    combineSimd(near, [[near]], from)
    settleTop(near, from, 2 * half - 2, out, from + n + 1 - 2 * half, by, sides)
    release(near)
    drop(sides)
    return out
  }

  // 変換した値の積を、和にまとめてから一度だけ逆変換する。terms は [a, b, 符号] の並びで、b が省かれたら二乗。
  // 積は整数へ丸めてから by 倍する。extra があれば、積を繰り上げるときに一緒に足す。
  // spent は、もう使わない変換。足す項のうち一つだけに現れるもので、その記憶域に積を求めてから返す。
  function products(list, n, extra = null, by = 1, spent = null) {
    // 初めの項は足す項にする。引く項しかなければ、全体の符号を反転する。
    const turned = list.every(([, , sign = 1]) => sign < 0),
      terms = turned ? list.map(([a, b]) => [a, b]) : list.toSorted((p, q) => (q[2] ?? 1) - (p[2] ?? 1) || q.includes(spent) - p.includes(spent))
    if (turned) by = -by
    let out = spent ?? borrow(terms[0][0].length)
    if (!combineSimd(out, terms, Math.max(0, n - 1 - SPARE))) {
      release(out)
      out = new Float64Array(terms[0][0].length)
      multiply(out, terms.map(([a, b, by]) => [plain(a), plain(b), by]))
      restore(out)
    }
    const product = settle(out, n, extra, by)
    release(out)
    return product
  }
  function multiply(out, terms) {
    terms.forEach(([a, b, by = 1], k) => {
      if (k)
        for (let i = 0; i < out.length; i += 2) {
          const c = b ?? a,
            p = a[i],
            q = a[i + 1],
            r = c[i],
            s = c[i + 1]
          out[i] += by * (p * r - q * s)
          out[i + 1] += by * (p * s + q * r)
        }
      else if (b)
        for (let i = 0; i < out.length; i += 2) {
          const p = a[i],
            q = a[i + 1],
            r = b[i],
            s = b[i + 1]
          out[i] = p * r - q * s
          out[i + 1] = p * s + q * r
        }
      else
        for (let i = 0; i < out.length; i += 2) {
          const p = a[i],
            q = a[i + 1]
          out[i] = (p - q) * (p + q)
          out[i + 1] = 2 * p * q
        }
    })
  }
  // 逆変換した値を整数へ丸めて、上から n 桁を返す。下の桁は、繰り上がりに要る分だけを読む。
  function settle(a, n, extra, by) {
    const more = extra && top(extra, n)
    if (n > SPARE + 1 && inside(a) && (!more || (inside(more) && more.byteOffset >= arena.first))) {
      const out = fresh(n)
      if (inside(out)) return settleSimd(a, n, more, by, out)
    }
    const scale = 2 / a.length,
      out = new Float64Array(2 * n),
      from = Math.max(0, n - 1 - SPARE)
    let p = 0,
      q = 0,
      worst = 0
    for (let i = from; i < 2 * n - 1; i++) {
      const u = a[2 * i] * scale,
        v = a[2 * i + 1] * scale,
        r = Math.round(u),
        s = Math.round(v),
        e = Math.abs(u - r),
        f = Math.abs(v - s)
      if (e > worst) worst = e
      if (f > worst) worst = f
      const at = 2 * (i - n + 1)
      p += by * r
      q += by * s
      if (more && at >= 0) {
        p += more[at]
        q += more[at + 1]
      }
      const c = Math.round(p * per),
        d = Math.round(q * per)
      if (at >= 0) {
        // 最も上の桁は、整数部として丸ごと残す。
        const last = i === 2 * n - 2
        out[at] = last ? p : p - c * base
        out[at + 1] = last ? q : q - d * base
      }
      p = c
      q = d
    }
    if (!(worst < ROUNDING)) throw new RoundingError(`FFT rounding ${worst}`)
    return out
  }

  const settleSimd = (a, n, more, by, out) => settleTop(a, n - 1 - SPARE, 2 * n - 2, out, -SPARE, by, more)
  // 逆変換した値 a の from 番目から end 番目の手前までを丸めて by 倍し、more を足して、繰り上げながら out の to 番目から書く。
  // 残った繰り上がりを、続く二桁に足す値として返す。
  function settleRange(a, from, end, out, to, by, more) {
    const { box } = arena,
      start = a.byteOffset + 16 * from,
      put = out.byteOffset + 16 * to
    setBox(2 / a.length, by)
    const run = more ? arena.e : arena.z
    run(start, put, a.byteOffset + 16 * end, box.byteOffset, more ? more.byteOffset + 16 * to : 0)
    check(Math.max(box[BOX.worst / 8], box[BOX.worst / 8 + 1]))
    const at = (name) => [0, 1].map((k) => box[BOX[name] / 8 + k]),
      [middle, high, higher, carried] = ['middle', 'high', 'higher', 'carried'].map(at)
    return [...[0, 1].map((k) => middle[k] + higher[k] + carried[k]), ...high]
  }
  function check(worst) {
    if (!(worst < ROUNDING)) throw new RoundingError(`FFT rounding ${worst}`)
  }
  // 同じことを、最も上の桁 last まで行う。最も上の桁は、整数部として丸ごと残す。
  function settleTop(a, from, last, out, to, by, more) {
    const over = settleRange(a, from, last, out, to, by, more),
      top = 2 * (to + last - from)
    for (const k of [0, 1]) {
      const value = (a[2 * last + k] * 2) / a.length,
        whole = Math.round(value)
      check(Math.abs(value - whole))
      out[top + k] = by * whole + (more ? more[top + k] : 0) + over[k] + over[2 + k] * base
    }
    return out
  }

  // 一度だけ使う変換は、作業領域をすぐに返す。
  const once = (n, values, extra, by) => {
    const list = values.map((x) => spectrum(x, n)),
      product = products([list], n, extra, by, list[0])
    release(...list.slice(1))
    return product
  }
  const mul = (x, y, n = Math.min(countOf(x), countOf(y)), extra = null, by = 1) => once(n, [x, y], extra, by)
  const square = (x, n = countOf(x), extra = null) => once(n, [x], extra)
  return { unit, mask, digitsFor, fromBig, toBig, add, sum, carry, keep, blank, splitFor, squareWith, spectrum, products, mul, square, top, countOf }
}

// 2^-bits を単位とする、BigInt の組で表した複素数の計算。積と商は、最後の桁が数だけ違うことがある。
const shift = (v, by) => (by >= 0 ? v << BigInt(by) : v >> BigInt(-by))
const bitLength = (v) => {
  const text = (v < 0n ? -v : v).toString(16)
  return v ? 4 * text.length - Math.clz32(parseInt(text[0], 16)) + 28 : 0
}
// 2^-bits を単位とする点の大きさ（log2 の切り上げ）。
export const sizeOf = (z, bits) => Math.max(...z.map(bitLength)) - bits

export const times = (x, y, bits) => {
  const long = longProduct(x, y, bits)
  if (long) return long
  const [a, b] = x,
    [c, d] = y,
    p = a * c,
    q = b * d,
    by = BigInt(bits)
  return [(p - q) >> by, ((a + b) * (c + d) - p - q) >> by]
}
/** 実数の積。桁が少なければ null を返す。一つの複素数にまとめて二乗すると、虚部が積の 2 倍になる。 */
export function timesReal(a, b, bits) {
  if (bits < LEAST_LONG || ![a, b].every((v) => wideEnough([v, 0n])) || sizeOf([a, b], bits) > 12) return null
  const long = longProduct([a, b], null, bits)
  return long && long[1] >> 1n
}
// 大きさをそろえて、答えの桁に要る分だけを計算する。桁が多いときは、逆数をニュートン法で求める。一度ごとに桁が倍になるので、積の数回分で済む。
export const over = (x, y, bits) => {
  if ((bits >= LEAST_LONG || wideEnough(y)) && x.some(Boolean)) {
    const top = sizeOf(y, bits),
      size = sizeOf(x, bits),
      wide = Math.max(64, bits + size - top + 32),
      scaled = (z, by, to) => z.map((v) => shift(v, to - bits - by))
    return rescale(
      longRatio((to) => scaled(x, size, to), (to) => scaled(y, top, to), wide) ?? ratio(scaled(x, size, wide), scaled(y, top, wide), wide),
      wide,
      bits + size - top,
    )
  }
  return ratio(x, y, bits)
}
const ratio = ([a, b], [c, d], bits) => {
  const size = c * c + d * d,
    by = BigInt(bits)
  return [((a * c + b * d) << by) / size, ((b * c - a * d) << by) / size]
}
const rescale = (z, from, to) => z.map((v) => shift(v, to - from))
// 逆数を求め始める桁数（ビット）。
const RATIO_SEED = 2 ** 14
// x/y。x(to) と y(to) は、大きさを 1/2 から 1 までに直した値を、2^-to を単位にして返す。桁が少なければ null を返す。
function longRatio(x, y, wide) {
  if (wide < LEAST_LONG) return null
  return apart(wide, (long, n) => {
    const few = long.digitsFor(RATIO_SEED),
      goals = [Math.ceil(n / 2) + 1]
    while (goals[0] > few) goals.unshift(Math.ceil(goals[0] / 2) + 1)
    const from = long.fromBig(x(wide), wide, n, long.blank(n)),
      by = long.fromBig(y(wide), wide, n, long.blank(n)),
      one = long.blank(n)
    one[2 * n - 2] = 1
    // 下の桁に 0 を足して、count 桁にする。
    const widen = (z, count) => {
      const out = long.blank(count)
      out.set(z, 2 * count - z.length)
      drop(z)
      return out
    }
    let inverse = long.fromBig(ratio([1n << BigInt(RATIO_SEED), 0n], y(RATIO_SEED), RATIO_SEED), RATIO_SEED, few)
    for (const count of goals) {
      if (count <= few) continue
      const held = widen(inverse, count),
        rest = long.mul(long.top(by, count), held, count, long.top(one, count), -1)
      inverse = long.mul(held, rest, count, held)
      drop(held, rest)
    }
    const held = widen(inverse, n),
      first = long.mul(from, held),
      rest = long.mul(by, first, n, from, -1)
    return long.toBig(long.mul(rest, held, n, first), wide)
  })
}

/** a^k を、仮数 m と 2 の指数 e で返す。a の大きさは 1/2 から 1 まで。桁が少なければ null を返す。 */
export function longPower(a, k, bits) {
  if (bits < LEAST_LONG) return null
  return apart(bits, (long, n) => {
    // 大きさを 1/2 から 1 までに保つ。積は小さくなるだけなので、2 の冪を掛けて戻す。
    const trim = (x, e) => {
      const size = [0, 1].map((i) => x[2 * n - 2 + i] + (x[2 * n - 4 + i] + x[2 * n - 6 + i] * 2 ** -long.unit) * 2 ** -long.unit)
      const by = -Math.ceil(Math.log2(Math.hypot(...size)))
      if (by <= 0) return { x, e }
      const wide = long.sum(x, x, 2 ** by - 1)
      drop(x)
      return { x: wide, e: e - by }
    }
    let whole = null,
      square = trim(
        long.fromBig(
          a.map((v) => v >> 1n),
          bits,
          n,
          long.blank(n),
        ),
        1,
      )
    for (; k; k = Math.floor(k / 2)) {
      if (k % 2) {
        const last = whole
        whole = last ? trim(long.mul(last.x, square.x), last.e + square.e) : { x: long.keep(square.x.slice()), e: square.e }
        if (last) drop(last.x)
      }
      if (k > 1) {
        const last = square
        square = trim(long.square(last.x), 2 * last.e)
        drop(last.x)
      }
    }
    return { m: long.toBig(whole.x, bits), e: whole.e }
  })
}

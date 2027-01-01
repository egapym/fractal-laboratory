// 数万桁から数百万桁の固定小数点の複素数を、倍精度の FFT で掛ける。複素数のまま変換するので、二乗は往復二回の変換で済む。
// BigInt の掛け算を実部と虚部に分けて行うより、二倍から四倍速い。
import { createKernels } from './longSimd.mjs'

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

// SIMD の計算の道具と、その記憶域。free は空いている場所。足りなければ、通常の配列と JavaScript の計算を使う。
const SLOTS = 20
let arena = null
/** これから count 桁までの乗算を続けて行うときに、SIMD の記憶域を用意する。 */
export function reserve(count) {
  const size = 2 * lengthFor(2 * count),
    bytes = 8 * size
  if (arena?.size === size) return
  // 係数の表は、変換の長さごとに一つ分の記憶域に収まる。
  const tables = 4 * bytes,
    kernels = createKernels(bytes, SLOTS, tables)
  arena = kernels && {
    ...kernels,
    size,
    free: Array.from({ length: SLOTS }, (_, i) => tables + bytes * i).reverse(),
    tables: new Map(),
    used: 0,
    room: tables,
  }
  spare = []
}

// 長さ n の変換の係数を、二つずつまとめて読める並びで記憶域に置く。場所がなければ null。
function tablesFor(n) {
  if (arena.tables.has(n)) return arena.tables.get(n)
  const { tables, third, whole } = planFor(n),
    lists = third ? [third, ...tables] : tables
  const place = (table, powers) => {
    const at = arena.used
    if (at + 8 * table.length > arena.room) return null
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

// 番地 at から bytes バイトの変換。長さと順序は、JavaScript の forward と inverse に合わせる。
function forwardSimd(at, bytes, tables, depth) {
  const limit = at + bytes
  if (bytes > 16 * LEAF) {
    arena.f(at, limit, bytes >> 2, tables[depth])
    for (let i = 0; i < 4; i++) forwardSimd(at + (bytes >> 2) * i, bytes >> 2, tables, depth + 1)
    return
  }
  for (; bytes >= 128; bytes >>= 2, depth++) arena.f(at, limit, bytes >> 2, tables[depth])
  if (bytes === 64) arena.g(at, limit)
  else arena.t(at, limit)
}
function inverseSimd(at, bytes, tables, depth) {
  const limit = at + bytes
  if (bytes > 16 * LEAF) {
    for (let i = 0; i < 4; i++) inverseSimd(at + (bytes >> 2) * i, bytes >> 2, tables, depth + 1)
    arena.i(at, limit, bytes >> 2, tables[depth])
    return
  }
  let size = bytes,
    deepest = depth
  for (; size >= 128; size >>= 2) deepest++
  if (size === 64) arena.j(at, limit)
  else arena.t(at, limit)
  for (size *= 4, deepest--; size <= bytes; size *= 4, deepest--) arena.i(at, limit, size >> 2, tables[deepest])
}
// a が SIMD の記憶域にあれば変換して true を返す。
function transformSimd(a, inverse) {
  const n = a.length / 2,
    ready = a.buffer === arena?.buffer && n >= 32 && tablesFor(n)
  if (!ready) return false
  const { whole, third, tables } = ready,
    at = a.byteOffset,
    part = 16 * whole
  if (third !== null && !inverse) arena.u(at, at + part, part, third)
  for (let p = at; p < at + a.byteLength; p += part) (inverse ? inverseSimd : forwardSimd)(p, part, tables, 0)
  if (third !== null && inverse) arena.v(at, at + part, part, third)
  return true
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
  if (transformSimd(a, false)) return
  const { whole, tables, third } = planFor(a.length / 2)
  if (third) forwardThird(a, whole, third)
  for (let p = 0; p < a.length; p += 2 * whole) forward(a, p, whole, tables, 0)
}
/** transform の逆。長さを掛けた値になる。 */
export function restore(a) {
  if (transformSimd(a, true)) return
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

  // 固定小数点の整数（2^-bits が単位）の組から n 桁の値を作る。
  function fromBig(value, bits, n) {
    const out = new Float64Array(2 * n),
      scale = unit * (n - 1)
    value.forEach((v, k) => {
      const shifted = scale >= bits ? v << BigInt(scale - bits) : v >> BigInt(bits - scale)
      writeDigits(shifted < 0n ? -shifted : shifted, shifted < 0n ? -1 : 1, out, k, n)
    })
    return out
  }
  function writeDigits(size, sign, out, k, n) {
    // 十六進の文字列は桁数に比例する時間で作れる。ビット単位で読み直して、一桁ずつ並べる。
    const text = size.toString(16)
    let held = 0,
      ready = 0,
      at = 0,
      carry = 0
    for (let i = text.length; i > 0 || ready > 0; ) {
      while (ready < unit && i > 0) {
        const code = text.charCodeAt(--i)
        held += (code > 57 ? code - 87 : code - 48) * 2 ** ready
        ready += 4
      }
      let digit = (held % base) + carry
      held = Math.floor(held / base)
      ready = Math.max(0, ready - unit)
      carry = digit > half ? 1 : 0
      digit -= carry * base
      if (at < n) out[2 * at + k] = sign * digit
      at++
    }
    if (carry && at < n) out[2 * at + k] = sign
  }

  // 2^-bits を単位とする整数の組へ戻す。
  function toBig(x, bits) {
    const n = countOf(x),
      scale = unit * (n - 1)
    return [0, 1].map((k) => {
      const value = join(x, k, 0, n)
      return bits >= scale ? value << BigInt(bits - scale) : value >> BigInt(scale - bits)
    })
  }
  // from 番目から end 番目までの桁を整数にまとめる。半分ずつ足すので、桁数に比例する時間で済む。
  function join(x, k, from, end) {
    if (end - from > 64) {
      const middle = from + ((end - from) >> 1)
      return (join(x, k, middle, end) << BigInt(unit * (middle - from))) + join(x, k, from, middle)
    }
    let sum = 0n
    for (let i = end - 1; i >= from; i--) sum = (sum << BigInt(unit)) + BigInt(x[2 * i + k])
    return sum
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

  // n 桁に切った値の変換。同じ n の積だけで使える。
  function spectrum(x, n) {
    const size = 2 * lengthFor(2 * n),
      a = borrow(size),
      digits = top(x, n)
    a.set(digits)
    a.fill(0, digits.length)
    transform(a)
    return a
  }
  // 変換した値の積を、和にまとめてから一度だけ逆変換する。terms は [a, b, 係数] の並びで、b が省かれたら二乗。
  // extra があれば、積を繰り上げるときに一緒に足す。
  function products(terms, n, extra = null) {
    const out = borrow(terms[0][0].length),
      inside = (a) => a.buffer === arena?.buffer
    terms.forEach(([a, b, by = 1], k) => {
      if (inside(out) && inside(a) && (!b || inside(b)) && (by === 1 || (k && by === -1))) {
        const run = k ? (by < 0 ? arena.s : arena.a) : arena.q
        run(out.byteOffset, a.byteOffset, (b ?? a).byteOffset, out.byteOffset + out.byteLength)
        return
      }
      if (!k && by !== 1) out.fill(0)
      if (k || by !== 1)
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
    const product = settle(out, n, extra)
    release(out)
    return product
  }
  // 逆変換し、整数へ丸めて、上から n 桁を返す。下の桁は、繰り上がりに要る分だけを読む。
  function settle(a, n, extra) {
    restore(a)
    const scale = 2 / a.length,
      out = new Float64Array(2 * n),
      from = Math.max(0, n - 1 - SPARE),
      more = extra && top(extra, n)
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
      p += r
      q += s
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

  // 一度だけ使う変換は、作業領域をすぐに返す。
  const once = (n, values, extra) => {
    const list = values.map((x) => spectrum(x, n)),
      product = products([list], n, extra)
    release(...list)
    return product
  }
  const mul = (x, y, n = Math.min(countOf(x), countOf(y)), extra = null) => once(n, [x, y], extra)
  const square = (x, n = countOf(x), extra = null) => once(n, [x], extra)
  return { unit, mask, digitsFor, fromBig, toBig, add, carry, spectrum, products, mul, square, top, countOf }
}

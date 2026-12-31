// 倍精度の数を二つ組にして、約 106 桁で差分と微分を計算する道具。
// 参照どうしの差が画素の間隔よりずっと大きい画角では、倍精度の 53 桁だけでは画素の位置が決まらない。
// 演算列を順に評価するので、式の名前や形には依存しない。
import { fixedMath } from './customFixedMath.mjs'
import { toNumber } from './fxp.mjs'

const SPLIT = 2 ** 27 + 1
// これより小さい値には、倍精度の範囲の下で桁が残っていないことがある。
const TINY = 2 ** -1000
// 直前の演算の下位の桁。戻り値は上位の桁。
let low = 0

export function multiply(a, b, c, d) {
  const p = a * c
  let t = SPLIT * a
  const ah = t - (t - a), al = a - ah
  t = SPLIT * c
  const ch = t - (t - c), cl = c - ch
  const e = ((ah * ch - p) + ah * cl + al * ch) + al * cl + (a * d + b * c), s = p + e
  low = e - (s - p)
  return s
}
export function add(a, b, c, d) {
  const s = a + c, v = s - a, e = (a - (s - v)) + (c - v), t = b + d, w = t - b, f = (b - (t - w)) + (d - w)
  const g = e + t, r = s + g, h = g - (r - s) + f, z = r + h
  low = h - (z - r)
  return z
}
function divide(a, b, c, d) {
  const q = a / c, p = multiply(q, 0, c, d), r = add(a, b, -p, -low), u = r / c
  const m = multiply(u, 0, c, d), s = add(r, low, -m, -low), z = add(q, 0, u, s / c)
  return z
}
export const lowPart = () => low

/** 0 でない値が倍精度の範囲の下に消えたときに、符号だけを残す。 */
export const signed = (v, negative) => v || (negative ? -Number.MIN_VALUE : Number.MIN_VALUE)

const bitLength = (v) => (v < 0n ? -v : v).toString(2).length

/** 固定小数点の値を、二つの倍精度の和に直す。 */
export function toPair(value, precision) {
  if (!value) return [0, 0]
  // 1 に近い普通の値では、桁数を数えずに済む。
  let shift = precision - 120, top = shift > 0 ? value >> BigInt(shift) : value << BigInt(-shift), high = Number(top)
  if (Math.abs(high) < 2 ** 112) {
    shift = Math.max(0, bitLength(value) - 120)
    top = value >> BigInt(shift)
    high = Number(top)
  }
  const rest = Number(top - BigInt(high)), scale = shift - precision
  if (scale > -900) return [high * 2 ** scale, rest * 2 ** scale]
  // 倍精度の範囲を下回る桁は落とす。0 に消える値は、符号だけを残す。
  return [signed(toNumber(value, precision), value < 0n), 0]
}

// 短い十進数の定数は、式に書かれた値を二つ組の桁で読み直せる。π や 1/3 のように桁の続く定数は、倍精度に丸めた値しか残っていない。
const exact = (a) => Number.isInteger(a) || String(a).replace(/e.*|[-.]/g, '').length <= 12
const LITERAL_BITS = 240
function constants(ops) {
  const { literal } = fixedMath(LITERAL_BITS)
  return ops.map(({ kind, a }) => (kind === 'const' ? toPair(literal(a), LITERAL_BITS) : null))
}
const light = new Set(['const', '+', '-', '*', '/', 'abs'])
const curved = new Set(['exp', 'sin', 'cos', 'sinh', 'cosh', 'logr', 'angle', 'powr', 'hypot', 'max', 'choose', 'merge', 'test', 'fract'])

/** 二つ組の桁で微分を求められる式かどうか。light は、値と差分も二つ組だけで求められる軽い式。 */
export function pairedKind({ ops, special, history, converge, comparisons }) {
  if (!ops || special || history || converge || comparisons) return null
  if (!ops.every(({ kind, a }) => (kind === 'const' ? exact(a) : light.has(kind) || curved.has(kind)))) return null
  return ops.every(({ kind }) => light.has(kind)) ? 'light' : 'curved'
}

/**
 * 軽い式の差分 f(Z+d·u, C+e·u) - f(Z, C) を u で割った値を求める関数を返す。u は 2 の冪で、差分の指数を分けて持つために使う。
 * z、c、dz、dc は [実部の上位, 下位, 虚部の上位, 下位]。結果は out に書く。
 */
export function makePairedDelta({ ops, output }) {
  const size = ops.length + 4, v = new Float64Array(2 * size), d = new Float64Array(2 * size), known = constants(ops)
  return (z, c, dz, dc, u, out) => {
    for (let k = 0; k < 4; k++) {
      v[k] = z[k]
      v[4 + k] = c[k]
      d[k] = dz[k]
      d[4 + k] = dc[k]
    }
    for (let j = 0; j < ops.length; j++) {
      const { kind, a, b } = ops[j], i = 2 * j + 8, p = 2 * a, q = 2 * b
      switch (kind) {
        case 'const':
          ;[v[i], v[i + 1]] = known[j]
          d[i] = d[i + 1] = 0
          break
        case '+':
          v[i] = add(v[p], v[p + 1], v[q], v[q + 1])
          v[i + 1] = low
          d[i] = add(d[p], d[p + 1], d[q], d[q + 1])
          d[i + 1] = low
          break
        case '-':
          v[i] = add(v[p], v[p + 1], -v[q], -v[q + 1])
          v[i + 1] = low
          d[i] = add(d[p], d[p + 1], -d[q], -d[q + 1])
          d[i + 1] = low
          break
        case '*': {
          v[i] = multiply(v[p], v[p + 1], v[q], v[q + 1])
          v[i + 1] = low
          if (v[p] && v[q]) v[i] = signed(v[i], v[p] < 0 !== v[q] < 0)
          const x = multiply(v[p], v[p + 1], d[q], d[q + 1]), xl = low
          const w = add(v[q], v[q + 1], u * d[q], u * d[q + 1]), y = multiply(w, low, d[p], d[p + 1])
          d[i] = add(x, xl, y, low)
          d[i + 1] = low
          break
        }
        case '/': {
          v[i] = divide(v[p], v[p + 1], v[q], v[q + 1])
          v[i + 1] = low
          if (v[p] && v[q]) v[i] = signed(v[i], v[p] < 0 !== v[q] < 0)
          const x = multiply(v[i], v[i + 1], d[q], d[q + 1]), n = add(d[p], d[p + 1], -x, -low), nl = low
          const w = add(v[q], v[q + 1], u * d[q], u * d[q + 1])
          d[i] = divide(n, nl, w, low)
          d[i + 1] = low
          break
        }
        case 'abs': {
          const sign = v[p] < 0 || (v[p] === 0 && d[p] < 0) ? -1 : 1
          v[i] = Math.abs(v[p])
          v[i + 1] = sign * v[p + 1]
          const w = add(v[p], v[p + 1], u * d[p], u * d[p + 1])
          // 折り目をまたぐ差分と、値も差も小さすぎて左右が決まらない差分は、呼び出し側が固定小数点で求め直す。
          if (sign * w < 0 || v[p] && d[p] && Math.abs(v[p]) < TINY && Math.abs(u * d[p]) < TINY) return false
          d[i] = sign * d[p]
          d[i + 1] = sign * d[p + 1]
          break
        }
      }
    }
    for (let k = 0; k < 2; k++) {
      out[2 * k] = d[2 * output[k]]
      out[2 * k + 1] = d[2 * output[k] + 1]
    }
    return true
  }
}

/**
 * 一反復の微分を二つ組の桁で求める関数を返す。結果の a は z、b は c での微分で、上位と下位を交互に 8 個並べる。
 * 値は、軽い式では二つ組で求め、超越関数を含む式では record が返す全演算の値 [値, 組になる関数の値] を使う。
 */
export function makePairedSlope({ ops, output }, record = null) {
  const size = ops.length + 4, v = new Float64Array(4 * size), g = new Float64Array(8 * size), known = record ? null : constants(ops)
  // z と c のどの成分を読むか。読まない成分の微分は 0 なので計算しない。
  const reads = [1, 2, 4, 8]
  for (const { kind, a, b } of ops) reads.push(kind === 'const' ? 0 : [a, ...(b === undefined ? [] : [b].flat())].reduce((all, k) => all | reads[k], 0))
  const lanes = reads.map((bits) => [0, 1, 2, 3].filter((k) => bits & (1 << k)))
  for (let k = 0; k < 4; k++) g[8 * k + 2 * k] = 1
  const out = { a: new Float64Array(8), b: new Float64Array(8) }
  // g[i] = s·g[a] + t·g[b]
  const chain = (i, a, s, sl, b, t, tl) => {
    for (const k of lanes[i]) {
      const o = 8 * i + 2 * k, x = multiply(s, sl, g[8 * a + 2 * k], g[8 * a + 2 * k + 1]), xl = low
      if (b < 0) {
        g[o] = x
        g[o + 1] = xl
        continue
      }
      const y = multiply(t, tl, g[8 * b + 2 * k], g[8 * b + 2 * k + 1])
      g[o] = add(x, xl, y, low)
      g[o + 1] = low
    }
  }
  return (z, c, point) => {
    if (record) {
      const list = record(point)
      for (let i = 0; i < 4; i++) for (let k = 0; k < 2; k++) v[4 * i + k] = list[2 * i + k]
      for (let k = 8; k < list.length; k++) v[k + 8] = list[k]
    } else for (let k = 0; k < 2; k++) {
      v[k] = z[k]
      v[4 + k] = z[2 + k]
      v[8 + k] = c[k]
      v[12 + k] = c[2 + k]
    }
    for (let j = 0; j < ops.length; j++) {
      const { kind, a, b } = ops[j], i = j + 4, o = 4 * i, p = 4 * a, q = 4 * b
      if (!record) {
        if (kind === 'const') [v[o], low] = known[j]
        else if (kind === '+') v[o] = add(v[p], v[p + 1], v[q], v[q + 1])
        else if (kind === '-') v[o] = add(v[p], v[p + 1], -v[q], -v[q + 1])
        else if (kind === '*') v[o] = multiply(v[p], v[p + 1], v[q], v[q + 1])
        else if (kind === '/') v[o] = divide(v[p], v[p + 1], v[q], v[q + 1])
        else {
          v[o] = Math.abs(v[p])
          low = v[p] < 0 ? -v[p + 1] : v[p + 1]
        }
        v[o + 1] = low
      }
      if (!reads[i]) continue
      const x = v[o], y = v[o + 1]
      switch (kind) {
        case '+':
          chain(i, a, 1, 0, b, 1, 0)
          break
        case '-':
          chain(i, a, 1, 0, b, -1, 0)
          break
        case '*':
          chain(i, a, v[q], v[q + 1], b, v[p], v[p + 1])
          break
        case '/': {
          const r = divide(1, 0, v[q], v[q + 1]), rl = low, s = multiply(-x, -y, r, rl)
          chain(i, a, r, rl, b, s, low)
          break
        }
        case 'abs':
          chain(i, a, v[p] < 0 ? -1 : 1, 0, -1)
          break
        case 'max': {
          const from = v[p] >= v[q] ? a : b
          chain(i, from, 1, 0, -1)
          break
        }
        case 'choose':
        case 'merge':
          chain(i, v[p] < 0 ? b[0] : b[1], 1, 0, -1)
          break
        case 'test':
        case 'fract':
          chain(i, a, 1, 0, -1)
          break
        case 'exp':
          chain(i, a, x, y, -1)
          break
        case 'cos':
          chain(i, a, -v[o + 2], -v[o + 3], -1)
          break
        case 'sin':
        case 'sinh':
        case 'cosh':
          chain(i, a, v[o + 2], v[o + 3], -1)
          break
        case 'hypot': {
          const s = divide(v[p], v[p + 1], x, y), sl = low, t = divide(v[q], v[q + 1], x, y)
          chain(i, a, s, sl, b, t, low)
          break
        }
        case 'logr':
        case 'angle': {
          const xx = multiply(v[p], v[p + 1], v[p], v[p + 1]), xl = low, yy = multiply(v[q], v[q + 1], v[q], v[q + 1])
          const r = add(xx, xl, yy, low), rl = low, s = divide(v[p], v[p + 1], r, rl), sl = low, t = divide(v[q], v[q + 1], r, rl), tl = low
          if (kind === 'logr') chain(i, a, s, sl, b, t, tl)
          else chain(i, a, -t, -tl, b, s, sl)
          break
        }
        case 'powr': {
          const s = multiply(x, y, v[q], v[q + 1]), sl = low, t = multiply(x, y, v[p], v[p + 1])
          chain(i, a, s, sl, b, t, low)
          break
        }
      }
    }
    for (let r = 0; r < 2; r++) for (let k = 0; k < 4; k++) for (let l = 0; l < 2; l++)
      (k < 2 ? out.a : out.b)[4 * r + 2 * (k & 1) + l] = g[8 * output[r] + 2 * k + l]
    return out
  }
}

// 固定小数点数と十進文字列の変換。桁数が数百万になっても、桁ごとの反復をせずに求める。
import { FxP } from './fxp.mjs'

const abs = (v) => (v < 0n ? -v : v)
// 先頭の数桁だけを求めるときに使う仮数のビット数。
const LEADING_BITS = 256
// これより長い整数は、全桁を文字列にせず先頭だけを求める。
const LONG_INTEGER = 2 ** 17
// 読み取る指数の上限。描画できる倍率（約 10^5050440）より大きく取る。
const MAX_EXPONENT = 2 ** 23

/** 整数の二進桁数。16 進の文字列から数えるので、二進の文字列を作らない。 */
export function bitLength(value) {
  if (value === 0n) return 0
  const digits = abs(value).toString(16)
  return digits.length * 4 - Math.clz32(parseInt(digits[0], 16)) + 28
}

/** 固定小数点数を、小数点以下 precision 桁で切り捨てた十進文字列にする。 */
export function fxpToDecimalString({ bigInt, scale }, precision) {
  const value = abs(bigInt), shift = BigInt(scale)
  const whole = (value >> shift).toString()
  const part = value & ((1n << shift) - 1n)
  const digits = part && precision > 0
    ? ((part * 10n ** BigInt(precision)) >> shift).toString().padStart(precision, '0').replace(/0+$/, '')
    : ''
  return `${bigInt < 0n ? '-' : ''}${whole}${digits && '.'}${digits}`
}

/** 十進文字列（指数表記を含む）を、小数点以下 scale ビットの固定小数点数にする。読めない文字列は null。 */
export function parseDecimalString(text, scale = 60) {
  const steps = parseSteps(text, scale)
  for (;;) {
    const { done, value } = steps.next()
    if (done) return value
  }
}

/** parseDecimalString と同じ値を、途中で画面へ制御を返しながら求める。数百万桁では一段が数百ミリ秒かかる。 */
export async function parseLongDecimal(text, scale = 60) {
  const steps = parseSteps(text, scale)
  for (;;) {
    const { done, value } = steps.next()
    if (done) return value
    await new Promise((resolve) => setTimeout(resolve))
  }
}

function* parseSteps(text, scale) {
  const match = /^([+-]?)(\d*)(?:\.(\d*))?(?:e([+-]?\d+))?$/i.exec(text.trim())
  if (!match || !(match[2] || match[3])) return null
  const [, sign, whole, fraction = '', power = '0'] = match
  const exponent = Number(power) - fraction.length
  // 整数と 10 の冪を別に求めてから、一度だけ割る。
  const digits = BigInt(whole + fraction)
  if (digits && !(Math.abs(exponent) <= MAX_EXPONENT)) return null
  yield
  const shifted = digits << BigInt(scale), power10 = digits ? 10n ** BigInt(Math.abs(exponent)) : 1n
  yield
  const value = exponent >= 0 ? shifted * power10 : shifted / power10
  return new FxP(sign === '-' ? -value : value, scale)
}

// 10 の冪の先頭の仮数と、二進の指数。
function powerOfTen(n) {
  const limit = 2 * LEADING_BITS
  let m = 1n, e = 0, base = 10n, power = 0
  const trim = (v, k) => {
    const extra = Math.max(0, bitLength(v) - limit)
    return [v >> BigInt(extra), k + extra]
  }
  for (; n; n = Math.floor(n / 2)) {
    if (n % 2) [m, e] = trim(m * base, e + power)
    ;[base, power] = trim(base * base, 2 * power)
  }
  return [m, e]
}

/** 十進の指数（10^n ≦ |value| となる最大の n）。1 未満は 0 とする。 */
export function decimalExponent({ bigInt, scale }) {
  const value = abs(bigInt) >> BigInt(scale), bits = bitLength(value)
  return bits <= LONG_INTEGER ? value.toString().length - 1 : leading(value, bits).exponent
}

// 長い整数の、十進の指数と先頭の 20 桁。
function leading(value, bits) {
  const shift = bits - LEADING_BITS, top = value >> BigInt(shift)
  let exponent = Math.floor((bits - 1) * Math.log10(2))
  for (;;) {
    // 先頭の仮数を 10^(exponent-19) で割ると 20 桁の整数になる。桁上がりは指数を直して計算し直す。
    const [m, e] = powerOfTen(exponent - 19)
    // 切り捨てた分で 10^n が 9.9…e(n-1) にならないよう、最後の桁を一つ上げる。
    const text = ((top << BigInt(shift - e)) / m + 1n).toString()
    if (text.length === 20) return { exponent, text }
    exponent += text.length - 20
  }
}

/** 長い整数の倍率を「1.2e5000000」の形にする。短い値は null を返し、通常の整形に任せる。 */
export function longScientific({ bigInt, scale }) {
  const value = abs(bigInt) >> BigInt(scale), bits = bitLength(value)
  if (bits <= LONG_INTEGER) return null
  const { exponent, text } = leading(value, bits)
  return `${bigInt < 0n ? '-' : ''}${text[0]}.${text[1]}e${exponent}`
}

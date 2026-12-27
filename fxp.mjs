/**
 * @author Bert Baron
 * @modified
 */

const ASSERTIONS = false

export class FxP {
  /**
   * @param {bigint} bigInt
   * @param {number} scale
   * @param {bigint} bigScale 省略可。指定する場合は scale と同じ値である必要がある
   */
  constructor(bigInt, scale, bigScale = 0n) {
    if (ASSERTIONS && typeof bigInt !== 'bigint') throw new Error(`intValue must be a bigint but is a ${typeof bigInt}`)
    if (ASSERTIONS && typeof scale !== 'number') throw new Error(`scale must be a number but is a ${typeof bigint}`)
    if (ASSERTIONS && bigScale && typeof bigScale !== 'bigint')
      throw new Error(`bigScale must be a bigint but is a ${typeof bigScale}`)
    this.bigInt = bigInt
    this.scale = scale
    this.bigScale = bigScale || BigInt(scale)
  }

  add(other) {
    if (ASSERTIONS && this.scale !== other.scale) throw new Error('Scales must be equal')
    return new FxP(this.bigInt + other.bigInt, this.scale)
  }

  subtract(other) {
    if (ASSERTIONS && this.scale !== other.scale) throw new Error('Scales must be equal')
    return new FxP(this.bigInt - other.bigInt, this.scale)
  }

  multiply(other) {
    if (ASSERTIONS && this.scale !== other.scale) throw new Error('Scales must be equal')
    return new FxP((this.bigInt * other.bigInt) >> this.bigScale, this.scale, this.bigScale)
  }

  divide(other) {
    if (ASSERTIONS && this.scale !== other.scale) throw new Error('Scales must be equal')
    return new FxP((this.bigInt << this.bigScale) / other.bigInt, this.scale, this.bigScale)
  }

  min(other) {
    if (ASSERTIONS && this.scale !== other.scale) throw new Error('Scales must be equal')
    return this.bigInt < other.bigInt ? this : other
  }

  max(other) {
    if (ASSERTIONS && this.scale !== other.scale) throw new Error('Scales must be equal')
    return this.bigInt > other.bigInt ? this : other
  }

  leq(other) {
    if (ASSERTIONS && this.scale !== other.scale) throw new Error('Scales must be equal')
    return this.bigInt <= other.bigInt
  }

  /**
   * 整数部のおおよその bit 長を返す。
   * 非常に大きい値には向くが、とても小さい値には向かない。
   *
   * @param {BigInt} value
   * @returns {number}
   */
  bits() {
    const n = this.bigInt >> this.bigScale
    if (n === 0n) return 0
    // 二進の文字列は桁数だけの長さになるので、16 進で数える。
    const digits = (n < 0n ? -n : n).toString(16)
    return digits.length * 4 - Math.clz32(parseInt(digits[0], 16)) + 27
    // return bits(this.bigInt >> this.bigScale)
  }

  withScale(scale) {
    const diff = scale - this.scale
    if (diff === 0) return this
    if (diff > 0) {
      return new FxP(this.bigInt << BigInt(diff), scale, this.bigScale + BigInt(diff))
    } else {
      return new FxP(this.bigInt >> BigInt(-diff), scale, this.bigScale + BigInt(diff))
    }
  }

  /**
   * 固定小数点数を number に変換する。
   * ただし値が number の表現範囲を超える場合がある。
   * @returns {number}
   */
  toNumber() {
    return toNumber(this.bigInt, this.scale)
  }

  bigIntValue() {
    return this.bigInt >> this.bigScale
  }

  toString() {
    return `${this.bigInt} / 2^${this.scale} (${this.toNumber()})`
  }

  toJSON() {
    return {
      bigInt: this.bigInt.toString(),
      scale: this.scale,
    }
  }
}

export function fromNumber(value, scale = 60) {
	if (Number.isInteger(value)) {
  return fromIntNumber(value, scale)
}

let prescale = 0
const exp = exponent(value)
if (exp < 53) {
  prescale = Math.min(1023, Math.min(scale, 53 - exp))
}
const sValue = Math.round(value * 2 ** prescale)
const bigScale = BigInt(scale)
const scaledValue = BigInt(sValue) << BigInt(scale - prescale)
return new FxP(scaledValue, scale, bigScale)
}

export function fromIntNumber(value, scale = 60) {
	const bigScale = BigInt(scale)
return new FxP(BigInt(value) << bigScale, scale, bigScale)
}

// 2 の冪だけが倍精度の範囲を下回っても、積は収まることがある。冪を二回に分け、値を 0 に落とさない。
const timesPower = (n, exponent) =>
  (exponent < -1022 ? n * 2 ** -1000 * 2 ** (exponent + 1000) : n * 2 ** exponent)

const LARGE_NUMBER = 1n << 513n
export function toNumber(bigInt, scale) {
  // 小さい整数は上位桁を調べなくても従来と同じ変換になる。
  if (bigInt < LARGE_NUMBER && bigInt > -LARGE_NUMBER) return timesPower(Number(bigInt), -scale)
  // 桁数だけを16進で求める。既存のシフト量と、負の値を含む丸め順は変更しない。
  const digits = (bigInt < 0n ? -bigInt : bigInt).toString(16)
  const size = (digits.length - 1) * 4 + 31 - Math.clz32(parseInt(digits[0], 16))
  const preScale = size - 512
  const n = Number(bigInt >> BigInt(preScale))
  return timesPower(n, preScale - scale)
}

/**
 * 与えられた数の 2 進指数を求める。
 * 0 や負数にも対応する。
 * @param {number} number
 * @returns {number}
 */
function exponent(number) {
  return number === 0 ? 0 : Math.floor(Math.log2(Math.abs(number)))
}

export function fromJSON(json) {
	return new FxP(BigInt(json.bigInt), json.scale)
}

// これより長い割る数では、上位だけから商を求める方が速い。
const LONG_DIVISOR = 1n << 8192n
const magnitude = (v) => (v < 0n ? -v : v)
const hexBits = (v) => v.toString(16).length * 4

/**
 * a / b と同じ整数を返す。割る数が長く商が短いときは、上位だけの商を求めてから、一度の掛け算で厳密に直す。
 * @param {bigint} a
 * @param {bigint} b
 * @returns {bigint}
 */
export function divideLong(a, b) {
  const divisor = magnitude(b)
  if (divisor < LONG_DIVISOR) return a / b
  const value = magnitude(a), size = hexBits(divisor), quotientBits = Math.max(0, hexBits(value) - size) + 8
  const drop = size - quotientBits - 64
  if (drop < size / 2) return a / b
  let quotient = (value >> BigInt(drop)) / (divisor >> BigInt(drop))
  let rest = value - quotient * divisor
  for (; rest < 0n; rest += divisor) quotient--
  for (; rest >= divisor; rest -= divisor) quotient++
  return (a < 0n) === (b < 0n) ? quotient : -quotient
}

/** キャンバスの整数座標を、view の中心と倍率で複素平面の固定小数点座標にする。 */
export function canvasPoint({ width, height, precision, zoom, center }, x, y) {
  const middle = center.map((v) => v.withScale(precision)), one = BigInt(precision)
  // 一単位あたりの画素数 zoom * width / 4。
  const scale = (zoom.withScale(precision).bigInt * BigInt(width)) >> 2n
  // scale が実質 0 なら、0 除算を避けるため中心へ寄せる。
  if (scale <= 0n) return middle
  // 中央からの距離を半画素の整数で持つ。
  return [[x, width], [y, height]].map(([at, size], i) =>
    middle[i].add(new FxP(divideLong(BigInt(2 * Math.round(at) - size) << BigInt(2 * precision - 1), scale), precision, one)))
}

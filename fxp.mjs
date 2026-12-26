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

const LARGE_NUMBER = 1n << 513n
export function toNumber(bigInt, scale) {
  // 小さい整数は上位桁を調べなくても従来と同じ変換になる。
  if (bigInt < LARGE_NUMBER && bigInt > -LARGE_NUMBER) return Number(bigInt) * 2 ** -scale
  // 桁数だけを16進で求める。既存のシフト量と、負の値を含む丸め順は変更しない。
  const digits = (bigInt < 0n ? -bigInt : bigInt).toString(16)
  const size = (digits.length - 1) * 4 + 31 - Math.clz32(parseInt(digits[0], 16))
  const preScale = size - 512
  const n = Number(bigInt >> BigInt(preScale))
  return n * 2 ** (preScale - scale)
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

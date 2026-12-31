// 参照軌道の同じ計算を繰り返さないための道具。
// 小さい相似形の近くの軌道は、始点のそばへ何度も戻り、同じ道をたどり直す。固定小数点では違う点でも、倍精度では同じ値になることが多い。
// 倍精度の値だけで決まる計算は、同じ値の点で一度だけ行えばよい。結果は、毎回計算した場合とビット単位で変わらない。

// 値の並びに同じものが少ない軌道では、この数を調べたところで番号付けをやめる。
const TRIAL = 1024
// 同じ値が並びのこの割合に届かなければ、少ないとみなす。
const SHARE = 1 / 4

/** 二つの倍精度の値の組に、値が同じなら同じになる番号（0 からの連番）を付ける関数を返す。繰り返しが少なければ -1 を返す。 */
export function makeLabels() {
  const value = new Float64Array(2), bits = new Uint32Array(value.buffer)
  let size = 64, table = new Int32Array(size).fill(-1), keys = new Uint32Array(4 * size), count = 0, asked = 0
  const slot = (a, b, c, d) => {
    let h = Math.imul(a ^ Math.imul(b, 0x9e3779b1), 0x85ebca6b) ^ Math.imul(c ^ Math.imul(d, 0xc2b2ae35), 0x27d4eb2f)
    h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d)
    return (h ^ (h >>> 13)) & (size - 1)
  }
  function grow() {
    const old = keys
    size *= 2
    table = new Int32Array(size).fill(-1)
    keys = new Uint32Array(4 * size)
    keys.set(old)
    for (let i = 0; i < count; i++) {
      let at = slot(keys[4 * i], keys[4 * i + 1], keys[4 * i + 2], keys[4 * i + 3])
      while (table[at] >= 0) at = (at + 1) & (size - 1)
      table[at] = i
    }
  }
  return (x, y) => {
    if (asked >= TRIAL && count > asked * (1 - SHARE)) return -1
    asked++
    value[0] = x
    value[1] = y
    const [a, b, c, d] = [bits[0], bits[1], bits[2], bits[3]]
    let at = slot(a, b, c, d)
    for (let i; (i = table[at]) >= 0; at = (at + 1) & (size - 1))
      if (keys[4 * i] === a && keys[4 * i + 1] === b && keys[4 * i + 2] === c && keys[4 * i + 3] === d) return i
    keys[4 * count] = a
    keys[4 * count + 1] = b
    keys[4 * count + 2] = c
    keys[4 * count + 3] = d
    table[at] = count
    const label = count++
    if (2 * count > size) grow()
    return label
  }
}

/** 軌道の先頭に、同じ値の点が使い回しに見合うほど多いかどうかを返す。短い軌道では、写しを残す手間の方が大きい。 */
export function hasRepeats(orbit) {
  const label = makeLabels(), length = Math.min(orbit.length, TRIAL)
  let count = 0
  for (let n = 0; n < length; n++) if (label(orbit[n][0], orbit[n][1]) === count) count++
  return count <= length * (1 - SHARE)
}

/** makeLinearizer の結果を、同じ値の点で使い回す。c と dc を変えずに呼ぶこと。反復番号や過去の点を読む式には使えない。 */
export function reuseSteps(linearize) {
  const label = makeLabels(), kept = []
  return (x, y, cx, cy, dc, n) => {
    const id = label(x, y)
    if (id >= 0 && kept[id]) return kept[id]
    const step = linearize(x, y, cx, cy, dc, n)
    return id < 0 ? step : (kept[id] = { ...step, a: step.a.slice(), b: step.b.slice(), id })
  }
}

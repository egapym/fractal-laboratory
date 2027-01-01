// 軌道が始点の近くへ戻るたびに、始点からのずれを比べて周期を求める。
// 深い倍率では、本体とそれに付く円の周期点が 1e-8 よりずっと近い。始点の近くで相対的に比べれば区別できる。
// 周期の長さに上限はなく、同じ手順を rebasedPeriod.mjs の WGSL でも使う。

// ずれの差がこの割合まで縮んだら、同じ周期点へ戻ったとみなす。
export const HOME_TOLERANCE = 1e-4
// 最も近づいたときの、この倍率（2 の冪）までの点だけを比べる。それより遠い点では、近い周期点どうしを区別できない。
export const HOME_BAND = 6
// 縮み方を調べる、戻った回数の差の上限。
export const HOME_LAGS = 32
// 差が縮んだとみなす量と、縮み方が同じとみなす幅（どちらも log2）。
export const HOME_SHRINK = 0.5
// 収束の初めは縮む割合が揺れるので、大きく縮むほど幅を広げる。
export const HOME_SAME_RATE = 0.3
export const HOME_RATE_SPREAD = 0.3

// 参照や軌道が始点へ戻る画角かどうかの境目（log2）。小さい相似形の大きさの平方根まで近づく。倍精度の範囲を下回る画角があるので、指数のまま返す。
export const homeReach = (precision) => -Math.max(8, Math.floor(precision / 5))

export function returnsHome(orbit, reach) {
  const [x, y] = orbit[0]
  for (let n = 1; n < orbit.length; n++) {
    if (Math.abs(orbit[n][0] - x) < reach && Math.abs(orbit[n][1] - y) < reach) return true
  }
  return false
}

// 印からの差（log2）と、その間隔。
const table = () => ({ gaps: new Float64Array(HOME_LAGS), spans: new Float64Array(HOME_LAGS) })
let epochs = [table(), table(), table()]

const recorded = (i) => epochs[0].spans[i] > 0 && epochs[0].spans[i] === epochs[1].spans[i] && epochs[0].spans[i] === epochs[2].spans[i]
// 三つの印の間で、差がどれだけ変わったか。
const change = (i, k) => epochs[k].gaps[i] - epochs[k + 1].gaps[i]

// 周期 1 の点へゆっくり近づく軌道では、長い間隔の差が先に小さくなることがある。
// そのときは短い間隔の差も同じ割合で縮むので、最短の間隔を周期とする。
// 周期が本当に長ければ、短い間隔の差は縮まずに残る。
function baseSpan(i) {
  const a = change(i, 0), b = change(i, 1)
  if (a < -HOME_SHRINK && b < -HOME_SHRINK) {
    // 二点を往復する軌道では、隣との差は位相によらず一定になる。縮んでいれば一点へ近づく途中とわかる。
    if (i === 1 && recorded(0) && change(0, 0) < -HOME_SHRINK && change(0, 1) < -HOME_SHRINK) return epochs[0].spans[0]
    const same = (rate, other) => Math.abs(other - rate) < Math.max(HOME_SAME_RATE, -HOME_RATE_SPREAD * rate)
    for (let k = 0; k < i; k++) {
      if (recorded(k) && same(a, change(k, 0)) && same(b, change(k, 1))) return epochs[0].spans[k]
    }
  }
  return epochs[0].spans[i]
}

// 十分には収束していない軌道でも、差が縮み続けている間隔があれば周期が決まる。
function shrinkingSpan(scale) {
  for (let i = 0; i < HOME_LAGS; i++) {
    if (recorded(i) && epochs[0].gaps[i] < scale - 3 && change(i, 0) < -HOME_SHRINK && change(i, 1) < -HOME_SHRINK) return baseSpan(i)
  }
  return 0
}

// 始点へ十分に近づかない軌道は null、周期が決まらない軌道は 0 を返す。
export function homePeriod(real, imag, length, from, [startReal, startImag], reach) {
  const band = 2 ** HOME_BAND
  let closest = Infinity, visits = 0, mark = 0, markVisit = 0, markReal = 0, markImag = 0
  let candidate = 0, matched = false, ended = 0
  const forget = () => {
    for (const { spans } of epochs) spans.fill(0)
    visits = candidate = ended = 0
  }
  forget()
  for (let n = from; n < length; n++) {
    const x = real[n] - startReal, y = imag[n] - startImag, size = Math.max(Math.abs(x), Math.abs(y))
    if (!(size < reach) || size > closest * band) continue
    // さらに深く戻った点は、それまでより小さい構造に入ったことを示す。
    if (size * band < closest) forget()
    closest = Math.min(closest, size)
    if (visits) {
      const lag = visits - markVisit - 1, span = n - mark
      const gap = Math.max(Math.abs(x - markReal), Math.abs(y - markImag))
      const close = gap <= HOME_TOLERANCE * size
      if (lag < HOME_LAGS) {
        epochs[0].gaps[lag] = gap ? Math.log2(gap) : -1e6
        epochs[0].spans[lag] = span
      }
      if (close && !matched) {
        matched = true
        // 三つの印で同じ間隔を測るまでは、短い周期へ近づく途中かどうかを見分けられない。
        const found = lag < HOME_LAGS ? recorded(lag) && baseSpan(lag) : span === candidate && (shrinkingSpan(Math.log2(closest)) || span)
        if (found) return found
        candidate = span
      }
    }
    visits++
    if ((visits & (visits - 1)) === 0) {
      ended = shrinkingSpan(Math.log2(closest)) || ended
      epochs = [epochs[2], epochs[0], epochs[1]]
      epochs[0].spans.fill(0)
      mark = n
      markVisit = visits - 1
      markReal = x
      markImag = y
      matched = false
    }
  }
  return visits ? shrinkingSpan(Math.log2(closest)) || ended || candidate : null
}

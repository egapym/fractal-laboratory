// 軌道が周期点の近くに長く留まる画角で、参照を「先頭の部分＋一周期」に閉じる。
// 内側の吸引周期、尖点や円の付け根のすり抜け、スパイラルの中心（反発的な周期）を、同じ手順で扱う。
// 画素は合流点で周期点からの差分に乗り換え、周期を 2^k 回まとめた写像で進むので、反復回数の対数で描ける。
import { fixedFormula } from './customFixedFormula.mjs'
import { makeFolds } from './customFixedMath.mjs'
import { kernelProgram } from './customPerturbation.mjs'
import { FixedOrbit, fixedPoint, readNumber } from './deepReference.mjs'
import { crossGap } from './gapPassage.mjs'
import { extended, isAnalytic, makeLinearizer } from './rebasedPerturbation.mjs'

// 中立に近い周期は、短い軌道なら一反復ずつ進めた方が正確なので、この反復まで待つ。
const SLOW_START = 4096
// 反発的な周期の点は、画面と同じくらい近いときだけ使う。深い画角ではすぐに見つかる。
const FAST_START = 64
const DEEP_PRECISION = 1024
const MIN_ITERATIONS = 8192
const MIN_REPEATS = 8
// 周期点とみなす、一周期後のずれの上限と、合流点から周期点までの距離の上限。
const NEAR = 2 ** -7
const MAX_CANDIDATES = 3
const MAX_STEPS = 48
const MAX_STALLS = 3
// 周期点を求める固定小数点の計算量。軌道を進めた量と同程度に抑える。
const MAX_WORK = 24
// 周期点の計算で許す、固定小数点の丸めの幅。
const SLACK = 40
// 画素どうしの差に対する、周期点までの距離の上限（2 の冪）。遠い周期点からの差では、f32 に残る画素の区別が減る。
// 反発的な周期は離れる途中で誤差が育つので、余裕を持たせるのは中立に近い周期だけにする。
const REACH = 4
// 中立な周期とみなす、画面内での乗数の変化に対する乗数のずれの上限。
const NEUTRAL = 2 ** 8
// 一周期の伸びがこれより大きい周期は、中立に近いとはみなさない。
const REPELLING = 1 / 16
const FLOOR = -(2 ** 28)
// 一つにまとめる隙間の最も短い長さ（2 の冪）と、反復回数の誤差の上限、参照一本で使う数の上限。
const MIN_GAP = 15
const GAP_NEED = 40
const GAP_START = 64, GAP_FIRST = 512
// 隙間の入口として調べる、周期点までの距離の上限（2 の冪）。
const GAP_REACH = -3
const MAX_GAPS = 16
// 参照を一反復ずつ進めて隙間を抜けてよい長さ。
const OWN_LENGTH = 2 ** 19

const sizeOf = (point, bits) => Math.max(...point.map((v) => extended(v, bits)[1]))
const rescale = (v, from, to) => (to > from ? v << BigInt(to - from) : v >> BigInt(from - to))
const pack = (values) => {
  const top = Math.max(...values.map(([, k]) => k))
  return top <= FLOOR ? { m: values.map(() => 0), e: 0 } : { m: values.map(([v, k]) => v * 2 ** Math.max(-1000, k - top)), e: top }
}

// f^period を bits 桁で評価する道具。周期点の近くの差分商から、乗数と 1 の差も桁落ちなしに求める。
// signs を渡すと、折り目では常にその側の式を使う。
function makeReturn(deep, bits, c, period, points, signs = null) {
  const folds = signs && makeFolds(), { evaluate } = fixedFormula(deep.task.iterationFunction, bits, folds, true), escape = deep.bailout * 1.01
  const step = 1n << BigInt(bits - Math.floor(bits / 3))
  const go = (start) => {
    const frame = { z: start, c, n: 0, history: [] }
    folds?.start(signs)
    points.length = 0
    for (; frame.n < period; frame.n++) {
      points.push(frame.z)
      if (!(frame.n & 127) && deep.stopped()) return null
      const next = evaluate(frame)
      if (!next || !(readNumber(next[0], bits) ** 2 + readNumber(next[1], bits) ** 2 < escape)) return null
      frame.z = next
    }
    return frame.z
  }
  // 一周期後の点と元の点との差。
  const gap = (z) => go(z)?.map((v, i) => v - z[i]) ?? null
  // 差の微分（乗数の行列から単位行列を引いたもの）。[行0列0, 行0列1, 行1列0, 行1列1] を仮数と指数で返す。
  const slope = (z) => {
    const sides = [[step, 0n], [-step, 0n], [0n, step], [0n, -step]].map(([x, y]) => gap([z[0] + x, z[1] + y]))
    if (sides.some((side) => !side)) return null
    const [e, w, n, s] = sides, third = Math.floor(bits / 3)
    return pack([e[0] - w[0], n[0] - s[0], e[1] - w[1], n[1] - s[1]].map((v) => {
      const [value, k] = extended(v, bits)
      return [value, value ? k - 1 + third : FLOOR]
    }))
  }
  return { gap, slope }
}

// 差 g を 0 にするニュートン法の一歩。
function newtonStep(slope, g, bits) {
  const [a, b, c, d] = slope.m, det = a * d - b * c
  if (!(Math.abs(det) > 1e-9 * (a * a + b * b + c * c + d * d))) return null
  const { m: [x, y], e } = pack(g.map((v) => extended(v, bits)))
  const move = [(d * x - b * y) / det, (a * y - c * x) / det]
  return move.every(Number.isFinite) ? move.map((v) => fixedPoint(v, e - slope.e, bits)) : null
}

// 周期点を求める。乗数が 1 に近いと周期点が重なりかけて収束が遅いので、広い歩幅も試す。
function solve(deep, start, bits, c, period, budget, signs = null) {
  const points = [], tools = makeReturn(deep, bits, c, period, points, signs)
  const accepted = 1n << BigInt(SLACK)
  const largest = (v) => v.reduce((most, x) => (x < 0n ? -x : x) > most ? (x < 0n ? -x : x) : most, 0n)
  let z = start, g = tools.gap(z), stalls = 0
  for (let k = 0; g; k++) {
    if (largest(g) <= accepted) {
      tools.gap(z)
      return { z, points: points.slice(), slope: tools.slope(z) }
    }
    if (k >= MAX_STEPS || (budget.left -= 7 * period) < 0) return null
    const slope = tools.slope(z), move = slope && newtonStep(slope, g, bits)
    const step = (x, y) => {
      const next = [z[0] + x, z[1] + y]
      return { z: next, g: tools.gap(next) }
    }
    const pick = (options) => options.filter((option) => option.g).reduce((a, b) => (a && largest(a.g) <= largest(b.g) ? a : b), null)
    const stride = (k) => step(-k * move[0], -k * move[1])
    let best = move && pick([stride(1n), stride(2n)])
    // 三つ以上の周期点が重なりかけた所（円の付け根）では、重なった数だけ歩幅を広げると一度で近づく。
    if (best && largest(best.g) > largest(g) >> 8n) best = pick([best, stride(3n), stride(4n), stride(5n)])
    if (!best || largest(best.g) >= largest(g)) {
      // 二つの周期点の中間では微分が消える。周期点までの距離はずれの平方根の程度なので、その周りから選び直す。
      if (stalls++ >= MAX_STALLS) return null
      const [value, exponent] = extended(largest(g), bits)
      best = null
      // 三つ以上が重なりかけた所では、距離はずれの三乗根、四乗根の程度になる。
      for (let order = 2; order <= 4 && !(best && largest(best.g) < largest(g) >> 1n); order++) {
        if ((budget.left -= 24 * period) < 0) return null
        const share = Math.floor(exponent / order), reach = (Math.abs(value) * 2 ** (exponent - order * share)) ** (1 / order)
        const found = pick(Array.from({ length: 24 }, (_, i) => {
          const size = reach * 2 ** (Math.floor(i / 8) - 1), angle = (i % 8) * Math.PI / 4
          return step(fixedPoint(size * Math.cos(angle), share, bits), fixedPoint(size * Math.sin(angle), share, bits))
        }))
        if (found && !(best && largest(best.g) <= largest(found.g))) best = found
      }
      if (!best) return null
    }
    ;({ z, g } = best)
  }
  return null
}

// 乗数 1+μ の μ と、一周期ごとの伸び |1+μ|-1 の対数を求める。
function multiplier({ m, e }) {
  const half = (m[0] + m[3]) / 2, spread = (m[0] - m[3]) / 2, under = spread * spread + m[1] * m[2]
  const roots = under >= 0 ? [half + Math.sqrt(under), half - Math.sqrt(under)].map((v) => [v, 0]) : [[half, Math.sqrt(-under)]]
  const unit = 2 ** Math.max(-1000, Math.min(1000, e))
  // |1+μ|²-1 = 2Re μ+|μ|²。μ が小さくても符号が残る。
  const growth = Math.max(...roots.map(([re, im]) => re + (re * re + im * im) * unit / 2))
  return { size: Math.max(...roots.map(([re, im]) => Math.hypot(re, im))), growth, exponent: e, roots }
}

// 中立に近い周期点の間を抜けるまでの周期の回数。乗数 1+μ の周期点の近くを通る軌道は、2π/|μ| 回で抜ける。
function passage(slope) {
  const { size, exponent } = multiplier(slope)
  const pull = size * 2 ** Math.max(-1000, Math.min(1000, exponent))
  return pull < 1 / 8 ? 2 * Math.PI / pull : Infinity
}

// 軌道の末尾と同じ点へ戻る周期の候補を、ずれの小さい順に返す。
function candidates(orbit, n, from) {
  const [x, y] = orbit[n], found = []
  let least = NEAR ** 2
  for (let period = 1; period <= (n - from) >> 1; period++) {
    const [u, v] = orbit[n - period], gap = (u - x) ** 2 + (v - y) ** 2
    if (gap > least) continue
    // 倍の周期や、わずかに近いだけの点は候補にしない。
    least = gap / 16
    found.push(period)
    if (!gap) break
  }
  return found.reverse().slice(0, MAX_CANDIDATES)
}

// 隙間をゆっくり抜ける軌道の、一周期の写像。折り目の側を軌道に合わせて固定すると、共役や絶対値を含む式の多くは、
// 正則な写像か、その共役になる。共役の写像は二度続けると正則になるので、周期を 2 倍にして、隙間の写像を使えるようにする。
function smoothReturn(deep, orbit, n, period) {
  const program = kernelProgram(deep.program), linearize = makeLinearizer(program), c = orbit.fixedC.map((v) => deep.number(v))
  let m = [1, 0, 0, 1]
  for (let k = n - period; k < n; k++) {
    const { a, lost } = linearize(...orbit[k], ...c, 0, k)
    if (lost) return null
    m = [a[0] * m[0] + a[1] * m[2], a[0] * m[1] + a[1] * m[3], a[2] * m[0] + a[3] * m[2], a[2] * m[1] + a[3] * m[3]]
  }
  const size = Math.hypot(...m) * 1e-6, turned = Math.hypot(m[0] + m[3], m[1] - m[2]) <= size
  if (!turned && !(Math.hypot(m[0] - m[3], m[1] + m[2]) <= size)) return null
  const whole = turned ? 2 * period : period
  if (n < 2 * whole + (orbit.gaps?.at(-1).at ?? 0)) return null
  // 一周期ごとの歩みがそろっている軌道だけを、抜ける途中とみなす。
  const step = [0, 1].map((k) => [0, 1].map((i) => orbit[n - k * whole][i] - orbit[n - (k + 1) * whole][i]))
  if (!(Math.hypot(step[0][0] - step[1][0], step[0][1] - step[1][1]) < Math.hypot(...step[0]) / 4)) return null
  const folds = makeFolds(), { evaluate } = fixedFormula(deep.task.iterationFunction, deep.precision, folds, true)
  const frame = { z: orbit.fixed.at(-1), c: orbit.fixedC, n: 0, history: [] }
  folds.start()
  for (; frame.n < whole; frame.n++) if (!(frame.z = evaluate(frame))) return null
  return { period: whole, signs: folds.signs }
}

// 画面の端まで c を動かしたときの乗数の変化が、中立からのずれと同程度かどうか。
function crossesNeutral(deep, found, bits, c, period, budget) {
  if ((deep.mask & 3) === 3) return false
  const own = multiplier(found.slope), gate = own.size * 2 ** Math.min(1000, own.exponent) < 1 / 8
  const span = deep.span.map((v) => rescale(v, deep.precision, bits))
  return [[span[0], 0n], [0n, span[1]]].some(([u, w]) => {
    if (!u && !w) return false
    const other = solve(deep, found.z, bits, [c[0] + (deep.mask & 1 ? 0n : u), c[1] + (deep.mask & 2 ? 0n : w)], period, budget)
    if (!other?.slope) return false
    const moved = multiplier(other.slope), scale = 2 ** Math.max(-1000, Math.min(1000, moved.exponent - own.exponent))
    // 尖点の両側では乗数が虚軸方向へ動くので、複素数のまま比べる。
    const change = gate
      ? Math.max(...own.roots.map(([re, im]) => Math.min(...moved.roots.map(([p, q]) => Math.min(Math.hypot(p * scale - re, q * scale - im), Math.hypot(p * scale - re, -q * scale - im))))))
      : Math.abs(moved.growth * scale - own.growth)
    return change * NEUTRAL >= (gate ? own.size : Math.abs(own.growth))
  })
}

/** 参照軌道の点を順に調べ、周期点の近くに留まっていれば軌道を閉じる関数を返す。 */
export function makeCycleFinder(deep) {
  const { task, precision } = deep
  if (!deep.rebasable || !deep.autonomous || deep.program.converge || deep.program.history || deep.program.comparisons ||
    task.recordOrbit || task.readEscapeZ || task.convergenceSupersampling || task.maxIter < MIN_ITERATIONS || deep.bailout === Infinity) return null
  // 浅めの画角では参照をそのまま進めた方が正確なので、参照の長さが足りるうちは使わない。
  if (task.requiredPrecision < (task.maxIter > deep.referenceLimit ? 28 : 48)) return null
  const first = precision >= DEEP_PRECISION ? FAST_START : GAP_FIRST
  const screen = Math.max(...deep.span.map((v) => extended(v, precision)[1]))
  // 並んだ周期点のうち、前に見つけた吸引的な点。軌道の位置によって、ニュートン法が別の点へ進むことがある。
  const pulls = new Map()
  return (orbit, count, spread) => {
    const n = count - 1, from = orbit.gaps ? orbit.gaps.at(-1).at + 1 : 0
    // 区間の表は 1 + 2^k の倍数で区切るので、合流点もその番号に置く。隙間の入口はどの番号でもよい。
    const aligned = !(n & (n - 1)), later = from > 0 && count - from >= GAP_START && !((count - from) & (count - from - 1))
    if (n < first || !(aligned || later) || (count * MIN_REPEATS > task.maxIter && task.maxIter <= deep.referenceLimit) || orbit.gaps?.length >= MAX_GAPS) return false
    for (const period of candidates(orbit, count, from)) {
      const smooth = isAnalytic(kernelProgram(deep.program)) ? null : smoothReturn(deep, orbit, n, period)
      if (smooth) {
        const passed = passFolded(deep, orbit, count, smooth)
        if (passed) return passed
        if (deep.stopped()) return false
      }
      const closed = attach(deep, orbit, count, period, spread, screen, n < SLOW_START, aligned, pulls)
      if (closed) return closed
      if (deep.stopped()) return false
    }
    return false
  }
}

// 折り目の側を固定した写像で、隙間を抜ける。周期点は実際の軌道が通る所にはなくてよい。
function passFolded(deep, orbit, n, { period, signs }) {
  const { precision } = deep, budget = { left: MAX_WORK * Math.max(n, 512) }, end = orbit.fixed.at(-1)
  let bits = Math.min(precision, 256), z = end.map((v) => rescale(v, precision, bits))
  for (;;) {
    const found = solve(deep, z, bits, orbit.fixedC.map((v) => rescale(v, precision, bits)), period, budget, signs)
    if (!found?.slope || !(sizeOf(end.map((v, i) => v - rescale(found.z[i], bits, precision)), precision) < GAP_REACH)) return null
    if (bits >= precision) {
      const gap = openGap(deep, orbit, n, period, found, bits, signs)
      return gap?.gap ? gap : null
    }
    const next = Math.min(precision, 2 * bits)
    z = found.z.map((v) => rescale(v, bits, next))
    bits = next
  }
}

function attach(deep, orbit, n, period, spread, screen, fastOnly, aligned, pulls) {
  const { precision } = deep, budget = { left: MAX_WORK * Math.max(n, 512) }
  const end = orbit.fixed.at(-1)
  // 合流点での画面の大きさ。周期点がこれより遠いと、反発的な周期では画素の区別が残らない。
  const reach = screen + (Number.isFinite(spread.large) ? spread.large : 0) + REACH
  let bits = Math.min(precision, 256), found = solve(deep, end.map((v) => rescale(v, precision, bits)), bits, orbit.fixedC.map((v) => rescale(v, precision, bits)), period, budget)
  if (!found?.slope) return false
  const distance = (z) => sizeOf(end.map((v, i) => v - rescale(z[i], bits, precision)), precision)
  const away = distance(found.z)
  if (!(away < GAP_REACH)) return false
  const rough = multiplier(found.slope), repels = rough.growth > 0 && rough.growth * 2 ** Math.min(1000, rough.exponent) > REPELLING
  const hidden = -bits / 2 + 8
  // 低い桁で距離が見えた反発的な周期は、画面より遠い。
  if (repels && distance(found.z) > Math.max(reach, hidden)) return false
  while (bits < precision) {
    const next = Math.min(precision, 2 * bits)
    found = solve(deep, found.z.map((v) => rescale(v, bits, next)), next, orbit.fixedC.map((v) => rescale(v, precision, next)), period, budget)
    if (!found?.slope) return false
    bits = next
  }
  const pull = pulls.get(period)
  if (pull && multiplier(found.slope).growth > 0 && passage(found.slope) < Infinity) found = solve(deep, pull, bits, orbit.fixedC.map((v) => rescale(v, precision, bits)), period, budget) ?? found
  if (!found.slope) return false
  let near = distance(found.z) <= (passage(found.slope) < Infinity ? reach : reach - REACH), { growth, size } = multiplier(found.slope)
  // 回りながら近づくだけの中立に近い点は、軌道が抜けていくこともあるので覚えない。
  if (growth < -size / 8) pulls.set(period, found.z)
  // 近づく周期では差が縮むので、合流点での丸めは残らない。離れる周期は、画面が中立な点の近くにある場合だけ使う。
  // 中立に近い周期では伸び縮みの向きが丸めに埋もれるので、実際に間を抜けるかどうかを先に調べる。
  if (!near && growth > -(2 ** -20) * size) {
    const gap = openGap(deep, orbit, n, period, found, bits)
    if (gap && !gap.settled) return gap.wait ? false : gap
    if (gap) {
      // 並んだ周期点のうち、軌道が落ち着く方を選び直す。
      found = solve(deep, gap.settled, bits, orbit.fixedC.map((v) => rescale(v, precision, bits)), period, budget)
      if (!found?.slope) return false
      near = distance(found.z) <= reach
      ;({ growth, size } = multiplier(found.slope))
    }
  }
  // 隙間を一度抜けるまでは、参照に沿って進めた方が正確になる。周期点からの差は、画素どうしの差よりずっと大きい。
  const once = !near && Math.abs(growth) < size / 8 ? 1.25 * passage(found.slope) * period : 0
  if (n < once && once < Math.min(OWN_LENGTH, deep.referenceLimit)) return false
  // 参照を延ばせる長さが尽きる手前では、もう少し遠い周期点も使う。
  const nearby = Math.log2(NEAR) + (2 * n > deep.referenceLimit && deep.task.maxIter > deep.referenceLimit ? 2 : 0)
  if (!aligned || !(away < nearby) || (fastOnly && !(repels && precision >= DEEP_PRECISION)) || (!near && growth > 0 && !crossesNeutral(deep, found, bits, orbit.fixedC, period, budget))) return false
  if (deep.stopped()) return false
  closeOrbit(deep, orbit, n, found.points, pack(end.map((v, i) => extended(v - found.z[i], precision))), found.slope)
  return true
}

// 参照が周期点の間を抜けるまでの長い区間を、一つの写像に置き換える。戻り値の gap に、抜けた後の点と画素の差の変化を入れる。
function openGap(deep, orbit, n, period, found, precision, signs = null) {
  const { slope, z } = found, size = multiplier(slope)
  // 抜けるまでの回数は、乗数と 1 の差に反比例する。
  const length = Math.max(0, -Math.log2(size.size) - size.exponent) + 3
  if (length + Math.log2(period) < MIN_GAP) return false
  const { task } = deep, half = deep.span.map((v, i) => (deep.mask & (1 << i) ? 0n : v / 2n))
  const pixel = Math.max(deep.size[0], deep.size[1]) / 2
  // 折り目のある式で一度分かった桁は、次に近づいたときの初めの値にする。
  let { need = GAP_NEED, slack = 0 } = (signs && deep.gapNeed) || {}
  for (let attempt = 0; attempt < 5; attempt++) {
    const bits = Math.ceil(Math.max(precision, deep.precision, need, slack) + 3 * length + 64), raise = (v) => rescale(v, deep.precision, bits)
    const gap = crossGap({
      formula: task.iterationFunction, bits, c: orbit.fixedC.map(raise), period, base: z.map((v) => rescale(v, precision, bits)),
      entry: orbit.fixed.at(-1).map(raise), half: half.map(raise), need, stopped: deep.stopped, signs, ...(slack && { slope: 30 + slack }),
    })
    if (!gap) return false
    // 今の点は周期点から遠く、必要な桁が得られない。もっと近づいてから調べ直す。
    if (gap.short) return { wait: true }
    if (gap.settled) return { settled: gap.settled.map((v) => rescale(v, bits, precision)) }
    const { linear } = gap, shift = Math.max(...linear.m.map(Math.abs))
    // 隣の画素との遅れの差より、回数の誤差を十分小さくする。
    let wanted = shift > 0 ? Math.max(GAP_NEED, Math.ceil(Math.log2(pixel) - Math.log2(shift) - linear.e + 24)) : GAP_NEED
    // 折り目や共役のある式では、c を動かす向きによって画素の動きの大きさが違う。小さい方の動きも誤差に埋もれないようにする。
    const moves = [[0, 1], [2, 3]].filter((_, i) => half[i]).map(([i, j]) => Math.hypot(linear.m[i], linear.m[j])), weak = Math.min(...moves)
    const extra = signs ? Math.max(0, Math.ceil(Math.log2(shift / weak)) || 0, gap.precise - 30) : 0
    if (extra > 4) {
      // 入口での歩みと画面の幅の比から見積もり、求め直す回数を減らす。
      const entry = 2 * sizeOf(orbit.fixed.at(-1).map((v, i) => v - rescale(z[i], precision, deep.precision)), deep.precision)
      wanted = Math.max(wanted + extra, gap.precise, entry - Math.min(...half.filter(Boolean).map((v) => extended(v, deep.precision)[1])) + 30)
      if (extra > slack + 4) {
        slack = Math.max(extra, wanted - 40)
        need = 0
        deep.gapNeed = { need: wanted, slack }
      }
    }
    if (wanted > need) {
      need = wanted
      continue
    }
    // 隙間へ何度も戻る軌道は、間の飛び回りで画素ごとにばらばらになる。折り目との前後を調べるのは最初の一度だけにする。
    if (orbit.gaps) gap.guards = []
    else if (gap.guards.some(({ values }) => values[0] < -(2 ** -12))) return false
    const rounds = gap.rounds * BigInt(period)
    if (rounds < BigInt(MIN_REPEATS * n)) return false
    const count = extended(rounds, 0), point = gap.point.map((v) => rescale(v, bits, deep.precision))
    // c の差に対する、出口の点のずれ。遅れに出口での速度を掛ける。
    const [p, q] = gap.speed.m, [a, b, c, d] = linear.m, [u, w] = half.map((v) => extended(v || 1n, deep.precision))
    const wide = Math.min(u[1], w[1]), fit = [u, w].map(([v, k], i) => (half[i] ? 2 ** (wide - k) / v : 0))
    const shear = [(p * a - q * b) * fit[0], (p * c - q * d) * fit[1], (q * a + p * b) * fit[0], (q * c + p * d) * fit[1]]
    const [s, t] = gap.slope
    const record = { ...gap, at: n, period, count, exact: rounds < 2n ** 22n ? Number(rounds) : 0, half: [u, w], across: [s, -t, t, s], shear: { m: shear, e: linear.e + gap.speed.e - wide }, point }
    ;(orbit.gaps ??= []).push(record)
    orbit.push(point.map((v) => deep.number(v)))
    orbit.fixed.push(point)
    return { gap: record }
  }
  return false
}

// 合流点から後ろを一周期の点に置き換える。shift は、もとの軌道から見た周期点とのずれ。
function closeOrbit(deep, orbit, n, points, shift, turn) {
  const { precision } = deep, { fixed } = orbit
  const kept = fixed instanceof FixedOrbit ? fixed.copy(n) : fixed.slice(0, n)
  orbit.length = n
  for (const point of [...points, points[0]]) {
    kept.push(point)
    orbit.push(point.map((v) => deep.number(v)))
  }
  Object.assign(orbit, { fixed: kept, junction: n, cycle: points.length, offset: shift, turn })
}

/** 固定小数点のまま元の点へ戻った軌道を、点を繰り返して並べる代わりに閉じる。 */
export function closeRepeated(deep, orbit, n, period) {
  // 合流点は区間の区切り（1 + 2^k の倍数）に置く。
  const start = 1 + 2 ** Math.ceil(Math.log2(Math.max(4, n - period)))
  const at = (k) => orbit.fixed.at(k < n ? k : n - period + ((k - n) % period))
  const points = Array.from({ length: period }, (_, k) => at(start + k))
  const tools = makeReturn(deep, deep.precision, orbit.fixedC, period, []), turn = tools.slope(points[0])
  if (!turn) return false
  for (let k = orbit.length; k < start; k++) {
    orbit.push(orbit[n - period + ((k - n) % period)])
    orbit.fixed.push(at(k))
  }
  closeOrbit(deep, orbit, start, points, { m: [0, 0], e: 0 }, turn)
  return true
}

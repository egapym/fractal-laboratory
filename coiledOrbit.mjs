// 反発する周期軌道のそばを何百万周も回って始点へ戻る参照を、回る部分を一つの写像にまとめた短い軌道で表す。
// 回っている間の点は、周期点と全桁が同じとみなせる。残すのは、周期軌道へ着くまでの点と、離れ始めてから始点へ戻るまでの点だけで、
// 軌道の長さは周期にも倍率にもよらない。回った後の点は、周期点のまわりの座標（cyclePassage.mjs）を λ^k 倍して直接求める。
import { fixedFormula } from './customFixedFormula.mjs'
import {
  add,
  cyclePoint,
  longCoefficients,
  over,
  passageKind,
  passingHome,
  power,
  rescale,
  runHere,
  sizeOf,
  sub,
  times,
} from './cyclePassage.mjs'
import { readNumber } from './deepReference.mjs'
import { splitPair } from './pairedFloatWgsl.mjs'
import { extended } from './rebasedPerturbation.mjs'
import { escapeCount, nucleusWithin, returnMap, SHARED } from './renormalizedOrbit.mjs'

// これより浅い画角では、一周期の点をすべて並べても軽い。
export const LEAST_BITS = 6000
// 核の軌道が分かっていても、これより浅い画角では使わない。画素が周期軌道のそばを通らない。
export const LEAST_KNOWN = 400
// 参照の軌道を一反復ずつ計算しても、数分で終わる桁数。
export const PLAIN_PRECISION = 2 ** 18
// 周期軌道へ着く点を探す桁数、反復数、周期の上限と、着いたとみなす近さ（2 の冪）。
const LOOK_BITS = 512,
  MAX_APPROACH = 64,
  MAX_CYCLE = 8,
  LANDED = -300
// 回った後の点を求める桁数と、その点の周期点からの距離（2 の冪）。回っている間の点は、ここまで周期点と同じとみなす。
const FINE_BITS = 900,
  LEAVING = 120
// 点を求め直すときのために残す、周期点と乗数の桁数。
const LONG_BITS = 2 ** 15
// 始点へ戻ったとみなす距離（2 の冪）と、周期軌道を離れてから戻るまでの反復数の上限。
const BACK = -100,
  MAX_RETURN = 20_000
// 核の位置に残す、画角の桁より細かい桁。
const SPARE = 64
// 核を求め直すときに余分に残す桁。相似形の中へ寄っても、この桁までは求め直さずに済む。
const INNER_DETAIL = 4096
// 一度で核が決まる、中心から核までの近さ（周期点に着いた距離に対する比、2 の冪）。
const SURE = 192
// 覚えておく核の数。
const MAX_KEPT = 8

const abs = (v) => (v < 0n ? -v : v)
const shift = (v, by) => (by >= 0 ? v << BigInt(by) : v >> BigInt(-by))

// 桁数を選んで一反復を計算する道具。start は、桁数から始点を返す。
export function makeTool(formula, start) {
  const kept = new Map()
  const at = (bits) => {
    if (!kept.has(bits)) {
      if (kept.size > 8) kept.delete(kept.keys().next().value)
      const { evaluate, math } = fixedFormula(formula, bits, null, true)
      kept.set(bits, { step: (z, c) => evaluate({ z, c, n: 0, history: [] }), start: start.map(math.literal) })
    }
    return kept.get(bits)
  }
  return { at, formula, analytic: true }
}

// 反発する周期軌道へ着く反復数と、その周期。着かなければ null。
function landingOf(tool, c, bits) {
  const { step, start } = tool.at(LOOK_BITS),
    parameter = rescale(c, bits, LOOK_BITS),
    points = [start]
  for (let n = 1; n <= MAX_APPROACH; n++) {
    const z = step(points[n - 1], parameter)
    if (!z || sizeOf(z, LOOK_BITS) > 64) return null
    points.push(z)
    for (let cycle = 1; cycle <= Math.min(MAX_CYCLE, n - 1); cycle++) {
      const gap = sub(z, points[n - cycle])
      if (!gap.some(Boolean) || sizeOf(gap, LOOK_BITS) < LANDED) return { enter: n - cycle, cycle }
    }
  }
  return null
}

/**
 * c（2^-bits が単位）の軌道が周期軌道へ着く様子。at 番目の点の周期点からのずれ offset（仮数と 2 の指数）と、周期点 point、乗数 slope。
 * 桁の多い計算はここだけで、軌道の点は unroll で何桁でも求められる。
 */
function landAt(tool, c, bits, { enter }, { cycle, list: polynomial, flips }) {
  const { step, start } = tool.at(bits),
    list = polynomial ? longCoefficients(tool, c, bits) : null
  if (polynomial && !list) return null
  let z = start
  for (let n = 0; n < enter; n++) z = step(z, c)
  const around = cyclePoint(
    { step: (digits) => tool.at(digits).step, list, flips },
    rescale(z, bits, 256),
    256,
    cycle,
    c,
    bits,
  )
  if (!around) return null
  const w = sub(z, around.point)
  if (!w.some(Boolean)) return null
  const [x, y] = rescale(around.slope, bits, 60).map(Number),
    gain = Math.log2(Math.hypot(x, y)) - 60,
    away = -sizeOf(w, bits),
    scale = Math.min(bits, LONG_BITS)
  // 周期点のごく近くへ着かない軌道では、まとめる部分が短い。
  if (!(gain > 0.05) || !(away > 2 * LEAVING)) return null
  return {
    at: enter,
    cycle,
    gain,
    away,
    landing: {
      scale,
      offset: { m: w.map((v) => shift(v, scale - bits + away)), e: -away },
      point: rescale(around.point, bits, scale),
      slope: rescale(around.slope, bits, scale),
      c: rescale(c, bits, scale),
    },
  }
}

/** 周期点から offset だけずれた所へ着いた軌道が、rounds 周して 2^-leaving ほど離れた所 z を、scale 桁で求める。誤差は、その距離の 2 乗に比例する。 */
function leave(tool, { cycle, gain, away, landing }, scale, leaving) {
  const { step } = tool.at(scale),
    [c, point, slope] = [landing.c, landing.point, landing.slope].map((v) => rescale(v, landing.scale, scale)),
    rounds = Math.floor((away - leaving) / gain)
  // ψ(x) = x + bend·x² + … の係数。差分の刻みは、三次の項が桁に残らない小ささにする。
  const fine = Math.floor(scale / 3),
    by = 1n << BigInt(scale - fine)
  const lap = (from) => {
    let z = add(point, from)
    for (let n = 0; n < cycle; n++) z = step(z, c)
    return sub(z, point)
  }
  const bend = over(
      add(lap([by, 0n]), lap([-by, 0n])).map((v) => shift(v, 2 * fine - 1)),
      sub(times(slope, slope, scale), slope),
      scale,
    ),
    turned = power(slope, rounds, scale),
    moved = times(rescale(landing.offset.m, landing.scale, scale), turned.m, scale).map((v) =>
      shift(v, turned.e + landing.offset.e),
    )
  return { rounds, turned, moved, bend, z: add(add(point, moved), times(bend, times(moved, moved, scale), scale)) }
}

/**
 * 周期軌道へ着いた軌道の続きを、scale 桁で求める。points は 2^-scale が単位の点で、at 番目の点から次の点までに、周期 cycle の軌道を rounds 周する。
 * 回った後の点は、周期点から 2^-leaving ほど離れた所から並べる。
 */
export function unroll(tool, landed, scale, leaving) {
  const { at, cycle, landing } = landed,
    { step, start } = tool.at(scale),
    c = rescale(landing.c, landing.scale, scale)
  const points = [start]
  for (let n = 0; n < at; n++) points.push(step(points[n], c))
  const { rounds, turned, moved, bend, z: left } = leave(tool, landed, scale, leaving)
  let z = left
  points.push(z)
  for (let n = 1; n <= MAX_RETURN; n++) {
    z = step(z, c)
    if (!z || sizeOf(z, scale) > 64) return null
    points.push(z)
    const back = sub(z, start)
    if (!back.some(Boolean) || sizeOf(back, scale) < BACK) {
      points[points.length - 1] = start
      return { rounds, points, scale, turned, moved, bend, period: at + cycle * rounds + n }
    }
  }
  return null
}

/** 始点から u（2^-bits が単位）だけ離れた点の軌道が、核の周回より早く周期軌道を離れた後、steps 回以内に半径 limit の外へ出るか。 */
export function escapesFrom({ formula, start, c, bits: from, at, cycle, gain, away, landing }, u, bits, limit, steps) {
  const tool = makeTool(formula, start),
    wide = Math.ceil(away / 64) * 64 + FINE_BITS,
    { step, start: first } = tool.at(wide),
    parameter = rescale(c, from, wide)
  let z = first,
    moved = add(first, rescale(u, bits, wide))
  for (let n = 0; n < at; n++) {
    z = step(z, parameter)
    moved = step(moved, parameter)
  }
  const { scale, offset } = landing,
    // 核の軌道のずれに、動いた分を足す。
    gap = add(sub(moved, z), offset.m.map((v) => shift(v, wide - scale + offset.e)))
  if (!gap.some(Boolean)) return false
  const near = -sizeOf(gap, wide),
    { step: next, start: still } = tool.at(FINE_BITS),
    fixed = rescale(landing.c, scale, FINE_BITS)
  let now
  if (near > 2 * LEAVING) {
    const exact = { m: gap.map((v) => shift(v, scale - wide + near)), e: -near }
    now = leave(tool, { cycle, gain, away: near, landing: { ...landing, offset: exact } }, FINE_BITS, LEAVING).z
  } else {
    now = add(still, rescale(u, bits, FINE_BITS))
    for (let n = 0; n < at; n++) now = next(now, fixed)
  }
  for (let n = 0; n < steps; n++) {
    if (Math.hypot(...now.map((v) => readNumber(v, FINE_BITS))) > limit) return true
    now = next(now, fixed)
    if (!now) return true
  }
  return false
}

// 式の空白の有無によらない、核を区別する条件。
const keyOf = (formula, start) => JSON.stringify([formula.replaceAll(/\s/g, ''), ...start.map((v) => Number(v ?? 0))])

/** 核 c のまわりを描くための短い軌道。まとめられない軌道なら null を返す。別のスレッドへそのまま渡せる。 */
export function coilOf({ formula, start, c, bits }) {
  const tool = makeTool(formula, start)
  if (bits < LEAST_BITS) return null
  const known = landingOf(tool, c, bits),
    kind = known && passageKind(tool, c, bits, known.enter, known.cycle),
    landed = kind && landAt(tool, c, bits, known, kind),
    found = landed && unroll(tool, landed, FINE_BITS, LEAVING)
  if (!found) return null
  const { rounds, points, scale, period } = found
  return { key: keyOf(formula, start), formula, start, c, bits, kind, ...landed, rounds, points, scale, period }
}

/** 画角の中心 center の近くにある核を、全桁で求め直してから、短い軌道を作る。 */
export const findCoil = (request) => runHere(searchCoil(request))

/** findCoil と同じ。長い計算は、runSegment に渡す条件の並びを yield して頼む。width は、同時に頼む数の目安。 */
export function* searchCoil({ formula, start, center, bits }, width = 1, tries = 2) {
  const near = coilOf({ formula, start, c: center, bits })
  if (!near) return null
  const { at, cycle, kind, period, points, scale, away, gain } = near,
    tool = makeTool(formula, start)
  // 始点へちょうど何周かで戻る、周期軌道の上の点から数える。
  const enter = at + ((period - at) % cycle)
  const fine = Math.ceil((bits + INNER_DETAIL) / 64) * 64,
    far = Math.ceil(16 * Math.sqrt(fine * gain * cycle)) + 1024
  const found = yield* passingHome(
    tool,
    {
      near: center,
      from: bits,
      guess: [0n, 0n],
      enter,
      kind,
      count: (period - enter) / cycle,
      digits: fine - away + SPARE,
      bits: fine + far,
      trail: (back) => ({ point: points.at(-1 - back * cycle), bits: scale }),
    },
    width,
  )
  if (!found) return null
  const c = rescale(found.c, found.bits, fine),
    moved = sub(c, rescale(center, bits, fine))
  // 核は、中心での乗数を使って求める。中心が遠いと乗数の違いが残るので、求めた核から求め直す。
  return tries > 1 && moved.some(Boolean) && sizeOf(moved, fine) > -away - SURE
    ? yield* searchCoil({ formula, start, center: c, bits: fine }, width, tries - 1)
    : coilOf({ formula, start, c, bits: fine })
}

// 核のまわりの相似形の大きさ（-log2）。c と始点のずれが一周期後に何倍になるかを、短い軌道に沿って掛け合わせる。
// 共役の関数になる反復もあるので、微分は縦横の行列で持つ。
function depthOf({ points, scale, at, cycle, rounds, gain, c, bits }, tool) {
  const { step } = tool.at(scale),
    parameter = rescale(c, bits, scale),
    near = 300,
    one = 1n << BigInt(scale - near),
    [start] = points
  const rate = (z, inC) => {
    const base = step(z, parameter),
      [[a, b], [p, q]] = [
        [one, 0n],
        [0n, one],
      ].map((by) =>
        sub(inC ? step(z, add(parameter, by)) : step(add(z, by), parameter), base).map((v) => readNumber(shift(v, near), scale)),
      )
    return [a, p, b, q]
  }
  const product = (a, b) => [a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3]],
    plus = (a, b) => a.map((v, i) => v + b[i]),
    size = (m) => Math.log2(Math.abs(m[0] * m[3] - m[1] * m[2])) / 2
  // 始点は臨界点なので、ずれの degree 乗で動く。
  const moved = (by) => {
    const to = step(add(start, [1n << BigInt(scale - by), 0n]), parameter)
    return Math.log2(Math.hypot(...sub(to, step(start, parameter)).map((v) => readNumber(v, scale))))
  }
  const [close, closer] = [40, 80].map(moved),
    degree = Math.round((close - closer) / 40)
  let inC = rate(start, true),
    inZ = close + 40 * degree
  for (let n = 1; n < at; n++) {
    const slope = rate(points[n])
    inC = plus(product(slope, inC), rate(points[n], true))
    inZ += size(slope)
  }
  // λ 倍と、c のずれによる周期点の動きを、周回の数だけ繰り返す。
  let z = points[at],
    turn = [1, 0, 0, 1],
    added = [0, 0, 0, 0]
  for (let n = 0; n < cycle; n++) {
    const slope = rate(z)
    added = plus(product(slope, added), rate(z, true))
    turn = product(slope, turn)
    z = step(z, parameter)
  }
  const [a, b, p, q] = plus(turn, [-1, 0, 0, -1]),
    back = [q, -b, -p, a].map((v) => v / (a * q - b * p))
  let total = size(plus(inC, product(back, added))) + rounds * gain
  inZ += rounds * gain
  for (let n = at + 1; n < points.length - 1; n++) {
    const more = size(rate(points[n]))
    total += more
    inZ += more
  }
  return total + inZ / (degree - 1)
}

/**
 * 倍率 view（log2）の画面の中に、周期軌道を長く回る核があり、その相似形が見えていれば、その核を返す。見えていなければ、その相似形の中で中心に最も近い核を返す。
 * depth は、画面に全体が収まる相似形の大きさ（log2）、aspect は画面の高さ / 幅。
 * known は、すでに分かっている短い軌道。centered は、全体が見える倍率で中央にあることを表す。coil は、移った先の参照に使える短い軌道。
 * 相似形の中は z^d + c と同じ形なので、nearest（findNearestNucleus）を浅い画角のまま使える。
 */
export function* searchShown({ formula, start, center, bits, depth, view = depth, aspect = 1, known = null }, width = 1, nearest = null) {
  if (bits < LEAST_BITS) return null
  const coil = known ?? (yield* searchCoil({ formula, start, center, bits }, width))
  if (!coil) return null
  const own = depthOf(coil, makeTool(formula, start)),
    away = sub(center, rescale(coil.c, coil.bits, bits)),
    apart = sizeOf(away, bits),
    // 画面の半幅は 2^(1 - view)。sizeOf は整数に切り上げるので、画面の端は倍精度の値で見分ける。
    scale = Math.floor(view),
    inside = [1, aspect].every((side, i) => Math.abs(readNumber(shift(away[i], scale), bits)) <= side * 2 ** (1 + scale - view)),
    whole = { c: coil.c, bits: coil.bits, period: coil.period, depth: own, coil }
  if (inside && own >= depth - 2 && own <= depth + 6)
    return { ...whole, centered: Math.abs(own - depth) <= 2 && apart < -depth - 5 }
  return nearest && (yield* searchInner(coil, whole, { away, apart, bits, depth }, width, nearest))
}

// 核 whole の相似形の中で、核から away 離れた画面の中心に最も近い核。
function* searchInner(coil, whole, { away, apart, bits, depth }, width, nearest) {
  const wanted = Math.ceil((Math.max(0, depth + apart) + 256) / 256) * 256,
    map = apart < -coil.away - wanted && mapOf(coil, wanted)
  if (!map) return null
  const { number, unit, degree } = map,
    spot = number.mul(number.read(away, bits), unit),
    inner = depth - number.log(unit)
  // 相似形より遠くまで見える画面や、相似形から離れた画面では、相似形そのものが最も近い。
  if (inner < -2 || spot.e > 4) return { ...whole, centered: false }
  const found = nearest({
    formula: `z^${degree}+c`,
    center: number.write(spot, number.bits),
    bits: number.bits,
    depth: inner,
  })
  if (!found) return null
  if (found.period === 1) return { ...whole, centered: false }
  const lowest = Math.ceil(number.log(unit) + found.depth) + INNER_DETAIL / 4
  // 核の桁が、見つけた相似形の深さに足りなければ、同じ核を多くの桁で求め直す。
  const finer = coil.bits >= lowest ? coil : yield* searchCoil({ formula: coil.formula, start: coil.start, center: rescale(coil.c, coil.bits, lowest), bits: lowest }, width)
  // 見つけた核がごく小さければ、元の面へ戻す係数にも、その大きさを見分ける桁が要る。
  const exact = finer && mapOf(finer, Math.ceil(found.depth) + 256)
  if (!exact) return null
  const moved = exact.number.over(exact.number.read(found.c, found.bits), exact.unit)
  return {
    c: add(finer.c, exact.number.write(moved, finer.bits)),
    bits: finer.bits,
    period: coil.period * found.period,
    depth: number.log(unit) + found.depth,
    centered: found.centered,
    coil: finer,
  }
}

const kept = []
/** 求めた軌道を、同じ核のまわりを描くときのために覚える。 */
export function rememberCoil(coil) {
  if (!coil || kept.includes(coil)) return
  kept.unshift(coil)
  kept.length = Math.min(kept.length, MAX_KEPT)
}

/** 覚えてある軌道のうち、倍率 zoom の画面の中に核があるもの。なければ、画面を相似形の中に含むもの。 */
export function coilShown({ formula, start, center, bits, zoom }) {
  const key = keyOf(formula, start),
    depth = sizeOf([zoom.bigInt], zoom.scale),
    // 画面の半幅は 2^(1 - zoom)。大きさはどちらも整数に切り上がるので、その分だけ広く取る。
    near = kept
      .filter((coil) => coil.key === key && coil.bits > depth + SPARE)
      .map((coil) => ({ coil, apart: sizeOf(sub(rescale(coil.c, coil.bits, bits), center), bits) }))
  return (near.find(({ apart }) => apart <= 3 - depth) ?? near.find(({ coil, apart }) => apart < -coil.away - FINE_BITS))?.coil ?? null
}

// 画面のそばとみなす、中心から核までの距離（画面の幅に対する比）。画素の位置の誤差は、f32 の丸めで画面の幅の REACH / 2^24 倍になる。
// 幅 1000 画素なら 1/30 画素にあたり、相似形の縁へ数百倍まで寄った画角でも、核の軌道を参照に使える。
const REACH = 512n
const startOf = ({ task }) => [task.z0Real ?? task.z0?.[0] ?? 0, task.z0Imag ?? task.z0?.[1] ?? 0]
const centerOf = (deep) => deep.frame(Math.floor(deep.task.w / 2), Math.floor(deep.task.h / 2)).c

// 入れ子の核を探す円の中心（画面の幅に対する比）と半径（2 の冪）。近い核ほど、画素の位置に桁が残る。
// 画面の中は小さい円に分けて中央から順に調べる。なければ、画面の中で最も長く留まる点の、脱出するまでの軌道を使う。
// どの点も脱出しなければ、画面は一つの核の内側にあるので、円を広げて探す。
const INNER = [0, 1, -1, 2, -2]
const SPOTS = INNER.flatMap((x) => INNER.map((y) => [x / 5, y / 5])).sort((a, b) => Math.hypot(...a) - Math.hypot(...b))
const SPOT = -2,
  MAX_RING = 64
// 入れ子の核の参照に並べる点の上限。
const MAX_POINTS = 2 ** 20

/**
 * この画角の参照に使える、覚えてある軌道。核が画面から遠ければ、核の相似形の中で、画面のそばにある核の軌道を作る。
 * nested は、その核の位置 shift（元の核からのずれ）と、何周期で始点へ戻るかと、途中で始点の近くを通る点のずれ。
 */
export function coilFor(deep) {
  const { task, precision } = deep
  if (!canCoil(deep)) return null
  const key = keyOf(task.iterationFunction, startOf(deep)),
    c = centerOf(deep),
    width = deep.span.map(abs).reduce((a, b) => (a > b ? a : b))
  const known = kept
    .filter((coil) => coil.key === key && coil.bits >= task.requiredPrecision + SPARE)
    .map((coil) => ({ coil, shift: sub(c, rescale(coil.c, coil.bits, precision)) }))
  const within = (reach) => known.find(({ shift }) => shift.every((v) => abs(v) <= reach * width))?.coil,
    shown = within(1n)
  if (shown) return shown
  for (const { coil, shift: away } of known) {
    const nested = nestedIn(coil, away, width, precision, 1.001 * Math.sqrt(deep.bailout) + 0.2)
    if (nested) return { ...coil, nested }
  }
  return within(REACH) ?? null
}

// 核ごとの一周期の写像と、最後に求めた画角の参照。
const maps = new WeakMap(),
  views = new WeakMap()
function nestedIn(coil, ...view) {
  let last = views.get(coil)
  if (!last?.view.every((v, i) => String(v) === String(view[i]))) views.set(coil, (last = { view, found: searchNested(coil, ...view) }))
  return last.found
}

// 一周期分の写像を、bits 桁以上で求める。共役の関数になる反復がある軌道では、複素数の一つの係数で表せない。
function mapOf(coil, bits) {
  if (!coil.kind.plain) return null
  const key = coil.points
  let map = maps.get(key)
  if (!(map?.number.bits >= bits)) maps.set(key, (map = returnMap(makeTool(coil.formula, coil.start), coil, bits, unroll)))
  return map
}

// 核 coil の相似形の中で、核から away 離れた幅 width の画面のそばにある核。長さは 2^-bits が単位。
function searchNested(coil, away, width, bits, limit) {
  const size = sizeOf(away, bits),
    // 画面の位置を、画素より細かく決める桁数。
    wanted = Math.ceil((size - sizeOf([width], bits) + 192) / 256) * 256
  // 相似形から離れるほど、写像の高次の項が効く。
  if (!(size < -coil.away - wanted)) return null
  const map = mapOf(coil, wanted)
  if (!map) return null
  const { number, unit, degree, kappa } = map,
    center = number.mul(number.read(away, bits), unit),
    reach = sizeOf([width], bits) + number.log(unit)
  const broad = number.mul(number.read([width, 0n], bits), unit),
    steps = Math.floor(MAX_POINTS / coil.points.length)
  const closed = (from, ring) => {
    const found = nucleusWithin(number, degree, from, reach + ring, steps)
    return (
      found && {
        center: found.c,
        shift: number.over(found.c, unit),
        period: found.period,
        returns: found.returns.map((w) => ({ ...number.over(w, kappa), number })),
        stops: [number.zero, ...found.returns, number.zero],
        map,
      }
    )
  }
  const spots = SPOTS.map((spot) => {
    const offset = number.read(spot.map((v) => BigInt(Math.round(v * 2 ** 20))), 20)
    return number.plus(center, number.mul(broad, offset))
  })
  for (const spot of spots) {
    const found = closed(spot, SPOT)
    // 画面の外の核より、画面の中の脱出する軌道の方が近い。
    if (found && number.log(number.plus(found.center, number.minus(center))) < number.log(broad) - 0.5) return found
  }
  const counts = spots.map((spot) => escapeCount(number, degree, spot, steps)),
    longest = Math.max(...counts)
  if (longest < steps) return escapingIn(coil, map, spots[counts.indexOf(longest)], limit)
  for (let ring = 0; ring <= MAX_RING; ring++) {
    const found = closed(center, ring)
    if (found) return found
  }
  return null
}

// 相似形の中の点 c（float）の、大きさが limit を越えるまでの軌道。始点のごく近くへ戻る間は、元の核と同じ点を繰り返す。
// 最後の一周は周期軌道を早く離れるので、周回数 rounds を求め直し、その後の点 rest を並べる。count は脱出までの反復数。
function escapingIn(coil, map, c, limit) {
  const { number, degree, unit, kappa, landed } = map,
    { mul, plus, over } = number,
    { at, cycle, gain, landing, period } = coil,
    shift = over(c, unit),
    returns = [],
    stops = [number.zero]
  let w = number.zero
  while (returns.length < MAX_POINTS) {
    w = plus(number.power(w, degree), c)
    const back = over(w, kappa)
    if (back.e > SHARED) break
    returns.push({ ...back, number })
    stops.push(w)
  }
  const from = returns.at(-1) ?? number.zero,
    offset = plus(
      plus(number.from(landing.offset, landing.scale), mul(landed.inZ, number.power(from, degree))),
      mul(landed.inC, shift),
    ),
    away = -offset.e,
    tool = makeTool(coil.formula, coil.start),
    { step, start } = tool.at(FINE_BITS),
    parameter = rescale(landing.c, landing.scale, FINE_BITS)
  let z = add(start, number.write(from, FINE_BITS)),
    rounds = 0
  if (away > 2 * LEAVING) {
    const exact = { m: rescale(offset.m, number.bits, landing.scale), e: offset.e }
    ;({ z, rounds } = leave(tool, { cycle, gain, away, landing: { ...landing, offset: exact } }, FINE_BITS, LEAVING))
  } else z = step(z, parameter)
  const rest = [z]
  while (Math.hypot(...rest.at(-1).map((v) => readNumber(v, FINE_BITS))) <= limit) {
    if (rest.length > MAX_RETURN) return null
    z = step(z, parameter)
    if (!z) return null
    rest.push(z)
  }
  return {
    shift,
    period: returns.length + 1,
    returns,
    stops,
    map,
    escape: { rest, rounds, count: returns.length * period + (rounds ? at + cycle * rounds : 1) + rest.length - 1 },
  }
}

/** 参照を短い軌道で表せる設定かどうか。途中の点を一つずつ集計する描画では使えない。 */
export function canCoil({ task, rebasable, autonomous, mask, program, bailout }) {
  return (
    !!task.coiled &&
    // knownCoil は、浅い画角でも、分かっている核の軌道を使う設定（中心の動かないアニメーション）。
    task.requiredPrecision > (task.knownCoil ? LEAST_KNOWN : LEAST_BITS) &&
    !!rebasable &&
    autonomous &&
    !mask &&
    bailout < Infinity &&
    // 軌道の点を読み戻さず GPU だけで集計する描画なら、まとめた周回の点がなくてもよい。
    (!task.recordOrbit || !!task.closeOrbit) &&
    !task.readEscapeZ &&
    !task.convergenceSupersampling &&
    !program.converge &&
    !program.comparisons &&
    !program.history &&
    !program.special
  )
}

/** 画角の中心が反発する周期軌道へ着くなら、findCoil に渡す条件を返す。 */
export function coilRequest(deep) {
  if (!canCoil(deep)) return null
  const { task, precision } = deep,
    start = startOf(deep),
    center = centerOf(deep)
  return (
    landingOf(makeTool(task.iterationFunction, start), center, precision) && {
      formula: task.iterationFunction,
      start,
      center,
      bits: precision,
    }
  )
}

// 始点のほかは、f32 の計算に足りる桁だけを持つ点の並び。相似形の中の核では、points を何度も繰り返す。
// 脱出する軌道では、from 番目からの点を rest に置く。
// returns は、繰り返しの継ぎ目の点の、始点からのずれ（仮数と 2 の指数）。slope は、そのずれ u から、u と c についての一反復の微分を求める。
class CoiledOrbit {
  constructor({ points, scale }, start, precision, { returns = [], slope, rest = null, from = Infinity } = {}) {
    Object.assign(this, { points, scale, start, precision, returns, rest, from, turn: points.length - 1 })
    if (slope) this.slope = (n) => (n >= from || n % this.turn || !returns[n / this.turn - 1] ? null : slope(returns[n / this.turn - 1]))
  }

  get length() {
    return this.rest ? this.from + this.rest.length : this.turn * (this.returns.length + 1) + 1
  }

  at(n) {
    if (n < 0) n += this.length
    if (!(n < this.length)) return undefined
    if (n >= this.from) return rescale(this.rest[n - this.from], this.scale, this.precision)
    if (n % this.turn) return rescale(this.points[n % this.turn], this.scale, this.precision)
    const back = this.returns[n / this.turn - 1]
    return back ? add(this.start, back.number.write(back, this.precision)) : this.start
  }

  gap(n) {
    if (n >= this.from) return sub(this.rest[n - this.from], this.points[0]).map((v) => extended(v, this.scale))
    const back = n % this.turn ? null : this.returns[n / this.turn - 1]
    return back
      ? back.m.map((v) => extended(v, back.number.bits)).map(([v, e]) => [v, v ? e + back.e : e])
      : sub(this.points[n % this.turn], this.points[0]).map((v) => extended(v, this.scale))
  }
}

/** 短い軌道を、一周期で閉じた参照の形にする。 */
export function coiledReference(deep, coil) {
  const { precision } = deep,
    { points, scale, at, cycle, rounds, nested } = coil,
    length = points.length - 1,
    base = rescale(coil.c, coil.bits, precision),
    fixedC = nested ? add(base, nested.map.number.write(nested.shift, precision)) : base
  const { returns = [], escape } = nested ?? {},
    // 最後の一周の始まり。
    final = returns.length * length,
    from = escape ? final + (escape.rounds ? at : 0) + 1 : Infinity
  const fixed = new CoiledOrbit(
      coil,
      deep.initial,
      precision,
      nested && { returns, slope: slopeIn(nested.map), rest: escape?.rest, from },
    ),
    once = points.map((point) => point.map((v) => readNumber(v, scale)))
  const orbit = Array.from({ length: fixed.length }, (_, n) =>
    n < from ? once[n % length] : escape.rest[n - from].map((v) => readNumber(v, scale)),
  )
  returns.forEach((back, k) => {
    const moved = back.number.write(back, 1100)
    orbit[(k + 1) * length] = once[0].map((v, i) => v + readNumber(moved[i], 1100))
  })
  // ends は、周回をまとめた点のうち、最後の一周の前まで。last は、周回数の違う最後の一周。
  const ends = escape ? final : orbit.length - 1,
    last = escape?.rounds ? { at: final + at, rounds: escape.rounds } : null
  Object.assign(orbit, { fixed, fixedC, precision, coil: { at, cycle, rounds, length, ends, last, turns: turnsOf(coil, sizeOf(deep.span, precision)) } })
  if (!escape) orbit.period = orbit.length - 1
  const [x, y] = deep.locate(fixedC)
  return {
    x,
    y,
    c: fixedC.map((v) => deep.number(v)),
    orbit,
    result: [escape ? escape.count + 3 : 2, 0, 0, 0],
    bla: null,
  }
}

// 一周期をまとめた w → w^degree + C に使う値。stops は、始点の近くへ戻る点の w で、画素が脱出とみなせる大きさになる前まで並べる。
const MOST_STOP = 9,
  MAP_BITS = 256
// width は、画面の幅の大きさ（2 の冪）。画面が相似形よりずっと大きければ、どの画素も一周期で離れるので使わない。
const WIDE_VIEW = 16
function turnsOf(coil, width) {
  const map = coil.nested?.map ?? mapOf(coil, MAP_BITS)
  if (!map || width + map.number.log(map.unit) > WIDE_VIEW) return null
  const { number, degree, kappa, unit } = map,
    { stops } = coil.nested ?? { stops: [number.zero, number.zero] },
    end = stops.findIndex(({ e }) => e > MOST_STOP),
    split = (a) => [...a.m.map((v) => readNumber(v, number.bits)), a.e]
  const shown = stops.slice(0, end < 0 ? stops.length : end)
  return {
    degree,
    unit: number.log(unit),
    values: [
      ...split(kappa),
      coil.period,
      ...split(unit),
      shown.length - 1,
      ...split(number.over(number.one, kappa)),
      Number(end < 0 && !coil.nested?.escape),
      // 下位の桁は、吸引的な周期を確かめる計算だけで使う。
      ...shown.flatMap((w) => {
        const pairs = number.write(w, 1100).map((v) => splitPair(readNumber(v, 1100)))
        return [0, 1].flatMap((k) => pairs.map((pair) => pair[k]))
      }),
    ],
  }
}

// 始点から u だけ離れた点での一反復の微分。始点は臨界点なので、z については degree·lead·u^(degree-1) になる。
function slopeIn({ number, degree, lead, born }) {
  const matrix = (a) => {
    const [x, y] = a.m.map((v) => readNumber(v, number.bits))
    return { m: Float64Array.from([x, -y, y, x]), e: a.e }
  }
  const times = number.read([BigInt(degree), 0n], 0)
  return (u) => ({ a: matrix(number.mul(number.mul(times, lead), number.power(u, degree - 1))), b: matrix(born) })
}

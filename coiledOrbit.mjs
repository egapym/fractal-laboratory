// 反発する周期軌道のそばを何百万周も回って始点へ戻る参照を、回る部分を一つの写像にまとめた短い軌道で表す。
// 回っている間の点は、周期点と全桁が同じとみなせる。残すのは、周期軌道へ着くまでの点と、離れ始めてから始点へ戻るまでの点だけで、
// 軌道の長さは周期にも倍率にもよらない。回った後の点は、周期点のまわりの座標（cyclePassage.mjs）を λ^k 倍して直接求める。
import { fixedFormula } from './customFixedFormula.mjs'
import {
  add,
  cyclePoint,
  isPolynomial,
  longCoefficients,
  over,
  passingHome,
  power,
  rescale,
  runHere,
  sizeOf,
  sub,
  times,
} from './cyclePassage.mjs'
import { readNumber } from './deepReference.mjs'
import { extended } from './rebasedPerturbation.mjs'

// これより浅い画角では、一周期の点をすべて並べても軽い。
export const LEAST_BITS = 6000
// 周期軌道へ着く点を探す桁数、反復数、周期の上限と、着いたとみなす近さ（2 の冪）。
const LOOK_BITS = 512,
  MAX_APPROACH = 64,
  MAX_CYCLE = 8,
  LANDED = -300
// 回った後の点を求める桁数と、その点の周期点からの距離（2 の冪）。回っている間の点は、ここまで周期点と同じとみなす。
const FINE_BITS = 900,
  LEAVING = 120
// 始点へ戻ったとみなす距離（2 の冪）と、周期軌道を離れてから戻るまでの反復数の上限。
const BACK = -100,
  MAX_RETURN = 20_000
// 核の位置に残す、画角の桁より細かい桁。
const SPARE = 64
// 一度で核が決まる、中心から核までの近さ（周期点に着いた距離に対する比、2 の冪）。
const SURE = 192
// 覚えておく核の数。
const MAX_KEPT = 8

const abs = (v) => (v < 0n ? -v : v)
const shift = (v, by) => (by >= 0 ? v << BigInt(by) : v >> BigInt(-by))

// 桁数を選んで一反復を計算する道具。start は、桁数から始点を返す。
function makeTool(formula, start) {
  const kept = new Map()
  const at = (bits) => {
    if (!kept.has(bits)) {
      if (kept.size > 8) kept.delete(kept.keys().next().value)
      const { evaluate, math } = fixedFormula(formula, bits, null, true)
      kept.set(bits, { step: (z, c) => evaluate({ z, c, n: 0, history: [] }), start: start.map(math.literal) })
    }
    return kept.get(bits)
  }
  return { at, analytic: true }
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
 * c（2^-bits が単位）の軌道が、周期軌道を長く回ってから始点の近くへ戻るなら、回る部分をまとめた軌道を返す。
 * points は 2^-scale が単位の点で、at 番目の点から次の点までに、周期 cycle の軌道を rounds 周する。
 */
function coilAt(tool, c, bits, known) {
  const { enter, cycle } = known,
    { step } = tool.at(bits),
    scale = FINE_BITS
  const list = longCoefficients(tool, c, bits)
  if (!list) return null
  let z = tool.at(bits).start
  const head = [z]
  for (let n = 0; n < enter; n++) head.push((z = step(z, c)))
  const around = cyclePoint(
    { step: (digits) => tool.at(digits).step, list },
    rescale(z, bits, 256),
    256,
    cycle,
    c,
    bits,
  )
  if (!around) return null
  const w = sub(z, around.point)
  if (!w.some(Boolean)) return null
  const slope = rescale(around.slope, bits, scale),
    [x, y] = rescale(around.slope, bits, 60).map(Number)
  const gain = Math.log2(Math.hypot(x, y)) - 60,
    away = -sizeOf(w, bits)
  // 周期点のごく近くへ着かない軌道では、まとめる部分が短い。
  if (!(gain > 0.05) || !(away > 2 * LEAVING)) return null
  const rounds = Math.floor((away - LEAVING) / gain)
  // ψ(x) = x + bend·x² + … の係数。差分の刻みは、三次の項が桁に残らない小ささにする。
  const few = list.map((a) => rescale(a, bits, scale)),
    point = rescale(around.point, bits, scale),
    by = 1n << BigInt(scale - 300)
  const lap = (at) => {
    let z = add(point, at)
    for (let n = 0; n < cycle; n++) z = few.reduceRight((sum, a) => add(times(sum, z, scale), a), [0n, 0n])
    return sub(z, point)
  }
  const bend = over(
    add(lap([by, 0n]), lap([-by, 0n])).map((v) => shift(v, 599)),
    sub(times(slope, slope, scale), slope),
    scale,
  )
  const own = -sizeOf(w, bits),
    turned = power(slope, rounds, scale)
  const moved = times(
    w.map((v) => shift(v, scale - bits + own)),
    turned.m,
    scale,
  ).map((v) => shift(v, turned.e - own))
  const points = head.map((v) => rescale(v, bits, scale)),
    { step: next, start } = tool.at(scale),
    parameter = rescale(c, bits, scale)
  z = add(add(point, moved), times(bend, times(moved, moved, scale), scale))
  points.push(z)
  for (let n = 1; n <= MAX_RETURN; n++) {
    z = next(z, parameter)
    if (!z || sizeOf(z, scale) > 64) return null
    points.push(z)
    const back = sub(z, start)
    if (!back.some(Boolean) || sizeOf(back, scale) < BACK) {
      points[points.length - 1] = start
      return { at: enter, cycle, rounds, points, scale, gain, away, period: enter + cycle * rounds + n }
    }
  }
  return null
}

// 式の空白の有無によらない、核を区別する条件。
const keyOf = (formula, start) => JSON.stringify([formula.replaceAll(/\s/g, ''), ...start.map((v) => Number(v ?? 0))])

/** 核 c のまわりを描くための短い軌道。まとめられない軌道なら null を返す。別のスレッドへそのまま渡せる。 */
export function coilOf({ formula, start, c, bits }) {
  const tool = makeTool(formula, start)
  if (bits < LEAST_BITS || !isPolynomial(tool, c, bits)) return null
  const known = landingOf(tool, c, bits),
    found = known && coilAt(tool, c, bits, known)
  return found && { key: keyOf(formula, start), c, bits, ...found }
}

/** 画角の中心 center の近くにある核を、全桁で求め直してから、短い軌道を作る。 */
export const findCoil = (request) => runHere(searchCoil(request))

/** findCoil と同じ。長い計算は、runSegment に渡す条件の並びを yield して頼む。width は、同時に頼む数の目安。 */
export function* searchCoil({ formula, start, center, bits }, width = 1, tries = 2) {
  const near = coilOf({ formula, start, c: center, bits })
  if (!near) return null
  const { at, cycle, period, points, scale, away, gain } = near,
    tool = makeTool(formula, start)
  // 始点へちょうど何周かで戻る、周期軌道の上の点から数える。
  const enter = at + ((period - at) % cycle)
  const fine = Math.ceil((bits + SPARE) / 64) * 64,
    far = Math.ceil(16 * Math.sqrt(fine * gain * cycle)) + 1024
  const found = yield* passingHome(
    tool,
    {
      near: center,
      from: bits,
      guess: [0n, 0n],
      enter,
      cycle,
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
function depthOf({ points, scale, at, cycle, rounds, gain, c, bits }, tool) {
  const { step } = tool.at(scale),
    parameter = rescale(c, bits, scale),
    near = 300,
    [start] = points
  const changed = (z, by, dz, dc) => {
    const one = 1n << BigInt(scale - by),
      move = ([x, y], on) => (on ? [x + one, y] : [x, y])
    return sub(step(move(z, dz), move(parameter, dc)), step(z, parameter))
  }
  const rate = (z, dz, dc) => changed(z, near, dz, dc).map((v) => readNumber(shift(v, near), scale))
  const product = ([a, b], [x, y]) => [a * x - b * y, a * y + b * x],
    plus = ([a, b], [x, y]) => [a + x, b + y],
    size = (v) => Math.log2(Math.hypot(...v))
  // 始点は臨界点なので、ずれの degree 乗で動く。
  const [close, closer] = [40, 80].map((by) => size(changed(start, by, true, false).map((v) => readNumber(v, scale)))),
    degree = Math.round((close - closer) / 40)
  let inC = rate(start, false, true),
    inZ = close + 40 * degree
  for (let n = 1; n < at; n++) {
    const slope = rate(points[n], true, false)
    inC = plus(product(slope, inC), rate(points[n], false, true))
    inZ += size(slope)
  }
  // λ 倍と、c のずれによる周期点の動きを、周回の数だけ繰り返す。
  let z = points[at],
    turn = [1, 0],
    added = [0, 0]
  for (let n = 0; n < cycle; n++) {
    const slope = rate(z, true, false)
    added = plus(product(slope, added), rate(z, false, true))
    turn = product(slope, turn)
    z = step(z, parameter)
  }
  const [x, y] = [turn[0] - 1, turn[1]],
    norm = x * x + y * y
  let total = size(plus(inC, product(added, [x / norm, -y / norm]))) + rounds * gain
  inZ += rounds * gain
  for (let n = at + 1; n < points.length - 1; n++) {
    const more = size(rate(points[n], true, false))
    total += more
    inZ += more
  }
  return total + inZ / (degree - 1)
}

/**
 * 倍率 depth（log2）の画面に、周期軌道を長く回る核の相似形が見えていれば、その核を返す。
 * known は、すでに分かっている短い軌道。centered は、全体が見える倍率で中央にあることを表す。
 */
export function* searchShown({ formula, start, center, bits, depth, known = null }, width = 1) {
  if (bits < LEAST_BITS) return null
  const coil = known ?? (yield* searchCoil({ formula, start, center, bits }, width))
  if (!coil) return null
  const own = depthOf(coil, makeTool(formula, start)),
    apart = sizeOf(sub(rescale(coil.c, coil.bits, bits), center), bits)
  // 画面の外にあるか、画面より大きいか、見分けられないほど小さい。
  if (apart > -depth || own < depth - 2 || own > depth + 6) return null
  return {
    c: coil.c,
    bits: coil.bits,
    period: coil.period,
    depth: own,
    centered: Math.abs(own - depth) <= 2 && apart < -depth - 5,
  }
}

const kept = []
/** 求めた軌道を、同じ核のまわりを描くときのために覚える。 */
export function rememberCoil(coil) {
  if (!coil || kept.includes(coil)) return
  kept.unshift(coil)
  kept.length = Math.min(kept.length, MAX_KEPT)
}

/** 覚えてある軌道のうち、倍率 zoom の画面の中に核があるもの。 */
export function coilShown({ formula, start, center, bits, zoom }) {
  const key = keyOf(formula, start),
    depth = sizeOf([zoom.bigInt], zoom.scale)
  return (
    kept.find(
      (coil) =>
        coil.key === key &&
        coil.bits > depth + SPARE &&
        sizeOf(sub(rescale(coil.c, coil.bits, bits), center), bits) <= -depth,
    ) ?? null
  )
}

// 画面のそばとみなす、中心から核までの距離（画面の幅に対する比）。画素の位置の誤差は、f32 の丸めで画面の幅の REACH / 2^24 倍になる。
// 幅 1000 画素なら 1/30 画素にあたり、相似形の縁へ数百倍まで寄った画角でも、核の軌道を参照に使える。
const REACH = 512n
const startOf = ({ task }) => [task.z0Real ?? task.z0?.[0] ?? 0, task.z0Imag ?? task.z0?.[1] ?? 0]
const centerOf = (deep) => deep.frame(Math.floor(deep.task.w / 2), Math.floor(deep.task.h / 2)).c

/** この画角の参照に使える、覚えてある軌道。 */
export function coilFor(deep) {
  const { task, precision } = deep
  if (!canCoil(deep)) return null
  const key = keyOf(task.iterationFunction, startOf(deep)),
    c = centerOf(deep),
    reach = REACH * deep.span.map(abs).reduce((a, b) => (a > b ? a : b))
  return (
    kept.find(
      (coil) =>
        coil.key === key &&
        coil.bits >= task.requiredPrecision + SPARE &&
        rescale(coil.c, coil.bits, precision).every((v, i) => abs(v - c[i]) <= reach),
    ) ?? null
  )
}

/** 参照を短い軌道で表せる設定かどうか。途中の点を一つずつ集計する描画では使えない。 */
export function canCoil({ task, rebasable, autonomous, mask, program, bailout }) {
  return (
    !!task.coiled &&
    task.requiredPrecision > LEAST_BITS &&
    !!rebasable &&
    autonomous &&
    !mask &&
    bailout < Infinity &&
    !task.recordOrbit &&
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

// 始点のほかは、f32 の計算に足りる桁だけを持つ点の並び。
class CoiledOrbit {
  constructor({ points, scale }, start, precision) {
    Object.assign(this, { points, scale, start, precision })
  }

  get length() {
    return this.points.length
  }

  at(n) {
    if (n < 0) n += this.length
    return n && n < this.length - 1
      ? rescale(this.points[n], this.scale, this.precision)
      : n < this.length
        ? this.start
        : undefined
  }

  gap(n) {
    return sub(this.points[n], this.points[0]).map((v) => extended(v, this.scale))
  }
}

/** 短い軌道を、一周期で閉じた参照の形にする。 */
export function coiledReference(deep, coil) {
  const { precision } = deep,
    { points, scale, at, cycle, rounds } = coil,
    fixedC = rescale(coil.c, coil.bits, precision)
  const orbit = points.map((point) => point.map((v) => readNumber(v, scale)))
  Object.assign(orbit, {
    fixed: new CoiledOrbit(coil, deep.initial, precision),
    fixedC,
    period: points.length - 1,
    precision,
    coil: { at, cycle, rounds },
  })
  const [x, y] = deep.locate(fixedC)
  return { x, y, c: fixedC.map((v) => deep.number(v)), orbit, result: [2, 0, 0, 0], bla: null }
}

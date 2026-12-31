// 参照を芯との差で進める計算と、前の画角の参照を芯にする計算が、全桁の計算と合うことを確かめる。
import assert from 'node:assert/strict'
import test from 'node:test'
import { CustomDeepZoom } from '../customDeepZoom.mjs'
import { fixedFormula } from '../customFixedFormula.mjs'
import { kernelProgram } from '../customPerturbation.mjs'
import { parseDecimalString } from '../decimalText.mjs'
import { fixedPoint, FollowedOrbit, gapAt, makeSpread } from '../deepReference.mjs'
import { FxP } from '../fxp.mjs'
import { coreOf, followFrom, pathFrom, pixelLog, roundingOf, senseOf } from '../orbitFollow.mjs'
import { add, lowPart, makePairedDelta, multiply, toPair } from '../pairedDelta.mjs'
import { extended, fitSharedRebase, makeLinearizer, makeSlopes, NEVER, prepareCarriedRebase, prepareRebase, prepareSharedRebase, RebaseCarry, staysInside } from '../rebasedPerturbation.mjs'
import { makeLabels, reuseSteps } from '../repeatedPoints.mjs'
import { findNuclei } from '../nucleusSearch.mjs'
import { fixedZoomFrame, renderCases } from './renderPerformanceBrowser.mjs'

// 周期 5,005 の小さい相似形の核から、画面 42 枚ぶん離れた点。参照は一周期で閉じず、46,040 反復で脱出する。
const RE = [
  '-1.740062382579339905220844167065825638296641720436171866879862418461182919644153056054840718339483225743450008259172138',
  '785492983677893366503417299549623738838303346465461290768441055486136870719850559269507357211790243666940134793753068611',
  '57474594382071288525822262910543364868574687613555666',
].join('')
const IM = [
  '-0.028175339779211048992411521144319509687539076742990608570401309595880174324092018638540081465856055361569508448677407',
  '700066903771019166533806041899932432086714702876898370483131652787371945926459208460043315033336285931810201703295807479',
  '99667210303070821501719947984780897986942627053206104',
].join('')
const running = () => false
const log = ([value, exponent]) => (value ? Math.log2(Math.abs(value)) + exponent : -Infinity)
const largest = (a, b, bits) => Math.max(...a.map((v, i) => log(extended(v - b[i], bits))))

// shift は、画面の幅の半分を単位とした中心の移動量。closer は、さらに拡大する倍率（2 の冪）。
function view(bits, options = {}, closer = 0, shift = 0) {
  const center = [RE, IM].map((text) => parseDecimalString(text, bits).bigInt), unit = (1n << BigInt(bits)) / 10n ** 276n, half = closer < 0 ? unit << BigInt(-closer) : unit >> BigInt(closer)
  const moved = half * BigInt(Math.round(shift * 1000)) / 1000n
  const corner = (sign) => center.map((v) => new FxP(v + moved + sign * half, bits))
  return { w: 32, h: 32, frameWidth: 32, frameHeight: 32, xOffset: 0, yOffset: 0, frameTopLeft: corner(-1n), frameBottomRight: corner(1n),
    precision: bits, requiredPrecision: 936, iterationFunction: 'z^2 + c', fractalType: 'custom', z0: [0, 0], z0Real: 0, z0Imag: 0,
    juliaRe: 0, juliaIm: 0, maxIter: 100000, escapeRadius: 4, smooth: true, supersampling: 0, skipTopLeft: false, readEscapeZ: false, finalOnly: false, ...options }
}

let views = 0
// 前の検査の参照を使わないように、脱出半径を少しずつ変える。
const fresh = () => ({ escapeRadius: 4 + ++views * 2 ** -20 })
const open = (task) => new CustomDeepZoom(task, running, true, undefined, true)

// 参照の点の誤差を、全桁より細かい計算と比べて画素の間隔の単位（log2）で返す。
function offset(deep, orbit) {
  const extra = 128n, bits = deep.precision + 128, { evaluate } = fixedFormula(deep.task.iterationFunction, bits), { fixed } = orbit
  const spread = makeSpread(deep.mask), linearize = makeSlopes(kernelProgram(deep.program)), pixel = pixelLog(deep)
  const c = orbit.fixedC.map((v) => v << extra), parameter = orbit.fixedC.map((v) => deep.number(v))
  let z = orbit.fixed.at(0).map((v) => v << extra), worst = -Infinity, checked = 0
  for (let n = 0; n + 1 < orbit.length; n++) {
    spread.follow(linearize(...orbit[n], ...parameter, n, spread, () => [z, c, bits]))
    // 許す誤差が軌道と同じ大きさに育った後は、全桁の計算とも合わない。
    if (spread.small + pixel > 6) break
    z = evaluate({ z, c, n, history: [] })
    checked++
    const miss = largest(fixed.at(n + 1).map((v) => v << extra), z, bits), gap = Math.max(...gapAt(fixed, n + 1, deep.precision).map(log))
    // 芯と同じとみなした点の違いは、点の座標と始点との差のどちらの倍精度にも現れない。
    if (miss > gap - (fixed.offset?.[fixed.find(n + 1)] ? 150 : 55)) worst = Math.max(worst, miss - spread.small - pixel)
  }
  assert.ok(checked > 90)
  return worst
}

test('始点の近くへ戻った参照の続きは、差で進めても画素の間隔よりずっと正確になる', () => {
  // 全桁のまま進める経路、桁を減らしながら進める経路、二つ組の差が要る深い画角。
  for (const [bits, closer] of [[1000, 0], [1100, 0], [1100, 40]]) {
    const deep = open(view(bits, fresh(), closer)), [{ orbit, result }] = deep.references
    assert.ok(orbit.fixed instanceof FollowedOrbit && orbit.fixed.core.length === 5006, String(bits))
    assert.equal(orbit.length, 46041)
    assert.equal(result[0], 46043)
    // 芯に沿う区間は、点の数よりずっと少ない。
    assert.ok(orbit.fixed.from.length < 1000)
    const worst = offset(deep, orbit)
    assert.ok(worst < -16 && worst < orbit.error - pixelLog(deep) + 2, `${bits} ${closer}: ${worst}`)
  }
})

// c = -2 のすぐ近くにある、周期 n の核。n 反復後の点が始点 0 へ戻る c を、実軸の上で求める。
function realNucleus(n, bits) {
  const one = 1n << BigInt(bits)
  let c = -2n * one
  for (let step = 0; step < 60; step++) {
    let z = 0n, slope = 0n
    for (let k = 0; k < n; k++) {
      slope = ((2n * z * slope) >> BigInt(bits)) + one
      z = ((z * z) >> BigInt(bits)) + c
    }
    const move = (z << BigInt(bits)) / slope
    c -= move
    if (move >= -1n && move <= 1n) return c
  }
  throw new Error('nucleus')
}
const PERIOD = 640, DEEP_BITS = 2900
let deepCenter = null
// 核から 2^-away 離れた、半分の幅が 2^-half の画角。shift は、幅の半分を単位とした移動量。
function deepView(iterationFunction, away, half, shift = 0) {
  deepCenter ??= realNucleus(PERIOD, DEEP_BITS)
  const unit = (k) => 1n << BigInt(DEEP_BITS - k), size = unit(half), moved = size * BigInt(Math.round(shift * 1000)) / 1000n
  const center = [deepCenter + unit(away) + moved, unit(away + 1) + moved], corner = (sign) => center.map((v) => new FxP(v + sign * size, DEEP_BITS))
  return { ...view(DEEP_BITS), iterationFunction, frameTopLeft: corner(-1n), frameBottomRight: corner(1n), requiredPrecision: half + 8, maxIter: 12000 }
}
// 始点へ最も近づいた点の、始点との差（log2）。
const nearest = (deep, orbit) => Math.min(...Array.from({ length: orbit.length - 1 }, (_, n) => Math.max(...gapAt(orbit.fixed, n + 1, deep.precision).map(log))))

test('始点への戻りが倍精度の下限を下回る深さでも、式の形によらず、参照は差で進む', () => {
  // 折り目のある式では、倍精度で 0 に消える虚部の符号が、折り目の左右を決める。
  for (const formula of ['z^2 + c', 'conj(z)^2 + c', '(|Re(z)| - i*|Im(z)|)^2 + c']) for (const half of [2470, 2530]) {
    const same = fresh(), first = open({ ...deepView(formula, 2420, half - 9, 0.2), ...same }), own = first.references[0].orbit, name = `${formula} ${half}`
    assert.ok(nearest(first, own) < -1100, name)
    assert.ok(own.fixed instanceof FollowedOrbit, name)
    assert.ok(offset(first, own) < -20, `${name}: ${offset(first, own)}`)
    const moved = open({ ...deepView(formula, 2420, half), ...same }), { orbit } = moved.references[0]
    assert.ok(orbit.fixed instanceof FollowedOrbit && orbit.fixed.core === own.fixed.core, name)
    assert.ok(offset(moved, orbit) < -20, `${name}: ${offset(moved, orbit)}`)
  }
})

test('0 でない臨界点へ深く戻る参照も、差で進む', () => {
  // z^2 + a と c*z*(1-z) は a = c/2 - c^2/4 で移り合う。臨界点 1/2 の近くでは、微分の桁が打ち消し合う。
  const bits = BigInt(DEEP_BITS), one = 1n << bits, root = (v) => {
    for (let x = 1n << BigInt((v.toString(2).length + 1) >> 1); ;) {
      const next = (x + v / x) >> 1n
      if (next >= x) return x
      x = next
    }
  }
  const center = one + root((one - 4n * realNucleus(PERIOD, DEEP_BITS)) << bits), unit = (k) => 1n << (bits - BigInt(k)), same = { ...fresh(), z0: [0.5, 0], z0Real: 0.5 }
  for (const half of [2452, 2461, 2520, 2550]) {
    const at = [center + unit(2420) + unit(half) / 4n, unit(2421)], corner = (sign) => at.map((v) => new FxP(v + sign * unit(half), DEEP_BITS))
    const deep = open({ ...view(DEEP_BITS), ...same, iterationFunction: 'c*z*(1-z)', frameTopLeft: corner(-1n), frameBottomRight: corner(1n), requiredPrecision: half + 8, maxIter: 12000 }), { orbit } = deep.references[0]
    assert.ok(orbit.fixed instanceof FollowedOrbit, `${half}`)
    assert.ok(offset(deep, orbit) < -20, `${half}: ${offset(deep, orbit)}`)
    // 0 の近くを通る点では、c での微分も倍精度の範囲の下限まで小さくなる。
    assert.ok(prepareRebase(deep, deep.references[0]).table.every(Number.isFinite), `${half}`)
  }
})

test('倍精度の下限を下回る深さの相似形のまわりでも、画面の近くの核で軌道を閉じる', () => {
  // 相似形の中の座標 v を c に直す。一周期の微分から決まる縮尺は、約 2^-2554。
  const bits = BigInt(DEEP_BITS), one = 1n << bits, center = realNucleus(PERIOD, DEEP_BITS)
  let z = 0n, slope = 0n, turn = one
  for (let k = 0; k < PERIOD; k++) {
    slope = ((2n * z * slope) >> bits) + one
    z = ((z * z) >> bits) + center
    if (k < PERIOD - 1) turn = (2n * turn * z) >> bits
  }
  const scale = (one << bits) * one / (slope * turn), scaled = (v) => (scale * BigInt(Math.round(v * 2 ** 40))) >> 40n
  for (const [x, y, half, period] of [[0.2, 0.1, 0.5, 1], [-1.05, 0.02, 0.03, 2], [-0.9, 0.05, 0.05, 2], [-0.12, 0.74, 0.05, 3], [-1.76, 0.02, 0.02, 3], [-1.3, 0.02, 0.02, 4]]) {
    const at = [center + scaled(x), scaled(y)], size = scaled(half) < 0n ? -scaled(half) : scaled(half), corner = (sign) => at.map((v) => new FxP(v + sign * size, DEEP_BITS))
    const deep = open({ ...view(DEEP_BITS, fresh()), frameTopLeft: corner(-1n), frameBottomRight: corner(1n), requiredPrecision: 2570, maxIter: 40000 }), { orbit } = deep.references[0]
    assert.equal(orbit.period, period * PERIOD, `${x}`)
    assert.ok(offset(deep, orbit) < -20, `${x}: ${offset(deep, orbit)}`)
  }
})

test('倍精度の範囲の下に消えた微分を、固定小数点の点から求め直す', () => {
  const bits = 4000, point = [3n, -2n].map((v) => v << BigInt(bits - 1500)), c = [1n, 1n].map((v) => v << BigInt(bits - 2))
  // z = (3 - 2i)·2^-1500 での微分。[実部, 虚部] の各行を、始点の大きさの k 乗を単位として並べる。
  for (const [formula, k, expected] of [
    ['z^2 + c', 1, [6, 4, -4, 6]], ['z^3 + c', 2, [15, 36, -36, 15]], ['conj(z)^2 + c', 1, [6, 4, 4, -6]],
    ['(|Re(z)| - i*|Im(z)|)^2 + c', 1, [6, 4, -4, 6]], ['z^2*exp(z) + c', 1, [6, 4, -4, 6]], ['z^2/(1+0.2*z^2) + c', 1, [6, 4, -4, 6]],
  ]) {
    const program = kernelProgram(open({ ...view(1000, fresh()), iterationFunction: formula }).program), spread = makeSpread(0)
    spread.compose([1, 0, 0, 1], 0, [1, 0, 0, 1], 3500)
    const step = makeSlopes(program)(0, 0, 0.25, 0.25, 700, spread, () => [point, c, bits])
    assert.equal(step.lost, false, formula)
    expected.forEach((v, i) => assert.ok(Math.abs(step.a[i] * 2 ** (step.shift + 1500 * k) - v) < 1e-12, `${formula} ${i}`))
    assert.deepEqual([...step.b], [1, 0, 0, 1])
  }
  // 折り目のある式では、0 に消える座標にも符号を残し、折り目の上の点として扱う。
  const ship = kernelProgram(open({ ...view(1000, fresh()), iterationFunction: '(|Re(z)| - i*|Im(z)|)^2 + c' }).program)
  for (const sign of [1n, -1n]) {
    const step = makeSlopes(ship)(-2, 0, -2, 0, 700, makeSpread(0), () => [[-2n << BigInt(bits), sign << 100n], c, bits])
    assert.equal(step.a[3], -4 * Number(sign))
    assert.ok(step.mode)
  }
  // 微分がまだ小さい所では、倍精度の結果をそのまま返す。
  const program = kernelProgram(open(view(1000, fresh())).program), spread = makeSpread(0)
  spread.compose([1, 0, 0, 1], 0, [1, 0, 0, 1], 10)
  assert.equal(makeSlopes(program)(2 ** -950, 0, 0.25, 0.25, 700, spread, () => assert.fail()).shift, undefined)
})

test('倍精度の下限に近い値も、固定小数点へ直せる', () => {
  for (const k of [-900, -1010, -1060, -1074]) {
    assert.equal(fixedPoint(2 ** k, 0, 1200), 1n << BigInt(1200 + k))
    assert.equal(fixedPoint(-(2 ** k), 40, 1200), -(1n << BigInt(1240 + k)))
  }
})

test('折り目の左右が倍精度で決まらない差分は、二つ組では求めない', () => {
  const program = kernelProgram(open({ ...view(1000, fresh()), iterationFunction: '(|Re(z)| - i*|Im(z)|)^2 + c' }).program)
  const delta = makePairedDelta(program), none = new Float64Array(4), out = new Float64Array(4), bits = 1500
  const at = (y) => Float64Array.of(...toPair(-2n << 1500n, bits), ...toPair(y, bits)), d = Float64Array.of(1, 0, 1, 0)
  // 虚部 -2^-1200 は倍精度では 0 に消えるが、差が 2^-1300 なら折り目の下側に残る。
  assert.equal(delta(at(-(1n << 300n)), none, d, none, 2 ** -1300, out), false)
  // 虚部がちょうど 0 なら、差の符号だけで決まる。
  assert.equal(delta(at(0n), none, d, none, 2 ** -900, out), true)
  assert.equal(out[2], -4)
})

test('動いた画角の参照は、前の参照との差で求めても、単独で求めた参照と同じ画像になる', () => {
  const own = fresh(), at = (closer, shift, options) => open(view(1100, { ...own, ...options }, closer, shift))
  const first = at(0, 0).references[0].orbit
  for (const [depth, shift] of [[0, 0.3], [3, 0.5], [12, 0.4], [30, -0.3]]) {
    const deep = at(depth, shift), { x, orbit, result } = deep.references[0]
    assert.ok(orbit !== first && orbit.fixed instanceof FollowedOrbit, String(depth))
    assert.ok(orbit.fixed.core === first.fixed.core)
    assert.ok(offset(deep, orbit) < -16, String(depth))
    const alone = open(view(1100, fresh(), depth, shift)).references[0]
    assert.equal(x, alone.x)
    assert.deepEqual(orbit.fixedC, alone.orbit.fixedC)
    assert.equal(orbit.length, alone.orbit.length)
    assert.equal(result[0], alone.result[0])
    // 表が読む倍精度の点も、最後の一桁を除いて同じ値になる。
    orbit.forEach(([u, v], n) => assert.ok(Math.hypot(u - alone.orbit[n][0], v - alone.orbit[n][1]) < 1e-9, `${depth}: ${n}`))
  }
  // 広い画角で閉じた参照を芯にしても、核が画面から遠い画角では閉じない。
  const other = fresh(), wide = open(view(1100, { ...other, requiredPrecision: 931 }, -5)).references[0].orbit, narrow = open(view(1100, other, 0, 0.1)).references[0].orbit
  assert.deepEqual([wide.period, narrow.period, narrow.length > 40000], [5005, undefined, true])
  // 参照を決める条件が違えば使わない。
  for (const options of [{ maxIter: 99999 }, { escapeRadius: 5 }, { iterationFunction: 'z*z + c' }])
    assert.ok(at(0, 0.01, options).references[0].orbit.fixed.core !== first.fixed.core, JSON.stringify(options))
})

test('前の参照と違う反復で始点のそばへ戻る参照も、倍精度の点に桁が残る', () => {
  for (const [formula, digits, seed] of [['z^4 + c', 60, 1], ['conj(z)^3 + c', 40, 2], ['z^2 + (0.25+0.1i)*z^3 + c', 40, 3], ['(|Re(z)| + i*|Im(z)|)^3 + c', 60, 1]]) {
    // 相似形の大きさが 2^6 倍と 2^2 倍になる画角。周期の違う核を、続けて画面の中央に置く。
    const views = [6, 2].map((wider) => {
      const { c, bits, depth, period } = findNuclei({ formula, depth: digits * Math.log2(10) - wider, seed }).next().value
      const scale = Math.ceil(depth) + 128, center = [c[0], -c[1]].map((v) => v >> BigInt(bits - scale)), half = 1n << 129n
      const corner = (sign) => center.map((v) => new FxP(v + sign * half + (half >> 5n), scale))
      return { period, task: { ...view(96), iterationFunction: formula, maxIter: 5000, precision: scale, requiredPrecision: Math.ceil(depth) + 10,
        frameTopLeft: corner(-1n), frameBottomRight: corner(1n), ...fresh() } }
    })
    views[1].task.escapeRadius = views[0].task.escapeRadius
    assert.notEqual(views[0].period, views[1].period)
    open(views[0].task)
    const deep = open(views[1].task), { orbit } = deep.references[0]
    assert.ok(orbit.fixed instanceof FollowedOrbit, formula)
    const wrong = Array.from(orbit).findIndex((point, n) => {
      const exact = orbit.fixed.at(n).map((v) => deep.number(v))
      return Math.hypot(point[0] - exact[0], point[1] - exact[1]) > 2 ** -40 * Math.hypot(...exact)
    })
    assert.equal(wrong, -1, `${formula}: ${wrong}`)
  }
})

test('二つ組の桁でも足りない深さでは、必要な桁数の整数の差で進める', () => {
  for (const closer of [90, 250]) {
    const deep = open(view(1100 + closer, fresh(), closer)), [{ orbit, result }] = deep.references
    assert.ok(orbit.fixed instanceof FollowedOrbit && orbit.fixed.core.length === 5006, String(closer))
    assert.deepEqual([orbit.length, result[0]], [46041, 46043])
    assert.ok(orbit.fixed.from.length < 5000, String(closer))
    const worst = offset(deep, orbit)
    assert.ok(worst < -16 && worst < orbit.error - pixelLog(deep) + 2, `${closer}: ${worst}`)
  }
})

test('すぐ近くの参照の道筋をたどっても、単独で求めた参照と同じ軌道になる', () => {
  // 少しずつ動き続けても、前の参照の誤差が積もって画素に届くことはない。
  for (const closer of [90, 250]) {
    const own = fresh(), alone = open(view(1100 + closer, fresh(), closer, 0.006)).references[0].orbit
    let deep, previous
    for (const shift of [0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006]) {
      deep = open(view(1100 + closer, own, closer, shift))
      const { orbit } = deep.references[0], { core } = orbit.fixed
      if (previous) assert.ok(previous.fixed.core === core && pathFrom(deep, core, orbit.fixedC, previous, deep.precision), `${closer} ${shift}`)
      previous = orbit
    }
    assert.equal(previous.length, alone.length)
    previous.forEach(([x, y], n) => assert.ok(Math.hypot(x - alone[n][0], y - alone[n][1]) < 1e-9, `${closer}: ${n}`))
    const worst = offset(deep, previous)
    assert.ok(worst < -16 && worst < previous.error - pixelLog(deep) + 2, `${closer}: ${worst}`)
    // 道筋をたどれないほど遠い c では使わない。
    const far = open(view(1100 + closer, { ...own, requiredPrecision: 900 }, closer - 45, 0.5))
    assert.equal(pathFrom(far, previous.fixed.core, far.frame(16, 16).c, alone, deep.precision), null)
  }
})

test('桁の少ない芯は、深い画角で要る桁数まで求め直して使い続ける', () => {
  const own = fresh(), first = open(view(1000, own)).references[0].orbit.fixed.core, { precision } = first
  const deep = open(view(1200, own, 120, 0.2)), { orbit } = deep.references[0], { core } = orbit.fixed
  assert.ok(core === first && core.precision > precision + 100, String(core.precision))
  assert.ok(offset(deep, orbit) < -16)
  // さらに深い画角でも、求め直した芯をそのまま使う。
  const next = open(view(1200, own, 130, 0.1)), again = next.references[0].orbit
  assert.ok(again.fixed.core === core && offset(next, again) < -16)
})

test('周期で閉じた参照は、一度に大きく拡大した画角でも芯になる', () => {
  const own = fresh(), wide = open(view(1100, { ...own, requiredPrecision: 931 }, -5)).references[0].orbit
  assert.equal(wide.period, 5005)
  const deep = open(view(1100, own, 40, 0.1)), { orbit } = deep.references[0], alone = open(view(1100, fresh(), 40, 0.1)).references[0].orbit
  // 閉じる前の軌道を芯にしたので、単独で開いた画角と違って、芯の終わりから先頭へ戻る差を持つ。
  assert.ok(orbit.fixed.core.home > alone.fixed.core.home && orbit.fixed.core.length === 5006)
  assert.equal(orbit.length, alone.length)
  assert.ok(offset(deep, orbit) < -16)
})

test('差の桁が芯までの距離の桁に近い深さでは、全桁の軌道に戻る', () => {
  const deep = open(view(1800, fresh(), 700)), [{ orbit, result }] = deep.references
  assert.ok(!(orbit.fixed instanceof FollowedOrbit))
  const plain = [], direct = new CustomDeepZoom({ ...view(1800, {}, 700), directOnly: true }, running).direct(16, 16, plain)
  assert.equal(orbit.length, plain.length)
  assert.equal(result[0], direct[0])
  plain.forEach(([x, y], n) => assert.ok(Math.hypot(orbit[n][0] - x, orbit[n][1] - y) < 1e-9, `point ${n}`))
})

test('軌道の感度よりはるかに深い画角の参照は、浅い画角の桁で求めても、全桁の軌道と同じになる', () => {
  const own = fresh(), first = open(view(1000, own))
  assert.equal(first.references[0].orbit.length, 46041)
  for (const [bits, closer, shift] of [[2000, 1000, 0.4], [3400, 2400, -0.7]]) {
    const deep = open({ ...view(bits, own, closer, shift), requiredPrecision: 936 + closer }), [{ orbit, result, x, y }] = deep.references
    // 桁は、画角の深さではなく感度で決まる。
    assert.ok((orbit.fixed.core?.precision ?? Math.max(...orbit.fixed.scales)) < 1600, String(bits))
    assert.equal(orbit.fixed.precision, deep.precision)
    assert.deepEqual([x, y], [16, 16])
    assert.deepEqual(orbit.fixedC, deep.frame(16, 16).c)
    const plain = [], direct = new CustomDeepZoom({ ...view(bits, own, closer, shift), directOnly: true }, running).direct(16, 16, plain)
    assert.equal(orbit.length, plain.length)
    assert.equal(result[0], direct[0])
    plain.forEach((point, n) => point.forEach((v, i) => assert.ok(Math.abs(orbit[n][i] - v) <= Math.abs(v) * 2 ** -44, `${bits} point ${n}`)))
  }
})

test('閉じた参照を描いた後に、核から離れた深い画角を開いても、一周期の軌道で済ませない', () => {
  const own = fresh(), [{ orbit: closed }] = open(view(1000, own, -8)).references
  assert.equal(closed.period, 5005)
  const deep = open({ ...view(2400, own, 1400), requiredPrecision: 936 + 1400 }), [{ orbit }] = deep.references
  assert.equal(orbit.period, undefined)
  assert.equal(orbit.length, 46041)
  assert.ok((orbit.fixed.core?.precision ?? Math.max(...orbit.fixed.scales)) < 1600)
})

test('浅い画角の感度で足りない所へ動いた深い画角では、浅い桁の参照を使わない', () => {
  // 遠くの、早く脱出する軌道の感度は小さい。
  const own = fresh(), wide = open({ ...view(1000, own, -460, 0.9), requiredPrecision: 476 }), [{ orbit: early }] = wide.references
  assert.ok(early.length >= 1024 && early.length < 46041, String(early.length))
  const sense = senseOf(early, kernelProgram(wide.program), wide.precision)
  assert.ok(sense + 128 < -0.7 * pixelLog(open(view(1000, fresh()))), String(sense))
  const deep = open(view(1000, own)), [{ orbit }] = deep.references, alone = open(view(1000, fresh())).references[0].orbit
  assert.equal(orbit.length, alone.length)
  assert.ok(offset(deep, orbit) < -16)
})

test('感度より十分小さい c のずれは、式の形によらず、軌道のどの点にも現れない', () => {
  const bits = 700, one = 1n << BigInt(bits), place = (v) => (BigInt(Math.round(v * 2 ** 50)) * one) >> 50n
  for (const [formula, x, y] of [
    ['z^2 + c', 0.135004, 0.633829], ['z^3 + c', 0.32, 0.690395], ['(|Re(z)| - i*|Im(z)|)^2 + c', -1.358568, -0.27298], ['conj(z)^2 + c', -1.028501, 0.111168],
    ['sin(z^2) + c', 0.333124, 0.623173], ['z^2*exp(z) + c', -0.210042, 1.043313], ['z^2/(1+0.2*z^2) + c', -1.671536, 0.862634],
  ]) {
    const c = [place(x), place(y)], half = one >> 400n, corner = (sign) => c.map((v) => new FxP(v + sign * half, bits))
    const deep = open({ ...view(1000), ...fresh(), frameTopLeft: corner(-1n), frameBottomRight: corner(1n), precision: bits, requiredPrecision: 400, maxIter: 1000, iterationFunction: formula })
    const [{ orbit }] = deep.references, sense = senseOf(orbit, kernelProgram(deep.program), deep.precision)
    assert.ok(sense > 10 && sense < 1000, `${formula}: ${sense}`)
    const miss = (by) => {
      const wide = deep.precision + 1200, { evaluate } = fixedFormula(formula, wide), base = orbit.fixedC.map((v) => v << 1200n), moved = [base[0] + (1n << BigInt(Math.floor(wide + by))), base[1]]
      let z = [0n, 0n], w = z, worst = -Infinity
      for (let n = 0; n + 1 < orbit.length; n++) {
        z = evaluate({ z, c: base, n, history: [] })
        w = evaluate({ z: w, c: moved, n, history: [] })
        worst = Math.max(worst, largest(z, w, wide) - Math.max(...z.map((v) => log(extended(v, wide)))))
      }
      return worst
    }
    assert.ok(miss(-sense - 64) < -60, `${formula}: ${miss(-sense - 64)}`)
  }
})

test('微分の状態は、保存した所へ戻せる', () => {
  const spread = makeSpread(0), state = () => [...spread.m, spread.exponent, spread.small, spread.large]
  spread.advance([2, 1, -1, 2], [1, 0, 0, 1])
  const restore = spread.save(), before = state()
  for (let n = 0; n < 200; n++) spread.advance([2, 1, -1, 2], [1, 0, 0, 1])
  assert.notDeepEqual(state(), before)
  restore()
  assert.deepEqual(state(), before)
})

test('前の参照との差で進める計算は、式の形によらず全桁の計算と合う', () => {
  const bits = 500, one = 1n << BigInt(bits), place = (v) => (BigInt(Math.round(v * 2 ** 50)) * one) >> 50n
  for (const [formula, x, y] of [
    ['z^2 + c', 0.135004, 0.633829], ['z^3 + c', 0.32, 0.690395], ['(|Re(z)| - i*|Im(z)|)^2 + c', -1.358568, -0.27298], ['conj(z)^2 + c', -1.028501, 0.111168],
    ['sin(z^2) + c', 0.333124, 0.623173], ['z^2*exp(z) + c', -0.210042, 1.043313], ['z^2/(1+0.2*z^2) + c', -1.671536, 0.862634], ['z^2 + (0.25+0.1i)*z^3 + c', -1.031623, -0.317495],
  ]) {
    const own = fresh(), at = (depth, move) => {
      const half = one >> BigInt(depth), center = [place(x) + ((one * BigInt(move)) >> 250n), place(y) + ((one * BigInt(3 * move)) >> 251n)]
      const corner = (sign) => center.map((v) => new FxP(v + sign * half, bits))
      return open({ ...view(1000), ...own, frameTopLeft: corner(-1n), frameBottomRight: corner(1n), precision: bits, requiredPrecision: depth, maxIter: 1000, iterationFunction: formula })
    }
    // 240 bit の画角から、画面 2^50 枚ぶん離れた 300 bit の画角と、2^110 枚ぶん離れた 360 bit の画角へ動く。
    for (const depth of [300, 360]) {
      const wide = at(240, 0), first = wide.references[0].orbit, deep = at(depth, 1), frame = deep.frame(16, 16), orbit = [frame.z.map((v) => deep.number(v))]
      assert.ok(first.length > 100, `${formula}: ${first.length}`)
      const end = followFrom(deep, coreOf(first, kernelProgram(wide.program), wide.precision), frame, orbit, makeSpread(0), 1000, () => () => null)
      assert.equal(end?.kind, 'escaped', formula)
      assert.equal(orbit.length, deep.references[0].orbit.length, formula)
      const worst = offset(deep, orbit)
      assert.ok(worst < -13, `${formula} ${depth}: ${worst}`)
    }
  }
})

test('二つ組の積と和は、倍精度の二倍の桁で合う', () => {
  const bits = 400, exact = (high, low) => [high, low].reduce((sum, v) => sum + parts(v), 0n)
  const parts = (v) => {
    if (!v) return 0n
    const k = Math.floor(Math.log2(Math.abs(v))), m = BigInt(v * 2 ** (52 - k)), shift = BigInt(bits + k - 52)
    return shift < 0n ? m >> -shift : m << shift
  }
  let seed = 7n
  const next = () => {
    seed = (seed * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n)
    return ((seed * seed * seed * seed) & ((1n << 200n) - 1n)) * (seed & 1n ? 1n : -1n) << 200n
  }
  for (let n = 0; n < 500; n++) {
    const a = next(), b = next(), [p, pl] = toPair(a, bits), [q, ql] = toPair(b, bits)
    for (const [name, high, low, truth] of [['multiply', multiply(p, pl, q, ql), lowPart(), (a * b) >> 400n], ['add', add(p, pl, q, ql), lowPart(), a + b]]) {
      const scale = Math.max(log(extended(truth, bits)), name === 'add' ? log(extended(a, bits)) : -Infinity)
      assert.ok(log(extended(exact(high, low) - truth, bits)) < scale - 98, `${name} ${n}`)
    }
  }
})

test('同じ点が続く区間の行を写した表は、写さずに作った表と同じ値になる', () => {
  for (const options of [{}, { smooth: false }]) {
    const deep = open(view(1000, { ...fresh(), ...options })), [reference] = deep.references, { fixed } = reference.orbit
    deep.mapped = true
    assert.ok(fixed.twins(16).reduce((sum, { count }) => sum + count, 0) > 30000)
    const copied = prepareRebase(deep, reference)
    fixed.twins = null
    const plain = prepareRebase(deep, { ...reference, orbit: Object.assign(reference.orbit.slice(), reference.orbit) })
    delete fixed.twins
    assert.equal(copied.last, plain.last)
    assert.deepEqual(copied.bases.length, plain.bases.length)
    const same = (name, a, at, b, from, size) => { for (let i = 0; i < size; i++) if (a[at + i] !== b[from + i]) assert.fail(`${name} ${i}`) }
    for (let n = 0; n <= copied.last; n++) {
      same(`point ${n}`, copied.points, 4 * n, plain.points, 4 * n, 3)
      same(`near ${n}`, copied.table, 2 * n, plain.table, 2 * n, 2)
      const [a, b] = [copied, plain].map(({ points }) => points[4 * n + 3])
      assert.equal(Math.sign(a), Math.sign(b))
      if (a) same(`record ${n}`, copied.table, 4 * Math.abs(a), plain.table, 4 * Math.abs(b), 20)
    }
    copied.bases.forEach((base, l) => same(`level ${l}`, copied.table, 4 * base, plain.table, 4 * plain.bases[l], 4 * copied.stride * Math.floor((copied.last - 1) / 2 ** (l + 2))))
  }
})

test('浅い画角では前の画角の参照を芯にせず、どの順で描いても同じ軌道になる', () => {
  const [w, h] = renderCases['boundary-cubic-6'].viewportSize, frame = fixedZoomFrame(renderCases['boundary-cubic-6'], w, h, FxP)
  const at = (options, shift) => {
    const moved = ([x, y]) => [new FxP(x.bigInt + (BigInt(shift) << BigInt(frame.precision - 51)), x.scale), y]
    const size = { w, h, frameWidth: w, frameHeight: h }
    return open({ ...view(1000), ...options, ...size, ...frame, frameTopLeft: moved(frame.frameTopLeft), frameBottomRight: moved(frame.frameBottomRight), maxIter: 5000, iterationFunction: 'z^3 + c' }).references[0].orbit
  }
  const same = fresh()
  assert.ok(at(same, 0).length > 1024)
  const next = at(same, 1), alone = at(fresh(), 1)
  assert.ok(!(next.fixed instanceof FollowedOrbit))
  assert.deepEqual([...next].flat(), [...alone].flat())
})

test('微分が小さい重根の近くの参照は、位置の誤差を大きく見積もる', () => {
  // c = 0 は三重根で、固定小数点では c の三乗が消える。
  const bits = 200, one = 1n << 200n, half = one >> 85n
  const corner = (sign) => [new FxP(sign * half + (one >> 90n), bits), new FxP(sign * half, bits)]
  const deep = open({ ...view(1000), ...fresh(), frameTopLeft: corner(-1n), frameBottomRight: corner(1n), precision: bits, requiredPrecision: 85, maxIter: 20000, iterationFunction: '(2+i)*z+0.5*(z+c)^3' })
  const { orbit } = deep.references[0], program = kernelProgram(deep.program)
  assert.ok(roundingOf(orbit, program, deep.precision) > pixelLog(deep))
})

test('差で進めた参照の表は、同じ計算を使い回さずに作った表と同じ値になる', () => {
  const deep = new CustomDeepZoom(view(1000, { ...fresh(), recordOrbit: true, closeOrbit: true, maxIter: 60000 }), running, true), [reference] = deep.references
  const trap = { mode: 'distance_closest', shape: 'cross', size: 0.1, threshold: 0.5, position: [0.1, 0] }
  const reused = prepareRebase(deep, reference, trap), plain = prepareCarriedRebase(deep, reference, trap, new RebaseCarry())
  assert.ok(reused.bases.length > 0)
  assert.deepEqual(reused.bases.length, plain.bases.length)
  reused.bases.forEach((base, l) => {
    const rows = Math.floor((reused.last - 1) / 2 ** (l + 2)), at = 4 * base, from = 4 * plain.bases[l], size = 4 * reused.stride
    for (let i = 0; i < rows; i++) for (let k = 0; k < size; k++)
      if (reused.table[at + i * size + k] !== plain.table[from + i * size + k]) assert.fail(`level ${l} row ${i} value ${k}`)
  })
})

// アニメーションと同じように、最も深い画角の参照を反復の上限で切って、倍率の近い画角の群ごとに共有の表を作る。
function sharedViews(path, options, from, to, maxIter) {
  const { orbit } = path, count = Math.min(orbit.length, maxIter + 1)
  const cut = Object.assign(orbit.slice(0, count), { fixed: orbit.fixed.copy(count), fixedC: orbit.fixedC, tests: orbit.tests })
  const at = (closer, sharedReference) => open(view(1100, { ...options, maxIter, requiredPrecision: 936 + closer, sharedReference }, closer))
  const deepest = at(to, count < orbit.length ? { ...path, orbit: cut, result: [2, 0, 0, 0] } : path), [reference] = deepest.references
  return { at: (closer) => at(closer, reference), deepest, reference, wide: at(from, reference) }
}

test('反復の上限が伸びていく群でも、前の群の行を残し、最初から作った表と同じ値になる', () => {
  // 参照の最後の点が脱出円のすぐ外に来る半径。続きの点が要るかどうかが、差分の育ち方で決まる。
  const end = open(view(1100, fresh())).references[0].orbit.at(-1), own = { escapeRadius: Math.hypot(...end) / 1.005 }, carry = new RebaseCarry(), kept = []
  let shape
  // 二つの中心は倍精度では同じ値になり、軌道の途中から違う点を通る。
  const paths = [0, 0.3].map((shift) => open(view(1100, own, 0, shift)).references[0])
  const apart = paths[0].orbit.findIndex(([x], n) => x !== paths[1].orbit[n][0])
  assert.ok(apart > 0 && apart < 22000, String(apart))
  for (const [closer, maxIter, center = 0] of [[-780, 900], [-772, 1500], [-764, 3000], [-756, 7300], [-560, 7300], [-420, 15000], [-300, 15000], [-140, 22000], [-140, 22000, 1], [-560, 7300], [-132, 22000], [-60, 100000], [-52, 100000],
    [-840, 7300], [-900, 7300], [-908, 7300], [-880, 7300], [-895, 46000], [-885, 100000], [-890, 100000]]) {
    const path = paths[center], { wide, reference, deepest } = sharedViews(path, own, closer, closer + 8, maxIter), before = kept.at(-1)?.last ?? 1
    const data = prepareSharedRebase(wide, reference, deepest, carry), alone = prepareSharedRebase(wide, reference, deepest, new RebaseCarry())
    assert.deepEqual([data.bases, data.last, data.exponent, data.prefix, data.records], [alone.bases, alone.last, alone.exponent, alone.prefix, alone.records])
    assert.deepEqual(data.points, alone.points)
    const floor = (i) => i >= 4 * data.bases[0] && (i - 4 * data.bases[0]) % (4 * data.stride) === 35
    // 三次式を使える差分の下限は、画素の差分よりずっと小さければ、倍精度の下限で桁を失った値と違ってよい。
    const tiny = (a, b) => Math.max(a, b) < -data.exponent - 64 && (Math.min(a, b) === NEVER || Math.abs(a - b) < 0.01)
    data.table.forEach((v, i) => v === alone.table[i] || (floor(i) && tiny(v, alone.table[i])) || assert.fail(`${closer}: ${i} ${v} ${alone.table[i]}`))
    // 前の群にもあった反復は、置き場所を広げても作り直さない。長い参照は三次式の表を持たないので、表の形が替わる群だけは作り直す。
    const remade = carry.steps.when.subarray(0, Math.min(before, data.last) - 2).filter((turn) => turn === carry.turn).length
    assert.ok(carry.shape !== shape || center || remade < 200 || closer < -800, `${closer}: ${remade} rows of ${before} were made again`)
    shape = carry.shape
    kept.push(data)
    // 同じ点を通る区間として覚えた行が、別の区間の行に置き換わっていても、値を確かめてから写す。
    if (kept.length === 3) carry.alikes.rows.fill(70)
  }
  assert.ok(new Set(kept.map(({ last }) => last)).size >= 4 && new Set(kept.map(({ stride }) => stride)).size === 2)
})

test('倍率の近い画角で共有する多項式から始めても、軌道の先頭から始めた場合と同じ番号と係数になる', () => {
  const own = fresh(), [path] = open(view(1100, own)).references
  let returned = 0, inside = 0
  for (const [closer, maxIter] of [[-820, 900], [-560, 9000], [-487, 16000], [-420, 900], [-244, 16000], [-190, 16000], [-60, 16000],
    // 始点へ戻った番号で反復の上限に達する群。
    [-600, 492], [-300, 5006]]) {
    const { at, wide, reference, deepest } = sharedViews(path, own, closer, closer + 6, maxIter)
    const data = prepareSharedRebase(wide, reference, deepest, new RebaseCarry()), { lead } = data
    for (const more of [0, 1.5, 3, 6]) {
      const deep = at(closer + Math.floor(more)), ref = deep.references[0], alone = { ...data, table: data.table.slice(), lead: { ...lead, guide: null } }
      const [a, b] = [data, alone].map((shared) => Float32Array.from(fitSharedRebase(shared, deep, ref).fitted))
      assert.deepEqual([a.length, a[2], a[3]], [b.length, b[2], b[3]], `${closer} ${more}`)
      // 始点の近くへ戻った番号の手前から始めたフレーム。
      returned += Number(!!lead.guide?.before && a[2] < lead.guide.n)
      const size = Math.max(...b.subarray(4, 44).map(Math.abs))
      a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) <= size * 2 ** -28, `${closer} ${more}: ${i} ${v} ${b[i]}`))
      // 四隅の点を途中から進めても、全画素が内側に留まるかどうかの判断は変わらない。
      const apart = Object.create(deep, { references: { value: [{ ...ref, orbit: Object.assign([...ref.orbit], { fixed: ref.orbit.fixed, fixedC: ref.orbit.fixedC }) }] } })
      assert.equal(staysInside(deep, data), staysInside(apart), `${closer} ${more}`)
      inside += Number(staysInside(deep, data))
    }
  }
  assert.ok(returned >= 2 && inside >= 4 && inside < 36, `${returned} ${inside}`)
})

test('同じ値の点にだけ同じ番号を付け、繰り返しのない並びでは番号をやめる', () => {
  const label = makeLabels(), points = Array.from({ length: 3000 }, (_, i) => [Math.sin(i), Math.cos(i) * 2 ** (i % 900)])
  const first = points.slice(0, 700).map(([x, y]) => label(x, y))
  assert.deepEqual(first, points.slice(0, 700).map((_, i) => i))
  for (let turn = 0; turn < 5; turn++) assert.deepEqual(points.slice(0, 700).map(([x, y]) => label(x, y)), first)
  assert.notEqual(label(0, 1), label(-0, 1))
  assert.equal(label(0, 1), label(0, 1))
  const plain = makeLabels(), labels = points.map(([x, y]) => plain(x, y))
  assert.equal(labels.at(-1), -1)
  assert.equal(new Set(labels.filter((id) => id >= 0)).size, labels.filter((id) => id >= 0).length)
})

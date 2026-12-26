// 極端に深い画角と長い反復で使う、参照の桁削減・周期点・隙間の写像・文字列の変換を確かめる。
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { bitLength, decimalExponent, fxpToDecimalString, longScientific, parseDecimalString } from '../decimalText.mjs'
import { CustomDeepZoom } from '../customDeepZoom.mjs'
import { FxP } from '../fxp.mjs'
import { crossGap } from '../gapPassage.mjs'
import { getPalette, initPallet, usedColorTable } from '../palette.js'
import { prepareRebase } from '../rebasedPerturbation.mjs'
import { decodeCount, EXACT_COUNT } from '../rebasedPerturbationGpu.mjs'
import { decodePermalinkSettings, encodeSettings } from '../settingsState.mjs'

const running = () => false
const read = (text, bits) => parseDecimalString(text, bits).bigInt

function view(formula, re, im, digits, options = {}) {
  const bits = Math.ceil(digits * Math.log2(10)) + 80, x = read(re, bits), y = read(im, bits)
  const half = (2n << BigInt(bits)) / 10n ** BigInt(digits)
  const corner = (sign) => [new FxP(x + sign * half, bits), new FxP(y + sign * half, bits)]
  return { w: 32, h: 32, frameWidth: 32, frameHeight: 32, xOffset: 0, yOffset: 0, frameTopLeft: corner(-1n), frameBottomRight: corner(1n),
    precision: bits, requiredPrecision: bits - 48, iterationFunction: formula, fractalType: 'custom', z0: [0, 0], z0Real: 0, z0Imag: 0,
    juliaRe: 0, juliaIm: 0, maxIter: 1e6, escapeRadius: 4, smooth: false, supersampling: 0, skipTopLeft: false, readEscapeZ: false, finalOnly: false, ...options }
}
const reference = (task) => new CustomDeepZoom(task, running, true, undefined, true).references[0]

test('十進文字列との変換は、桁数によらず値を保つ', () => {
  for (const [text, scale, digits, expected] of [
    ['-0.75', 60, 20, '-0.75'], ['1.5e3', 60, 5, '1500'], ['12345e-7', 90, 12, '0.001234499999'], ['.5', 8, 4, '0.5'], ['0', 60, 10, '0'],
  ]) assert.equal(fxpToDecimalString(parseDecimalString(text, scale), digits), expected, text)
  for (const text of ['', 'x', '1.2.3', '1e', '--1', '1e99999999']) assert.equal(parseDecimalString(text), null, text)
  const zoom = parseDecimalString('4.7e1000000', 3321930)
  assert.equal(longScientific(zoom), '4.7e1000000')
  assert.equal(decimalExponent(zoom), 1000000)
  assert.equal(longScientific(parseDecimalString('1e60000', 40)), '1.0e60000')
  assert.equal(longScientific(parseDecimalString('1e300', 40)), null)
  for (const value of [0n, 1n, 15n, 16n, 255n, -256n, 1n << 900n]) assert.equal(bitLength(value), value ? (value < 0n ? -value : value).toString(2).length : 0)
})

test('隙間の通過写像は、一反復ずつ進めた軌道と同じ点に着く', () => {
  for (const [formula, base, near, step] of [
    ['z^2 + c', '0.25', 8, (z, c, bits) => z * z / (1n << bits) + c],
    ['z^3 + c', '0.38490017945975050967276585366797163709840116751532', 8, (z, c, bits) => ((z * z) >> bits) * z / (1n << bits) + c],
  ]) {
    const bits = 220, one = 1n << BigInt(bits), c = read(base, bits) + one / 10n ** BigInt(near)
    let z = 0n
    for (let n = 0; n < 512; n++) z = step(z, c, BigInt(bits))
    // 尖点の外では、固定点が実軸の上下へ分かれる。片方の近くから探し始める。
    const fixed = formula === 'z^2 + c' ? one / 2n : read('0.57735026918962576450914878050195745564760175127013', bits)
    const gap = crossGap({ formula, bits, c: [c, 0n], period: 1, base: [fixed, one / 10n ** 4n], entry: [z, 0n], half: [one >> 60n, one >> 60n], need: 40, stopped: running })
    assert.ok(gap?.rounds > 10000n, formula)
    for (let n = 0n; n < gap.rounds; n++) z = step(z, c, BigInt(bits))
    const off = Math.log2(Math.abs(Number(z - gap.point[0])) / Number(one))
    assert.ok(off < -40, `${formula}: 2^${off} after ${gap.rounds}`)
  }
})

test('10^100 回の通過も一つの写像になる', () => {
  const task = view('z^2 + c', `0.25${'0'.repeat(197)}1`, '0', 300, { maxIter: 1e120 }), { orbit, result } = reference(task)
  assert.equal(orbit.gaps?.length, 1)
  const [m, e] = orbit.gaps[0].count
  assert.ok(Math.abs(Math.log2(m) + e - Math.log2(Math.PI) - 100 * Math.log2(10)) < 1e-9)
  assert.ok(orbit.length < 5000 && result[0] !== 2)
})

test('長く留まる参照は、周期点の一周期で閉じる', () => {
  // -2 は 2 に、i は周期 2 の点に落ちる。
  for (const [re, im, cycle] of [['-2', '0', 1], ['0', '1', 2]]) {
    const { orbit } = reference(view('z^2 + c', re, im, 1000, { maxIter: 1e100 }))
    assert.equal(orbit.cycle, cycle)
    assert.ok(orbit.length < 100, `${re}+${im}i: ${orbit.length}`)
  }
  // 隙間を自分で抜けられる短い通過では、周期点へ乗り換えない。
  const { orbit } = reference(view('z^3 + c', '0.38490018045975050967276585366797163709840116751532', '0.00000000000142', 11, { maxIter: 400000 }))
  assert.ok(!orbit.gaps && !(orbit.junction < 80000), String(orbit.junction))
  // 反発する周期の点が画素どうしの差より遠ければ、乗り換えずに脱出するまで進める。
  const passing = reference(view('z^3 + c', '0.58972517774045741', '0.55883308390046549', 12, { maxIter: 100000 }))
  assert.ok(!passing.orbit.junction && passing.result[0] !== 2)
})

test('普通の境界でも、反復の上限によらず参照が短く終わる', () => {
  // すぐに一点へ落ち着く軌道は、周期の候補を調べる前に閉じる。
  const settled = reference(view('(|Re(z)| - i*|Im(z)|)^2 + c', '0.27163622529192677', '0.29091045529939513', 5, { maxIter: 1e9 })).orbit
  assert.ok(settled.cycle && settled.length < 5000, String(settled.length))
  // 円の外へ一度出てから戻って落ち着く軌道は、脱出した後の点を延ばし続けない。
  const deep = new CustomDeepZoom(view('c*exp(z)', '0.18538027375080762', '1.85292426415314337', 5, { maxIter: 1e9 }), running, true, undefined, true)
  assert.ok(prepareRebase(deep, deep.references[0]))
  assert.ok(deep.references[0].orbit.fixed.length < 100000)
})

test('深い参照は桁を減らしても、全桁の計算と同じ軌道になる', () => {
  // i のごく近くの点は、周期 2 の反発点から離れるまでに、画素の間の差が画面の倍率と同じだけ育つ。
  const task = view('z^2 + c', `0.${'0'.repeat(1200)}3`, '1', 1200, { maxIter: 20000 })
  const short = new CustomDeepZoom(task, running, true).references[0].orbit, full = []
  new CustomDeepZoom({ ...task, directOnly: true }, running).direct(16, 16, full)
  assert.equal(short.length, full.length)
  assert.ok(full.length > 3000)
  full.forEach(([x, y], n) => assert.ok(Math.hypot(short[n][0] - x, short[n][1] - y) < 1e-9, `point ${n}`))
})

test('24 bit に収まらない反復数は対数の符号で表す', () => {
  assert.equal(decodeCount(12345), 12345)
  assert.equal(decodeCount(EXACT_COUNT), EXACT_COUNT)
  assert.equal(decodeCount(EXACT_COUNT + 8192), 2 * EXACT_COUNT)
  const large = EXACT_COUNT + Math.round(8192 * (300 * Math.log2(10) - 23))
  assert.ok(large < 2 ** 24 - 8 && Math.abs(Math.log10(decodeCount(large)) - 300) < 1e-4)
})

test('長い反復の色の表は使う色だけを求め、値は全体を求めた表と同じになる', () => {
  const colors = getPalette('mandelbrot'), values = Int32Array.from([2, 4, 700, 9000, 2000003, 2 ** 24 - 8])
  const lazy = initPallet(colors, '1', '0', null, 1e100), used = usedColorTable(colors, '1', '0', 2 ** 24, values)
  assert.ok(lazy.length <= 2 ** 26 + 20)
  const base = new Uint8ClampedArray(4 * values.length), over = base.slice(), other = base.slice()
  colors.renderPixels(base, over, values, new Uint8Array(values.length), null, lazy, true)
  colors.renderPixels(other, over, values, new Uint8Array(values.length), null, used, true)
  assert.deepEqual(base, other)
  assert.ok(base.every((value, i) => i % 4 !== 3 || value === 255))
  const small = initPallet(colors, '1', '0', null, 10000)
  // 滑らかな配色で重ねる隣の色。
  values.subarray(1, 4).forEach((value, i) => assert.deepEqual(over.slice(4 * i + 4, 4 * i + 7), small.slice(4 * value + 4, 4 * value + 7)))
  for (const value of [4, 700, 9000]) assert.deepEqual(small.slice(4 * value, 4 * value + 4), lazy.slice(4 * value, 4 * value + 4))
})

test('共有リンクは、上限を渡した画角だけ長い反復を保つ', () => {
  const point = (text, scale) => { const { bigInt } = parseDecimalString(text, scale); return { bigInt: String(bigInt), scale } }
  const settings = { zoom: point('1e10000', 33300), center: [point('-2', 33300), point('0', 33300)], max_iter: 1e100 }
  const encoded = encodeSettings(settings)
  assert.equal(decodePermalinkSettings(encoded).max_iter, 100_000)
  assert.equal(decodePermalinkSettings(encoded, () => 1e300).max_iter, 1e100)
  assert.equal(decodePermalinkSettings(encoded, () => 1e300).zoom.bigInt, settings.zoom.bigInt)
})

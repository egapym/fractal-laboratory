// 極端に深い画角と長い反復で使う、参照の桁削減・周期点・隙間の写像・文字列の変換を確かめる。
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { bitLength, decimalExponent, fxpToDecimalString, longScientific, parseDecimalString, parseLongDecimal } from '../decimalText.mjs'
import { packKept, unpackReference } from '../animationReference.mjs'
import { adoptKept, CustomDeepZoom, keptReferenceIn, prepareSlowReference } from '../customDeepZoom.mjs'
import { compileIterationFunction } from '../customFunctionParser.mjs'
import { canvasPoint, divideLong, FxP } from '../fxp.mjs'
import { crossGap } from '../gapPassage.mjs'
import { findNuclei } from '../nucleusSearch.mjs'
import { getPalette, initPallet, paintColors } from '../palette.js'
import { compileOrbit, ESCAPED, ORBIT, RESTED, RETURNED } from '../orbitWasm.mjs'
import { asLongTask, canRenderLong, longSampler } from '../rebasedCpu.mjs'
import { deltaProgram, kernelProgram } from '../customPerturbation.mjs'
import { isAnalytic, makeLinearizer, prepareRebase, staysInside } from '../rebasedPerturbation.mjs'
import { decodeCount, EXACT_COUNT } from '../rebasedPerturbationGpu.mjs'
import { decodePermalinkSettings, decodeSettings, encodeSettings, MAX_LINK_SCALE, readLinkParams, writeLinkParams } from '../settingsState.mjs'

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

test('中心が同じまま深くしても、浅い画角で選んだ遠くの核を参照に使わない', () => {
  const center = [read('0.376600866223331747416305578959', 64), read('-0.678396518534135495045341155', 64)], w = 1174, h = 936
  // アニメーションのフレームと同じく、画角が変わっても桁数と中心は変わらない。
  const at = (bits) => {
    const half = [BigInt(w / 2) << BigInt(64 - bits), BigInt(h / 2) << BigInt(64 - bits)]
    const corner = (sign) => center.map((v, i) => new FxP(v + sign * half[i], 64))
    return reference(view('z^2 + c', '0', '0', 1, {
      w, h, frameWidth: w, frameHeight: h, frameTopLeft: corner(-1n), frameBottomRight: corner(1n), precision: 64, requiredPrecision: bits + 9, maxIter: 141700,
    }))
  }
  const away = ({ x, y }) => Math.hypot(x - w / 2, y - h / 2) / w, shallow = at(32), deep = at(50)
  assert(shallow.orbit.period > 0 && away(shallow) < 8)
  // 核が遠いと画素の位置に f32 の桁が残らず、隣り合う画素が同じ色になる。
  assert(away(deep) < 8, `${away(deep)} screens away`)
})

test('中心だけが小さい相似形の内側にある画角を、全画面が内側とみなさない', () => {
  // 軌道が一周ごとに臨界点 z = 1 へ 1e-25 ほどまで近づき、倍精度では臨界点との差が消える。
  const at = (digits) => new CustomDeepZoom(view('c*(z+1/z)', '-0.8099896785192768815377581620838645297898660148912707413327320090', '0.5401521913107307980976140335228496858238909912987525186455564888', digits, { z0: [1, 0], z0Real: 1, maxIter: 4600 }), running, true, undefined, true)
  const wide = at(49)
  assert.equal(wide.references[0].result[0], 2)
  assert(wide.direct(0, 0)[0] > 4 && wide.direct(31, 31)[0] > 4)
  assert.equal(staysInside(wide), false)
  // 相似形の内側に収まる画角では、画素ごとの計算を省ける。
  const narrow = at(55)
  assert.equal(narrow.direct(0, 0)[0], 2)
  assert.equal(staysInside(narrow), true)
})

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
  const lazy = initPallet(colors, '1', '0', null, 1e100)
  assert.ok(lazy.length <= 2 ** 26 + 20)
  const base = new Uint8ClampedArray(4 * values.length), over = base.slice(), other = base.slice()
  colors.renderPixels(base, over, values, new Uint8Array(values.length), null, lazy, true)
  paintColors(new Int32Array(other.buffer), { values }, { palette: colors.id, density: '1', rotate: '0', maxIter: 1e100, smooth: false })
  assert.deepEqual(base, other)
  assert.ok(base.every((value, i) => i % 4 !== 3 || value === 255))
  const small = initPallet(colors, '1', '0', null, 10000)
  // 滑らかな配色で重ねる隣の色。
  values.subarray(1, 4).forEach((value, i) => assert.deepEqual(over.slice(4 * i + 4, 4 * i + 7), small.slice(4 * value + 4, 4 * value + 7)))
  for (const value of [4, 700, 9000]) assert.deepEqual(small.slice(4 * value, 4 * value + 4), lazy.slice(4 * value, 4 * value + 4))
})

// 倍率は有効桁数を 80 bit に切り上げる。元の値を下回ると、1e100 が 9.9e99 と表示される。
function assertZoom(actual, expected) {
  const [a, b] = [actual, expected].map(({ bigInt }) => BigInt(bigInt))
  assert.equal(actual.scale, expected.scale)
  assert.ok(a >= b && a - b <= b >> 79n)
}

test('共有リンクは、上限を渡した画角だけ長い反復を保つ', () => {
  const point = (text, scale) => { const { bigInt } = parseDecimalString(text, scale); return { bigInt: String(bigInt), scale } }
  const settings = { zoom: point('1e10000', 33300), center: [point('-2', 33300), point('0', 33300)], max_iter: 1e100 }
  const encoded = encodeSettings(settings)
  assert.equal(decodePermalinkSettings(encoded).max_iter, 100_000)
  assert.equal(decodePermalinkSettings(encoded, () => 1e300).max_iter, 1e100)
  assertZoom(decodePermalinkSettings(encoded, () => 1e300).zoom, settings.zoom)
})

test('長い座標の共有リンクは二進で短くなり、サーバーへ送られない場所に入る', () => {
  const settings = view('z^2 + c', `-0.${'123456789'.repeat(1200)}`, `0.0${'987654321'.repeat(1200)}`, 10000)
  const [x, y] = settings.frameTopLeft, json = ({ bigInt, scale }) => ({ bigInt: String(bigInt), scale })
  const params = { center: [json(x), json(y)], zoom: json(parseDecimalString('1e10000', 33300)), max_iter: 1000, note: '式「z」' }
  const encoded = encodeSettings(params), restored = decodeSettings(encoded)
  assert.deepEqual([restored.center, restored.max_iter, restored.note], [params.center, params.max_iter, params.note])
  assertZoom(restored.zoom, params.zoom)
  // 開き直したリンクから作るリンクは変わらない。
  assert.equal(encodeSettings(restored), encoded)
  // 中心座標の 2 × 33,300 bit を 6 bit ずつ書いた長さに、設定の分だけを足した長さに収まる。
  assert.ok(encoded.length < 2 * 33300 / 6 + 60, `${encoded.length}`)
  const url = new URL('https://example.com/ja/?gpu=1')
  writeLinkParams(url, encoded)
  assert.equal(url.search, '?gpu=1')
  assert.equal(readLinkParams(new URL(url.href)), encoded)
  writeLinkParams(url, '1a-_')
  assert.equal(url.href, 'https://example.com/ja/?gpu=1&params=1a-_')
  assert.equal(readLinkParams(url), '1a-_')
  // 壊れた長さや、上限を超える桁数は受け付けない。
  const link = (...bytes) => '1' + Buffer.from(bytes).toString('base64url')
  // 小数 10 桁、倍率 0x6162 << 4、中心 0、Julia の座標なし。
  assert.equal(decodePermalinkSettings(link(10, 4, 4, 0x61, 0x62, 0, 0, 0)).zoom.bigInt, String(0x6162 << 4))
  for (const bytes of [[], [10], [10, 4, 4, 0x61], [10, 200, 1, 4, 0x61, 0, 0, 0], [10, 0, 0, 0, 0], [10, 2, 255, 255, 63, 1, 0, 0, 0],
    [255, 255, 63, 2, 0, 1, 0, 0, 0], [255, 255, 255, 255, 255, 2]]) assert.throws(() => decodePermalinkSettings(link(...bytes)), `${bytes}`)
})

test('最も深い共有リンクも、Julia の座標を含めて長さの上限に収まる', () => {
  // 桁の並びに偏りのない座標。
  const digits = (seed) => { let v = BigInt(seed), text = ''; while (text.length < MAX_LINK_SCALE / 4) { v = (v * 6364136223846793005n + 1442695040888963407n) % (1n << 64n); text += (v >> 8n).toString(16).padStart(14, '0') } return BigInt('0x' + text) % (1n << BigInt(MAX_LINK_SCALE)) }
  const at = (bigInt) => ({ bigInt: String(bigInt), scale: MAX_LINK_SCALE }), view = (seed) => ({ zoom: at(digits(seed) << BigInt(MAX_LINK_SCALE - 60)), center: [at(digits(seed + 1)), at(-digits(seed + 2))] })
  const settings = { ...view(1), juliaView: view(4), max_iter: 1000 }, restored = decodePermalinkSettings(encodeSettings(settings))
  assert.deepEqual([restored.center, restored.juliaView.center], [settings.center, settings.juliaView.center])
  assertZoom(restored.zoom, settings.zoom)
  assertZoom(restored.juliaView.zoom, settings.juliaView.zoom)
  const over = { ...settings, juliaView: null, center: settings.center.map((v) => ({ ...v, scale: MAX_LINK_SCALE + 1 })) }
  assert.throws(() => decodePermalinkSettings(encodeSettings(over)), /Invalid permalink coordinates/)
})

test('長い座標の換算は、全桁の計算と一致する', async () => {
  const text = `-0.${'31415926535'.repeat(3000)}e-3`
  assert.equal((await parseLongDecimal(text, 120000)).bigInt, parseDecimalString(text, 120000).bigInt)
  const long = (seed, bits) => BigInt('0x' + seed.repeat(Math.ceil(bits / 4 / seed.length))) >> 3n
  for (const [a, b] of [[long('9ab3', 30000), long('7c1', 29900)], [long('f', 20000), long('f', 19960)], [long('13', 9000), long('ef', 26000)], [long('5d', 60000), long('b7', 9000)]])
    for (const [p, q] of [[a, b], [-a, b], [a, -b], [b * 5n, b], [b * -5n + 1n, b], [0n, b]]) assert.equal(divideLong(p, q), p / q)
  // 倍率 1 では、幅 4 が複素平面の 4 に当たる。
  const one = 1n << 60n, center = [new FxP(one / 2n, 60), new FxP(-one, 60)]
  const at = canvasPoint({ width: 8, height: 6, precision: 60, zoom: new FxP(one, 60), center }, 0, 6)
  assert.deepEqual(at.map((v) => v.toNumber()), [-1.5, 0.5])
  assert.equal(canvasPoint({ width: 8, height: 6, precision: 60, zoom: new FxP(0n, 60), center }, 0, 6)[0].toNumber(), 0.5)
})

test('制御を返しながら進めた参照は、続けて進めた参照と同じになる', async () => {
  const task = view('z^2 + c', '-2', '0', 10500, { maxIter: 3000 }), ready = await prepareSlowReference(task, running)
  assert.ok(ready.traced)
  const [a, b] = [task, ready].map((one) => new CustomDeepZoom(one, running, true).references[0])
  assert.equal(b.orbit, ready.traced.orbit)
  assert.deepEqual([...b.orbit], [...a.orbit])
  assert.deepEqual([b.result, b.orbit.cycle, b.orbit.junction], [a.result, a.orbit.cycle, a.orbit.junction])
  assert.equal(await prepareSlowReference(view('z^2 + c', '-2', '0', 10500, { maxIter: 3000 }), () => true), null)
  const shallow = view('z^2 + c', '-2', '0', 100)
  assert.equal(await prepareSlowReference(shallow, running), shallow)
})

test('近くの核で閉じた参照も一度だけ計算し、同じ画角を描く別のスレッドへ渡せる', async () => {
  const { c, bits, depth } = findNuclei({ formula: 'z^2 + c', z0: [0, 0], depth: 33000 }).next().value
  // 核を画面の中心から外すので、参照は計算を始めた点から核へ移って閉じる。
  const digits = Math.floor(depth), half = 1n << BigInt(bits - digits + 1), middle = [c[0] + half / 3n, half / 5n - c[1]]
  const task = (size = 32, options = {}) => ({
    ...view('z^2 + c', '0', '0', 1, { maxIter: 1e6, ...options }), w: size, h: size, frameWidth: size, frameHeight: size, precision: bits, requiredPrecision: digits + 12,
    frameTopLeft: middle.map((v) => new FxP(v - half, bits)), frameBottomRight: middle.map((v) => new FxP(v + half, bits)),
  })
  const ready = await prepareSlowReference(task(), running)
  assert.ok(ready.traced.orbit.fixedC.some((v, i) => v !== ready.traced.c[i]), 'The reference must move to the nucleus')
  const { orbit } = reference(ready)
  assert.equal(orbit, ready.traced.orbit, 'The traced orbit was computed again')

  const sent = structuredClone(packKept(keptReferenceIn(task())))
  const kept = { ...sent, orbit: unpackReference(sent.packed).orbit, result: sent.packed.result }
  // 脱出の半径が違っても、脱出しない参照は使える。
  for (const radius of [4, Math.sqrt(128)]) {
    const found = adoptKept(task(32, { escapeRadius: radius, smooth: true }), kept, running)
    assert.deepEqual([...found.orbit], [...orbit])
    assert.deepEqual([found.orbit.period, found.orbit.fixedC, found.result], [orbit.period, orbit.fixedC, [2, 0, 0, 0]])
  }
  assert.equal(adoptKept(task(32, { maxIter: 5e5 }), kept, running), null, 'Another iteration limit needs another reference')
  assert.equal(adoptKept(task(128), kept, running), null, 'A finer view needs a more precise reference')
  assert.equal(keptReferenceIn(view('z^2 + c', '-2', '0', 10500)), null, 'The reference lies outside this view')
  assert.equal(keptReferenceIn(view('z^2 + c', '-2', '0', 100)), null)
})

test('退化した周期点の近くでも、参照が短く閉じる', () => {
  // cos(z) + c の尖点。周期点が三つ重なるので、普通のニュートン法は途中で進まなくなる。
  const edge = '-1.57079632679'
  for (const [re, im, digits] of [[`${edge}3896619231321691639751442098584699687552910487472296153908`, '0', 17], [`${edge}4896619231321691639751442098584699687552910487472296153908`, '0.000000000001', 19]]) {
    const { orbit } = reference(view('cos(z) + c', re, im, digits, { maxIter: 1e60 }))
    assert.ok(orbit.length < 300000, `${re}: ${orbit.length}`)
    assert.ok(orbit.junction || orbit.period || orbit.cycle || orbit.gaps, `${re}: open reference`)
  }
})

test('CPU の長い反復は、一反復ずつ進めた結果と同じになる', () => {
  const step = { 'z^3 + c': ([x, y], [a, b]) => [x * (x * x - 3 * y * y) + a, y * (3 * x * x - y * y) + b], 'z^2 + c': ([x, y], [a, b]) => [x * x - y * y + a, 2 * x * y + b], 'conj(z)^2 + c': ([x, y], [a, b]) => [x * x - y * y + a, b - 2 * x * y] }
  for (const [formula, re, im, digits, options] of [
    ['z^2 + c', '-0.74364388703', '0.13182590421', 5, { fractalType: 'mandelbrot' }], ['z^2 + c', '0.25', '0', 6, {}],
    ['conj(z)^2 + c', '0.27163622529215070', '0.29091045529958370', 5, {}], ['z^3 + c', '0.589725', '0.558833', 4, {}], ['z^2 + c', '-0.75', '0.0001', 5, {}],
  ]) {
    const maxIter = 400000, task = view(formula, re, im, digits, { maxIter, ...options, requiredPrecision: 28 })
    assert.ok(canRenderLong(task), formula)
    const sample = longSampler(asLongTask(task), running), corner = task.frameTopLeft.map((v) => v.toNumber()), far = task.frameBottomRight.map((v) => v.toNumber())
    let inside = 0, escaped = 0
    for (let i = 0; i < 64; i++) {
      const px = (i % 8) * 4 + 1, py = (i >> 3) * 4 + 2, c = [px, py].map((v, k) => corner[k] + (far[k] - corner[k]) * v / 32)
      const run = (d) => { let z = [0, 0], n = 0; while (n < maxIter && z[0] ** 2 + z[1] ** 2 <= 16) z = step[formula](z, [d[0], d[1]]), n++; return z[0] ** 2 + z[1] ** 2 <= 16 ? 2 : n + 3 }
      // 初期値をわずかに動かしただけで変わる画素は、倍精度では決まらない。
      const expected = run(c), other = run([c[0] * (1 + 2e-15), c[1] * (1 - 2e-15)])
      const actual = sample(px, py, running)[0]
      if (expected === 2) inside++
      else escaped++
      if (expected === other) assert.equal(actual, expected, `${formula} ${re} at ${px},${py}`)
    }
    assert.ok(inside + escaped === 64)
  }
})

test('生成した反復ループは、一反復ずつの評価と同じ点と微分になる', () => {
  let seed = 7
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647 * 2 - 1
  for (const formula of ['z^2 + c', 'z^3 + c', 'cos(z) + c', 'c*exp(z)', 'conj(z)^2 + c', '(|Re(z)| - i*|Im(z)|)^2 + c', 'z^2.5 + c', 'z*log(z) + c', 'sinh(z)/z + c', 'tanh(z) + c', 'arg(z) + z^2 + c', 'z^2 + c + 0.1*fract(z)', 'conj(z)/(z + 2) + c']) {
    const program = kernelProgram(deltaProgram(formula)), { words, run, turn } = compileOrbit(program), next = compileIterationFunction(formula), linearize = makeLinearizer(program)
    const near = (actual, expected, what) => actual.forEach((v, i) => assert.ok(Math.abs(v - expected[i]) <= 1e-12 * (1 + Math.hypot(...expected)), `${formula} ${what}: ${actual} / ${expected}`))
    for (let i = 0; i < 40; i++) {
      const [x, y, a, b] = [random(), random(), random(), random()], first = next(x, y, a, b, 0), second = next(...first, a, b, 1)
      if (!second.every((v) => Math.abs(v) < 1e6)) continue
      words.set([x, y, a, b, 1e30, 99, 99, 0, 99, 99, 1e30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
      assert.equal(run(2), 2)
      near([words[ORBIT.X], words[ORBIT.Y]], second, 'point')
      const p = linearize(x, y, a, b, 0, 0).a.slice(), q = linearize(...first, a, b, 0, 1).a.slice()
      words.set([x, y, a, b, 1e30])
      assert.ok(turn(2))
      near([...words.slice(ORBIT.SLOPE, ORBIT.SLOPE + 4)], [q[0] * p[0] + q[1] * p[2], q[0] * p[1] + q[1] * p[3], q[2] * p[0] + q[3] * p[2], q[2] * p[1] + q[3] * p[3]], 'slope')
    }
  }
  // 止まる理由と、止まるまでの反復数。
  const { words, run } = compileOrbit(kernelProgram(deltaProgram('z^2 + c')))
  const start = (x, c, home, gate = [0, 0, 0]) => words.set([x, 0, c, 0, 16, 0, 0, home, 99, 99, 1e30, 0, 0, 0, 0, 0, 0, 0, ...gate])
  start(1, 1, 0)
  assert.deepEqual([run(100), words[ORBIT.STATE], words[ORBIT.X]], [2, ESCAPED, 5])
  start(0.5, 0.25, 0)
  run(100)
  assert.equal(words[ORBIT.STATE], RESTED)
  start(1, -1, 1e-3)
  assert.deepEqual([run(100), words[ORBIT.STATE]], [1, RETURNED])
  start(1, 1, 0, [5, 0, 1e-3])
  assert.deepEqual([run(100), words[ORBIT.STATE], words[ORBIT.X]], [2, ESCAPED, 5])
  start(1, 1, 0, [2, 0, 1e-3])
  assert.deepEqual([run(100), words[ORBIT.STATE], words[ORBIT.X]], [1, RETURNED, 2])
  // 履歴を読む式は、一反復ずつの評価に任せる。
  assert.equal(compileOrbit(kernelProgram(deltaProgram('z^2 + c + 0.1*zDelay(1)'))), null)
})

test('折り目を含む式の尖点も隙間の写像で抜け、CPU で描ける', () => {
  const step = { '(|Re(z)| - i*|Im(z)|)^2 + c': ([x, y], [a, b]) => [x * x - y * y + a, b - 2 * Math.abs(x * y)], 'conj(z)^2 + c': ([x, y], [a, b]) => [x * x - y * y + a, b - 2 * x * y] }
  for (const [formula, re] of [['(|Re(z)| - i*|Im(z)|)^2 + c', '0.25000001'], ['conj(z)^2 + c', '0.25000001']]) {
    const task = view(formula, re, '0', 11, { maxIter: 200000 }), { orbit } = reference(task)
    assert.equal(orbit.gaps?.length, 1, `${formula} ${re}`)
    const sample = longSampler(task, running), corner = task.frameTopLeft.map((v) => v.toNumber()), far = task.frameBottomRight.map((v) => v.toNumber())
    let compared = 0
    for (let i = 0; i < 64; i++) {
      // 実軸の上の行も含める。画面は下が虚部の正の向きなので、符号を戻す。
      const px = (i % 8) * 4 + 1, py = (i >> 3) * 4, c = [px, py].map((v, k) => corner[k] + (far[k] - corner[k]) * v / 32)
      c[1] = -c[1]
      const run = (d) => { let z = [0, 0], n = 0; while (n < 200000 && z[0] ** 2 + z[1] ** 2 <= 16) z = step[formula](z, d), n++; return z[0] ** 2 + z[1] ** 2 <= 16 ? 2 : n + 3 }
      const expected = run(c)
      if (expected !== run([c[0] * (1 + 2e-15), c[1] * (1 - 2e-15)])) continue
      compared++
      assert.equal(sample(px, py, running)[0], expected, `${formula} ${re} at ${px},${py}`)
    }
    assert.ok(compared > 20, `${formula} ${re}: ${compared}`)
  }
})

test('CPU の長い反復は、停止した参照を残さず、扱えない画角を断る', () => {
  const task = view('z^3 + c', '0.38490017945', '0', 8, { maxIter: 1e9 }), other = { ...task, maxIter: 2e9 }
  let calls = 0
  assert.equal(longSampler(other, () => ++calls === 1), null)
  assert.ok(longSampler(other, running))
  const flat = { ...task, frameBottomRight: task.frameTopLeft }
  assert.equal(canRenderLong(flat), false)
  for (const options of [{ maxIter: 1000 }, { trapSpec: {} }, { periodRotation: 0 }, { requiredPrecision: 400 }, { iterationFunction: 'z^2 + c + 0.1*zDelay(1)' }]) assert.equal(canRenderLong({ ...task, ...options }), false, JSON.stringify(options))
})

test('z について正則な式かどうかを、式の書き方によらず見分ける', () => {
  for (const [formula, expected] of [
    ['z^2 + c', true], ['cos(z) + c', true], ['c*exp(z)', true], ['z*z + 0.5/c', true], ['c*(z+1/z)', true],
    ['conj(z)^2 + c', false], ['(|Re(z)| - i*|Im(z)|)^2 + c', false], ['z*z + c/(1+abs2(z))', false], ['boxFold(z^2, 1)^2 + c', false],
  ]) assert.equal(isAnalytic(kernelProgram(deltaProgram(formula))), expected, formula)
})

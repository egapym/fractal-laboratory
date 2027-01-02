import { packReference, unpackReference } from '../animationReference.mjs'
import { CustomDeepZoom } from '../customDeepZoom.mjs'
import { deltaProgram, kernelProgram } from '../customPerturbation.mjs'
import { basinShader, basinValues, findBasins } from '../gpuBasin.mjs'
import { compileIterationFunction } from '../customFunctionParser.mjs'
import { coilFor, coilOf, makeTool, unroll } from '../coiledOrbit.mjs'
import { renderCustomDeepGpu } from '../customDeepWebGPU.mjs'
import { renderDeepOrbits } from '../customOrbitGpu.mjs'
import { parseDecimalString } from '../decimalText.mjs'
import { fromNumber, FxP } from '../fxp.mjs'
import { MandelbrotCustom } from '../mandelbrotCustom.mjs'
import { MandelbrotWebGPU } from '../mandelbrotWebGPU.mjs'
import { renderOrbitPeriod } from '../orbitPeriod.mjs'
import { renderOrbitPeriodWebGPU } from '../orbitPeriodWebGPU.mjs'
import { finishPixels, longSampler } from '../rebasedCpu.mjs'
import { renderRebasedPeriod, staysUndecided } from '../rebasedOrbitGpu.mjs'
import { prepareRebase } from '../rebasedPerturbation.mjs'
import { WorkerContext } from '../workerContext.mjs'
import { findNuclei } from '../nucleusSearch.mjs'
import { returnMap } from '../renormalizedOrbit.mjs'
import { fixedZoomFrame, renderCases } from './renderPerformanceBrowser.mjs'

// 小さい相似形の中心を写す画角。名前、式、初期値、小数部の桁数、中心の整数、倍率の指数、中心の周期の順。
const views = [
  ['mandel-15', 'z^2 + c', 0, 167, '30807005024791583738653590703651550221959224780375', '-117911956464491921749814954214718363251025253246136', 32.3, 88],
  ['mandel-50', 'z^2 + c', 0, 388, '103819401555377995862434912253618576452696974065992611725309332570703982285062433341673666779425833808475233693981990', '-397362507212761168606116072039317070876563331456114771295076701914585837832366502199926490587228906238791887108578766', 99.02, 281],
  ['cubic-6', 'z^3 + c', 0, 96, '-20745189805129287347946490317', '-77398438022394577986061604465', 10.91, 45],
  ['cubic-15', 'z^3 + c', 0, 142, '-1459814888440968264563860632279491594980086', '-5446432890834134435029734052873789961934303', 24.86, 101],
  ['ship-15', '(|Re(z)| - i*|Im(z)|)^2 + c', 0, 174, '20394742478776279580272421283605076387453592635262109', '-29482407263933114141456956926991940315440235470686925', 34.41, 95],
  ['ship-50', '(|Re(z)| - i*|Im(z)|)^2 + c', 0, 414, '36034390885536897871810168056047628292161767740382710289642216720006782515752189342925583177769595348594212342184673681537665', '-52090904736881126285316922142111352180187324301917465408417581833934507808416288511151428397507856907343764729897430822736185', 106.83, 302],
  ['tricorn-6', 'conj(z)^2 + c', 0, 104, '13940478739718676247384789214840', '-20684928877557014098069161709953', 13.39, 43],
  ['cosine-15', 'cos(z) + c', 0, 159, '500205943658828251909375907422880631299962663890', '-972374328960894756799865138887802622069964515173', 29.88, 84],
  ['tangent-15', 'tan(z)^2 + c', 0, 160, '1190118186729861079129439169230315465849212828319', '503750576240952829435083049287913529185962861003', 30.33, 90],
  ['sinh2-15', 'sinh(z*z) + c', 0, 194, '-26403134168495332055072248508718794761111750109712162453897', '31396099262986451748243209192214903629169226282636572577865', 40.53, 94],
  ['boxfold-15', 'boxFold(z^2, 1)^2 + c', 0, 157, '150075654593694822016877516613174408536603988085', '88445185952092597386572540115261032522798613354', 29.37, 84],
  ['lambda-15', 'c*(z+1/z)', 1, 165, '-25947367442423957972589790362735526674668918801060', '25784552380809572959696039217351567589791255085624', 31.64, 86],
  ['quartic-50', 'z^4 + 0.3*z^2 + c', 0, 401, '3349289679430743124263211546560030876730334149955576093606310096618021444696948310285694526282088887825148795414530090854', '-3960624379287653356036488638085378212972553818892796261748945711372037295791595010704497944324842517579289086723200628689', 102.95, 264],
  ['rational-15', 'z*z + 0.5/c', 0, 164, '28121364343137580604798344364488085892406232612314', '-7987980837303923725435940103696735730122381189441', 31.48, 93],
  // 中心の参照は脱出し、画面の一部は小さい相似形の内側にある。0 の近くで参照の先頭へ戻らないと、内側まで脱出する。
  ['sinh2-rim', 'sinh(z*z) + c', 0, 197, '-211225073347962656440577988069750358088893995586207887308856', '251168794103891613985945673537719229033353813003397312556391', 40.53, 94],
  ['cosine-rim', 'cos(z) + c', 0, 162, '4001647549270626015275007259383044493855457310517', '-7778994631687158054398921111102421264987754983009', 29.88, 84],
  ['damping-15', 'z*z + c/(1+abs2(z))', 0, 165, '-5054037580255512210044811167909915814346971334767', '39342930069293261702024106927487304104127696786306', 31.76, 101],
]
const w = 32, h = 20
const stopped = () => false
const shiftBits = (v, by) => (by >= 0 ? v << BigInt(by) : v >> BigInt(-by))
const result = document.getElementById('result')
const assert = (condition, message) => { if (!condition) throw new Error(message) }

function frame([, iterationFunction, z0, bits, re, im, depth, period], options = {}) {
  const zoom = BigInt(Math.round(10 ** (depth % 1) * 1000)) * 10n ** BigInt(Math.floor(depth))
  const half = (2000n << BigInt(bits)) / zoom
  // 中心の点そのものは対称で特別な軌道になるので、少しずらす。
  const x = BigInt(re) + half * 137n / 1000n, y = BigInt(im) + half * 71n / 1000n
  const corner = (sign) => [new FxP(x + sign * half, bits), new FxP(y + sign * half * BigInt(h) / BigInt(w), bits)]
  return { w, h, frameWidth: w, frameHeight: h, xOffset: 0, yOffset: 0, frameTopLeft: corner(-1n), frameBottomRight: corner(1n),
    precision: bits, requiredPrecision: bits - 48, iterationFunction, fractalType: 'custom', z0: [z0, 0], z0Real: z0, z0Imag: 0,
    juliaRe: 0, juliaIm: 0, maxIter: Math.max(1000, 20 * period), escapeRadius: 4, smooth: true, supersampling: 0,
    skipTopLeft: false, readEscapeZ: false, finalOnly: false, ...options }
}

// 画面を横に shift/10000 画素ずらした、固定小数点の直接計算。
function shifted(task, shift) {
  const offset = (task.frameBottomRight[0].bigInt - task.frameTopLeft[0].bigInt) * BigInt(shift) / BigInt(10000 * task.w)
  const move = ([x, y]) => [new FxP(x.bigInt + offset, x.scale), y]
  return { ...task, directOnly: true, frameTopLeft: move(task.frameTopLeft), frameBottomRight: move(task.frameBottomRight) }
}

// 単精度の差分は、境界に接する画素の結果をわずかに変える。直接計算の画面を 1/2000 画素ずらした変化を超えないことを確かめる。
function compare(name, expected, jitter, actual, differs) {
  let changed = 0, allowed = 0
  const count = w * h
  for (let i = 0; i < count; i++) {
    if (differs(expected, actual, i)) changed++
    if (differs(expected, jitter, i)) allowed++
  }
  assert(changed <= allowed + count * 0.01, `${name}: ${changed} changed pixels, 1/2000 pixel shift changes ${allowed}`)
  return { name, changed, allowed }
}

const colorDiffers = (a, b, i) =>
  a.values[i] !== b.values[i] || a.signs[i] !== b.signs[i] || (!!a.smooth && Math.abs(a.smooth[i] - b.smooth[i]) > 1)

async function counted(device, run) {
  let submissions = 0
  const submit = device.queue.submit
  device.queue.submit = function (...args) {
    submissions++
    return submit.apply(this, args)
  }
  try {
    return [await run(), submissions]
  } finally {
    delete device.queue.submit
  }
}

// 滑らかな配色では、脱出した番号から対数の整数部を引いた値を並べる。
const smoothCount = ([n, size]) => (n < 4 || !(size > 1) ? n : Math.max(4, n - Math.floor(Math.log2(Math.log2(size)) - 1)))

// 区画ごとに進めた点から始める描画の、画素の値を読む。
async function renderTiled(device, task) {
  let words
  const encodeFrame = async (source) => {
    const read = device.createBuffer({ size: 4 * task.w * task.h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), encoder = device.createCommandEncoder()
    encoder.copyBufferToBuffer(source, 0, read, 0, read.size)
    device.queue.submit([encoder.finish()])
    await read.mapAsync(GPUMapMode.READ)
    words = new Uint32Array(read.getMappedRange().slice(0))
    read.destroy()
    return {}
  }
  await renderCustomDeepGpu(device, { ...task, encodeFrame }, stopped)
  return words
}

// 画面の一部だけが、参照から離れるのと同じ反復で 0 の近くを通る画角。先に離れると、その部分の全画素が同じ値になる。
async function checkNearStart(device) {
  const [w, h] = [1320, 944], bits = 212, step = 424614355715798274350681045461194940n
  const center = [283173831517541035817234433164027888206114474n, -411297466448386712661723892375097933234059285n].map((v) => v << 64n)
  const corner = (sign) => [w, h].map((size, k) => new FxP(center[k] + sign * step * BigInt(size) / 2n, bits))
  const task = { ...frame(find('ship-15')), w, h, frameWidth: w, frameHeight: h, frameTopLeft: corner(-1n), frameBottomRight: corner(1n),
    precision: bits, requiredPrecision: 114, maxIter: 1000 }
  const points = Array.from({ length: 256 }, (_, k) => [460 + 3 * (k % 16), 431 + 3 * (k >> 4)])
  const exact = [0, 5].map((shift) => {
    const deep = new CustomDeepZoom(shifted(task, shift), stopped)
    return points.map(([x, y]) => smoothCount(deep.direct(x, y)))
  })
  const { values } = await renderCustomDeepGpu(device, task, stopped), words = await renderTiled(device, task)
  const wrong = (list) => list.filter((value, i) => Math.abs(value - exact[0][i]) > 1).length
  const row = { name: 'near start', allowed: wrong(exact[1]) }
  for (const [name, at] of [['alone', (i) => values[i]], ['tiled', (i) => words[i] & (2 ** 22 - 1)]]) {
    const list = points.map(([x, y]) => at(y * w + x))
    row[name] = { wrong: wrong(list), distinct: new Set(list).size }
    assert(row[name].wrong <= row.allowed + 0.05 * points.length, `near start ${name}: ${row[name].wrong} of ${points.length} pixels are wrong, 1/2000 pixel shift changes ${row.allowed}`)
  }
  return row
}

async function checkColors(device, view, options) {
  const task = frame(view, options), name = view[0] + (options ? ' ' + JSON.stringify(options) : '')
  const [actual, submissions] = await counted(device, () => renderCustomDeepGpu(device, task, stopped))
  assert(submissions > 0 && actual && !actual.customCpuFallback && actual.values?.length === w * h, name + ': missing GPU frame')
  assert(new Set(actual.values).size > 8, name + ': flat image')
  const cpu = new MandelbrotCustom({ shouldStop: stopped })
  const direct = (shift) => {
    const moved = shifted(task, shift), deep = new CustomDeepZoom(moved, stopped)
    return cpu.renderDeepSamples(moved, (x, y) => deep.direct(x, y))
  }
  const expected = direct(0), jitter = direct(5), row = compare(name, expected, jitter, actual, colorDiffers)
  // 画面をずらしても内側のままの画素は、差分の桁が残っていれば脱出しない。
  const lost = expected.values.filter((value, i) => value === 2 && jitter.values[i] === 2 && actual.values[i] !== 2).length
  assert(lost <= 1, `${name}: ${lost} inside pixels escaped`)
  return { ...row, lost }
}

async function checkOrbits(device, view, mode) {
  const task = frame(view, mode), period = mode.periodRotation != null
  const name = view[0] + ' ' + (period ? 'period' : `${mode.trapSpec.mode} ${mode.trapSpec.shape ?? ''}`)
  const [actual, submissions] = await counted(device, () => renderDeepOrbits(device, task, stopped))
  assert(submissions > 0 && actual?.[period ? 'rgba' : 'otData'], name + ': missing GPU frame')
  const cpu = new MandelbrotCustom({ shouldStop: stopped })
  const expected = await cpu.process(shifted(task, 0)), jitter = await cpu.process(shifted(task, 5))
  return compare(name, expected, jitter, actual, period
    ? (a, b, i) => a.orbitPeriods[i] !== b.orbitPeriods[i]
    : (a, b, i) => !(Math.abs(a.otData[i] - b.otData[i]) <= 1e-3 * Math.max(1, Math.abs(a.otData[i]))))
}

// 中心の軌道は周期 3 の反発点の近くに長く留まる。最後の反復がそこに当たっても、相似形の周期を答える。
async function checkLongPeriod(device, name, maxIter, expected) {
  const task = frame(find(name), { maxIter, periodRotation: 0, showPeriodLabels: true })
  const [actual, submissions] = await counted(device, () => renderRebasedPeriod(device, task, stopped))
  assert(submissions > 0 && actual?.orbitPeriods, `long period ${name}: missing GPU frame`)
  const colors = await renderCustomDeepGpu(device, { ...task, periodRotation: null }, stopped), found = {}
  let changed = 0
  colors.values.forEach((value, i) => {
    const escaped = actual.rgba[4 * i] === 255 && actual.rgba[4 * i + 1] === 255
    if (escaped === (value === 2)) changed++
    if (!escaped) found[actual.orbitPeriods[i]] = (found[actual.orbitPeriods[i]] ?? 0) + 1
  })
  assert(changed <= w * h * 0.01, `long period ${name}: ${changed} pixels changed sides`)
  // 付随する円は本体の倍数になる。収束していない画素と、Burning Ship の周期を持たない軌道は、周期なしになる。
  const periodic = Object.entries(found).reduce((sum, [key, count]) => sum + (key > 0 ? count : 0), 0)
  assert(found[expected] > 0.5 * periodic && Object.keys(found).every((key) => key % expected === 0), `long period ${name}: ${JSON.stringify(found)}`)
  return { name: 'long period ' + name, maxIter, changed, found, repaired: actual.repaired }
}

// 主カージオイドに付く周期 period の円。1 バイトに収まらない周期も、GPU 経路で CPU と同じ番号になる。
async function checkBulb(device, period) {
  let turn = Math.round(period * 0.382)
  for (const divides = (a, b) => (b ? divides(b, a % b) : a); divides(turn, period) > 1;) turn++
  const angle = 2 * Math.PI * turn / period, radius = Math.sin(angle / 2) / period ** 2
  // 接点から、境界に垂直な向きへ半径だけ外に出た点を中心にする。
  const slope = [Math.sin(2 * angle) - Math.sin(angle), Math.cos(angle) - Math.cos(2 * angle)], size = Math.hypot(...slope)
  const center = [Math.cos(angle) / 2 - Math.cos(2 * angle) / 4 + slope[1] / size * radius, Math.sin(angle) / 2 - Math.sin(2 * angle) / 4 - slope[0] / size * radius]
  const corner = (sign) => center.map((value, i) => fromNumber(value + sign * 1.3 * radius * (i ? 1 : w / h), 80))
  const task = { ...frame(find('mandel-15'), { maxIter: 20000, periodRotation: 0, showPeriodLabels: true }),
    requiredPrecision: 32, frameTopLeft: corner(-1), frameBottomRight: corner(1) }
  const row = { name: 'period bulb', period }
  for (const fractalType of ['mandelbrot', 'custom']) {
    const actual = await renderRebasedPeriod(device, { ...task, fractalType }, stopped)
    const iterate = fractalType === 'custom' ? compileIterationFunction(task.iterationFunction).bind(null) : null
    const expected = renderOrbitPeriod({ ...task, fractalType }, { shouldStop: stopped }, iterate, 1e20)
    assert(actual?.orbitPeriods, `period bulb ${fractalType}: missing GPU frame`)
    // CPU が反復不足で決められない縁の画素にも、GPU は続きを進めて番号を付ける。付けるなら円盤の周期の倍数になる。
    const added = expected.orbitPeriods.filter((value, i) => !value && actual.orbitPeriods[i] && actual.orbitPeriods[i] % period === 0).length
    const changed = expected.orbitPeriods.filter((value, i) => value !== actual.orbitPeriods[i]).length - added
    const count = expected.orbitPeriods.filter((value) => value === period).length
    // 番号の円の内側は、収束の遅い縁を除いて埋まる。
    assert(count > w * h * 0.25 && changed <= 1 && added <= w * h * 0.01, `period bulb ${fractalType} ${period}: ${changed} changed and ${added} added labels, ${count} expected`)
    row[fractalType] = changed
    if (fractalType === 'custom') continue
    // 固定小数点の専用計算は、許容差まで縮んだ画素だけに番号を付ける。付けた番号は CPU と同じになる。
    const fixed = await renderOrbitPeriodWebGPU(device, { ...task, fractalType })
    const wrong = fixed.orbitPeriods.filter((value, i) => value && value !== expected.orbitPeriods[i]).length
    assert(fixed.orbitPeriods.includes(period) && wrong <= 1, `period bulb fixed ${period}: ${wrong} wrong labels`)
  }
  return row
}

// 通常 Mandelbrot の専用レンダラーも、深いズームでは同じカーネルで描く。
async function checkMandelbrot(device, view) {
  let actual
  const renderer = new MandelbrotWebGPU({ onGpuUpdate(answer) { if (answer.isFinished) actual = answer } }, new WorkerContext(),
    (error) => { throw new Error(error) }, { devicePromise: Promise.resolve(device) })
  const task = { ...frame(view), fractalType: 'mandelbrot', jobToken: 'a', jobId: 'a', paramHash: 'a' }
  await renderer.process(task)
  assert(actual?.values && new Set(actual.values).size > 8, view[0] + ': flat Mandelbrot image')
  const cpu = new MandelbrotCustom({ shouldStop: stopped })
  const direct = (shift) => {
    const moved = shifted({ ...task, fractalType: 'custom', escapeRadius: Math.sqrt(128) }, shift)
    const deep = new CustomDeepZoom(moved, stopped)
    return cpu.renderDeepSamples(moved, (x, y) => deep.direct(x, y))
  }
  const expected = direct(0), jitter = direct(5), row = compare('Mandelbrot renderer ' + view[0], expected, jitter, actual, colorDiffers)
  // 反復の上限を 24 bit より大きくしても、すでに脱出していた画素の値は変わらない。
  actual = null
  await renderer.process({ ...task, maxIter: 1e120, jobToken: 'vast', jobId: 'vast' })
  row.vast = compare('Mandelbrot renderer vast ' + view[0], expected, jitter, actual, (a, b, i) => expected.values[i] !== 2 &&
    // 24 bit の反復数と一緒に返す補間色は 6 bit になる。
    (a.values[i] !== b.values[i] || a.signs[i] !== b.signs[i] || Math.abs(a.smooth[i] - b.smooth[i]) > 5)).changed
  // 描けない長さでは、黒い画像を完成とせず、CPU にも渡さずに中止する。
  actual = null
  await renderer.process({ ...task, maxIter: 1e305, jobToken: 'long', jobId: 'long' })
  assert(actual?.error && !actual.values && !actual.customCpuFallback, 'Too many iterations did not stop the frame')
  // 途中で止めた描画は、古い画像を完成として通知しない。
  actual = null
  const running = renderer.process({ ...task, jobToken: 'b', jobId: 'b' })
  renderer.newTask = null
  await running
  assert(!actual, 'Stopped Mandelbrot frame returned an image')
  renderer.mandelbrotPipeline.dispose()
  return row
}

// 尖点と円の付け根のすぐ外を抜ける画角。最後は中心のずれの大きさと、画素の幅を決める倍率の桁。
const passages = [
  ['cusp', 'z^2 + c', '0.25', '0', 10, 14.3], ['cubic cusp', 'z^3 + c', '0.38490017945975050967276585366797163709840116751532', '0', 10, 14.3],
  ['exponential cusp', 'c*exp(z)', '0.36787944117144232159552377016146086744581113103177', '0', 8, 11.3],
  // 折り目に接する尖点。隙間を抜ける間は、参照と同じ側の式で進む。
  ['folded cusp', '(|Re(z)| - i*|Im(z)|)^2 + c', '0.25', '0', 8, 11.3], ['conjugate cusp', 'conj(z)^2 + c', '0.25', '0', 8, 11.3],
  ['valley', 'z^2 + c', '-0.75', '1', 5, 11],
]
function passage([name, formula, re, im, near, depth], options) {
  const bits = Math.ceil(depth * Math.log2(10)) + 80, one = 1n << BigInt(bits)
  const read = (text) => {
    const [, sign, whole, part = ''] = /^(-?)(\d+)(?:\.(\d+))?$/.exec(text)
    return (sign ? -1n : 1n) * BigInt(whole + part) * one / 10n ** BigInt(part.length)
  }
  // im が 1 なら虚軸の向きへ、0 なら実軸の向きへ離れる。
  const shift = one / 10n ** BigInt(near), x = read(re) + (im === '1' ? 0n : shift), y = im === '1' ? shift : 0n
  const half = 2n * one * 1000n / BigInt(Math.round(1000 * 10 ** (depth % 1))) / 10n ** BigInt(Math.floor(depth))
  const corner = (sign) => [new FxP(x + sign * half, bits), new FxP(y + sign * half * BigInt(h) / BigInt(w), bits)]
  return { ...frame(find('mandel-15')), iterationFunction: formula, precision: bits, requiredPrecision: bits - 48, frameTopLeft: corner(-1n), frameBottomRight: corner(1n), smooth: false, ...options }
}
// 隙間を抜ける長い反復は、まとめて進めても一反復ずつの固定小数点計算と同じ反復数になる。
async function checkPassage(device, view) {
  const task = passage(view, { maxIter: 1e6 }), row = { name: 'passage ' + view[0] }
  const [near, far] = [task, { ...task, maxIter: 1e120 }].map((t) => renderCustomDeepGpu(device, t, stopped))
  const actual = await near, vast = await far, deep = new CustomDeepZoom({ ...task, directOnly: true }, stopped)
  const points = [[1, 1], [w - 2, 2], [w >> 1, h >> 1], [3, h - 2]]
  const wrong = points.filter(([x, y]) => deep.direct(x, y)[0] !== actual.values[y * w + x])
  assert(!wrong.length, `passage ${view[0]}: wrong iteration at ${wrong}`)
  assert(actual.values.every((value, i) => value === 2 || value === vast.values[i]), `passage ${view[0]}: a vast limit changed escaped pixels`)
  return { ...row, largest: Math.max(...actual.values), kinds: new Set(actual.values).size }
}
// 10^100 回で抜ける画角も短い時間で描け、画素ごとの違いが残る。
async function checkVastPassage(device) {
  const view = ['', 'z^2 + c', '0.25', '0', 200, 300], started = performance.now()
  const image = await renderCustomDeepGpu(device, passage(view, { maxIter: 1e120 }), stopped)
  const capped = await renderCustomDeepGpu(device, passage(view, { maxIter: 1e100 }), stopped)
  // π×10^100 回。符号は 2^23 から先が対数になり、画素ごとの増減（入口までの数百回を含む）は一反復ずつ足される。
  const expected = Math.log2(Math.PI) + 100 * Math.log2(10)
  assert(image.values.every((value) => Math.abs((value - 2 ** 23) / 8192 + 23 - expected) < 0.2), 'passage vast: wrong length')
  assert(new Set(image.values).size > 4, 'passage vast: flat image')
  assert(capped.values.every((value) => value === 2), 'passage vast: pixels escaped before the limit')
  return { name: 'passage vast', kinds: new Set(image.values).size, ms: Math.round(performance.now() - started) }
}
// 参照を離れた画素が同じ狭い隙間を何度も通る画角。区間の写像で進めても、固定小数点の直接計算と同じ値になる。
async function checkSlowPassage(device, [formula, re, im, bits, maxIter, every]) {
  const [w, h] = [400, 250], scale = 100, half = (1n << BigInt(scale)) >> BigInt(bits)
  const corner = (sign) => [new FxP(BigInt(re) + sign * half, scale), new FxP(BigInt(im) + sign * half * BigInt(h) / BigInt(w), scale)]
  const task = { ...frame(find('mandel-15')), iterationFunction: formula, w, h, frameWidth: w, frameHeight: h, frameTopLeft: corner(-1n), frameBottomRight: corner(1n), precision: scale, requiredPrecision: bits + 13, maxIter, smooth: false }
  const create = device.createShaderModule
  let crossed = false
  device.createShaderModule = function (options) {
    crossed ||= options.code.includes('crossPassage(')
    return create.call(this, options)
  }
  let image
  try {
    image = await renderCustomDeepGpu(device, task, stopped)
  } finally {
    delete device.createShaderModule
  }
  assert(crossed, `slow passage ${formula}: the passage was not used`)
  const points = Array.from({ length: Math.floor(w * h / every) }, (_, k) => every * k + (every >> 1)).map((i) => [i % w, Math.floor(i / w)])
  const [exact, near] = [0, 5].map((shift) => {
    const deep = new CustomDeepZoom(shifted(task, shift), stopped)
    return points.map(([x, y]) => deep.direct(x, y)[0])
  })
  const wrong = points.filter(([x, y], i) => image.values[y * w + x] !== exact[i] && near[i] === exact[i]).length, unstable = exact.filter((value, i) => value !== near[i]).length
  assert(wrong <= 0.02 * points.length, `slow passage ${formula}: ${wrong} of ${points.length} stable pixels are wrong`)
  return { name: 'slow passage ' + formula, points: points.length, wrong, unstable, inside: exact.filter((value) => value === 2).length }
}
// 特別な点ではない境界。中央の軌道が落ち着く周期は、一周期をまとめて進められないことがある。
// 臨界点を外した初期値で、実際の軌道の途中点を GPU の吸引域判定に渡す。
// 内側と決まった点は、CPU で上限まで進めても脱出しないことを確認する。
async function checkBasin(device) {
  const formula = 'z^2 + c', z = [0.01, 0.02], limit = 1e6, bailout = 16
  const angle = 2 * Math.PI * 0.00107, a = Math.cos(angle) / 2, b = Math.sin(angle) / 2
  const center = [a - a * a + b * b, b - 2 * a * b], reach = 2 ** -28
  const place = (i, count) => ({ z, c: [center[0], center[1] + reach * (2 * i / count - 1)] })
  const basins = findBasins(formula, kernelProgram(deltaProgram(formula)), { view: { center, reach }, bailout, limit, place })
  assert(basins.some((family) => family.curves), 'basin: missing curves')
  const table = new Float32Array(basinValues(basins, center))
  const count = 32, points = new Float32Array(count * 8), expected = []
  for (let i = 0; i < count; i++) {
    const { c } = place(i, count)
    let [x, y] = z
    for (let n = 0; n < limit && x * x + y * y <= bailout; n++) {
      if (n === limit / 2) points.set([0, c[1] - center[1], 0, 0, x, x - Math.fround(x), y, y - Math.fround(y)], 8 * i)
      ;[x, y] = [x * x - y * y + c[0], 2 * x * y + c[1]]
    }
    expected.push(x * x + y * y <= bailout)
  }
  const code = `
    @group(0) @binding(0) var<storage,read> table:array<vec4f>;
    @group(0) @binding(1) var<storage,read> points:array<vec4f>;
    @group(0) @binding(2) var<storage,read_write> result:array<u32>;
    fn power(k:i32)->f32{return exp2(f32(k));}
    ${basinShader}
    @compute @workgroup_size(32) fn main(@builtin(global_invocation_id) id:vec3u){
      let i=id.x;
      findBasin(0u,points[2u*i].xy,0);
      let p=points[2u*i+1u];
      result[i]=0u;
      if(basin!=0u && !capturedByRate && inBasin(p.xz,p.yw)){result[i]=1u;}
    }`
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } })
  const input = (data) => {
    const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
    device.queue.writeBuffer(buffer, 0, data)
    return buffer
  }
  const size = count * 4, output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
  const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
  const buffers = [input(table), input(points), output]
  try {
    const entries = buffers.map((buffer, binding) => ({ binding, resource: { buffer } }))
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass()
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }))
    pass.dispatchWorkgroups(1)
    pass.end()
    encoder.copyBufferToBuffer(output, 0, read, 0, size)
    device.queue.submit([encoder.finish()])
    await read.mapAsync(GPUMapMode.READ)
    const values = new Uint32Array(read.getMappedRange()), captured = values.reduce((sum, v) => sum + v, 0)
    assert(values.every((v, i) => !v || expected[i]), 'basin: captured an escaping point')
    assert(captured && expected.includes(false), `basin: captured ${captured} of ${expected.filter(Boolean).length} inside`)
    return { name: 'basin', captured, inside: expected.filter(Boolean).length, count }
  } finally {
    for (const buffer of [...buffers, read]) buffer.destroy()
  }
}

async function checkOrdinary(device) {
  const row = { name: 'ordinary' }
  for (const [formula, re, im] of [['z^2 + c', '0.01304589231643853', '0.64335837273237906'], ['z^3 + c', '0.58972517774045741', '0.55883308390046549']]) {
    const task = passage(['', formula, re, '0', 60, 8], { maxIter: 1e9 }), bits = task.precision
    const y = BigInt(Math.round(Number(im) * 2 ** 52)) << BigInt(bits - 52)
    for (const corner of [task.frameTopLeft, task.frameBottomRight]) corner[1] = new FxP(corner[1].bigInt + y, bits)
    const image = await renderCustomDeepGpu(device, task, stopped), kinds = new Set(image.values).size
    assert(kinds > 100, `ordinary ${formula}: ${kinds} iteration counts`)
    row[formula] = kinds
  }
  return row
}
const around = (formula, re, im, digits, options) => {
  const bits = Math.ceil(digits * Math.log2(10)) + 60, fixed = (text) => parseDecimalString(text, bits).bigInt
  const half = (2n << BigInt(bits)) / 10n ** BigInt(digits), corner = (sign) => [new FxP(fixed(re) + sign * half, bits), new FxP(fixed(im) + sign * half * BigInt(h) / BigInt(w), bits)]
  return { ...passage(['', formula, '0', '0', 20, digits], options), precision: bits, requiredPrecision: bits - 48, frameTopLeft: corner(-1n), frameBottomRight: corner(1n) }
}
// 極端に長い反復の境界。GPU が決められない画素は CPU が最後まで進める。すべてを CPU だけで決めた結果と比べる。
// 丸めで行き先が変わる画素の多い画角では、画素ごとの一致ではなく、内側の割合が偏らないことを確かめる。
async function checkUnending(device, [formula, re, im, every, allowed]) {
  const size = { w: 160, h: 100, frameWidth: 160, frameHeight: 100 }, task = around(formula, re, im, 5, { maxIter: 1e9, ...size }), started = performance.now()
  const image = await renderCustomDeepGpu(device, task, stopped), ms = Math.round(performance.now() - started)
  assert(image.finishedOnCpu > 0 && image.undecided === 0, `unending ${formula}: ${image.finishedOnCpu} pixels handed over, ${image.undecided} undecided`)
  const pixels = Uint32Array.from({ length: Math.floor(size.w * size.h / every) }, (_, i) => i * every)
  const { values } = finishPixels(task, pixels, stopped, { shouldStop: stopped }, Infinity)
  const inside = pixels.reduce((n, pixel) => n + (image.values[pixel] === 2), 0), expected = values.reduce((n, value) => n + (value === 2), 0)
  const differ = values.reduce((n, value, i) => n + ((value === 2) !== (image.values[pixels[i]] === 2)), 0)
  assert(Math.abs(inside - expected) <= allowed * pixels.length, `unending ${formula}: ${inside} pixels inside instead of ${expected}`)
  // CPU が進めている途中でも、すぐに止まる。
  let halt = 0
  const cut = await renderCustomDeepGpu(device, task, () => halt > 0, (_kind, done) => {
    if (done > 0) halt ||= performance.now()
  }), waited = Math.round(performance.now() - halt)
  assert(cut === null && waited < 1000, `unending ${formula}: stopped after ${waited} ms`)
  return { name: 'unending ' + formula, ms, finishedOnCpu: image.finishedOnCpu, inside, expected, differ, waited }
}
// 折り目のある式の、脱出も周期への収束もしない軌道が占める領域。進めても決まらないことを見極め、未確定として終える。
async function checkUndecided(device) {
  const size = { w: 160, h: 100, frameWidth: 160, frameHeight: 100 }, started = performance.now()
  const image = await renderCustomDeepGpu(device, around('|Re(z^2)| + i*Im(z^2) + c', '-1.3658', '-0.0557', 5, { maxIter: 1e9, ...size }), stopped), ms = Math.round(performance.now() - started)
  assert(image.values.every((value) => value === 2) && image.undecided > 0.9 * image.finishedOnCpu, `undecided: ${image.undecided} of ${image.finishedOnCpu} pixels`)
  assert(ms < 20000, `undecided: ${ms} ms`)
  return { name: 'undecided', ms, finishedOnCpu: image.finishedOnCpu, undecided: image.undecided }
}
// 参照の点そのものの画素。差が 0 のまま別の隙間へ着いても、同じ所へ戻ったとはみなさない。
async function checkCenter(device) {
  const task = passage(['', 'conj(z)^2 + c', '-1.75', '0', 12, 19], { maxIter: 1e9 }), pixel = [w >> 1, h >> 1]
  const image = await renderCustomDeepGpu(device, task, stopped), expected = longSampler(task, stopped)(...pixel)[0]
  assert(expected > 1e6 && image.values[pixel[1] * w + pixel[0]] === expected, `center: ${image.values[pixel[1] * w + pixel[0]]} instead of ${expected}`)
  return { name: 'center', expected }
}
// 参照から長く離れて進む画素。単精度の軌道は脱出せずに同じ点へ戻ることがあり、内側と誤る。
// 中心をわずかに動かしても倍精度の結果が変わらない画素だけを比べる。それ以外は、境界の細部で決まらない。
async function checkFreeOrbits(device, [formula, re, im, digits]) {
  const task = around(formula, re, im, digits, { maxIter: 3e6 }), started = performance.now()
  const image = await renderCustomDeepGpu(device, task, stopped), ms = Math.round(performance.now() - started), step = compileIterationFunction(formula)
  const from = task.frameTopLeft.map((v) => v.toNumber()), to = task.frameBottomRight.map((v) => v.toNumber())
  const run = (a, b, limit) => {
    let x = 0, y = 0, n = 0
    for (; n < limit && x * x + y * y <= 16; n++) [x, y] = step(x, y, a, b, n)
    return x * x + y * y <= 16 ? 2 : n + 3
  }
  let settled = 0, wrong = 0
  image.values.forEach((value, i) => {
    const a = from[0] + (to[0] - from[0]) * (i % w) / w, b = from[1] + (to[1] - from[1]) * Math.floor(i / w) / h
    // 内側と判定された画素は、遅れて脱出しないことも確かめる。
    const limit = value === 2 ? 100000 : 20000, expected = run(a, b, limit)
    if (expected === 2 || run(a * (1 + 1e-14), b, limit) !== expected || run(a, b * (1 - 1e-14), limit) !== expected) return
    settled++
    if (value !== expected) wrong++
  })
  assert(settled > 100 && wrong <= settled * 0.01, `free orbits ${formula}: ${wrong} of ${settled} pixels differ`)
  return { name: 'free orbits ' + formula, settled, wrong, ms }
}
// 周期点が重なる尖点と、始点へ戻らない収束式。反復の上限によらず描け、先に脱出や収束が決まった画素は内側に変わらない。
async function checkCusp(device, name, [formula, re, im, digits], maxIter) {
  const started = performance.now(), image = await renderCustomDeepGpu(device, around(formula, re, im, digits, { maxIter }), stopped), ms = Math.round(performance.now() - started)
  const short = await renderCustomDeepGpu(device, around(formula, re, im, digits, { maxIter: 1e5 }), stopped)
  const lost = short.values.filter((value, i) => value !== 2 && image.values[i] === 2).length
  assert(image.values && !lost, `${name}: ${lost} finished pixels became interior`)
  return { name, kinds: new Set(image.values).size, ms }
}
// 桁数だけが多い画角。-2 の画素は、距離の 4 を底とする対数だけ反復して脱出する。
async function checkDepth(device, digits) {
  // 実軸の上の画素は必ず内側になるので、画素の列が軸に重ならない倍率にする。
  const task = passage(['', 'z^2 + c', '-2', '1', digits, digits + 0.02], { maxIter: 1e100 }), started = performance.now()
  const image = await renderCustomDeepGpu(device, task, stopped)
  // 2(4^n)|δc|/3 ≈ 4 となる n に、値の 4 と画素の位置によるずれが加わる。
  const steps = digits * Math.log2(10) / 2, off = image.values.filter((value) => value !== 2 && Math.abs(value - 4 - steps) > 12).length
  // 針のすぐ横には、もっと長く留まる画素が少しある。
  assert(off <= w * h * 0.01 && !image.values.includes(2) && new Set(image.values).size > 2, `depth ${digits}: ${off} wrong iterations`)
  return { name: 'depth ' + digits, ms: Math.round(performance.now() - started) }
}

const adapter = await navigator.gpu?.requestAdapter()
if (!adapter) throw new Error('WebGPU unavailable')
const device = await adapter.requestDevice()
const errors = []
device.addEventListener('uncapturederror', (event) => errors.push(event.error.message))
const only = new URLSearchParams(location.search).get('case')
const find = (name) => views.find((view) => view[0] === name)
const rows = []
async function check(name, run) {
  if (only && !name.includes(only)) return
  rows.push(await run())
  result.textContent = 'Running…\n' + rows.map((row) => JSON.stringify(row)).join('\n')
  await new Promise((resolve) => setTimeout(resolve, 0))
}

try {
  for (const view of views) await check('colors ' + view[0], () => checkColors(device, view))
  await check('colors supersampling', () => checkColors(device, find('cubic-15'), { supersampling: 2 }))
  // 10 万回を越える反復は、閉じた参照で続ける。どちらの詰め方でも、直接計算と同じ反復数を返す。
  for (const [name, maxIter] of [['mandel-15', 150000], ['cubic-15', 150000], ['ship-15', 150000], ['mandel-50', 10000], ['quartic-50', 10000]])
    await check('long ' + name, () => checkColors(device, find(name), { maxIter }))
  await check('long wide', async () => {
    const [short, long] = await Promise.all([4e6, 5e6].map((maxIter) => renderCustomDeepGpu(device, frame(find('mandel-50'), { maxIter }), stopped)))
    const same = short.values.every((value, i) => value === long.values[i] || value === 2) && short.signs.every((sign, i) => sign === long.signs[i] || short.values[i] === 2)
    assert(same && short.smooth.every((light, i) => Math.abs(light - long.smooth[i]) <= 5 || short.values[i] === 2), 'long wide: packed channels differ')
    return { name: 'long wide', largest: Math.max(...long.values) }
  })
  await check('near start', () => checkNearStart(device))
  await check('basin', () => checkBasin(device))
  for (const view of [
    ['z^4 + c', '598941772785721167326540411699', '52978469929371743079628', 42, 100000, 1009],
    ['exp(z) + c', '-1267636228080545144718152328807', '39696814196300865916108', 28, 10000, 4001],
  ]) await check('slow passage ' + view[0], () => checkSlowPassage(device, view))
  await check('colors plain', () => checkColors(device, find('ship-15'), { smooth: false }))
  for (const name of ['cubic-6', 'tricorn-6', 'cosine-15'])
    await check('period ' + name, () => checkOrbits(device, find(name), { periodRotation: 0, showPeriodLabels: true }))
  for (const name of ['quartic-50', 'ship-50']) {
    const period = find(name).at(-1)
    await check('period long ' + name, async () => {
      // 桁数の多い直接計算は遅いので、判定に要る周回数だけで比べる。
      const row = await checkOrbits(device, find(name), { maxIter: 6 * period, periodRotation: 0, showPeriodLabels: true })
      const { found } = await checkLongPeriod(device, name, 40 * period + 7, period)
      return { ...row, found }
    })
  }
  for (const period of [192, 400, 1001]) await check('period bulb ' + period, () => checkBulb(device, period))
  for (const [name, maxIter, expected] of [['mandel-15', 88 * 120 + 15, 88], ['mandel-15', 1000000, 88], ['cubic-15', 200000, 101], ['ship-15', 150000, 95], ['mandel-50', 281 * 40 + 100, 281], ['mandel-50', 1000000, 281]])
    await check('long period ' + name, () => checkLongPeriod(device, name, maxIter, expected))
  // 全点を読み戻す経路は、長い反復を引き受けない。
  await check('long period limits', async () => {
    const limits = [150000, 2 ** 21].map((maxIter) => renderDeepOrbits(device, frame(find('mandel-15'), { maxIter, periodRotation: 0 }), stopped, false))
    const [short, long] = await Promise.all(limits)
    assert(short.customCpuFallback && long.error && !long.customCpuFallback, 'long period limits: unexpected fallback')
    return { name: 'long period limits' }
  })
  const trap = { size: 0.5, angle: 0.3 }
  for (const [name, trapSpec] of [
    ['cubic-15', { ...trap, mode: 'distance_average', shape: 'ring' }],
    ['cubic-6', { ...trap, mode: 'distance_closest', shape: 'point' }],
    ['ship-15', { ...trap, mode: 'distance_farthest', shape: 'parabola' }],
    ['sinh2-15', { ...trap, mode: 'capture_first', shape: 'point', threshold: 0.7 }],
    ['mandel-15', { mode: 'tia' }],
  ]) await check('trap ' + name, () => checkOrbits(device, find(name), { trapSpec }))
  // 閉じた参照を何周もたどる集計。形の大きさと閾値を等しくし、0 の近くを通る点が判定の境目に来るようにする。
  const bitmapData = Uint8ClampedArray.from({ length: 4 * 64 }, (_, i) => (i % 4 === 3 ? (i * 37) % 256 : i))
  for (const [name, trapSpec] of [
    ['mandel-15', { mode: 'tia' }],
    ['mandel-15', { mode: 'distance_average', shape: 'ring', size: 0.5, threshold: 0.5 }],
    ['cubic-15', { mode: 'distance_closest', shape: 'triangle', size: 0.5 }],
    ['cubic-15', { mode: 'capture_first', shape: 'point', threshold: 0.2, startIter: 500 }],
    ['mandel-15', { mode: 'distance_farthest', shape: 'bitmap', size: 1.5, threshold: 0.9, bitmapData, bitmapWidth: 8, bitmapHeight: 8 }],
  ]) await check(`long trap ${name} ${trapSpec.mode}`, () => checkOrbits(device, find(name), { maxIter: 8800, trapSpec }))
  // 不透明な画像はどの点も同じ距離になる。飛ばした区間と一反復ずつの点で距離がわずかでも違うと、選ぶ点が入れ替わる。
  const opaque = { shape: 'bitmap', size: 1, tx: 1, ty: 0, angle: Math.PI / 12, threshold: 0.5, bitmapWidth: 8, bitmapHeight: 8, bitmapData: bitmapData.map((value, i) => (i % 4 === 3 ? 255 : value)) }
  const opaqueView = ['opaque-9', 'z^2 + c', 0, 94, '-24769047513108771889527069568', '-1042842081431596483205466286', 9.064, 50]
  for (const mode of ['distance_farthest', 'distance_closest'])
    await check('trap opaque ' + mode, () => checkOrbits(device, opaqueView, { trapSpec: { ...opaque, mode } }))
  // 10 万回を越える反復でも、反復数・象限・補間色は通常配色と同じ値になる。
  await check('long trap channels', async () => {
    for (const maxIter of [1e6, 5e6]) {
      const task = frame(find('mandel-50'), { maxIter }), colors = await renderCustomDeepGpu(device, task, stopped)
      const actual = await renderDeepOrbits(device, { ...task, trapSpec: { mode: 'tia' } }, stopped)
      assert(actual?.otData?.every(Number.isFinite), 'long trap channels: missing GPU frame')
      const changed = colors.values.filter((value, i) => value !== actual.values[i] || colors.signs[i] !== actual.signs[i] || Math.abs(colors.smooth[i] - actual.smooth[i]) > 5).length
      assert(changed <= w * h * 0.1 && Math.max(...actual.values) > 1000, `long trap channels: ${changed} changed pixels at ${maxIter}`)
    }
    return { name: 'long trap channels' }
  })
  for (const view of passages) await check('passage ' + view[0], () => checkPassage(device, view))
  await check('passage vast', () => checkVastPassage(device))
  for (const view of [['conj(z)^2 + c', '0.27163622529215070', '0.29091045529958370', 8], ['conj(z)^2 + c', '-0.02380207017880244', '0.27902875353610829', 8]])
    await check('free orbits ' + view[1], () => checkFreeOrbits(device, view))
  await check('cusp cosine', () => checkCusp(device, 'cusp cosine', ['cos(z) + c', '-1.5707963267938966192313216916397514420985846996875529104874722961539', '0', 17], 1e9))
  await check('cusp cosine side', () => checkCusp(device, 'cusp cosine side', ['cos(z) + c', '-1.5707963267948966192313216916397514420985846996875529104874722961539', '0.000000000001', 19], 1e60))
  await check('converge long', () => checkCusp(device, 'converge long', ['converge(z, (2/3)*z + (c - (2/3)*(c-1)*z)/(3*z^2+(c-1)), z^3+(c-1)*z-c, 1e-5)', '0.33220358977370945', '1.60845738210674449', 6], 1e60))
  await check('ordinary', () => checkOrdinary(device))
  await check('unending', () => checkUnending(device, ['z^2 + c', '0.34728853875458110', '0.35463151988413943', 7, 0.005]))
  await check('unending cosine', () => checkUnending(device, ['cos(z) + c', '1.61221353960840297', '1.42006315026056429', 3, 0.025]))
  await check('undecided', () => checkUndecided(device))
  await check('center', () => checkCenter(device))
  for (const digits of [1000, 10000]) await check('depth ' + digits, () => checkDepth(device, digits))
  for (const name of ['mandel-15', 'mandel-50']) await check('renderer ' + name, () => checkMandelbrot(device, find(name)))
  // 一反復の重い式は、平面のマスごとに覚えた写像で進める。広げた表で描き直しても、直接計算と同じ像になる。
  await check('mapped', async () => {
    const row = { name: 'mapped' }, cpu = new MandelbrotCustom({ shouldStop: stopped })
    const newton = 'slope(s) = ((s+0.002)!-(s-0.002)!)/0.004;\nconverge(z+c,res,(z)!-2,z-res/slope(z),2e-5)'
    for (const [name, formula, center, bits] of [['newton', newton, [0.7, 0.2], 7], ['shifted', '0.5*(z+0.5)! + c', [0.3, 0.4], 3]]) for (const supersampling of [0, 2]) {
      const half = 2 ** (1 - bits), corner = (sign) => center.map((value, i) => fromNumber(value + sign * half * (i ? h / w : 1), 96))
      const task = { ...frame(find('ship-15'), { maxIter: 200, supersampling }), iterationFunction: formula, requiredPrecision: bits + 12, precision: 96, frameTopLeft: corner(-1), frameBottomRight: corner(1) }
      const label = `mapped ${name} SS ${supersampling}`, expected = await cpu.process({ ...task, directOnly: true }), jitter = await cpu.process(shifted(task, 20))
      // 階乗の収束式は、式を直接計算するカーネルでも丸めに敏感なので、ずらす量を 1/500 画素にする。
      // 二度目は、広げた表と、これ以上は広げないという記録を使う。
      for (const round of [1, 2]) row[`${name} ss${supersampling} ${round}`] = compare(label, expected, jitter, await renderCustomDeepGpu(device, task, stopped), colorDiffers).changed
      const deep = new CustomDeepZoom(task, stopped, true, undefined, true)
      deep.mapped = true
      assert(prepareRebase(deep, deep.references[0])?.atlas, label + ': no map')
      const trap = await renderDeepOrbits(device, { ...task, trapSpec: { mode: 'distance_closest', shape: 'cross', tx: 0.1, ty: -0.1 } }, stopped)
      compare(label + ' trap', expected, jitter, trap, (a, b, i) => a.values[i] !== b.values[i])
    }
    return row
  })
  // 差分が単精度の範囲を越えて脱出する画素も、参照の次の点が範囲の外なら GPU だけで決まる。
  await check('thrown', async () => {
    const row = { name: 'thrown' }, size = { w: 160, h: 100, frameWidth: 160, frameHeight: 100 }, [juliaRe, juliaIm] = [-0.0662, 0.0375]
    for (const digits of [3, 7]) {
      const task = around('z*z + c + 0.01*sin(n*z)', String(juliaRe), String(-juliaIm), digits, { fractalType: 'julia-custom', juliaRe, juliaIm, maxIter: 1000, ...size })
      // 倍精度の計算は丸めの差が育って正しくないので、固定小数点と比べる。
      const actual = await renderCustomDeepGpu(device, task, stopped), deep = new CustomDeepZoom({ ...task, directOnly: true }, stopped)
      assert(actual?.values && !actual.customCpuFallback, `thrown 1e${digits}: the CPU took over`)
      row[digits] = 0
      for (let i = 0; i < actual.values.length; i += 97) if (actual.values[i] !== deep.direct(i % size.w, Math.floor(i / size.w))[0]) row[digits]++
      assert(row[digits] <= 1, `thrown 1e${digits}: ${row[digits]} wrong pixels`)
    }
    return row
  })
  // 全体が内側の画角は、GPU を使わずに終わる。終点の座標を求める描画では、最後の反復まで飛ばしても脱出と誤らず、一回の投入で終わる。
  await check('inside', async () => {
    const row = { name: 'inside' }
    for (const formula of ['0.3*zeta(z+2)+c', 'z*z*z + 0.2*c', 'z*z + c - 0.15*zAt(20)', 'z*z + c + 0.2*zDelay(5)']) {
      const task = frame(['', formula, 0, 160, String(-3n * (1n << 160n) / 100n), String((1n << 160n) / 100n), 21, 50])
      for (const readEscapeZ of [false, true]) {
        const [actual, submissions] = await counted(device, () => renderCustomDeepGpu(device, { ...task, readEscapeZ }, stopped))
        assert(actual?.values.every((value) => value === 2), 'inside: escaped pixels in ' + formula)
        assert(submissions === Number(readEscapeZ), `inside: ${submissions} submissions for ${formula}`)
      }
      row[formula] = true
    }
    return row
  })
  // 参照から分岐の境界までの距離が単精度で 0 になる深さでも、境界は参照の位置へずれない。
  await check('faint branch', async () => {
    const row = { name: 'faint branch' }
    for (const [near, depth] of [[60, 60.2], [160, 160.2]]) {
      const task = passage(['', 'iflt(Re(c),0,0,5)+0.01*z', '0', '0', near, depth], { maxIter: 128 })
      const actual = await renderCustomDeepGpu(device, task, stopped), deep = new CustomDeepZoom({ ...task, directOnly: true }, stopped)
      const expected = Array.from({ length: w }, (_, x) => deep.direct(x, 5)[0]), line = [...actual.values.slice(5 * w, 6 * w)]
      row[near] = line.findIndex((value) => value !== line[0])
      assert(row[near] > 0 && line.every((value, x) => value === expected[x]), `faint branch ${near}: the boundary is at ${row[near]}`)
    }
    return row
  })
  // 履歴と、c だけで決まる値を組み合わせた式。通常配色と周期のどちらも、直接計算と同じ結果になる。
  await check('history parameter', async () => {
    const row = { name: 'history parameter' }, cpu = new MandelbrotCustom({ shouldStop: stopped })
    const corner = (sign) => [-0.1 + 2 * sign, 0.08 + 1.5 * sign].map((value) => fromNumber(value, 80))
    for (const formula of ['z*z+0.05*zDelay(n/2)+0.1*cos(3*c)+c', '0.6*z+0.05*zAt(n/2)+0.1*exp(c)+c']) {
      const deep = frame(['', formula, 0, 160, String(-(1n << 160n) / 10n), String((1n << 160n) / 12n), 12, 20])
      const wide = { ...deep, requiredPrecision: 19, frameTopLeft: corner(-1), frameBottomRight: corner(1) }
      const colors = await renderCustomDeepGpu(device, deep, stopped), expected = await cpu.process({ ...deep, directOnly: true })
      assert(colors?.values?.every((value, i) => value === expected.values[i]), 'history parameter: colors of ' + formula)
      const period = { ...wide, periodRotation: 0, showPeriodLabels: true }
      const actual = await renderRebasedPeriod(device, period, stopped)
      const direct = renderOrbitPeriod(period, { shouldStop: stopped }, compileIterationFunction(formula), 1e20)
      const found = new Set(direct.orbitPeriods)
      assert(found.size > 1 && actual?.orbitPeriods?.every((value, i) => value === direct.orbitPeriods[i]), 'history parameter: periods of ' + formula)
      row[formula] = [...found]
    }
    return row
  })
  // 周期 195 へゆっくり近づく画素を、さらに長い周期の候補と取り違えて CPU へ回さない。
  await check('slow approach', async () => {
    const formula = '(|Re(z)| - i*|Im(z)|)^2 + c', [w, h] = [253, 151]
    const row = { name: 'slow approach' }
    for (const supersampling of [0, 2]) {
      const view = { w, h, frameWidth: w, frameHeight: h, fractalType: 'custom', iterationFunction: formula, maxIter: 2000, supersampling, periodRotation: 0, showPeriodLabels: true }
      const task = { ...view, xOffset: 0, yOffset: 0, z0Real: 0, z0Imag: 0, juliaRe: 0, juliaIm: 0, escapeRadius: 4, ...fixedZoomFrame(renderCases['burning-ship-period-195'], w, h, FxP) }
      const actual = await renderRebasedPeriod(device, task, stopped)
      const direct = renderOrbitPeriod(task, { shouldStop: stopped }, compileIterationFunction(formula), 1e20)
      // 反復不足で CPU が決められない画素のうち、続きを進めて 195 へ近づくと確かめられたものには GPU だけが番号を付ける。
      const same = (value, i) => value === direct.orbitPeriods[i] || (value === 195 && !direct.orbitPeriods[i])
      assert(direct.orbitPeriods.includes(195) && actual?.orbitPeriods.every(same), 'slow approach: periods')
      const colors = [actual, direct].map(({ rgba }) => new Uint32Array(rgba.buffer)), recolored = colors[0].filter((value, i) => value !== colors[1][i]).length
      assert(recolored < w * h / 100, `slow approach: ${recolored} changed colors`)
      const samples = w * h * Math.max(1, supersampling) ** 2
      assert(actual.repaired < samples / 100, `slow approach: ${actual.repaired} of ${samples} samples on CPU`)
      row['ss' + supersampling] = actual.repaired
    }
    return row
  })
  // 反復の上限までに数周しか回らない長い周期も、許容差まで縮むのを待たずに GPU だけで決まる。
  await check('converging period', async () => {
    const [w, h] = [94, 110], row = { name: 'converging period' }
    for (const supersampling of [0, 2]) {
      const task = { ...frame(find('ship-15'), { maxIter: 3000, supersampling, periodRotation: 0, showPeriodLabels: true }), w, h, frameWidth: w, frameHeight: h,
        ...fixedZoomFrame(renderCases['burning-ship-period-160'], w, h, FxP) }
      const actual = await renderRebasedPeriod(device, task, stopped)
      const direct = renderOrbitPeriod(task, { shouldStop: stopped }, compileIterationFunction(task.iterationFunction), 1e20)
      for (const [name, { orbitPeriods } = {}] of [['GPU', actual], ['CPU', direct]])
        assert(orbitPeriods?.every((value) => value === 160), `converging period: ${name} SS ${supersampling}`)
      assert(actual.repaired === 0, `converging period: ${actual.repaired} samples on CPU`)
      row['ss' + supersampling] = actual.repaired
    }
    return row
  })
  // 差が丸めに埋もれた候補は、組の精度の軌道を続けて GPU だけで決める。CPU が求めた番号は失わない。
  await check('settling period', async () => {
    const [w, h] = [96, 80], half = 2 ** -14, center = [-0.8201032366071429, -0.10553850446428571]
    const corner = (sign) => center.map((value, i) => fromNumber(value + sign * half * (i ? h / w : 1), 96))
    const task = { ...frame(find('ship-15'), { maxIter: 2000, periodRotation: 0, showPeriodLabels: true }), w, h, frameWidth: w, frameHeight: h,
      iterationFunction: 'z^2.5 + c', requiredPrecision: 33, frameTopLeft: corner(-1), frameBottomRight: corner(1) }
    const actual = await renderRebasedPeriod(device, task, stopped)
    const expected = renderOrbitPeriod(task, { shouldStop: stopped }, compileIterationFunction(task.iterationFunction), 1e20)
    const known = expected.orbitPeriods.filter((value) => value > 0).length
    const lost = expected.orbitPeriods.filter((value, i) => value > 0 && value !== actual.orbitPeriods[i]).length
    const added = expected.orbitPeriods.filter((value, i) => !value && actual.orbitPeriods[i]).length
    assert(actual.repaired === 0 && known > 1000 && lost <= 0.01 * known, `settling period: ${actual.repaired} samples on CPU, ${lost}/${known} lost, ${added} added`)
    return { name: 'settling period', known, lost, added }
  })
  // 境界のすぐ近くでは、組の精度で確かめ直す軌道が脱出することがある。離れたまま動かない点を、短い周期とみなさない。
  await check('escaping retest', async () => {
    const [w, h] = [377, 440], row = { name: 'escaping retest' }
    const spec = renderCases['uneven-power-period'], whole = fixedZoomFrame(spec, w, h, FxP)
    // 倍精度で 30 万回進めて確かめた周期。参照の位置で結果が変わるので、画面の一部だけにはしない。
    for (const [shift, pixels] of [[1n, [[286, 52, 390], [242, 390, 660]]], [2n, [[286, 52, 390]]]]) {
      const move = ([re, im]) => [new FxP(re.bigInt + (shift << BigInt(whole.precision - 27)), re.scale), im]
      const actual = await renderRebasedPeriod(device, { ...frame(find('ship-15'), { maxIter: 5000, periodRotation: 0, showPeriodLabels: true }), ...whole,
        frameTopLeft: move(whole.frameTopLeft), frameBottomRight: move(whole.frameBottomRight), iterationFunction: spec.expression,
        w, h, frameWidth: w, frameHeight: h }, stopped)
      for (const [x, y, period] of pixels) {
        const found = actual.orbitPeriods[y * w + x]
        assert(found === period, `escaping retest: (${x}, ${y}) shifted by ${shift} has period ${found}, expected ${period}`)
        row[`${x},${y},${shift}`] = found
      }
    }
    return row
  })
  // 収束式の周期も GPU だけで決める。根へゆっくり近づく軌道は、差が縮む途中でも周期 1 とみなさない。
  await check('convergence period', async () => {
    const [w, h] = [95, 110], row = { name: 'convergence period' }
    const newton = 'converge(z, (2/3)*z + (c - (2/3)*(c-1)*z)/(3*z^2+(c-1)), z^3+(c-1)*z-c, 1e-5)'
    const damped = 'converge(z+c, z-0.02*(z^3-1)/(3*z^2), z^3-1, 1e-5)'
    for (const [name, formula, center, zoom] of [
      ['copy', newton, [0.36, 0], 190], ['shallow copy', newton, [0.36, 0], 40], ['damped', damped, [0.3, 0.2], 50],
    ]) for (const supersampling of [0, 2]) {
      const corner = (sign) => center.map((value, i) => fromNumber(value + (sign * 2 * (i ? h / w : 1)) / zoom, 88))
      const task = { ...frame(find('ship-15'), { maxIter: 1000, supersampling, periodRotation: 0, showPeriodLabels: true }), w, h, frameWidth: w, frameHeight: h,
        iterationFunction: formula, requiredPrecision: Math.floor(Math.log2(754 * zoom)) + 5, frameTopLeft: corner(-1), frameBottomRight: corner(1) }
      const actual = await renderRebasedPeriod(device, task, stopped), label = `convergence period: ${name} SS ${supersampling}`
      const direct = renderOrbitPeriod(task, { shouldStop: stopped }, compileIterationFunction(formula), 1e20)
      const known = direct.orbitPeriods.filter((value) => value > 0).length
      const changed = direct.orbitPeriods.filter((value, i) => value !== actual?.orbitPeriods[i]).length
      assert(name === 'damped' ? known === 0 : known > (name === 'copy' ? 500 : 20), `${label}: ${known} periodic pixels on CPU`)
      assert(actual?.repaired === 0 && changed <= 0.01 * known, `${label}: ${actual?.repaired} samples on CPU, ${changed}/${known} changed`)
      row[`${name} ss${supersampling}`] = [known, changed]
    }
    return row
  })
  // 落ち着く前に拾った 41 や 37 の間隔を、周期 3 の倍数での一致だけで確定しない。
  await check('early candidate', async () => {
    const [w, h] = [94, 110]
    const task = { ...frame(find('tangent-15'), { maxIter: 5000, periodRotation: 0, showPeriodLabels: true }), w, h, frameWidth: w, frameHeight: h,
      ...fixedZoomFrame(renderCases['uneven-tangent-period'], w, h, FxP) }
    const row = { name: 'early candidate' }
    const direct = renderOrbitPeriod(task, { shouldStop: stopped }, compileIterationFunction(task.iterationFunction), 1e20)
    for (const [name, { orbitPeriods } = {}] of [['GPU', await renderRebasedPeriod(device, task, stopped)], ['CPU', direct]]) {
      row[name] = orbitPeriods?.filter((value) => value === 3).length
      assert(row[name] > 500 && !orbitPeriods.includes(41) && !orbitPeriods.includes(37), `early candidate: ${name} ${row[name]} pixels of period 3`)
    }
    return row
  })
  // 飛ばした反復で付けた印の点には、多項式の誤差がある。一点へ収束した軌道で、誤差に埋もれた距離から長い周期を選ばない。
  await check('resumed mark', async () => {
    const [w, h] = [192, 188], row = { name: 'resumed mark' }
    // 周期 3 の軌道は、印から飛ばす先までに見つけた間隔を引き継がないと、反復の上限までに決まらない。
    for (const [iterationFunction, center, bits, maxIter, period] of [
      ['z*z + 0.5/c', [1.7645786830357142, -1.0872628348214286], 15, 570, 1],
      ['z*z + 0.5/c', [1.7645786830357142, -1.0872628348214286], 25, 750, 1],
      ['z^2 + c', [-0.140743775, 0.654647313], 25, 750, 3],
    ]) {
      const half = 2 ** (1 - bits), corner = (sign) => center.map((value, i) => fromNumber(value + sign * half * (i ? h / w : 1), 96))
      const task = { ...frame(find('ship-15'), { maxIter, periodRotation: 0, showPeriodLabels: true }), w, h, frameWidth: w, frameHeight: h,
        iterationFunction, requiredPrecision: bits + 14, frameTopLeft: corner(-1), frameBottomRight: corner(1) }
      const { orbitPeriods, repaired } = await renderRebasedPeriod(device, task, stopped)
      const right = orbitPeriods.filter((value) => value === period).length
      row[`${iterationFunction} 2^${bits}`] = right
      assert(right === w * h && repaired === 0, `resumed mark: ${right}/${w * h} pixels of period ${period} for ${iterationFunction} at 2^${bits}, ${repaired} samples on CPU`)
    }
    return row
  })
  // はじめから組の精度で描く画角でも、反復番号は実際の反復とそろう。ずれると、上限の直前の脱出を見落とす。
  await check('late escape', async () => {
    const [w, h] = [192, 188], center = [-0.7422572544642858, -0.10484095982142858], maxIter = 300, half = 2 ** -14, row = { name: 'late escape' }
    const corner = (sign) => center.map((value, i) => fromNumber(value + sign * half * (i ? h / w : 1), 96))
    const task = { ...frame(find('ship-15'), { maxIter, periodRotation: 0, showPeriodLabels: true }), w, h, frameWidth: w, frameHeight: h,
      iterationFunction: 'z^2 + c', requiredPrecision: 29, frameTopLeft: corner(-1), frameBottomRight: corner(1) }
    const deep = new CustomDeepZoom({ ...task, periodRotation: null, recordOrbit: true, closeOrbit: true }, stopped, true)
    assert(staysUndecided(deep, deep.references[0]), 'late escape: the view is not drawn in paired precision from the start')
    const { rgba } = await renderRebasedPeriod(device, task, stopped)
    let late = 0, wrong = 0
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const re = center[0] + (2 * x / w - 1) * half, im = center[1] + (2 * y / h - 1) * half * h / w
      let a = 0, b = 0, n = 0
      while (n < maxIter && a * a + b * b <= task.escapeRadius ** 2) [a, b, n] = [a * a - b * b + re, 2 * a * b + im, n + 1]
      if (n < maxIter - 40 || a * a + b * b <= task.escapeRadius ** 2) continue
      late++
      if (rgba.subarray(4 * (y * w + x), 4 * (y * w + x) + 3).some((value) => value !== 255)) wrong++
    }
    Object.assign(row, { late, wrong })
    assert(late > 200 && wrong <= 0.02 * late, `late escape: ${wrong}/${late} pixels escaping just before the limit are missed`)
    return row
  })
  // 狭い帯を巡るカオス的な軌道を、4 周の縮みだけで周期 63 としない。
  await check('chaotic bands', async () => {
    const [w, h] = [127, 80]
    const task = { ...frame(find('ship-15'), { maxIter: 4000, periodRotation: 0, showPeriodLabels: true }), w, h, frameWidth: w, frameHeight: h,
      ...fixedZoomFrame(renderCases['burning-ship-chaotic-period'], w, h, FxP) }
    const row = { name: 'chaotic bands' }
    const gpu = await renderRebasedPeriod(device, task, stopped)
    const direct = renderOrbitPeriod(task, { shouldStop: stopped }, compileIterationFunction(task.iterationFunction), 1e20)
    for (const [name, { orbitPeriods } = {}] of [['GPU', gpu], ['CPU', direct]]) {
      row[name] = orbitPeriods?.filter((value) => value > 0).length
      assert(row[name] <= 0.002 * w * h, `chaotic bands: ${name} ${row[name]} periodic pixels`)
    }
    assert(gpu.repaired === 0, `chaotic bands: ${gpu.repaired} samples on CPU`)
    return row
  })
  // アニメーションのフレームは、中心が同じ画角の間で参照軌道と区間の表を共有する。どの画角も単独の計算と同じ精度になる。
  for (const name of ['mandel-50', 'cubic-15', 'ship-50', 'tricorn-6', 'cosine-15', 'quartic-50', 'rational-15', 'lambda-15'])
    for (const whole of [false, true]) await check((whole ? 'shared path ' : 'shared ') + name, async () => {
      const deepest = frame(find(name)), id = crypto.randomUUID(), row = { name: (whole ? 'shared path ' : 'shared ') + name }
      const corners = (scale) => {
        const [a, b] = [deepest.frameTopLeft, deepest.frameBottomRight]
        const move = (sign) => a.map((v, i) => new FxP((v.bigInt + b[i].bigInt) / 2n + sign * (b[i].bigInt - v.bigInt) * scale / 2n, v.scale))
        return { frameTopLeft: move(-1n), frameBottomRight: move(1n), requiredPrecision: deepest.requiredPrecision - Number(scale).toString(2).length + 1 }
      }
      const group = { id, deepest: corners(1n), widest: corners(256n), precision: deepest.precision, maxIter: deepest.maxIter }
      // 経路全体で一本の参照を使う場合は、群より深い画角の、上限も大きい軌道から始まる。
      if (whole) {
        const { frameTopLeft: a, frameBottomRight: b } = deepest, bits = 20n
        const move = (sign) => a.map((v, i) => new FxP(((v.bigInt + b[i].bigInt) << (bits + 3n)) + sign * ((b[i].bigInt - v.bigInt) << 3n), v.scale + Number(bits) + 4))
        group.precision += Number(bits) + 4
        group.path = { id: crypto.randomUUID(), deepest: { frameTopLeft: move(-1n), frameBottomRight: move(1n), requiredPrecision: deepest.requiredPrecision + Number(bits) }, maxIter: 2 * deepest.maxIter }
      }
      const cpu = new MandelbrotCustom({ shouldStop: stopped })
      // 群の途中の画角では、反復の上限も群の最大より小さいことがある。
      const views = [[256n, deepest.maxIter >> 1, group], [16n, deepest.maxIter - 7, group], [1n, deepest.maxIter, group]]
      if (whole) {
        // 上限の小さい群は、経路の参照を途中まで使う。
        const { references: [{ orbit }] } = new CustomDeepZoom({ ...deepest, ...group.path.deepest, precision: group.precision }, stopped, true, undefined, true)
        const maxIter = Math.min(deepest.maxIter, orbit.length - 5)
        views.push([4n, maxIter, { ...group, id: crypto.randomUUID(), maxIter }])
        // 倍率の近いフレームがない画角は表を共有せず、別の Worker から受け取った参照だけを使う。
        const { path, precision } = group, view = { ...path.deepest, maxIter: path.maxIter, precision }
        const obtain = async (compute) => {
          const packed = packReference(await compute(view))
          return packed ? unpackReference(structuredClone(packed)) : undefined
        }
        views.push([2n, deepest.maxIter, { id: crypto.randomUUID(), single: true, precision, maxIter: deepest.maxIter, path: { id: crypto.randomUUID(), obtain } }])
      }
      for (const [scale, maxIter, group] of views) {
        const task = { ...deepest, ...corners(scale), maxIter }
        const actual = await renderCustomDeepGpu(device, { ...task, group }, stopped)
        assert(actual?.values?.length === w * h, `shared ${name} x${scale}: missing GPU frame`)
        const direct = (shift) => {
          const moved = shifted(task, shift), deep = new CustomDeepZoom(moved, stopped)
          return cpu.renderDeepSamples(moved, (x, y) => deep.direct(x, y))
        }
        const { changed, allowed } = compare(`shared ${name} x${scale}`, direct(0), direct(5), actual, colorDiffers)
        row['x' + scale] = [changed, allowed]
      }
      return row
    })
  const closeReturn = ['-481959839295896780705258950645700134198396775876692458594105448217712999882864658775922936701870864756141477260380553394328091422991958204194127832672810783577910377647243847833687998480065867229097455533109355612346168767117922815160345830843405954311469021720622526119300299', '-7803962874001547114405750598357701271572664056754532975380064922808925133696906524055902947043731739780546492592665364986489867778526318068305285861012194257527303830373973229196966690103514995522793354459954405841904653990478639745407238481950678356024550931026612512672431'].map(BigInt)
  // 軌道が始点のすぐ近くへ戻る 15015 反復目で参照の先頭へ乗り換えないと、二乗の項が消えて全画素が内側になる。
  await check('close return', async () => {
    const scale = 915, center = closeReturn, half = 6638940487916794083n, maxIter = 21281
    const corner = (sign) => [new FxP(center[0] + sign * half, scale), new FxP(center[1] + sign * half * BigInt(h) / BigInt(w), scale)]
    const task = { ...frame(find('mandel-50')), maxIter, precision: scale, requiredPrecision: 867, frameTopLeft: corner(-1n), frameBottomRight: corner(1n) }
    const { values } = await renderCustomDeepGpu(device, task, stopped)
    const deep = new CustomDeepZoom({ ...task, directOnly: true }, stopped)
    const samples = [[0, 0], [7, 3], [24, 6], [31, 19], [3, 15]].map(([x, y]) => [values[y * w + x], deep.direct(x, y)[0]])
    assert(samples.every(([actual, expected]) => expected > 3 && Math.abs(actual - expected) <= 1), 'close return: ' + JSON.stringify(samples))
    return { name: 'close return', inside: values.filter((value) => value === 2).length, samples }
  })
  // 参照が小さい相似形の核に重なるか、半画素ずれた画角。始点へ戻った差分を参照の先頭へ乗り換えないか、始点に記録がないと、
  // 差分のべきが f32 の範囲を下回って消え、相似形の外側の画素が内側になる。
  for (const [formula, digits, seed] of [['z^2 + c', 100, 1], ['z^3 + c', 70, 4], ['z^4 + c', 60, 1], ['z^6 + c', 140, 1],
    ['conj(z)^2 + c', 140, 4], ['(|Re(z)| + i*|Im(z)|)^3 + c', 140, 3], ['(|Re(z)| + i*|Im(z)|)^4 + c', 70, 1]]) {
    const name = `nucleus ${formula} e${digits}`
    await check(name, async () => {
      const { c, bits, depth, period } = findNuclei({ formula, depth: digits * Math.log2(10), seed }).next().value
      const scale = Math.ceil(depth) + 128, center = [c[0], -c[1]].map((v) => v >> BigInt(bits - scale)), row = { name }
      // 大きい画面は、区画ごとに進めた点から始める描画を調べる。
      for (const [label, w, h, halves] of [['on', 32, 20, 0n], ['beside', 32, 20, 1n], ['tiled', 960, 600, 0n]]) {
        const pixel = (4n << 128n) / BigInt(w), corner = (sign) => [w, h].map((size, i) => new FxP(center[i] + (halves * pixel + sign * pixel * BigInt(size)) / 2n, scale))
        const task = { ...frame(find('mandel-50')), w, h, frameWidth: w, frameHeight: h, iterationFunction: formula, smooth: false, maxIter: Math.min(8000, 30 * period), precision: scale,
          requiredPrecision: Math.ceil(depth) + 10, frameTopLeft: corner(-1n), frameBottomRight: corner(1n) }
        const words = label === 'tiled' && await renderTiled(device, task), { values } = words ? {} : await renderCustomDeepGpu(device, task, stopped)
        const deep = new CustomDeepZoom({ ...task, directOnly: true }, stopped), stride = w / 32
        const samples = Array.from({ length: 64 }, (_, n) => [((n * 13 + 5) % 32) * stride, ((n * 7 + 3 + (n >> 5)) % 20) * stride]).map(([x, y]) => [words ? words[y * w + x] & (2 ** 22 - 1) : values[y * w + x], deep.direct(x, y)[0]])
        // 境界の画素は、ごく小さな丸めでも反復数が変わる。
        const outside = samples.filter(([, expected]) => expected > 3).length, wrong = samples.filter(([actual, expected]) => Math.abs(actual - expected) > 1).length
        assert(outside >= 24 && wrong <= 6, name + ': ' + JSON.stringify({ label, outside, wrong, samples: samples.slice(0, 8) }))
        row[label] = wrong
      }
      return row
    })
  }
  // 周期軌道を長く回る核のまわりを、回る部分をまとめた短い軌道で描く。一反復ずつの参照と比べ、画面を 1/2000 画素ずらした変化を超えないことを確かめる。
  // back は、相似形が画面に広がる倍率から何段（2 の指数）手前か。move は、画面の幅に対する核のずれ。
  for (const [formula, digits, seed, back, move, options] of [['z^2+c', 2100, 1, 1, 0], ['z^2+c', 2100, 1, 9, 0.3, { smooth: true }], ['z^2+c', 2400, 1, 1200, 0.1], ['z^3+c', 2300, 2, 2, 0.4, { smooth: true }],
    // アニメーションの終点手前。長い一次近似の区間を何周も使ってから参照を離れる。
    ['z^2+c', 2100, 3, 96, 0],
    ['(z^2+c)^2+c', 2100, 2, 1, -0.2, { supersampling: 2 }], ['z^4+0.3*z^2+c', 2200, 3, 3, 0], ['c*z^2+1', 2100, 4, 1, 0.1],
    // 相似形の縁に寄って、核が画面の外にある画角。位置の桁が減るので、1/400 画素のずれと比べる。
    ['z^2+c', 2100, 1, -5, 6], ['z^3+c', 2300, 2, -7, -40],
    // 核が画面の幅の 512 倍より遠い画角。move は、相似形を z^d + c の面に直したときの位置。画面のそばの別の核か、脱出する軌道を参照にする。
    ['z^2+c', 2100, 1, -24, [-1.5436890126920764, 0]], ['z^2+c', 2100, 1, -16, [0, 1]], ['z^2+c', 2100, 1, -11, [-1.9407998, 0]],
    ['z^3+c', 2300, 2, -14, [0.34062501931660666, 1.2712298784187086]],
    // 多項式でない式と、共役・絶対値のある式。
    ['c*(z+1/z)', 2100, 1, 2, 0.1, { z0Real: 1 }], ['c*(z+1/z)', 2100, 1, -16, [0, 1], { z0Real: 1 }],
    ['conj(z)^2+c', 2200, 1, 2, 0.1], ['(|Re(z)| - i*|Im(z)|)^2 + c', 2100, 1, 2, 0]]) {
    const name = `coil ${formula} e${digits} back ${back}`
    await check(name, async () => {
      const start = [options?.z0Real ?? 0, 0]
      const { c, bits, depth, period } = findNuclei({ formula, z0: start, depth: digits * Math.log2(10), seed, approach: 8 }).next().value, [w, h] = [300, 200]
      const scale = Math.ceil(depth) + 192, pixel = (4n << BigInt(scale - Math.floor(depth) + back)) / BigInt(w)
      let away = [pixel * BigInt(Math.round(w * (move?.length ? 0 : move))), 0n]
      if (move?.length) {
        const { number, unit } = returnMap(makeTool(formula, start), coilOf({ formula, start, c, bits }), 256, unroll)
        away = number.write(number.over(number.read(move.map((v) => BigInt(Math.round(v * 2 ** 50))), 50), unit), scale)
      }
      const center = [c[0], -c[1]].map((v, i) => shiftBits(v, scale - bits) + (i ? -away[i] : away[i]))
      const corner = (sign, shift = 0n) => [w, h].map((size, i) => new FxP(center[i] + sign * pixel * BigInt(size) / 2n + (i ? 0n : shift), scale))
      const task = { ...frame(find('mandel-50')), smooth: false, w, h, frameWidth: w, frameHeight: h, iterationFunction: formula, maxIter: 50 * period, precision: scale,
        requiredPrecision: Math.ceil(depth - back) + 13, frameTopLeft: corner(-1n), frameBottomRight: corner(1n), ...options }
      // 一反復ずつの計算へ戻ったら、この方法で描けていない。
      const { sample, direct } = CustomDeepZoom.prototype, guard = (run) => function (...values) {
        if (this.task.traceLater) return run.apply(this, values)
        throw new Error(name + ': fell back to the ordinary orbit')
      }
      Object.assign(CustomDeepZoom.prototype, { sample: guard(sample), direct: guard(direct) })
      let actual, vast
      try {
        const used = coilFor(new CustomDeepZoom({ ...task, coiled: true, traceLater: {} }, stopped, true, undefined, true))
        actual = await renderCustomDeepGpu(device, task, stopped)
        vast = await renderCustomDeepGpu(device, { ...task, maxIter: 1e100 }, stopped)
        const coil = coilFor(new CustomDeepZoom({ ...task, coiled: true, traceLater: {} }, stopped, true, undefined, true))
        assert(coil?.period === period && coil.points.length < 400 && (used || coil.bits >= task.requiredPrecision), name + ': the short orbit was not used')
      } finally {
        Object.assign(CustomDeepZoom.prototype, { sample, direct })
      }
      const fine = back < 0 ? 400n : 2000n, half = pixel / fine
      const expected = await renderCustomDeepGpu(device, { ...task, coiled: false }, stopped)
      const moved = await renderCustomDeepGpu(device, { ...task, coiled: false, frameTopLeft: corner(-1n, half), frameBottomRight: corner(1n, half) }, stopped)
      assert(actual?.values?.length === w * h, name + ': missing GPU frame')
      if (expected.customCpuFallback) {
        // 一反復ずつの参照では描けない画角は、全桁で直接求めた数画素と比べる。境界では、隣の画素の値になってもよい。
        const exact = new CustomDeepZoom({ ...task, directOnly: true }, stopped)
        const samples = [[41, 33], [150, 20], [263, 71], [87, 142], [219, 171]].map(([x, y]) => {
          const around = [-1, 0, 1].flatMap((dy) => [-1, 0, 1].map((dx) => actual.values[(y + dy) * w + x + dx])).map((v) => (v === 2 ? Infinity : v))
          return [exact.direct(x, y)[0], Math.min(...around), Math.max(...around)]
        })
        const outside = samples.filter(([value]) => value !== 2).length
        assert(outside >= 3 && samples.every(([value, low, high]) => (value === 2 ? high === Infinity : value >= low - 1 && value <= high + 1)), name + ': ' + JSON.stringify(samples))
        return { name, samples }
      }
      const count = (other) => expected.values.filter((value, i) => Math.abs(value - other.values[i]) > 1 || (value === 2) !== (other.values[i] === 2)).length
      const [changed, allowed] = [count(actual), count(moved)], kinds = new Set(expected.values).size
      assert(kinds > 8 && changed <= allowed + w * h * 0.01, `${name}: ${changed} changed pixels, 1/${fine} pixel shift changes ${allowed}, ${kinds} kinds`)
      // 上限を 10^100 回にすると、脱出した画素の順序は変わらず、内側の画素だけが新しく脱出し得る。
      assert(vast.values.every((value, i) => actual.values[i] === 2 || value !== 2), name + ': a vast limit lost escaped pixels')
      return { name, changed, allowed, kinds }
    })
  }
  // 小さい相似形を囲む模様の中心。軌道が何度も始点へ戻るので、画面全体の多項式で戻りを越えて進めると、中心の近くだけ桁が失われて模様がつぶれる。
  // back は、相似形が画面に広がる倍率から何段（2 の指数）手前か。模様は画面の中心から離して置く。
  for (const [formula, digits, seed, back] of [['z^2 + c', 26, 2, 7], ['z^3 + c', 24, 1, 12], ['conj(z)^2 + c', 24, 1, 7], ['cos(z) + c', 24, 1, 7], ['sinh(z*z) + c', 24, 1, 7],
    // 次数の高い式は、始点から離れた所でも値がほとんど動かない。参照の先頭へ戻す距離が二次式と同じだと、c の桁に埋もれる。
    ['z^4 + c', 24, 1, 7], ['z^4 + c', 24, 1, 18], ['z^6 + c', 24, 1, 12]]) {
    const name = `embedded returns ${formula} e${digits} back ${back}`
    await check(name, async () => {
      const { c, bits, depth, period } = findNuclei({ formula, depth: digits * Math.log2(10), seed }).next().value
      const [w, h] = [800, 560], scale = Math.ceil(depth) + 128, at = [w / 2 + 90, h / 2 - 31]
      const pixel = (4n << BigInt(scale - Math.floor(depth) + back)) / BigInt(w)
      const center = [c[0], -c[1]].map((v, i) => (v >> BigInt(bits - scale)) - pixel * BigInt(at[i] - [w, h][i] / 2))
      const corner = (sign) => [w, h].map((size, i) => new FxP(center[i] + sign * pixel * BigInt(size) / 2n, scale))
      const task = { ...frame(find('mandel-50')), w, h, frameWidth: w, frameHeight: h, iterationFunction: formula, smooth: false, maxIter: Math.min(6000, 30 * period),
        precision: scale, requiredPrecision: Math.ceil(depth - back) + 14, frameTopLeft: corner(-1n), frameBottomRight: corner(1n) }
      const { values } = await renderCustomDeepGpu(device, task, stopped)
      const exact = [0, 5].map((shift) => new CustomDeepZoom(shifted(task, shift), stopped))
      let stable = 0, wrong = 0
      // つぶれが数画素だけの画角もあるので、模様の中心の画素も含める。
      for (let y = at[1] - 20; y <= at[1] + 20; y += 4) for (let x = at[0] - 20; x <= at[0] + 20; x += 4) {
        const [expected, moved] = exact.map((deep) => deep.direct(x, y)[0])
        // わずかにずらしても値が変わらない画素だけを比べる。
        if (expected !== moved) continue
        stable++
        if (Math.abs(values[y * w + x] - expected) > 1) wrong++
      }
      assert(stable >= 70 && wrong <= 3, name + ': ' + JSON.stringify({ period, stable, wrong }))
      return { name, stable, wrong }
    })
  }
  // 中央の参照が周期点にちょうど重なり、ずれが 0 になる画角。合流点で差分を失うと、-2 の針が左右逆に描かれる。
  for (const [formula, re, im] of [['z^2 + c', -2, 0], ['z^2 + c', 0, 1]])
    for (const digits of [290, 500]) {
      const name = `exact cycle ${formula} ${re},${im} e${digits}`
      await check(name, async () => {
        const scale = Math.ceil(digits * Math.log2(10)) + 64, half = (2n << BigInt(scale)) / 10n ** BigInt(digits)
        const corner = (sign) => [new FxP((BigInt(re) << BigInt(scale)) + sign * half, scale), new FxP((BigInt(-im) << BigInt(scale)) + sign * half * BigInt(h) / BigInt(w), scale)]
        const task = { ...frame(find('mandel-50')), iterationFunction: formula, maxIter: 10000, precision: scale, requiredPrecision: scale - 48, frameTopLeft: corner(-1n), frameBottomRight: corner(1n) }
        const { references: [{ orbit }] } = new CustomDeepZoom(task, stopped, true, undefined, true)
        assert(orbit.junction && !orbit.offset.m.some(Boolean), name + ': the reference is not closed on the exact cycle')
        const actual = await renderCustomDeepGpu(device, task, stopped), cpu = new MandelbrotCustom({ shouldStop: stopped })
        const direct = (shift) => {
          const moved = shifted(task, shift), deep = new CustomDeepZoom(moved, stopped)
          return cpu.renderDeepSamples(moved, (x, y) => deep.direct(x, y))
        }
        return compare(name, direct(0), direct(5), actual, colorDiffers)
      })
    }
  // 経路の最も深い画角で閉じた参照（周期 5005）を、2^200 倍以上広い群で使う。
  await check('closed path', async () => {
    const scale = 915, center = closeReturn, half = 6638940487916794083n, row = { name: 'closed path' }
    const view = (bits) => {
      const corner = (sign) => [half, half * BigInt(h) / BigInt(w)].map((v, i) => new FxP(center[i] + sign * (v << BigInt(bits)), scale))
      return { frameTopLeft: corner(-1n), frameBottomRight: corner(1n), requiredPrecision: 867 - bits }
    }
    const base = { ...frame(find('mandel-50')), precision: scale }
    // 1200 ビットの参照は、点を短い形で持つ。4900 回の群は、一周期の途中までを使う。
    for (const [bits, maxIter, precision] of [[200, 9000, scale], [420, 5400, scale], [200, 9000, 1200], [420, 5400, 1200], [420, 4900, 1200]]) {
      const group = { id: crypto.randomUUID(), deepest: view(bits), widest: view(bits + 8), precision, maxIter,
        path: { id: 'closed ' + precision, deepest: view(0), maxIter: 100000 } }
      const task = { ...base, ...view(bits + 3), maxIter }
      const { values } = await renderCustomDeepGpu(device, { ...task, group }, stopped)
      const deep = new CustomDeepZoom({ ...task, directOnly: true }, stopped)
      const samples = [[0, 0], [7, 3], [24, 6], [31, 19], [3, 15], [17, 11]].map(([x, y]) => [values[y * w + x], deep.direct(x, y)[0]])
      assert(samples.every(([actual, expected]) => Math.abs(actual - expected) <= 2) && new Set(values).size > 8, 'closed path: ' + JSON.stringify(samples))
      const alone = await renderCustomDeepGpu(device, task, stopped)
      const changed = values.filter((value, i) => value !== alone.values[i]).length
      assert(changed <= w * h / 100, `closed path x2^${bits} ${maxIter} ${precision}: ${changed} pixels differ from a frame without sharing`)
      row[`x2^${bits} ${maxIter} ${precision}`] = { samples, changed }
    }
    return row
  })
  // 大きい画像では、8×8 画素の区画ごとに進めた点から始める。画素ごとの計算と比べ、並行して繰り返しても同じ結果になることを確かめる。
  for (const name of ['mandel-15', 'mandel-50', 'cubic-15', 'ship-15', 'sinh2-15', 'quartic-50'])
    await check('shared tiles ' + name, async () => {
      const [w, h] = [1024, 640], found = find(name), row = { name: 'shared tiles ' + name }
      // 閉じた参照は区画を使わないので、中心を小さい相似形の外へずらす。
      const near = frame(found, { w, h, frameWidth: w, frameHeight: h, maxIter: 4000 })
      const move = ([x, y]) => [x, y].map((v, k) => new FxP(v.bigInt + 3n * (near.frameBottomRight[k].bigInt - near.frameTopLeft[k].bigInt), v.scale))
      const task = { ...near, frameTopLeft: move(near.frameTopLeft), frameBottomRight: move(near.frameBottomRight) }
      let tiled = 0
      const { createBindGroup } = device
      // 区画の点を置くバッファは 9 番に結び付ける。
      device.createBindGroup = (options) => {
        if ([...options.entries].some(({ binding }) => binding === 9)) tiled++
        return createBindGroup.call(device, options)
      }
      const render = () => renderTiled(device, task)
      try {
        const first = await render(), { values } = await renderCustomDeepGpu(device, task, stopped)
        assert(tiled, name + ': the frame did not start from tiles')
        // 境界の画素は、どちらの計算でも単精度の丸めで変わる。固定小数点の計算から外れる画素が増えないことを確かめる。
        const deep = new CustomDeepZoom({ ...task, directOnly: true }, stopped), mask = 2 ** 22 - 1
        const samples = Array.from({ length: 500 }, (_, k) => (k * 7919 * 83) % (w * h)).map((i) => [i, deep.direct(i % w, Math.floor(i / w))])
        const wrong = (at) => samples.filter(([i, exact]) => at(i) && Math.abs(at(i) - smoothCount(exact)) > 1).length
        row.wrong = wrong((i) => first[i] & mask)
        row.alone = wrong((i) => values[i])
        assert(new Set(values).size > 8 && row.wrong <= row.alone + 0.02 * samples.length, `${name}: ${row.wrong} of ${samples.length} pixels are wrong, ${row.alone} when computed one by one`)
        await Promise.all(Array.from({ length: 2 }, async () => {
          for (let k = 0; k < 40; k++) {
            const again = await render(), broken = again.filter((word, i) => word !== first[i]).length
            assert(!broken, `${name}: ${broken} pixels changed when the frame was repeated`)
          }
        }))
      } finally {
        device.createBindGroup = createBindGroup
      }
      return row
    })
  // 参照を替えても進まない画角で、再投入を続けない。
  await check('retries', async () => {
    const task = frame(find('cubic-6'), { z0: [4, 0], z0Real: 4 })
    const [, submissions] = await counted(device, () => renderCustomDeepGpu(device, task, stopped))
    assert(submissions <= 6, 'Unbounded GPU reference retries: ' + submissions)
    assert(await renderCustomDeepGpu(device, task, () => true) === null, 'Stopped deep frame returned an image')
    return { name: 'retries', submissions }
  })
  await device.queue.onSubmittedWorkDone()
  assert(!errors.length, errors.join('\n'))
  // 名前の誤りで何も検査しなかった場合を、合格にしない。
  assert(rows.length, 'No test matches case: ' + only)
  result.textContent = 'PASS: rebased deep zoom kernel (' + adapter.info.architecture + ')\n' + rows.map((row) => JSON.stringify(row)).join('\n')
} finally {
  device.destroy()
}

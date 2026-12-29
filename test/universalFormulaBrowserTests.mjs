import { renderCustomDeepGpu } from '../customDeepWebGPU.mjs'
import { CustomDeepZoom } from '../customDeepZoom.mjs'
import { renderDeepOrbits } from '../customOrbitGpu.mjs'
import { deltaProgram } from '../customPerturbation.mjs'
import { FxP, fromNumber } from '../fxp.mjs'
import { MandelbrotCustom } from '../mandelbrotCustom.mjs'
import { pairedFloatFunctions, pairedStep, splitPair, widePairedStep, widePairFunctions } from '../pairedFloatWgsl.mjs'
import { MandelbrotCustomWebGPU } from '../mandelbrotCustomWebGPU.mjs'
import { calculatePixelOrbitTrap } from '../orbitTrap.mjs'
import { OrbitTrapWebGPU } from '../orbitTrapBitmapWebGPU.mjs'
import { compileIterationFunction } from '../customFunctionParser.mjs'
import { renderRebasedPeriod } from '../rebasedOrbitGpu.mjs'
import { fixedFormula } from '../customFixedFormula.mjs'
import { WorkerContext } from '../workerContext.mjs'

// 集合の境界にある画角。名前、式、初期値、倍率の指数（2 進）、中心の整数（小数部は指数 + 40 bit）、最大反復の順。
const views = [
  ["factorial", "0.5*(z+0.5)! + c", [0, 0], 45, '-70349129975343182582232796', '13388185126407625770457965', 1110],
  ["argument", "z*z + 0.1*arg(Re(z+c) - i*Im(z+c)) + c", [0, 0], 45, '-29944227956955066658418103', '18725793326944477385251693', 1110],
  ["modulo", "z*z + 3*mod(c*c, 1+i) - (2.1 + 1.5*i)", [0, 0], 45, '-4779854761757839449316206', '23607861033666071588428653', 1110],
  ["zAt", "z*z + c - 0.15*zAt(20)", [0, 0], 25, '-25615853927632956855', '-13055671436956401664', 750],
  ["zDelay", "z*z + c + 0.2*zDelay(5)", [0, 0], 25, '-19031189165307705052', '-12607095824518142830', 750],
  ["half angle", "exp((z^2 + z) / atanSqrt(c^3))", [1, -1], 45, '-47903042090888397066637898', '-29476281861986609985112357', 1110],
  ["newton minibrot", "converge(z, (2/3)*z + (c - (2/3)*(c-1)*z)/(3*z^2+(c-1)), z^3+(c-1)*z-c, 1e-5)", [0, 0], 45, '45629277496188025875314395', '-24974448982711366967249189', 1110],
  ["newton cube", "converge(z+c, (2/3)*z + 1/(3*z^2), z^3-1, 1e-5)", [0, 0], 45, '-50736020897841520618204599', '1999665640950983038224676', 1110],
  ["newton weave", "converge(sin(2.6*Re(z+c)) + i*sin(2.6*Im(z+c)), (3/4)*z + 1/(4*z^3), z^4-1, 1e-5)", [0, 0], 45, '-21089738863857016282321482', '24123153717948416396361727', 1110],
  ["rotating", "rotate(c,-n)*(z+1/z)", [1, 0], 25, '31099534344893347547', '13079943627358825910', 750],
  ["power", "z^2.5 + c", [0, 0], 45, '-31727473960862986962431415', '-4082882837725386269711214', 1110],
  ["square root", "sqrt(z^3) + c", [0, 0], 45, '-46943555872261677585755575', '14584408715520863191508114', 1110],
  ["logarithm", "ln(z^2+1) + c*z^2", [1, 0], 45, '-21047402098984550021913454', '-42747622926134498557053221', 1110],
  ["parameter power", "z^c + c", [0, 0], 45, '63453823934705480840436589', '36314948411837508314951094', 1110],
]
// 一反復の演算が多く、参照の各点の高次の級数で進める式。
const factorialSlope = "slope(s) = ((s+0.002)!-(s-0.002)!)/0.004;\nconverge(z+c,res,(z)!-2,z-res/slope(z),2e-5)"
const heavy = [
  ["factorial slope", factorialSlope, [0, 0], 15, '-27564756508344320', '69434159294054400', 100],
  ["deep factorial slope", factorialSlope, [0, 0], 30, '-866830164555299028992', '-576021641224033140736', 100],
  // 参照が先に収束し、画面の中央だけが後から収束する画角。最後の数は、画素を選ぶ中央の幅の割合。
  ["late factorial slope", factorialSlope, [0, 0], 20, '-846511803201486848', '-562520264276967424', 100, 1 / 16],
]
// 先頭の反復をまとめて飛ばす履歴式。飛ばした先で読む過去の点は、直前の点、固定の番号、反復番号で決まる番号の 3 通り。
const histories = [
  ["deep zDelay", "z*z + c + 0.2*zDelay(5)", [0, 0], 45, '-19955649293093730434903479', '-13219497228013919709467210', 1110],
  ["deep zAt", "z*z + c + 0.1*zAt(n-3) + 0.05*zAt(4)", [0, 0], 45, '-18621440793787497371926528', '18594026777126569620312649', 1110],
  ["deep history index", "z*z + c + 0.05*zAt(n/3)*zDelay(2)", [0, 0], 45, '2577132905378981803907949', '-24822332551220317301019210', 1110],
]
// どの c でも、数反復で反発的な周期にちょうど乗る式と、その周期。
const cycles = [
  [["exact cycle of two", "c/z^(c/z)", [0, 0], 25, '44683798195926316763', '34496685996847473810', 750], 2],
  [["exact fixed point", "z*z + z/c", [-1, 0], 45, '33970097076149173749659355', '18585277689440309881377353', 1110], 1],
]
// 浅い画角でも、軌道が閉じる番号 [始まり, 終わり] から先の丸め誤差を残さない式。
const closed = [
  [["closed power", "c/z^(c/z)", [0, 0], 12, '5854679515581644', '4953959590107545', 1000], [1, 3]],
  [["closed quotient", "z*z / c*c", [1, 0], 17, '187349744498612608', '158526706351133696', 1000], [0, 1]],
  [["closed fixed point", "z*z + z/c", [-1, 0], 5, '45739683715482', '38702809297715', 1000], [1, 2]],
]
// 画面の一部だけが負の実軸をまたいで別の枝へ移り、その後も長く留まる画角。
const branch = ["power branch", "z^2.5 + c", [0, 0], 66, '15431642646061621944817368995756', '-55260884039027744342444430944990', 1000]
// 倍率 1e5 倍ほどで、参照を離れた後の反復の丸めが画素間の差に届く画角。
const shallowPowers = [
  ["shallow power 2.5", "z^2.5 + c", [0, 0], 17, '9950959691043941', '113223597716160950', 1000],
  ["shallow power 3.5", "z^3.5 + c", [0, 0], 17, '-52963277128137809', '70575216545017913', 1000],
]
// 円の外へ一度出るかどうかだけで内外が分かれる画角。脱出円を無視すれば、外側の画素も内側に留まる。
// logarithm branch だけは、対数の枝をまたぐ画素で分かれる。
const rims = [
  ["argument rim", "arg(z) + c", [0, 0], 25, '-33498295217672554018', '8228728512700496318', 200],
  ["parameter power rim", "z^c + c", [0, 0], 25, '-20522014023401763512', '12972909522018420664', 200],
  ["logarithm rim", "ln(z*z+1) + c", [0, 0], 25, '15203766363262198974', '17508267733027759980', 200],
  ["logarithm branch", "ln(z*z+1) + c", [0, 0], 25, '-13458196108818798794', '32571966392293683396', 200],
  ["indexed rim", "arg(z) + c + 0.01*sin(n)", [0, 0], 25, '-33170027840304556415', '8425688939121297212', 200],
  ["deep argument rim", "arg(z) + c", [0, 0], 250, '-1942228405929720437119817437146651203056603832780027589068121319192795268489315859760649', '2473157734299644907158642131159878788839466095362895497795768348578228478809727026681323', 200],
]
const stopped = () => false
const result = document.getElementById('result')
const assert = (condition, message) => { if (!condition) throw new Error(message) }

// bits を省くと、元の画角の代わりに原点中心の 1 倍を使う。
function frame(view, options = {}, shallow = false) {
  const [, iterationFunction, z0, depth, re, im, maxIter] = view
  // 深い画角は照合用の固定小数点計算が重いため、画素数を抑える。
  const [w, h] = shallow ? [48, 27] : [20, 12], bits = shallow ? 100 : depth + 40, precision = Math.max(100, bits + 40)
  const place = (value) => BigInt(value) << BigInt(precision - bits)
  const [x, y] = shallow ? [0n, 0n] : [place(re), place(im)]
  const half = (2n << BigInt(precision)) >> BigInt(shallow ? 0 : depth)
  const corner = (sign) => [new FxP(x + sign * half, precision), new FxP(y + sign * half * BigInt(h) / BigInt(w), precision)]
  return { w, h, frameWidth: w, frameHeight: h, xOffset: 0, yOffset: 0, frameTopLeft: corner(-1n), frameBottomRight: corner(1n),
    precision, requiredPrecision: (shallow ? 0 : depth) + 14, iterationFunction, fractalType: 'custom', z0, z0Real: z0[0], z0Imag: z0[1],
    juliaRe: 0, juliaIm: 0, maxIter: shallow ? 500 : maxIter, escapeRadius: 4, smooth: true, supersampling: 0,
    skipTopLeft: false, readEscapeZ: iterationFunction.includes('converge('), finalOnly: false, ...options }
}
// 画面を横に shift/1000 画素ずらす。単精度の差分で許す変化の目安にする。
function shifted(task, shift, options = { directOnly: true }) {
  const offset = (task.frameBottomRight[0].bigInt - task.frameTopLeft[0].bigInt) * BigInt(shift * 2) / BigInt(2000 * task.w)
  const move = ([x, y]) => [new FxP(x.bigInt + offset, x.scale), y]
  return { ...task, ...options, frameTopLeft: move(task.frameTopLeft), frameBottomRight: move(task.frameBottomRight) }
}
function compare(name, expected, jitter, actual, differs) {
  const count = expected.length ?? expected.values?.length ?? expected.orbitPeriods.length
  let changed = 0, allowed = 0
  for (let i = 0; i < count; i++) {
    if (differs(expected, actual, i)) changed++
    if (differs(expected, jitter, i)) allowed++
  }
  assert(changed <= 1.5 * allowed + count * 0.02, `${name}: ${changed} changed pixels, 1/1000 pixel shift changes ${allowed}`)
  return { name, changed, allowed }
}

async function checkColors(device, view, options) {
  const task = frame(view, options), name = view[0] + (options ? ' ' + JSON.stringify(options) : '')
  const actual = await renderCustomDeepGpu(device, task, stopped)
  assert(actual && !actual.customCpuFallback && actual.values?.length === task.w * task.h, name + ': missing GPU frame')
  assert(new Set(actual.values).size > 5, name + ': flat image')
  const cpu = new MandelbrotCustom({ shouldStop: stopped })
  const direct = (shift) => {
    const moved = shifted(task, shift), deep = new CustomDeepZoom(moved, stopped)
    return cpu.renderDeepSamples(moved, (x, y) => deep.direct(x, y))
  }
  return compare(name, direct(0), direct(1), actual, (a, b, i) => a.values[i] !== b.values[i] || a.signs[i] !== b.signs[i])
}

// 固定小数点の計算では、階乗などが上限を越えた点を極とみなして打ち切る。本来の値まで追う GPU とは比べられない。
function clipped(task, x, y) {
  const { precision, frameTopLeft, frameBottomRight, w, h } = task, { evaluate } = fixedFormula(task.iterationFunction, precision)
  const at = (k, place, size) => frameTopLeft[k].bigInt + (frameBottomRight[k].bigInt - frameTopLeft[k].bigInt) * BigInt(place) / BigInt(size)
  const c = [at(0, x, w), -at(1, y, h)], pole = BigInt(1e19) << BigInt(precision)
  let z = task.z0.map((v) => fromNumber(v, precision).bigInt)
  for (let n = 0; n < task.maxIter; n++) {
    z = evaluate({ z, c, n, history: [] })
    // 収束した点では 0/0 になって終わる。
    if (!z) return false
    if (z[0] > pole) return true
  }
  return false
}

// 枝をまたいだ画素は、小さい画面や変化した画素の総数では丸め誤差と区別できない。実際の画面の大きさで描き、
// 1/1000 画素ずらしても直接計算が変わらない画素だけを比べる。
async function checkStable(device, view, slack = 1) {
  const size = { w: 640, h: 384, frameWidth: 640, frameHeight: 384 }, task = frame(view, size)
  const actual = await renderCustomDeepGpu(device, task, stopped)
  assert(actual && !actual.customCpuFallback, view[0] + ': missing GPU frame')
  const cpu = new MandelbrotCustom({ shouldStop: stopped })
  const direct = async (x, y, shift) =>
    (await cpu.process({ ...shifted(task, shift), w: 1, h: 1, xOffset: x, yOffset: y })).values[0]
  const central = (at, length) => Math.floor(length / 2 + (at - length / 2) * (view[7] ?? 1))
  let stable = 0
  const wrong = []
  for (let k = 0; k < 240; k++) {
    const x = central((k * 97 + 13) % size.w, size.w), y = central((k + 0.5) * size.h / 240, size.h), value = actual.values[y * size.w + x]
    const expected = await direct(x, y, 0)
    // 反復回数の 1 の違いは、脱出の直前の丸めだけでも起きる。
    if (Math.abs(value - expected) > slack) {
      let moved = false
      for (const shift of [1, -1, 0.5, -0.5, 2, -2]) moved ||= Math.abs(await direct(x, y, shift) - expected) > slack
      if (moved || clipped(task, x, y)) continue
      wrong.push(`(${x},${y}) ${value}, expected ${expected}`)
    }
    stable++
  }
  assert(stable >= 120, `${view[0]}: only ${stable} stable pixels`)
  assert(!wrong.length, `${view[0]}: ${wrong.length} of ${stable} stable pixels differ: ${wrong.slice(0, 3).join('; ')}`)
  return { name: view[0], stable }
}

// 先頭の反復を飛ばした軌道配色を、実際の画面の大きさで固定小数点の軌道の集計と比べる。
async function checkTraps(device, view) {
  const size = { w: 640, h: 384, frameWidth: 640, frameHeight: 384 }, shape = { shape: 'ring', tx: 0.1, ty: -0.1, size: 0.7, threshold: 1 }
  const cpu = new MandelbrotCustom({ shouldStop: stopped }), rows = {}
  cpu.escapeRadius = view[1].includes('converge(') ? Infinity : 4
  for (const trapSpec of [{ mode: 'tia' }, ...['distance_average', 'distance_closest', 'distance_farthest', 'capture_first', 'capture_step'].map((mode) => ({ mode, ...shape, startIter: 40, captureStep: 60 }))]) {
    const task = frame(view, { ...size, trapSpec }), actual = await renderDeepOrbits(device, task, stopped), name = `${view[0]} ${trapSpec.mode}`
    assert(actual?.otData && !actual.customCpuFallback, name + ': missing GPU frame')
    const direct = [0, 1, -1].map((shift) => {
      const moved = shifted(task, shift), deep = new CustomDeepZoom({ ...moved, trapSpec: null, recordOrbit: true }, stopped, true)
      return (x, y) => cpu.deepTraps({ ...moved, w: 1, h: 1 }, deep, null, y, x)[0]
    })
    let stable = 0
    const wrong = []
    for (let k = 0; k < 60; k++) {
      const x = (k * 97 + 13) % size.w, y = Math.floor((k + 0.5) * size.h / 60), [expected, ...moved] = direct.map((sample) => sample(x, y))
      const jitter = Math.max(...moved.map((value) => Math.abs(value - expected)))
      if (!(jitter < 1e-3)) continue
      stable++
      const value = actual.otData[y * size.w + x]
      if (!(Math.abs(value - expected) <= 1e-3 + 4 * jitter)) wrong.push(`(${x},${y}) ${value}, expected ${expected}`)
    }
    assert(stable >= 15, `${name}: only ${stable} stable pixels`)
    assert(wrong.length <= 0.05 * stable, `${name}: ${wrong.length} of ${stable} stable pixels differ: ${wrong.slice(0, 3).join('; ')}`)
    rows[trapSpec.mode] = `${wrong.length}/${stable}`
  }
  return { name: view[0] + ' traps', ...rows }
}

// 画素ごとに求めると丸めで周期から外れる式でも、全画素が同じ周期になる。
async function checkCycle(device, [view, period]) {
  const size = { w: 160, h: 96, frameWidth: 160, frameHeight: 96 }
  const actual = await renderRebasedPeriod(device, frame(view, { ...size, periodRotation: 0, showPeriodLabels: true }), stopped)
  assert(actual?.orbitPeriods, view[0] + ': missing GPU frame')
  const wrong = actual.orbitPeriods.filter((found) => found !== period)
  assert(!wrong.length, `${view[0]}: ${wrong.length} pixels have another period, such as ${wrong[0]}`)
  assert(new Set(new Uint32Array(actual.rgba.buffer)).size === 1, view[0] + ': the color is not uniform')
  return { name: view[0], period }
}

// 浅い倍率でも、周期にちょうど乗る式は脱出しない画素を一様に描き、集計は同じ点を繰り返した答えと一致する。
async function checkClosed(device, [view, [start, end]], shallow) {
  const size = { w: 96, h: 54, frameWidth: 96, frameHeight: 54 }, task = frame(view, { ...size, maxIter: 1000 }, shallow), name = `${view[0]} ${shallow ? '1x' : '2^' + view[3]}`
  task.requiredPrecision = (shallow ? 0 : view[3]) + 16
  const next = compileIterationFunction(view[1]), { w, h } = task
  const orbitOf = (i) => {
    const c = [0, 1].map((k) => {
      const [a, b] = [task.frameTopLeft[k], task.frameBottomRight[k]].map((v) => v.toNumber())
      return (k ? -1 : 1) * (a + ((b - a) * (k ? Math.floor(i / w) : i % w)) / (k ? h : w))
    })
    const points = []
    const step = (zr, zi, cr, ci, n) => (n < end ? (points[n + 1] = next(zr, zi, cr, ci, n, { z: [] }).slice(0, 2)) : points[start + 1 + ((n - start) % (end - start))])
    return { c, step }
  }
  const all = Array.from({ length: w * h }, (_, i) => i), margin = 0.02
  // 脱出円の縁と、c=0 のような特異点に近い画素は、丸めで内外が分かれてもよい。
  const kinds = all.map((i) => {
    const { c, step } = orbitOf(i)
    let z = [view[2][0], view[2][1]], far = 0
    for (let n = 0; n < end; n++) {
      z = step(...z, ...c, n)
      if (!Number.isFinite(z[0] + z[1])) return null
      far = Math.max(far, Math.hypot(...z))
    }
    return Math.hypot(...c) < margin || Math.abs(far - 4) < margin ? null : far < 4
  })
  const inner = all.filter((i) => kinds[i]), outer = all.filter((i) => kinds[i] === false)
  assert(inner.length > 0.1 * all.length, name + ': too few inner pixels')
  const token = () => 'closed' + Math.random(), render = async (task) => {
    let latest
    const renderer = new MandelbrotCustomWebGPU({ onGpuUpdate(update) { latest = update } }, new WorkerContext(), (error) => errors.push(String(error)), { devicePromise: Promise.resolve(device) })
    await renderer.process({ ...task, jobToken: token() })
    return latest
  }
  const colors = await render(task)
  assert(colors?.values, name + ': missing GPU colors')
  assert(inner.every((i) => colors.values[i] === 2) && outer.every((i) => colors.values[i] !== 2), name + ': colors are on the wrong side')
  const period = await render({ ...task, periodRotation: 0, showPeriodLabels: true })
  assert(period?.orbitPeriods, name + ': missing GPU period')
  assert(inner.every((i) => period.orbitPeriods[i] === end - start), name + ': another period')
  const shape = { shape: 'ring', tx: 0.1, ty: -0.1, size: 0.7, threshold: 1 }
  for (const trapSpec of [{ mode: 'tia' }, { mode: 'distance_average', ...shape }, { mode: 'distance_closest', ...shape }, { mode: 'distance_farthest', ...shape }]) {
    const actual = await renderDeepOrbits(device, { ...task, trapSpec }, stopped)
    assert(actual?.otData && !actual.customCpuFallback, `${name} ${trapSpec.mode}: missing GPU frame`)
    const wrong = inner.filter((i) => {
      const { c, step } = orbitOf(i), value = calculatePixelOrbitTrap(...c, ...view[2], step, task.maxIter, trapSpec, 4, -1)
      return !(Math.abs(value - actual.otData[i]) <= 3e-6 * Math.max(1, Math.abs(value)))
    })
    assert(!wrong.length, `${name} ${trapSpec.mode}: ${wrong.length} of ${inner.length} pixels differ`)
  }
  // 浅い画角の専用の描画も、平均の途中で脱出させない。
  if (shallow) {
    const trap = new OrbitTrapWebGPU((error) => errors.push(String(error)))
    const { rgba } = await trap.render({ ...task, jobToken: token(), trapSpec: { mode: 'distance_average', ...shape }, colorPatternId: 'cosineRgb', inSetColor: [18, 52, 86] })
    assert(inner.every((i) => rgba[4 * i] === 0x12 && rgba[4 * i + 1] === 0x34 && rgba[4 * i + 2] === 0x56), name + ': the trap is not uniform')
  }
  return { name, inner: inner.length, outer: outer.length }
}

// 1/1000 画素ずらしても内外が変わらない画素で、通常の配色・TIA・周期の内外と補間色を直接計算と比べる。
async function checkRim(device, view) {
  const task = frame(view), name = view[0], cpu = new MandelbrotCustom({ shouldStop: stopped })
  const direct = (shift) => {
    const moved = shifted(task, shift), deep = new CustomDeepZoom(moved, stopped)
    return cpu.renderDeepSamples(moved, (x, y) => deep.direct(x, y))
  }
  const expected = direct(0), jitter = [direct(1), direct(-1)], inside = (frame, i) => frame.values[i] === 2
  const stable = [...expected.values.keys()].filter((i) => jitter.every((frame) => inside(frame, i) === inside(expected, i)))
  const kept = stable.filter((i) => inside(expected, i)).length
  assert(stable.length >= 0.95 * task.w * task.h && kept > 40 && stable.length - kept > 40, `${name}: ${kept} of ${stable.length} stable pixels are inside`)
  const color = (frame, i) => frame.values[i] + frame.smooth[i] / 255
  const colors = await renderCustomDeepGpu(device, task, stopped)
  assert(colors && !colors.customCpuFallback, name + ': missing GPU frame')
  const tia = await renderDeepOrbits(device, { ...task, trapSpec: { mode: 'tia' } }, stopped)
  for (const [mode, actual] of [['colors', colors], ['tia', tia]]) {
    assert(actual?.values, `${name} ${mode}: missing GPU frame`)
    const wrong = stable.filter((i) => inside(actual, i) !== inside(expected, i))
    assert(!wrong.length, `${name} ${mode}: ${wrong.length} of ${stable.length} stable pixels are on the wrong side`)
    const shaded = stable.filter((i) => !inside(expected, i) && !(Math.abs(color(actual, i) - color(expected, i)) < 0.1))
    assert(shaded.length <= 0.02 * stable.length, `${name} ${mode}: ${shaded.length} pixels have another color`)
  }
  // 反復番号に依存する軌道は周期を持たない。
  if (!view[1].includes('sin(n)')) {
    const period = await renderRebasedPeriod(device, { ...task, periodRotation: 0, showPeriodLabels: true }, stopped)
    assert(period?.orbitPeriods, name + ' period: missing GPU frame')
    const wrong = stable.filter((i) => period.orbitPeriods[i] > 0 && !inside(expected, i))
    assert(!wrong.length, `${name} period: ${wrong.length} escaping pixels have a period`)
  }
  return { name, stable: stable.length, inside: kept }
}

// 浅い倍率の軌道モードは、CPU の倍精度と比べる。
async function checkOrbits(device, view, mode) {
  const task = frame(view, mode, true), period = mode.periodRotation != null, name = `${view[0]} ${period ? 'period' : 'tia'} 1x`
  const actual = period ? await renderRebasedPeriod(device, task, stopped) : await renderDeepOrbits(device, task, stopped)
  assert(actual?.[period ? 'rgba' : 'otData'], name + ': missing GPU frame')
  const cpu = async (shift) => new MandelbrotCustom({ shouldStop: stopped }).process(shifted(task, shift, {}))
  return compare(name, await cpu(0), await cpu(1), actual, period
    ? (a, b, i) => a.orbitPeriods[i] !== b.orbitPeriods[i]
    : (a, b, i) => a.values[i] >= 4 !== b.values[i] >= 4 || (a.values[i] >= 4 && !(Math.abs(a.otData[i] - b.otData[i]) <= 0.01)))
}

// 単精度 2 個の組が、シェーダーの最適化後も倍精度に近い桁を保つことを確かめる。
async function checkPairs(device) {
  const formulas = ['z*z + c/(1+abs2(z))', 'sin(z) + c', 'cosh(z*z) + c', 'exp((z^2 + z) / atanSqrt(c^3))', 'z^c + c', 'fract(z) + mod(c, 0.3)', '0.5*(z+0.5)! + c', 'zeta(z)+c']
  const points = Array.from({ length: 64 }, (_, k) => [0.618034, 0.754877, 0.5698, 0.381966].map((r, i) => ((((k + 0.37) * r) % 1) - 0.5) * (i < 2 ? 4 : 3)))
  // 途中の値だけが f32 の範囲を越える式は、指数を分けた演算で計算する。
  const large = ['(exp(90*z)+c)/(exp(90*z)-2*c)', 'tanh(80*z)+c*sinh(90*z)/cosh(90*z)', '((z+3)^60+c)/((z+3)^60+1)']
  const worst = {}
  for (const [formula, wide] of [...formulas.flatMap((f) => [[f, false], [f, true]]), ...large.map((f) => [f, true])]) {
    const module = device.createShaderModule({ code: `
@group(0) @binding(0) var<storage,read> source:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> output:array<vec4f>;
${pairedFloatFunctions}${wide ? widePairFunctions + widePairedStep(deltaProgram(formula), 'step') : pairedStep(deltaProgram(formula), 'step')}
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
  pairGuard=bitcast<u32>(source[${2 * points.length}].x);
  ${wide ? '' : 'stepHold(source[2u*id.x+1u]);'}
  output[id.x]=step(source[2u*id.x],source[2u*id.x+1u],1.0);
}` })
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
    const data = new Float32Array(points.length * 8 + 4)
    data.set(points.flatMap((p) => p.flatMap(splitPair)))
    const buffer = (size, usage) => device.createBuffer({ size, usage })
    const source = buffer(data.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
    const output = buffer(points.length * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const read = buffer(output.size, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)
    device.queue.writeBuffer(source, 0, data)
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass()
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [source, output].map((b, binding) => ({ binding, resource: { buffer: b } })) }))
    pass.dispatchWorkgroups(points.length)
    pass.end()
    encoder.copyBufferToBuffer(output, 0, read, 0, output.size)
    device.queue.submit([encoder.finish()])
    await read.mapAsync(GPUMapMode.READ)
    const actual = new Float32Array(read.getMappedRange()), { evaluate } = fixedFormula(formula, 160)
    let error = 0
    points.forEach((p, k) => {
      const [zr, zi, cr, ci] = p.map((v) => splitPair(v).reduce((sum, part) => sum + (BigInt(part * 2 ** 80) << 80n), 0n))
      const exact = evaluate({ z: [zr, zi], c: [cr, ci], n: 1, history: [] }).map((v) => Number(v) / 2 ** 160)
      const value = [actual[4 * k] + actual[4 * k + 1], actual[4 * k + 2] + actual[4 * k + 3]]
      error = Math.max(error, Math.hypot(value[0] - exact[0], value[1] - exact[1]) / Math.max(1e-3, Math.hypot(...exact)))
    })
    for (const b of [source, output, read]) b.destroy()
    assert(error < 1e-10, `Paired floats lost precision for ${formula}: ${error}`)
    worst[formula + (wide ? ' (wide)' : '')] = Number(error.toExponential(1))
  }
  return { name: 'paired floats', worst }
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
  await check('pairs', () => checkPairs(device))
  for (const view of views) await check('colors ' + view[0], () => checkColors(device, view))
  // 収束の判定に使う残差の誤りは、反復回数の 1 の違いとして現れる。
  for (const view of heavy) await check('stable ' + view[0], () => checkStable(device, view, 0))
  await check('colors supersampling', () => checkColors(device, find('square root'), { supersampling: 2 }))
  await check('stable power branch', () => checkStable(device, branch))
  // 参照を使わない直接計算は、レーンの数より画素の多い画面で、前の画素の状態を次へ持ち越さないことも確かめる。
  for (const name of ['zAt', 'zDelay']) await check('stable ' + name, () => checkStable(device, find(name)))
  for (const view of histories) await check('stable ' + view[0], () => checkStable(device, view))
  for (const view of [...histories, find('newton cube'), find('logarithm'), heavy[0]]) await check('traps ' + view[0], () => checkTraps(device, view))
  for (const cycle of cycles) await check('period ' + cycle[0][0], () => checkCycle(device, cycle))
  for (const cycle of closed) for (const shallow of [true, false]) await check('closed ' + cycle[0][0], () => checkClosed(device, cycle, shallow))
  for (const view of shallowPowers) await check('stable ' + view[0], () => checkStable(device, view))
  for (const view of rims) await check('rim ' + view[0], () => checkRim(device, view))
  const labels = { periodRotation: 0, showPeriodLabels: true }, tia = { trapSpec: { mode: 'tia' } }
  const cubic = ['cubic', 'z^3 + c', [0, 0]], sine = ['sine', 'sin(z) + c', [0, 0]], tanh = ['tanh', 'tanh(z*z) + c', [0, 0]]
  for (const view of [cubic, sine, tanh, find('power')]) {
    await check('period ' + view[0], () => checkOrbits(device, view, labels))
    await check('tia ' + view[0], () => checkOrbits(device, view, tia))
  }
  // 停止した描画は画像を返さない。
  await check('stop', async () => {
    for (const name of ['zDelay', 'square root', 'newton cube'])
      assert(await renderCustomDeepGpu(device, frame(find(name)), () => true) === null, name + ': stopped frame returned an image')
    return { name: 'stop' }
  })
  await device.queue.onSubmittedWorkDone()
  assert(!errors.length, errors.join('\n'))
  // 名前の誤りで何も検査しなかった場合を、合格にしない。
  assert(rows.length, 'No test matches case: ' + only)
  result.textContent = 'PASS: universal formulas (' + adapter.info.architecture + ')\n' + rows.map((row) => JSON.stringify(row)).join('\n')
} finally {
  device.destroy()
}

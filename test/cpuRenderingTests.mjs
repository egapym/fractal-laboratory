import assert from 'node:assert/strict'
import test from 'node:test'
import { compileIterationFunction } from '../customFunctionParser.mjs'
import * as fxp from '../fxp.mjs'
import { MandelbrotCustom } from '../mandelbrotCustom.mjs'
import { MandelbrotFloat } from '../mandelbrotFloat.mjs'
import { ORBIT_PERIOD_CPU_PIXEL, periodSharingRadius, renderOrbitPeriod } from '../orbitPeriod.mjs'
import { findOrbitPeriodLabels } from '../orbitPeriodLabels.mjs'
import { createFoldedOrbitPair, PAIR_TAIL_START } from '../orbitPeriodSimd.mjs'
import { bitmapTrapVisit, calculatePixelOrbitTrap, trapSharingRange, TRAP_MODE, TRAP_SHAPE } from '../orbitTrap.mjs'
import { OrbitReplay } from '../orbitReplay.mjs'
import {
  COLOR_PATTERN, CustomOrbitTrapPalette, DEFAULT_ORBIT_TRAP_PATTERN_COLORS, getPalette, initPallet, makeOrbitTrapColorFn,
  orbitPeriodRgb,
} from '../palette.js'
import { CONVERGED_FLAG } from '../sharedCalculations.mjs'

const context = { shouldStop: () => false }
const baseTask = {
  w: 7,
  h: 5,
  frameWidth: 7,
  frameHeight: 5,
  xOffset: 0,
  yOffset: 0,
  frameTopLeft: [fxp.fromNumber(-1.7), fxp.fromNumber(-0.8)],
  frameBottomRight: [fxp.fromNumber(0.4), fxp.fromNumber(0.7)],
  maxIter: 31,
  smooth: true,
  supersampling: 0,
  z0Real: 0.1,
  z0Imag: -0.05,
  juliaRe: -0.7,
  juliaIm: 0.2,
}

function periodTask(re, im = 0) {
  const point = [fxp.fromNumber(re, 128), fxp.fromNumber(-im, 128)]
  return {
    ...baseTask,
    w: 1, h: 1, frameWidth: 1, frameHeight: 1,
    frameTopLeft: point, frameBottomRight: point,
    fractalType: 'mandelbrot', requiredPrecision: 58,
    maxIter: 300, z0Real: 0, z0Imag: 0, periodRotation: 0,
  }
}

test('quadratic shortcuts preserve bounded and escaping orbits at high iteration limits', () => {
  const renderer = new MandelbrotFloat(context)
  const maxIter = 10000
  for (const [cr, ci] of [[0, 0], [-1, 0], [0.250001, 0], [-1.25001, 0.01], [-0.7, 0], [-0.75, 0.1]]) {
    for (const [zr, zi] of [[0, 0], [0.5, 0.125], [3, 0]]) {
      for (const bailout of [0.125, 0.25, 4, 128]) {
        let x = zr, y = zi, iter = -1
        while (iter <= maxIter && x * x + y * y <= bailout) {
          const nextRe = x * x - y * y + cr
          y = 2 * x * y + ci
          x = nextRe
          iter++
        }
        const expected = iter > maxIter ? [2, 0, 0, 0] : [iter + 4, x * x + y * y, x, y]
        assert.deepEqual(renderer.iterateQuadratic(zr, zi, cr, ci, maxIter, bailout), expected)
      }
    }
  }
})

test('Main view takes unfixed z0 components from the pixel only at initialization', async () => {
  for (const [renderer, fractalType] of [[new MandelbrotFloat(context), 'mandelbrot'], [new MandelbrotCustom(context), 'custom']]) {
    for (const [z0Components, z0Real, z0Imag] of [
      ['real', -0.25, 0.5], ['imag', 0.75, -0.125], ['none', 0.75, 0.5], ['both', -0.25, -0.125],
    ]) {
      const task = {
        ...periodTask(0.75, 0.5), fractalType, iterationFunction: 'z*z+c', z0Real: -0.25, z0Imag: -0.125,
        trapSpec: { mode: 'distance_closest', shape: 'ring', size: 0.5 },
      }
      for (const settings of [{ periodRotation: 0 }, { periodRotation: null }, { periodRotation: null, supersampling: 2 }]) {
        const expected = await renderer.process({ ...task, ...settings, z0Real, z0Imag })
        const actual = await renderer.process({ ...task, ...settings, z0Components })
        for (const key of ['values', 'zreal', 'zimag', 'otData', 'rgba']) {
          assert.deepEqual(actual[key], expected[key], `${fractalType} ${z0Components} ${key}`)
        }
      }
    }
  }
})

test('Julia fixes only the selected component for each initial point, including traps and periods', async () => {
  for (const [renderer, fractalType] of [[new MandelbrotFloat(context), 'julia'], [new MandelbrotCustom(context), 'julia-custom']]) {
    for (const [juliaComponents, juliaRe, juliaIm] of [['real', -0.75, 0.5], ['imag', 0.25, -0.125], ['both', -0.75, -0.125]]) {
      const task = {
        ...periodTask(0.25, 0.5), fractalType, iterationFunction: 'z*z+c', juliaRe: -0.75, juliaIm: -0.125,
        trapSpec: { mode: 'distance_closest', shape: 'ring', size: 0.5 },
      }
      for (const settings of [{ periodRotation: 0 }, { periodRotation: null }, { periodRotation: null, supersampling: 2 }]) {
        const expected = await renderer.process({ ...task, ...settings, juliaRe, juliaIm })
        const actual = await renderer.process({ ...task, ...settings, juliaComponents })
        for (const key of ['values', 'zreal', 'zimag', 'otData', 'rgba']) {
          assert.deepEqual(actual[key], expected[key], `${fractalType} ${juliaComponents} ${key}`)
        }
      }
    }
  }
})

test('Smooth keeps escaped pixels apart from the interior color indices', async () => {
  // 1〜2 回で脱出する点は、補正すると内側の色の番号（2 と 3）まで下がる。
  const size = 24, corner = (x, y) => [fxp.fromNumber(x), fxp.fromNumber(y)]
  for (const supersampling of [0, 2]) {
    const task = {
      ...periodTask(0), w: size, h: size, frameWidth: size, frameHeight: size, periodRotation: null, smooth: true, supersampling,
      frameTopLeft: corner(-2, -2), frameBottomRight: corner(2, 2), iterationFunction: 'z*z+c', juliaRe: -0.75, juliaIm: 0.1,
    }
    const standard = await new MandelbrotFloat(context).process({ ...task, fractalType: 'julia' })
    assert.ok(standard.values.every((value) => value === 2 || value >= 4 || (supersampling && value === 3)), 'escaped pixels use interior colors')
  }
})

test('Orbit Period distinguishes the shortest period, unresolved orbits and escapes', async () => {
  const standard = new MandelbrotFloat(context)
  const custom = new MandelbrotCustom(context)
  for (const [re, im, period] of [[0, 0, 1], [-1, 0, 2], [-0.1225611669, 0.7448617666, 3], [-2, 0, 1], [1, 0, -1], [0.25, 0, 0]]) {
    const task = periodTask(re, im)
    const expected = period < 0
      ? Uint8ClampedArray.of(255, 255, 255, 255)
      : Uint8ClampedArray.of(...orbitPeriodRgb(period, 0), 255)
    assert.deepEqual((await standard.process(task)).rgba, expected, `Mandelbrot c=${re}+${im}i`)
    assert.deepEqual((await standard.process({ ...task, requiredPrecision: 90 })).rgba, expected, 'fixed-point')
    assert.deepEqual((await custom.process({ ...task, fractalType: 'custom', iterationFunction: 'z*z+c' })).rgba, expected, 'custom')
  }
})

test('Orbit Period recognizes long and non-power-of-two cycles only when three repeats fit', () => {
  // 一定数の異なる値を順に通るため、最短周期は試験式で指定した値と一致する。
  for (const period of [63, 64, 65, 97, 128, 192, 253, 254, 512, 1001, 5005]) {
    const formula = `mod(n+1,${period})/8192`
    const evaluate = compileIterationFunction(formula)
    for (const [maxIter, expected] of [[3 * period - 2, 0], [3 * period - 1, period]]) {
      const task = {
        ...periodTask(0), fractalType: 'custom', iterationFunction: formula, maxIter, showPeriodLabels: true,
        // 上限を保存した旧リンクの値は、判定に影響しない。
        periodStyle: { maxPeriod: 64 },
      }
      const labels = renderOrbitPeriod(task, context, evaluate)
      const plain = renderOrbitPeriod({ ...task, showPeriodLabels: false }, context, evaluate)
      assert.equal(labels.orbitPeriods[0], expected, `period ${period}, maxIter ${maxIter}`)
      assert.deepEqual(labels.rgba, Uint8ClampedArray.of(...orbitPeriodRgb(expected, 0), 255))
      assert.deepEqual(plain.rgba, labels.rgba)
      assert.equal(plain.orbitPeriods, null)
    }
  }
})

test('a doubled Mandelbrot period needs only three repeats, not a label limit', () => {
  const c = -1.4011463258269462
  for (const [maxIter, expected] of [[700, 0], [1800, 256]]) {
    const result = renderOrbitPeriod({ ...periodTask(c), maxIter, showPeriodLabels: true }, context)
    assert.equal(result.orbitPeriods[0], expected)
    assert.deepEqual(result.rgba, Uint8ClampedArray.of(...orbitPeriodRgb(expected, 0), 255))
  }
})

test('an orbit still approaching a short cycle is not mistaken for a long one', () => {
  // 主カージオイドと周期 2 の円の内側。収束が遅く、長い間隔の点が先に一致する画素を含む。
  let resolved = 0
  for (let i = 0; i < 1500; i++) {
    const angle = 0.3 + i * 0.0015, size = 0.975 + (i % 12) * 0.002
    const re = size * (Math.cos(angle) / 2) - size * size * Math.cos(2 * angle) / 4
    const im = size * (Math.sin(angle) / 2) - size * size * Math.sin(2 * angle) / 4
    const period = renderOrbitPeriod({ ...periodTask(re, im), maxIter: 1000, showPeriodLabels: true }, context).orbitPeriods[0]
    assert.ok(period <= 64, `c=${re}+${im}i: ${period}`)
    if (period === 1) resolved++
  }
  assert.ok(resolved > 300, String(resolved))
})

test('the shared orbit proof preserves the shortest period and aperiodic classification', () => {
  function period(orbit) {
    const task = { ...periodTask(0), requiredPrecision: 40, maxIter: orbit.length - 1, showPeriodLabels: true }
    return renderOrbitPeriod(task, context, null, Infinity, {
      direct(x, y, unused, record) {
        orbit.forEach(([zr, zi], n) => record(n, zr, zi))
        return [2]
      },
    }).orbitPeriods[0]
  }
  for (const [points, expected] of [
    [Array.from({ length: 310 }, () => [0.5, -0.25]), 1],
    [Array.from({ length: 310 }, (_, n) => [0.5 * (n % 2), 0.25]), 2],
    [Array.from({ length: 310 }, (_, n) => [n * 1e-5, (n % 3) * 0.25]), 0],
    [Array.from({ length: 780 }, (_, n) => [(n % 253) / 256, 0]), 253],
    [Array.from({ length: 1560 }, (_, n) => [(n % 512) / 512, 0]), 512],
  ]) {
    const radius = periodSharingRadius(points, {})
    assert.ok(radius > 0)
    assert.equal(period(points), expected)
    const perturbed = points.map(([x, y], n) => [x + radius * (n % 2 ? 1 : -1), y + radius * (n % 3 ? -1 : 1)])
    assert.equal(period(perturbed), expected)
  }
  assert.equal(periodSharingRadius(Array.from({ length: 310 }, (_, n) => [(n % 2) * 1e-8, 0]), {}), 0)
  assert.equal(periodSharingRadius(Array.from({ length: 310 }, (_, n) => [(n % 2) * (1e-8 + 1e-14), 0]), {}), 0)
  assert.equal(periodSharingRadius([[1, 0], [1, 0]], {}), 0)
  // 深い倍率で始点へ戻る軌道は、隣の画素と周期が違うことがある。始点から離れて収束する軌道は共有できる。
  const deep = { fractalType: 'custom', iterationFunction: 'z*z+c', requiredPrecision: 85 }
  const returning = Array.from({ length: 310 }, (_, n) => [n % 2, 0])
  const settling = Array.from({ length: 310 }, (_, n) => [n ? 0.5 : 0, 0])
  assert.equal(periodSharingRadius(returning, deep), 0)
  assert.ok(periodSharingRadius(returning, { ...deep, iterationFunction: 'z*z+c+0*n' }) > 0)
  assert.ok(periodSharingRadius(settling, deep) > 0)
  // 2周目以降だけが許容誤差の境界にある軌道。
  const borderline2 = Array.from({ length: 9 }, (_, n) => [(n % 2) + 1e-8 * Math.floor(n / 2), 0])
  assert.equal(periodSharingRadius(borderline2, {}), 0)
})

test('deep traps stop on a selected point, including an escaping capture point', () => {
  const renderer = new MandelbrotCustom(context)
  renderer.escapeRadius = 4
  const deep = { frame: () => ({ c: [0, 0], z: [0, 0] }), number: Number, stopped: () => false }
  const task = { w: 1, h: 1, maxIter: 1000, supersampling: 0 }
  let evaluations = 0
  const iterate = () => () => [++evaluations, 0]
  const spec = { mode: TRAP_MODE.CAPTURE_STEP, shape: TRAP_SHAPE.RING, size: 0.5, captureStep: 5 }
  assert.equal(renderer.deepTraps({ ...task, trapSpec: spec }, deep, iterate)[0], 4.5)
  assert.equal(evaluations, 5)
  evaluations = 0
  assert.equal(renderer.deepTraps({ ...task, trapSpec: { ...spec, captureStep: 6 } }, deep, iterate)[0], 0)
  assert.equal(evaluations, 5)
  evaluations = 0
  assert.equal(renderer.deepTraps({
    ...task, trapSpec: { mode: TRAP_MODE.CAPTURE_STEP, shape: TRAP_SHAPE.BITMAP,
      bitmapWidth: 1, bitmapHeight: 1, bitmapData: Uint8ClampedArray.of(255, 0, 0, 255), size: 1, captureStep: 5 },
  }, deep, () => () => [++evaluations / 100, 0])[0], -(Math.round(0.55 * 4095) * 4096 + Math.round(0.5 * 4095) + 1))
  assert.equal(evaluations, 5)
})

test('Orbit Period applies rotation to Julia and preserves history in custom formulas', async () => {
  const task = { ...periodTask(0), fractalType: 'julia', juliaRe: -1, juliaIm: 0, periodRotation: 90 }
  const { rgba } = await new MandelbrotFloat(context).process(task)
  assert.deepEqual(rgba, Uint8ClampedArray.of(...orbitPeriodRgb(2, 90), 255))

  const custom = new MandelbrotCustom(context)
  const delayed = await custom.process({
    ...task, fractalType: 'julia-custom', frameTopLeft: [fxp.fromNumber(1), fxp.fromNumber(0)],
    iterationFunction: '-zDelay(1)',
  })
  assert.deepEqual(delayed.rgba, Uint8ClampedArray.of(...orbitPeriodRgb(4, 90), 255))
  const escape = await custom.process({ ...task, fractalType: 'julia-custom', iterationFunction: 'mod(n, 95)/20' })
  assert.deepEqual(escape.rgba, Uint8ClampedArray.of(...orbitPeriodRgb(-1, 90), 255))
})

test('Orbit Period supersampling averages colors across a period boundary', async () => {
  const task = {
    ...periodTask(-2), frameBottomRight: [fxp.fromNumber(2, 128), fxp.fromNumber(0, 128)], supersampling: 2,
  }
  const renderer = new MandelbrotFloat(context)
  const { rgba, orbitPeriods } = await renderer.process({ ...task, showPeriodLabels: true })
  const inside = orbitPeriodRgb(2, 0)
  const outside = orbitPeriodRgb(-1, 0)
  assert.deepEqual(rgba, Uint8ClampedArray.of(...inside.map((value, i) => (value + outside[i]) / 2), 255))
  assert.deepEqual(orbitPeriods, Uint32Array.of(0))
  assert.deepEqual(
    (await renderer.process({ ...periodTask(-1), showPeriodLabels: true, supersampling: 2 })).orbitPeriods,
    Uint32Array.of(2),
  )
  assert.equal((await renderer.process(task)).orbitPeriods, null)
})

test('Orbit Period CPU rendering and GPU refinement preserve repeated and non-autonomous orbits', () => {
  for (const [expr, re, autonomous] of [['z*z+c', -1, true], ['mod(n, 95)/20', 0, false], ['-zDelay(1)', 0, false]]) {
    const compiled = compileIterationFunction(expr)
    let calls = 0
    const iterate = Object.assign((...args) => {
      calls++
      return compiled(...args)
    }, { autonomous: compiled.autonomous })
    assert.equal(iterate.autonomous, autonomous)
    const task = { ...periodTask(re), fractalType: 'custom', iterationFunction: expr, maxIter: 1001, showPeriodLabels: true }
    const reference = renderOrbitPeriod(task, context, (...args) => {
      calls++
      return compiled(...args)
    }, 1e20)
    const referenceCalls = calls
    calls = 0
    const cpu = renderOrbitPeriod(task, context, iterate, 1e20)
    assert.deepEqual(cpu.rgba, reference.rgba)
    assert.deepEqual(cpu.orbitPeriods, reference.orbitPeriods)
    if (autonomous) assert.ok(calls < referenceCalls)
    else assert.equal(calls, referenceCalls)
    calls = 0
    const refined = renderOrbitPeriod({
      ...task,
      periodGpuRgba: Uint8ClampedArray.of(0, 0, 0, ORBIT_PERIOD_CPU_PIXEL),
    }, context, iterate, 1e20)
    assert.deepEqual(refined.rgba, reference.rgba)
    assert.deepEqual(refined.orbitPeriods, reference.orbitPeriods)
    if (autonomous) assert.ok(calls < referenceCalls)
    else assert.equal(calls, referenceCalls)
  }
})

test('Orbit Period CPU fast paths match the compiled iteration when refining GPU pixels', () => {
  for (const iterationFunction of ['(|Re(z)| - i*|Im(z)|)^2 + c', 'fold(z)^2+c', 'conj(z)^2+c', 'sin(z)+c',
    'cos(z)+c', 'tan(z)^2+c', 'exp((z^2*Im(z)))+c']) {
    const iterate = compileIterationFunction(iterationFunction)
    const task = {
      ...periodTask(-1.72, 0.03), fractalType: 'custom', iterationFunction, maxIter: 1000,
      z0Real: 0.05, z0Imag: -0.01, showPeriodLabels: true,
    }
    const cpu = renderOrbitPeriod(task, context, (...args) => iterate(...args), 1e20)
    const optimized = renderOrbitPeriod(task, context, iterate, 1e20)
    assert.deepEqual(optimized.rgba, cpu.rgba)
    assert.deepEqual(optimized.orbitPeriods, cpu.orbitPeriods)
    const refined = renderOrbitPeriod({
      ...task,
      periodGpuRgba: Uint8ClampedArray.of(0, 0, 0, ORBIT_PERIOD_CPU_PIXEL),
    }, context, iterate, 1e20)
    assert.deepEqual(refined.rgba, cpu.rgba)
    assert.deepEqual(refined.orbitPeriods, cpu.orbitPeriods)
  }
})

test('Orbit Period SIMD rounds both folded lanes like scalar JS, including a shared early escape', () => {
  const pair = createFoldedOrbitPair(192)
  assert.ok(pair, 'The test Node.js supports WebAssembly SIMD')
  const { scratch, advance } = pair
  for (const factor of [-2, 2]) {
    for (const seeds of [
      [0, -0, -0, 0, 0, -1, -0, 0],
      [-0.45, -0.485, 0.6, 0.61, -0.45, -0.485, 0.6, 0.61],
      [0, 5, 0, -0, -0.485, -0.485, 0.6, 0.6],
      [Number.MIN_VALUE, -Number.MIN_VALUE, 0.125, -0.125, 0, -0, -0, 0],
    ]) {
      scratch.set([...seeds, 16, 16, factor < 0 ? -1 : 1, factor < 0 ? -1 : 1])
      let [x, X, y, Y, c, C, d, D] = seeds
      const first = 809, last = 1000
      let n = 0
      const suffix = []
      for (; n <= last; n++) {
        if (!(x * x + y * y <= 16 && X * X + Y * Y <= 16)) break
        if (n >= first) suffix.push(x, X, y, Y)
        if (n === last) { n++; break }
        const nextX = x * x - y * y + c, next2X = X * X - Y * Y + C
        y = factor * Math.abs(x) * Math.abs(y) + d
        Y = factor * Math.abs(X) * Math.abs(Y) + D
        x = nextX
        X = next2X
      }
      assert.equal(advance(first, last), n)
      assert.deepEqual(Array.from(scratch.subarray(0, 4)), [x, X, y, Y])
      assert.deepEqual(Array.from(scratch.subarray(PAIR_TAIL_START, PAIR_TAIL_START + suffix.length)), suffix)
    }
  }
})

test('Folded Orbit Period SIMD preserves correction boundaries, subpixels and labels for Julia and the parameter plane', () => {
  const task = {
    ...baseTask, w: 13, h: 8, frameWidth: 17, frameHeight: 13, xOffset: 2, yOffset: 3,
    frameTopLeft: [fxp.fromNumber(-0.53), fxp.fromNumber(-0.67)],
    frameBottomRight: [fxp.fromNumber(-0.44), fxp.fromNumber(-0.56)],
    maxIter: 1000, requiredPrecision: 19, periodRotation: 0.2, showPeriodLabels: true,
  }
  for (const iterationFunction of ['(|Re(z)| - i*|Im(z)|)^2 + c', 'fold(z)^2+c']) {
    const iterate = compileIterationFunction(iterationFunction)
    for (const rendering of [
      { fractalType: 'custom', supersampling: 0, z0Real: 0, z0Imag: 0 },
      { fractalType: 'julia-custom', supersampling: 2, juliaComponents: 'imag', juliaIm: 0.54 },
      { fractalType: 'julia-custom', supersampling: 0, juliaComponents: 'real', juliaRe: -0.5 },
    ]) {
      const frame = { ...task, ...rendering, iterationFunction }
      const cpu = renderOrbitPeriod(frame, context, (...args) => iterate(...args), 1e20)
      const rgba = cpu.rgba.slice(), labels = cpu.orbitPeriods.slice()
      for (let i = 0; i < labels.length; i++) {
        // 連続区間・穴・奇数幅の末尾を混在させて、補正対象外への書き込みを検査する。
        if (i % 7 !== 3) { rgba[4 * i + 3] = ORBIT_PERIOD_CPU_PIXEL; labels[i] = 0 }
      }
      const gpu = renderOrbitPeriod({ ...frame, periodGpuRgba: rgba, periodGpuLabels: labels }, context, iterate, 1e20)
      assert.deepEqual(gpu.rgba, cpu.rgba)
      assert.deepEqual(gpu.orbitPeriods, cpu.orbitPeriods)
      const plain = renderOrbitPeriod({ ...frame, showPeriodLabels: false }, context, iterate, 1e20)
      assert.deepEqual(plain.rgba, cpu.rgba)
      assert.equal(plain.orbitPeriods, null)
    }
  }
})

test('Generic Orbit Period evaluation matches each double-precision operation and preserves history and lazy forms', () => {
  for (const expression of [
    '0.36*z*z*z+c+0.15*(c*c+c)',
    'z*z*z-0.36*z+c',
    '0.72*sin(z)+0.4*sin(6*c)+0.1*exp(c)+c',
    'iflt(Re(z),0,0.48*z+0.2*sin(8*c)+c,-0.48*z+0.2*sin(8*c)+c)',
    '0.61*z+0.13*zDelay(n/2)+0.25*cos(8*c)+c',
    'let(q,sin(c),iflt(Re(z),0,0.3*z+q,0.2*z-q))',
    'sin(1/c)+z+0.00001*n',
  ]) {
    const standard = compileIterationFunction(expression)
    const period = standard.orbitPeriodEvaluator()
    assert.equal(standard.autonomous, period.autonomous)
    for (const [cr, ci] of [[0.13, -0.32], [0.4, 0.3], [0.13, -0.32], [+0, -0], [-0, +0]]) {
      const history = { z: [] }, optimizedHistory = { z: [] }
      for (let n = 0; n < 30; n++) {
        const re = n % 3 ? Math.sin(n) : -0, im = Math.cos(n)
        const expected = standard(re, im, cr, ci, n, history)
        const actual = period(re, im, cr, ci, n, optimizedHistory)
        assert.deepEqual(Array.from(actual), Array.from(expected), `${expression}, step ${n}`)
      }
      assert.deepEqual(optimizedHistory, history)
    }
  }
})

test('Generic Orbit Period reuses independent functions only with the same signed coordinates', () => {
  const formula = '0.3*z+sin(2*c)+sin(z)'
  const compiled = compileIterationFunction(formula)
  const period = compiled.orbitPeriodEvaluator()
  const original = Math.sin
  let calls = 0
  try {
    Math.sin = x => { calls++; return original(x) }
    for (let n = 0; n < 10; n++) period(n / 13, 0.1, -0, 0.2, n)
    // sin(z) は10回、sin(2*c) は同じ c で1回だけ評価する。
    assert.equal(calls, 11)
    period(0.1, 0.1, +0, 0.2, 10)
    assert.equal(calls, 13)
  } finally {
    Math.sin = original
  }
})

test('Orbit Period only shares conjugate rows when the full sampling grid and formula allow it', () => {
  for (const iterationFunction of ['sin(z)+c', 'cos(z)+c', 'tan(z)^2+c', 'exp((z^2*Im(z)))+c', 'conj(z)^2+c']) {
    const iterate = compileIterationFunction(iterationFunction)
    for (const supersampling of [0, 2]) {
      for (const settings of [
        {}, { z0Imag: 0.25 }, { yOffset: 1, h: 7 },
        { fractalType: 'julia-custom', juliaIm: 0 }, { fractalType: 'julia-custom', juliaIm: 0.5 },
      ]) {
        const task = {
          ...baseTask, fractalType: 'custom', iterationFunction, maxIter: 100, h: 8, frameHeight: 8,
          frameTopLeft: [fxp.fromNumber(-1), fxp.fromNumber(-1)],
          frameBottomRight: [fxp.fromNumber(1), fxp.fromNumber(1)],
          z0Real: 0, z0Imag: 0, supersampling, showPeriodLabels: true, ...settings,
        }
        const expected = renderOrbitPeriod(task, context, (...args) => iterate(...args), 1e20)
        const actual = renderOrbitPeriod(task, context, iterate, 1e20)
        assert.deepEqual(actual.rgba, expected.rgba)
        assert.deepEqual(actual.orbitPeriods, expected.orbitPeriods)
      }
    }
  }
})

test('Orbit Period labels use the largest fitting size, then the nearest position to the center', () => {
  const width = 22
  const height = 11
  const periods = new Uint8Array(width * height)
  function fill(left, top, w, h, period) {
    for (let y = top; y < top + h; y++) periods.fill(period, y * width + left, y * width + left + w)
  }
  fill(1, 1, 9, 9, 2)
  fill(4, 4, 3, 3, 0) // 中央が空いた領域
  fill(11, 1, 3, 3, 2) // 同じ周期の別領域
  fill(16, 1, 3, 6, 13) // 2 桁のラベル幅より細い領域
  fill(19, 7, 3, 3, 4)

  const measure = (period) => ({ width: period < 10 ? 1 : 2, height: 1 })
  const labels = findOrbitPeriodLabels(periods, width, height, measure, { minSize: 2, maxSize: 10, padding: 0 })
  const [ring, separate, other] = labels
  assert.equal(ring.period, 2)
  assert.equal(ring.size, 3)
  assert.equal((ring.x - 5.5) ** 2 + (ring.y - 5.5) ** 2, 9)
  assert.deepEqual(separate, { period: 2, size: 3, x: 12.5, y: 2.5, left: 11, top: 1, right: 14, bottom: 4 })
  assert.deepEqual(other, { period: 4, size: 3, x: 20.5, y: 8.5, left: 19, top: 7, right: 22, bottom: 10 })
  assert.equal(labels.length, 3)
})

test('Orbit Period labels fit the glyph aspect ratio and reserve space for the outline', () => {
  const width = 16
  const height = 8
  const periods = new Uint8Array(width * height).fill(13)
  const measure = () => ({ width: 2, height: 1 })
  const [label] = findOrbitPeriodLabels(periods, width, height, measure, { minSize: 1, maxSize: 12, padding: 1 })
  assert.deepEqual(label, { period: 13, size: 6, x: 8, y: 4, left: 0, top: 0, right: 16, bottom: 8 })
  const [capped] = findOrbitPeriodLabels(periods, width, height, measure, { minSize: 1, maxSize: 4, padding: 1 })
  assert.equal(capped.size, 4)
  assert.deepEqual([capped.x, capped.y], [8, 4])
})

test('Julia centers a label in each disconnected region of the same period', () => {
  const width = 20
  const height = 10
  const periods = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) periods.fill(2, y * width, y * width + 6)
  for (let y = 3; y < 7; y++) periods.fill(2, y * width + 8, y * width + 12)
  const measure = () => ({ width: 1, height: 1 })
  const opts = { minSize: 2, maxSize: 10, padding: 0 }
  assert.equal(findOrbitPeriodLabels(periods, width, height, measure, opts).length, 2)
  const labels = findOrbitPeriodLabels(periods, width, height, measure, opts)
  assert.deepEqual(labels.map(({ period, x, y }) => [period, x, y]), [[2, 3, 5], [2, 10, 5]])
})

test('Julia uses a wide part of the region when another period occupies the center', () => {
  const width = 200
  const height = 140
  const periods = new Uint8Array(width * height)
  for (let y = 20; y < 120; y++) periods.fill(2, y * width + 20, y * width + 180)
  for (let y = 62; y < 78; y++) periods.fill(1, y * width + 28, y * width + 172)
  const measure = () => ({ width: 1, height: 1 })
  const [outer, inner] = findOrbitPeriodLabels(periods, width, height, measure, {
    minSize: 7, maxSize: 36, padding: 1,
  })
  assert.deepEqual([outer.period, outer.size, outer.x, Math.abs(outer.y - 70)], [2, 36, 100, 27])
  assert.deepEqual([inner.period, inner.size, inner.x, inner.y], [1, 14, 100, 70])
})

test('Julia labels each period independently and skips a period whose regions are too small', () => {
  const width = 30
  const height = 10
  const periods = new Uint8Array(width * height)
  for (let y = 2; y < 8; y++) {
    periods.fill(5, y * width + 1, y * width + 6)
    periods.fill(5, y * width + 9, y * width + 12)
    periods.fill(1, y * width + 15, y * width + 21)
    periods.fill(15, y * width + 23, y * width + 27)
  }
  periods[29] = 20
  const labels = findOrbitPeriodLabels(periods, width, height, (period) => ({ width: period < 10 ? 1 : 2, height: 1 }), {
    minSize: 2, maxSize: 10, padding: 0,
  })
  assert.deepEqual(labels.map(({ period, x, y }) => [period, x, y]), [[5, 3.5, 5], [5, 10.5, 5], [1, 18, 5], [15, 25, 5]])
})

// 記録した軌道とは独立に、必ず2回目のパスでトラップを計算する。
class SeparateTrapRenderer extends MandelbrotCustom {
  calculateOrbitTraps(...args) {
    this._trapReplay = null
    return super.calculateOrbitTraps(...args)
  }
}

function equalChannels(expected, actual) {
  for (const key of ['values', 'smooth', 'signs', 'zreal', 'zimag', 'otData']) {
    assert.deepEqual(actual[key], expected[key], key)
  }
}

test('custom Cosine RGB interpolates between its selected colors', () => {
  const pattern = COLOR_PATTERN.COSINE_RGB
  const grayscale = makeOrbitTrapColorFn(pattern, [[0, 0, 0], [255, 255, 255]], 1)
  assert.deepEqual(grayscale(0), [0, 0, 0])
  assert.deepEqual(grayscale(0.25), [255, 255, 255])
  assert.deepEqual(grayscale(1), [0, 0, 0])
  const [red, green, blue] = grayscale(0.0625)
  assert.ok(red > 0 && red < 255)
  assert.equal(red, green)
  assert.equal(red, blue)

  const colored = makeOrbitTrapColorFn(pattern, [[200, 0, 0], [0, 0, 240]], 1)
  assert.deepEqual(colored(0.0625), [100, 0, 120])
  assert.deepEqual(makeOrbitTrapColorFn(pattern)(0), [0, 37, 128])
})

test('the default Cosine RGB colors are rounded from the exact cosines', () => {
  const phases = [1, 0.75, 0.5].map((k) => k * Math.PI)
  for (const cycles of [0, 0.5, 1, 3, 64]) {
    const color = makeOrbitTrapColorFn(COLOR_PATTERN.COSINE_RGB, undefined, cycles)
    const special = [0, 2 ** -40, 1 / 36, 1 / 16, 0.25, 1, 4, 7.5625, 1e20, 3e38, Infinity, NaN]
    for (const distance of [...special, ...Array.from({ length: 50000 }, (_, i) => Math.fround((i * 0.6180339887) % 3))]) {
      const alpha = Math.sqrt(Math.max(distance, 0)) * cycles * 2 * Math.PI
      const expected = phases.map((phase) => Math.round((Math.cos(alpha - phase) + 1) * 127.5)), actual = color(distance)
      if (actual.some((v, k) => !Object.is(v, expected[k]))) assert.deepEqual(actual, expected, `${distance} ${cycles}`)
    }
  }
})

test('custom palettes start with the corresponding Mandelbrot and Cross colors', () => {
  assert.deepEqual(initPallet(getPalette('mandelbrot_custom'), 1, 0, 1, 100), initPallet(getPalette('mandelbrot'), 1, 0, 1, 100))

  const customTrap = new CustomOrbitTrapPalette()
  const crossTrap = getPalette('orbit_trap_ring')
  for (const distance of [0, 0.01, 0.0625, 0.25, 1]) {
    assert.deepEqual(customTrap._colorFn(distance), crossTrap._colorFn(distance))
  }
  assert.deepEqual(DEFAULT_ORBIT_TRAP_PATTERN_COLORS[COLOR_PATTERN.COSINE_RGB], [[0, 37, 128], [255, 218, 128]])
  customTrap.setPatternColors(COLOR_PATTERN.COSINE_RGB, [[0, 0, 0], [255, 255, 255]])
  assert.deepEqual(customTrap._colorFn(0), [0, 0, 0])
  customTrap.resetTrapSpec()
  assert.deepEqual(customTrap._colorFn(0), crossTrap._colorFn(0))
})

test('軌道と収束の配色は、画素の並びによらず、値ごとの色をそのまま塗る', () => {
  const count = 300, values = Int32Array.from({ length: count }, (_, i) => (i % 11 ? 4 + i % 40 : 2)), rgba = new Uint8ClampedArray(4 * count)
  const traps = Float32Array.from({ length: count }, (_, i) => (i % 7 ? ((i * 0.6180339887) % 1) * (1 + i % 5) : 0)), inside = [17, 34, 51]
  const channel = (hue, saturation, light, offset) => {
    const v = Math.max(0, Math.min(1, Math.abs(((offset + 6 * hue) % 6) - 3) - 1))
    return Math.round((light + saturation * (v - 0.5) * (1 - Math.abs(2 * light - 1))) * 255)
  }
  const colors = [[10, 200, 30], [250, 5, 90], [60, 70, 240]]
  const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t))
  for (const [pattern, chosen, color] of [
    [COLOR_PATTERN.COSINE_RGB, undefined, (v) => [1, 0.75, 0.5].map((phase) => Math.round((Math.cos(Math.sqrt(v) * 6 * Math.PI - phase * Math.PI) + 1) * 127.5))],
    [COLOR_PATTERN.COSINE_RGB, colors, (v) => mix(colors[0], colors[1], (1 - Math.cos(Math.sqrt(v) * 6 * Math.PI)) * 0.5)],
    [COLOR_PATTERN.HSL_CAPTURE, undefined, (v) => (v ? [0, 4, 2].map((offset) => channel((Math.floor(v) / 6) % 1, 1, (v % 1) * 0.75, offset)) : inside)],
    [COLOR_PATTERN.TIA_TRIANGLE, colors, (v) => {
      const light = 1 - 2 * Math.abs(((v * 4) % 1) - 0.5)
      return light < 0.5 ? mix(colors[0], colors[1], light * 2) : mix(colors[1], colors[2], light * 2 - 1)
    }],
  ]) {
    const palette = new CustomOrbitTrapPalette()
    palette.inSetColor = inside
    palette._colorFn = makeOrbitTrapColorFn(pattern, chosen)
    palette.renderPixels(rgba, null, values, null, null, null, false, null, null, traps)
    assert.deepEqual([...rgba], [...traps].flatMap((v, i) => [...(values[i] <= 3 ? inside : color(v)), 255]), `${pattern} ${!!chosen}`)
  }
  const re = traps.map((v) => v - 1), im = traps.map((v, i) => Math.sin(i)), signs = Int8Array.from(values, (_, i) => (i % 3 ? CONVERGED_FLAG : 0))
  const lookup = Uint8ClampedArray.from({ length: 4 * 50 }, (_, i) => (i % 4 === 3 ? 255 : i))
  getPalette('convergence').renderPixels(rgba, null, values, null, signs, lookup, false, re, im, null, 30)
  assert.deepEqual([...rgba], [...values].flatMap((value, i) => {
    const light = lookup[4 * value], hue = Math.atan2(-im[i], re[i]) / (2 * Math.PI) + 30 / 360, turn = hue - Math.floor(hue)
    return [...(signs[i] ? [0, 4, 2].map((offset) => channel(turn, 0.82, 0.12 + light / 560, offset)) : Array(3).fill(Math.round(light * 0.24))), 255]
  }))
})

test('Bitmap Orbit Trap uses Background even with no image selected', () => {
  const palette = new CustomOrbitTrapPalette()
  const rgba = new Uint8ClampedArray(8)
  const values = Int32Array.of(2, 5)
  const trapValues = Float32Array.of(0, 0.25)
  palette.inSetColor = [17, 34, 51]
  palette.updateTrapSpec({ shape: TRAP_SHAPE.BITMAP, bitmapBackgroundColor: '#aabbcc' })
  palette.renderPixels(rgba, null, values, null, null, null, false, null, null, trapValues)
  assert.deepEqual(rgba, Uint8ClampedArray.of(17, 34, 51, 255, 170, 187, 204, 255))
})

test('Bitmap Orbit Trap supersampling averages composited RGB colors', async () => {
  const palette = new CustomOrbitTrapPalette()
  const trapSpec = {
    mode: TRAP_MODE.CAPTURE_STEP, captureStep: 1, shape: TRAP_SHAPE.BITMAP,
    size: 1, tx: 2.5, ty: 0.25, bitmapWidth: 2, bitmapHeight: 2, bitmapBackgroundColor: '#ffffff',
    bitmapData: Uint8ClampedArray.of(255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 255, 0, 0, 0, 0),
  }
  palette.updateTrapSpec(trapSpec)
  for (const [fractalType, Renderer] of [['mandelbrot', MandelbrotFloat], ['custom', MandelbrotCustom]]) {
    const task = {
      ...baseTask, fractalType, iterationFunction: 'z*z+c', z0Real: 0, z0Imag: 0, smooth: false,
      w: 1, h: 1, frameWidth: 1, frameHeight: 1,
      frameTopLeft: [fxp.fromNumber(2), fxp.fromNumber(-0.25)],
      frameBottomRight: [fxp.fromNumber(3), fxp.fromNumber(0.75)],
      supersampling: 2, trapSpec,
    }
    const { values, otData } = await new Renderer(context).process(task)
    const rgba = new Uint8ClampedArray(4)
    palette.renderPixels(rgba, null, values, null, null, null, false, null, null, otData)
    assert.deepEqual(rgba, Uint8ClampedArray.of(159, 128, 159, 255), fractalType)
  }
})

test('history-free generic expressions leave supplied history untouched', () => {
  for (const expr of ['cos(z*z)+c', 'z*z+c+0.01*n']) {
    const history = { z: [] }
    compileIterationFunction(expr)(0.1, 0.2, -0.3, 0.4, 3, history)
    assert.deepEqual(history.z, [], expr)
  }
  const history = { z: [] }
  const fn = compileIterationFunction('zAt(3)+zDelay(1)')
  assert.deepEqual(fn(1, 2, 0, 0, 0, history), [0, 0])
  assert.deepEqual(fn(3, 4, 0, 0, 1, history), [1, 2])
  assert.deepEqual(fn(5, 6, 0, 0, 3, history), [5, 6])
})

test('trap reuse preserves every output channel, including history and supersampling', async () => {
  let cases = 0
  for (const fractalType of ['custom', 'julia-custom']) {
    for (const shape of Object.values(TRAP_SHAPE)) {
      for (const mode of Object.values(TRAP_MODE)) {
        for (const supersampling of [0, 2]) {
          const task = {
            ...baseTask,
            fractalType,
            supersampling,
            skipTopLeft: cases % 2 === 0,
            iterationFunction:
              cases % 3 === 0 ? 'z*z+c+0.1*zDelay(2)' : cases % 3 === 1 ? 'cos(z*z)+c' : 'z*z+c+0.01*n',
            trapSpec: {
              shape,
              mode,
              size: 0.7,
              angle: 0.4,
              threshold: 0.8,
              captureStep: 3,
              bitmapWidth: 2,
              bitmapHeight: 1,
              bitmapData: new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 0]),
            },
          }
          equalChannels(
            await new SeparateTrapRenderer(context).process(task),
            await new MandelbrotCustom(context).process(task),
          )
          cases++
        }
      }
    }
  }
  assert.equal(cases, 216)
})

test('long history traces fall back correctly beyond the cached prefix', async () => {
  const task = {
    ...baseTask,
    w: 2,
    h: 2,
    frameWidth: 2,
    frameHeight: 2,
    frameTopLeft: [fxp.fromNumber(-0.02), fxp.fromNumber(-0.02)],
    frameBottomRight: [fxp.fromNumber(0.02), fxp.fromNumber(0.02)],
    maxIter: 5000,
    fractalType: 'custom',
    iterationFunction: '0.7*z+0.01*zDelay(1)+c',
    trapSpec: { shape: 'line', mode: 'average', size: 1, angle: 0.4 },
  }
  equalChannels(
    await new SeparateTrapRenderer(context).process(task),
    await new MandelbrotCustom(context).process(task),
  )
})

test('matching replay avoids evaluation; divergent traces never resume replay', () => {
  let calls = 0
  const replay = new OrbitReplay((zr, zi) => {
    calls++
    return [zr + 1, zi]
  }, 5)
  replay.reset()
  replay.record(0, 0, 0, 0, 1)
  replay.record(1, 0, 0, 0, 2)
  assert.deepEqual([...replay.play(0, 0, 0, 0, 1)], [1, 0])
  assert.equal(calls, 2)
  replay.play(8, 0, 0, 0, 2)
  replay.play(1, 0, 0, 0, 2)
  assert.equal(calls, 4)
  replay.reset()
  replay.record(0, 0, 0, 0, 1)
  replay.play(-0, 0, 0, 0, 1)
  assert.equal(calls, 6, 'signed zero must trigger the original evaluator')
})

test('trap preparation notices mutations of the same spec object', () => {
  const step = (zr, zi, cr, ci) => [zr * zr - zi * zi + cr, 2 * zr * zi + ci]
  for (const shape of ['line', 'square', 'triangle', 'parabola', 'bitmap']) {
    const spec = { shape, mode: 'closest', size: 1, angle: 0.2, bitmapWidth: 2, bitmapHeight: 1 }
    const value = (trap) => calculatePixelOrbitTrap(-0.7, 0.2, 0.1, -0.1, step, 40, trap)
    value(spec)
    Object.assign(spec, { size: 0.8, angle: 1.1, bitmapWidth: 1, bitmapHeight: 3 })
    assert.equal(value(spec), value({ ...spec }))
  }
})

test('orbit traps project an upward imaginary axis into the same trap geometry', () => {
  const step = (_zr, _zi, cr, ci) => [cr, ci]
  for (const shape of ['triangle', 'parabola', 'bitmap']) {
    const spec = {
      shape, mode: 'closest', tx: 0.1, ty: -0.2, size: 1, angle: 0.4,
      bitmapWidth: 1, bitmapHeight: 2,
      bitmapData: new Uint8ClampedArray([255, 0, 0, 255, 0, 0, 255, 0]),
    }
    const screen = calculatePixelOrbitTrap(0.25, -0.5, 0, 0, step, 2, spec)
    const complex = calculatePixelOrbitTrap(0.25, 0.5, 0, 0, step, 2, spec, 4, -1)
    assert.equal(complex, screen, shape)
  }
})

test('軌道トラップの共有はしきい値・ゼロ距離・画像セル・TIA分岐をまたがない', () => {
  const orbit = [[0, 0], [0.25, 0], [0.5, 0]], c = [0.25, 0]
  const range = (spec, samples = 1) => trapSharingRange(orbit, c, spec, 16, 1e-16, samples)
  const avg = { mode: TRAP_MODE.DISTANCE_AVERAGE, shape: TRAP_SHAPE.POINT, threshold: 0.75 }
  assert.ok(range(avg) > 0)
  assert.equal(range({ ...avg, threshold: 0.5 }), 0)
  assert.ok(range({ ...avg, threshold: 0.1 }) > 0)
  assert.equal(range({ ...avg, mode: TRAP_MODE.DISTANCE_CLOSEST, tx: 0.5 }), 0)
  assert.ok(range({ ...avg, mode: TRAP_MODE.CAPTURE_FIRST, threshold: 0.3 }, 4) > 0)
  assert.equal(range({ ...avg, mode: TRAP_MODE.CAPTURE_FIRST, threshold: 0.25 }), 0)

  const bitmap = { ...avg, shape: TRAP_SHAPE.BITMAP, size: 2, bitmapWidth: 2, bitmapHeight: 2,
    bitmapData: new Uint8ClampedArray(16).fill(255) }
  assert.equal(range(bitmap, 2), 0) // v がセル境界のちょうど上
  assert.ok(range({ ...bitmap, ty: 0.12 }, 2) > 0)

  const capture = { ...avg, mode: TRAP_MODE.CAPTURE_STEP, captureStep: 2 }
  assert.ok(range({ ...capture, threshold: 0.5 }) > 0)
  assert.equal(range({ ...capture, tx: 0.5 }), 0)
  assert.equal(range({ ...capture, captureStep: 3 }), 0)
  assert.equal(range({ ...avg, shape: TRAP_SHAPE.LINE, size: 0, threshold: 0.5 }), 0)
  assert.equal(range({ ...avg, shape: TRAP_SHAPE.PARABOLA, size: 0.5, threshold: 0.5 }), 0)
  assert.equal(range({ ...avg, shape: TRAP_SHAPE.TRIANGLE, tx: 0.5 }), 0)
  const tia = { mode: TRAP_MODE.TIA }
  assert.ok(range(tia) > 0)
  assert.equal(trapSharingRange([[0, 0], [1, 0], [1 + 5e-11, 0]], [1, 0], tia, 16, 1e-16), 0)
})


test('ビットマップの一点読み戻しは不透明度、同距離の優先順、閾値と開始反復を保つ', () => {
  const orbit = [[0, 0], [-0.49, 0.125], [-0.2, 0.125], [0.1, 0.125], [0.45, 0.125]]
  const bitmapData = new Uint8ClampedArray(32)
  ;[255, 255, 120, 120].forEach((a, i) => { bitmapData[(i + 4) * 4 + 3] = a })
  const bitmap = { shape: TRAP_SHAPE.BITMAP, size: 1, bitmapWidth: 4, bitmapHeight: 2, bitmapData, threshold: 0.8 }
  const check = (mode, index, extra = {}, points = orbit) => {
    const spec = { ...bitmap, mode, ...extra }
    const visit = bitmapTrapVisit(points, spec, 16, 1e-12)
    assert.equal(visit?.index, index)
    let n = 0
    const expected = calculatePixelOrbitTrap(0, 0, ...points[0], () => points[++n], points.length - 1, spec, 4, -1)
    assert.equal(index ? visit.readPoint(...points[index]) : visit.value, expected)
  }
  check(TRAP_MODE.DISTANCE_CLOSEST, 1)
  check(TRAP_MODE.DISTANCE_FARTHEST, 4)
  check(TRAP_MODE.DISTANCE_FARTHEST, 2, { threshold: 1 - 120 / 255 }) // 不等号は厳密
  check(TRAP_MODE.CAPTURE_FIRST, 3, { startIter: 2, threshold: 1 - 120 / 255 }) // 等号も捕捉
  check(TRAP_MODE.CAPTURE_FIRST, 0, { startIter: 2, threshold: 0.1 })
  check(TRAP_MODE.CAPTURE_FIRST, 0, { threshold: 1.1 }, [[0, 0], [0.6, 0.125], ...orbit.slice(1)])
  check(TRAP_MODE.DISTANCE_FARTHEST, 0, { bitmapData: new Uint8ClampedArray(32).fill(9), threshold: 1 })
})

test('ビットマップの一点は最終UVが変わっても正しく、異なるアルファと画像外は共有しない', () => {
  const bitmapWidth = 4096
  const bitmapData = new Uint8ClampedArray(bitmapWidth * 8).fill(255)
  const orbit = [[0, 0], [0, 0.00005], [0.1, 0.00005]]
  const spec = { shape: TRAP_SHAPE.BITMAP, bitmapWidth, bitmapHeight: 2, bitmapData, size: 1,
    mode: TRAP_MODE.DISTANCE_CLOSEST, tx: 0.5 - 1000.5 / 4095 }
  const visit = bitmapTrapVisit(orbit, spec, 16, 1e-12)
  assert.equal(visit?.index, 1)
  assert.equal(visit.value, undefined)
  assert.notEqual(visit.readPoint(-1e-10, orbit[1][1]), visit.readPoint(1e-10, orbit[1][1]))

  const seam = { ...spec, tx: 0.5 - 1001 / bitmapWidth }
  assert.equal(bitmapTrapVisit(orbit, seam, 16, 1e-12)?.index, 1)
  bitmapData[(bitmapWidth + 1000) * 4 + 3] = 128
  assert.equal(bitmapTrapVisit(orbit, seam, 16, 1e-12), null)
  assert.equal(bitmapTrapVisit(orbit, { ...spec, tx: 0.5 }, 16, 1e-12), null)
})


test('TIA GPU未確定画素のCPU補正は元タイルの値を維持し次の通常描画へマスクを残さない', async () => {
  const mask = Uint8Array.from({length:baseTask.w*baseTask.h}, (_,i)=>+(i%4===1||i%7===0))
  for (const [Renderer, fractalType, iterationFunction, depth] of [
    [MandelbrotFloat,'mandelbrot','z^2+c',0], [MandelbrotFloat,'julia','z^2+c',0],
    [MandelbrotCustom,'custom','sin(z)+c',0], [MandelbrotCustom,'custom','2*z+c+0.25*zDelay(2)',100],
  ]) {
    const renderer = new Renderer(context), task={...baseTask,fractalType,iterationFunction,trapSpec:{mode:TRAP_MODE.TIA},supersampling:depth?0:2}
    if(depth){const p=440,u=1n<<BigInt(p),d=u/10n**100n;Object.assign(task,{precision:p,requiredPrecision:340,
      frameTopLeft:[new fxp.FxP(3n*u/2n-d,p),new fxp.FxP(-d,p)],frameBottomRight:[new fxp.FxP(3n*u/2n+d,p),new fxp.FxP(d,p)]})}
    const expected=await renderer.process(task),masked=await renderer.process({...task,tiaGpuUncertain:mask}),
      colored=await renderer.process({...task,tiaGpuUncertain:mask,tiaGpuColorOnly:true}),again=await renderer.process(task)
    for(let i=0;i<mask.length;i++)if(mask[i]){
      assert.equal(colored.values[i],expected.values[i],fractalType+' color-only classification')
      if(expected.values[i]>3)assert.equal(colored.otData[i],expected.otData[i],fractalType+' color-only TIA')
    }
    for(const key of ['values','otData']){
      assert.deepEqual(again[key],expected[key])
      for(let i=0;i<mask.length;i++)if(mask[i])assert.equal(masked[key][i],expected[key][i],fractalType+' '+key+' '+i)
    }
  }
})

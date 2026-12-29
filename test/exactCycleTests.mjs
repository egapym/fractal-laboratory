import assert from 'node:assert/strict'
import { test } from 'node:test'
import { compileIterationFunction } from '../customFunctionParser.mjs'
import { createDeepTrajectory } from '../buddhabrotDeepZoom.mjs'
import { getBuddhabrotProjection } from '../buddhabrotProjection.mjs'
import { getInitialBuddhabrotSamplingRange } from '../buddhabrotSampling.mjs'
import { closeCycle, closedFormula, closeSamples, viewCycle } from '../exactCycle.mjs'
import { functionPresets } from '../functionPresets.mjs'
import * as fxp from '../fxp.mjs'
import { MandelbrotCustom } from '../mandelbrotCustom.mjs'
import { calculatePixelOrbitTrap } from '../orbitTrap.mjs'

const view = (iterationFunction, z0Real, zoom, options = {}) => {
  const w = 40, h = 38, half = 2 / zoom, [re, im] = zoom <= 1 ? [0, 0] : [1.3, 1.1]
  const requiredPrecision = Math.ceil(Math.log2(zoom * w)) + 8
  const at = (v) => fxp.fromNumber(v).withScale(requiredPrecision + 64)
  return {
    type: 'task', fractalType: 'custom', iterationFunction, z0Real, z0Imag: 0, w, h, frameWidth: w, frameHeight: h, xOffset: 0, yOffset: 0,
    maxIter: 1000, escapeRadius: 4, smooth: true, supersampling: 0, requiredPrecision, precision: requiredPrecision + 48,
    frameTopLeft: [at(re - half), at(-im - half)], frameBottomRight: [at(re + half), at(-im + half)], ...options,
  }
}
const render = (task) => new MandelbrotCustom({ shouldStop: () => false }).process(closeCycle(task, false))
// 1 → c → 1、1 → 1、-1 → 1-1/c → 1-1/c のように、c によらず閉じる軌道。
const closing = [['c/z^(c/z)', 1, [0, 2]], ['z*z/c*c', 1, [0, 1]], ['z*z+z/c', -1, [1, 2]], ['f(x)=c/x; f(z)', 1, [0, 2]]]

test('どの c でも閉じる軌道だけを、倍率によらず見分ける', () => {
  for (const [formula, z0, cycle] of closing)
    for (const zoom of [0.5, 1, 4000, 4300, 1e13]) assert.deepEqual(viewCycle(view(formula, z0, zoom))?.cycle, cycle, `${formula} ${zoom}`)
  assert.equal(viewCycle(view('c/z^(c/z)', 1.001, 4000)), null)
  assert.equal(viewCycle(view('z^2+c', 0, 1)), null)
  // 画面の一部だけで閉じる式と、周期へ引き込まれるだけの式。ちょうど乗っていても、ずれが縮む周期なら丸め誤差は育たない。
  for (const formula of ['c', 'log(exp(c))+0*z']) assert.equal(viewCycle(view(formula, 0, 4000)), null)
  assert.equal(viewCycle(view('log(exp(c/z))', 1, 0.5, { escapeRadius: 100 })), null)
  assert.deepEqual(viewCycle(view('log(exp(c/z))', 1, 4000, { escapeRadius: 100 })).cycle, [0, 2])
  assert.equal(viewCycle(view('z^2/8+c/64', 0, 1)), null)
  for (const { expr, z0Real = 0, z0Imag = 0 } of functionPresets) {
    const task = view(expr, z0Real, 1, { z0Imag }), found = viewCycle(task)
    if (!found) assert.equal(closeCycle(task), task, expr)
  }
})

test('置き換えた式は、閉じるまでは元の式と同じ点を、その後は同じ周期の点を返す', () => {
  for (const [formula, z0, [start, end]] of closing) {
    const next = compileIterationFunction(formula), closed = compileIterationFunction(closedFormula(formula, [start, end]))
    const orbit = [[z0, 0]], history = { z: [] }
    for (let n = 0; n < 40; n++) {
      const [re, im] = closed(...orbit[n], 0.7, 0.4, n, history), [x, y] = next(...orbit[n], 0.7, 0.4, n, { z: [] })
      assert.ok(Math.hypot(re - x, im - y) < 1e-13, `${formula} ${n}`)
      if (n + 1 >= end) assert.deepEqual([re, im].map((v) => v + 0), orbit[n + 1 - end + start].map((v) => v + 0))
      orbit.push([re, im])
    }
  }
})

test('閉じる軌道の画素は、浅い倍率でも深い倍率でも内側になり、周期の長さも一致する', async () => {
  for (const [formula, z0, [start, end]] of closing)
    for (const zoom of [30, 4000, 4300, 1e13]) {
      const { values } = await render(view(formula, z0, zoom))
      assert.ok(values.every((v) => v === 2), `${formula} ${zoom}`)
      const { orbitPeriods } = await render(view(formula, z0, zoom, { periodRotation: 0, showPeriodLabels: true }))
      assert.ok(orbitPeriods.every((v) => v === end - start), `${formula} ${zoom}`)
    }
  // |c| が脱出半径を越える画素は、最初の反復で脱出する。
  const { values } = await render(view('c/z^(c/z)', 1, 0.5))
  assert.ok(values.includes(4) && values.includes(2) && values.every((v) => v === 2 || v <= 4))
})

test('閉じる軌道の TIA と軌道トラップは、同じ点を繰り返した集計と一致する', async () => {
  const shape = { shape: 'ring', tx: 0.1, ty: -0.1, size: 0.7, threshold: 1 }
  const traps = [{ mode: 'tia' }, ...['distance_average', 'distance_closest', 'distance_farthest'].map((mode) => ({ mode, ...shape })),
    { mode: 'capture_first', ...shape, startIter: 7 }, { mode: 'capture_step', ...shape, captureStep: 501 }]
  for (const [formula, z0, [start, end]] of closing.slice(0, 3))
    for (const zoom of [30, 1e13]) for (const trapSpec of traps) {
      const task = view(formula, z0, zoom, { trapSpec }), next = compileIterationFunction(formula), { otData } = await render(task)
      for (const i of [0, 333, 777, 1519]) {
        const c = [0, 1].map((k) => {
          const [a, b] = [task.frameTopLeft[k], task.frameBottomRight[k]].map((v) => v.toNumber())
          return (k ? -1 : 1) * (a + ((b - a) * (k ? Math.floor(i / task.w) : i % task.w)) / (k ? task.h : task.w))
        })
        const points = []
        const repeated = (zr, zi, cr, ci, n) => (n < end ? (points[n + 1] = next(zr, zi, cr, ci, n, { z: [] }).slice(0, 2)) : points[start + 1 + ((n - start) % (end - start))])
        const value = calculatePixelOrbitTrap(...c, z0, 0, repeated, 1000, trapSpec, 4, -1)
        assert.ok(Math.abs(value - otData[i]) < 1e-6 * Math.max(1, Math.abs(value)), `${formula} ${zoom} ${trapSpec.mode} ${value} ${otData[i]}`)
      }
    }
})

const sampled = (iterationFunction, z0Real, options = {}) => ({
  fractalType: 'custom', iterationFunction, z0Components: 'both', z0Real, z0Imag: 0, width: 60, height: 40, maxIter: 1000, escapeRadius: 4,
  center: { x: 0, y: 0 }, zoom: 1, ...options,
})

test('Buddhabrot の標本を取る範囲でも、閉じる軌道だけを置き換える', () => {
  const fixed = (v) => fxp.fromNumber(v).withScale(140).toJSON(), place = { zoom: fixed(1e13), center: [fixed(-3.1), fixed(0.4)] }
  for (const [formula, z0, cycle] of closing.slice(0, 3)) {
    const base = sampled(formula, z0)
    for (const params of [base, { ...base, ...getInitialBuddhabrotSamplingRange(base) }, { ...base, center: { x: -3.1, y: 0.4 }, zoom: 1e13, fixedView: place },
      { ...base, zoom: 1, fixedSampling: place }]) {
      const closed = closeSamples(params)
      assert.deepEqual(closed.closed, { formula, cycle }, formula)
      assert.equal(closed.iterationFunction, closedFormula(formula, cycle))
      // もう一度渡しても変わらない。閉じる前に終わる反復数では置き換えない。
      assert.equal(closeSamples(closed), closed)
      const short = { ...params, maxIter: cycle[1] }
      assert.equal(closeSamples(short), short)
    }
  }
  for (const { expr, z0Real = 0, z0Imag = 0 } of functionPresets) {
    const params = sampled(expr, z0Real, { z0Imag })
    assert.equal(closeSamples(params), params, expr)
  }
  // 同じ点に留まるだけで丸めが育たない式と、画面への写し方が c の係数で決まる式は、そのまま描く。
  for (const params of [sampled('z', 0, { fractalType: 'julia-custom' }), sampled('f(x)=c/x; f(z)', 1), sampled('2*c-z', 1), sampled('4*c-3*z', 1)])
    assert.equal(closeSamples(params), params, params.iterationFunction)
})

test('深い画角の軌道は、閉じた後も同じ点を通り、脱出しない', () => {
  const fixed = (v) => fxp.fromNumber(v).withScale(140).toJSON(), fixedView = { zoom: fixed(1e13), center: [fixed(-3.1), fixed(0.4)] }
  for (const [formula, z0, cycle] of closing) for (const mode of ['buddha', 'antibuddha']) {
    const options = { ...sampled(formula, z0, { mode, zoom: 1e13, center: { x: -3.1, y: 0.4 }, fixedView }), closedCycle: cycle, directOnly: true }
    const points = new Float64Array(2 * options.maxIter), period = cycle[1] - cycle[0]
    const count = createDeepTrajectory(options, getBuddhabrotProjection(formula, 'custom'))(points, 0.3, 0.7, 0, 0)
    assert.equal(count, mode === 'buddha' ? 0 : options.maxIter, formula)
    for (let n = cycle[0] + period; n < count; n++)
      assert.deepEqual([...points.subarray(2 * n, 2 * n + 2)], [...points.subarray(2 * (n - period), 2 * (n - period) + 2)], `${formula} ${n}`)
  }
})

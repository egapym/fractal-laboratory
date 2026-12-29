import assert from 'node:assert/strict'
import test from 'node:test'
import { renderCustomDeepGpu } from '../customDeepWebGPU.mjs'
import { renderDeepOrbits } from '../customOrbitGpu.mjs'
import { FxP } from '../fxp.mjs'
import { MandelbrotCustom } from '../mandelbrotCustom.mjs'
import { makeOrbitTrapColorFn, OrbitTrapPalette } from '../palette.js'
import { renderRebasedPeriod } from '../rebasedOrbitGpu.mjs'

const w = 24, h = 16

function view(iterationFunction, center, bits, maxIter, extra = {}, precision = 192) {
  const at = (v) => BigInt(Math.round(v * 2 ** 50)) << BigInt(precision - 50), half = 1n << BigInt(precision - bits)
  const corner = (side) => center.map((v) => new FxP(at(v) + side * half, precision))
  return {
    w, h, frameWidth: w, frameHeight: h, xOffset: 0, yOffset: 0, maxIter, escapeRadius: 4, smooth: true, supersampling: 0,
    fractalType: 'custom', iterationFunction, z0: [0, 0], z0Real: 0, z0Imag: 0, precision, requiredPrecision: bits + 5,
    frameTopLeft: corner(-1n), frameBottomRight: corner(1n), ...extra,
  }
}
const period = { periodRotation: 0, showPeriodLabels: true }
const running = () => false
const drawOnCpu = (task) => new MandelbrotCustom({ shouldStop: running }).process(task)

// デバイスを渡さないので、画素ごとの計算へ進めば失敗する。
test('画面全体が同じ周期になる画角は、画素ごとに計算せず CPU と同じ周期を返す', async () => {
  const history = 'z*z + c + 0.05*zAt(n/3)*zDelay(2)'
  for (const [formula, center, bits, maxIter, expected] of [
    ['z^2 + c', [-0.1, 0.1], 60, 400, 1],
    ['z^2 + c', [-1, 0.05], 60, 400, 2],
    ['z^4 + 0.3*z^2 + c', [0.1, 0.1], 100, 400, 1],
    [history, [-0.1, 0.1], 100, 600, 1],
    ['z*z + c + 0.1*sin(n)*zDelay(2)', [-0.1, 0.1], 100, 600, 0],
  ]) {
    const task = view(formula, center, bits, maxIter, period)
    const result = await renderRebasedPeriod(null, task, running)
    assert.deepEqual(new Set(result.orbitPeriods), new Set([expected]), formula)
    assert.deepEqual([...result.orbitPeriods], [...(await drawOnCpu(task)).orbitPeriods], formula)
    assert.deepEqual([...result.rgba.slice(0, 4)], [...result.rgba.slice(-4)])
    assert.equal(result.rgba[3], 255)
  }
})

test('短い周期へ遅く収束する途中の画角は、画素ごとの判定に任せる', async () => {
  // 一周で約 -0.995 倍に縮み、2,800 反復では 2 反復の間隔だけが許容差を下回る。
  await assert.rejects(renderRebasedPeriod(null, view('z^2 + c', [-0.745, 0], 60, 2800, period), running), TypeError)
})

test('通常配色も、全画素が内側と分かる画角では画素ごとに計算しない', async () => {
  for (const formula of ['z^2 + c', 'z*z + 0.5/(c + 3)', 'z*z + c + 0.1*sin(n)*zDelay(2)']) {
    const task = view(formula, [-0.1, 0.1], 60, 400)
    const { values, signs } = await renderCustomDeepGpu(null, task, running)
    const cpu = await drawOnCpu(task)
    assert.deepEqual([...values], [...cpu.values], formula)
    assert.deepEqual([...signs], [...cpu.signs], formula)
    assert.deepEqual(new Set(values), new Set([2]), formula)
    // 終点の座標も求める描画は省けない。
    await assert.rejects(renderCustomDeepGpu(null, { ...task, readEscapeZ: true }, running), TypeError, formula)
  }
})

test('軌道の配色は、色だけが要り全画素が内側なら、軌道を集計しない', async () => {
  const palette = new OrbitTrapPalette('test', 'test', { mode: 'tia' }, makeOrbitTrapColorFn('tia_triangle'), { inSetColor: [9, 8, 7] })
  const paint = ({ values, otData }) => {
    const rgba = new Uint8ClampedArray(4 * w * h)
    palette.renderPixels(rgba, null, values, null, null, null, false, null, null, otData)
    return [...rgba]
  }
  for (const trapSpec of [{ mode: 'tia' }, { mode: 'capture_first', shape: 'cross', tx: 0, ty: 0, threshold: 1 }]) for (const supersampling of [0, 2]) {
    const task = view('z^2 + c', [-0.1, 0.1], 60, 400, { trapSpec, supersampling }), name = `${trapSpec.mode} ${supersampling}`
    const result = await renderDeepOrbits(null, { ...task, colorOnly: true }, running), cpu = await drawOnCpu(task)
    assert.equal(result.uniform, true, name)
    assert.deepEqual([...result.values], [...cpu.values], name)
    assert.deepEqual(paint(result), paint(cpu), name)
    assert.deepEqual(paint(result).slice(0, 4), [9, 8, 7, 255], name)
    // 軌道の値を読む呼び出しと、脱出する画素を含みうる画角では省けない。
    await assert.rejects(renderDeepOrbits(null, task, running), TypeError, name)
    await assert.rejects(renderDeepOrbits(null, { ...view('z^2 + c', [-2, 0], 60, 400), trapSpec, supersampling, colorOnly: true }, running), TypeError, name)
  }
})

test('脱出する画素を含みうる画角と収束式は、画素ごとに計算する', async () => {
  // 集合の先端では、参照が残っても隣の画素との差が広がり続ける。
  await assert.rejects(renderCustomDeepGpu(null, view('z^2 + c', [-2, 0], 60, 400), running), TypeError)
  await assert.rejects(renderCustomDeepGpu(null, view('z^2 + c', [0.25, 0], 20, 3000), running), TypeError)
  // 比較で値が跳ぶ式と、画素の間隔が倍精度では 0 になる倍率。
  await assert.rejects(renderCustomDeepGpu(null, view('iflt(Re(z)+3,0,5,0.5*z+c)', [-0.1, 0.1], 60, 400), running), TypeError)
  await assert.rejects(renderCustomDeepGpu(null, view('z^2 + c', [-0.1, 0.1], 1100, 400, {}, 1200), running), TypeError)
  // 参照がちょうど収束の境目にある収束式。隣の画素は先に収束する。
  for (const maxIter of [99, 100, 101])
    await assert.rejects(renderCustomDeepGpu(null, view('converge(z+c, 0.9*z, z, 1e-5)', [1.00001e-5 / 0.9 ** 100, 0], 20, maxIter, { escapeRadius: 64 }), running), TypeError)
})

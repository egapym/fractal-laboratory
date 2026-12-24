import assert from 'node:assert/strict'
import test from 'node:test'
import { CustomDeepZoom } from '../customDeepZoom.mjs'
import { parameterOnly } from '../customDeltaShader.mjs'
import { fixedFormula } from '../customFixedFormula.mjs'
import { deltaProgram, makeDelta, perturbationProgram } from '../customPerturbation.mjs'
import { functionPresets } from '../functionPresets.mjs'
import { FxP } from '../fxp.mjs'
import { canRenderPaired } from '../pairedDirectGpu.mjs'
import { splitPair } from '../pairedFloatWgsl.mjs'
import { canRebase, prepareRebase } from '../rebasedPerturbation.mjs'

const stopped = () => false
const PRECISION = 220
const fixed = (value) => BigInt(Math.round(value * 2 ** 60)) << BigInt(PRECISION - 60)

// 演算列から求めた差分を、固定小数点の評価器で 2 点を引いた差と比べる。
function deltaError(formula, z, c, size) {
  const program = deltaProgram(formula)
  assert.ok(program, formula)
  const { evaluate } = fixedFormula(formula, PRECISION)
  const at = (x, y) => evaluate({ z: x, c: y, n: 1, history: [] })
  const [Z, C] = [z, c].map((v) => v.map(fixed))
  const d = [size, -0.7 * size], e = [0.4 * size, 0.9 * size]
  const move = (point, by) => point.map((v, i) => v + BigInt(Math.round(by[i] * 2 ** 160)) * 2n ** BigInt(PRECISION - 160))
  const base = at(Z, C), next = at(move(Z, d), move(C, e))
  const exact = next.map((v, i) => Number(v - base[i]) / 2 ** PRECISION)
  const actual = makeDelta(program)(z, c, d, e, 1, [z, z])
  return Math.hypot(actual[0] - exact[0], actual[1] - exact[1]) / Math.hypot(...exact)
}

test('対数・偏角・べき・剰余・特殊関数の差分は、極小の幅でも高精度の差と一致する', () => {
  for (const formula of [
    'ln(z^2+1) + c*z^2', 'sqrt(z^3) + c', 'z^2.5 + c', 'z^c + c', 'z^(z/c) + c', 'z*z + 0.1*arg(z+c) + c',
    'z*z + 3*mod(c*c, 1+i) - 2', 'exp((z^2 + z) / atanSqrt(c^3))', '0.5*(z+0.5)! + c', 'zeta(z) + c', 'zeta(c) + z',
    'sum(k,1,5,z^k/k) + c', 'poly(z,c,1,0.5,0.25)',
  ]) {
    for (const [z, c] of [[[0.7, 0.4], [0.3, -0.6]], [[-1.3, 0.8], [-0.9, 0.35]]]) {
      for (const size of [2 ** -90, 2 ** -30, 2 ** -12]) {
        const error = deltaError(formula, z, c, size)
        assert.ok(error < 1e-7, `${formula} ${z} ${c} 2^${Math.log2(size)}: ${error}`)
      }
    }
  }
})

test('従来の演算列を使う式は変わらず、特殊関数だけを新しい演算列へ展開する', () => {
  for (const { expr } of functionPresets) {
    const basic = perturbationProgram(expr)
    if (basic) assert.equal(deltaProgram(expr), basic, expr)
  }
  assert.equal(perturbationProgram('z^2.5 + c'), null)
  assert.ok(canRebase(deltaProgram('z^2.5 + c'), 'z^2.5 + c'))
  // 有理数の境界は、展開の途中で倍精度に丸めた定数へ畳み込まない。
  const { ops } = deltaProgram('iflt(Re(z),0.1+0.2,sqrt(z),z^2) + c')
  assert.ok(!ops.some(({ kind, a }) => kind === 'const' && a === 0.1 + 0.2))
})

test('0 のべきは評価器と同じ値にする', () => {
  const step = makeDelta(deltaProgram('z^2.5 + c'))
  const [x, y] = step([0, 0], [0.5, 0.25], [2 ** -20, 0], [0, 0], 0, [[0, 0]])
  assert.ok(Math.abs(x / 2 ** -50 - 1) < 1e-12 && Math.abs(y) < 1e-30)
  const [u, v] = step([2 ** -20, 0], [0.5, 0.25], [-(2 ** -20), 0], [0, 0], 0, [[0, 0]])
  assert.ok(Math.abs(u / -(2 ** -50) - 1) < 1e-12 && v === 0)
})

const newton = 'converge(z+c, (2/3)*z + 1/(3*z^2), z^3-1, 1e-5)'
const frame = (x, y, bits) => {
  const unit = 1n << BigInt(bits), half = unit >> 60n
  const corner = (sign) => [new FxP(BigInt(Math.round(x * 2 ** 40)) * unit / 2n ** 40n + sign * half, bits), new FxP(BigInt(Math.round(-y * 2 ** 40)) * unit / 2n ** 40n + sign * half, bits)]
  return { frameTopLeft: corner(-1n), frameBottomRight: corner(1n), precision: bits, requiredPrecision: 70 }
}
const scene = (iterationFunction, x, y, options = {}) => ({
  w: 32, h: 32, frameWidth: 32, frameHeight: 32, xOffset: 0, yOffset: 0, maxIter: 200, escapeRadius: 4, smooth: true, supersampling: 0,
  fractalType: 'custom', iterationFunction, z0: [0, 0], ...frame(x, y, 160), ...options,
})

test('収束式は初回の式を通した点を先頭とし、残差の余裕がある区間だけをまとめる', () => {
  const deep = new CustomDeepZoom(scene(newton, 0.31, 0.74), stopped, true)
  const [reference] = deep.references
  assert.ok(deep.rebasable && reference.result[4])
  const data = prepareRebase(deep, reference)
  assert.deepEqual(data.seed, [1, 0, 0, 1, 1, 0, 0, 1])
  // 先頭との差は、初期値ではなく 1 点目を基準にする。
  assert.deepEqual(Array.from(data.table.slice(2, 4)), [0, 0])
  // 残差は最後の点だけが許容値を下回る。
  const residual = (n) => Math.hypot(data.table[data.residuals * 4 + 2 * n], data.table[data.residuals * 4 + 2 * n + 1])
  for (let n = 1; n < data.last; n++) assert.ok(residual(n) > 1e-5, String(n))
  assert.ok(residual(data.last) <= 1e-5)
  // CPU では残差を調べない差分計算へ進まず、画素ごとに直接求める。
  const cpu = new CustomDeepZoom(scene(newton, 0.31, 0.74), stopped)
  assert.deepEqual(cpu.sample(3, 5), cpu.direct(3, 5))
})

test('項数を固定した特殊関数は、近似の範囲を外れた参照では使わない', () => {
  const inside = new CustomDeepZoom(scene('zeta(z)+c', 0.2, 0.3), stopped, true)
  assert.ok(prepareRebase(inside, inside.references[0]))
  // 虚部が大きいと固定した項数では収束しない。
  const outside = new CustomDeepZoom(scene('zeta(z+200*i)+c', 0.2, 0.3), stopped, true)
  assert.equal(prepareRebase(outside, outside.references[0]), null)
})

test('c だけで決まる部分式を反復の外へ出し、分岐と折り返しは残す', () => {
  const held = parameterOnly(deltaProgram('zeta(c) + z'))
  assert.equal(held.needed.length, 2)
  assert.equal(parameterOnly(deltaProgram('z^2 + c')), null)
  const program = deltaProgram('z*z + 3*mod(c*c, 1+i) + 1/(c*c*c+2)')
  const { fixed: movable } = parameterOnly(program)
  program.ops.forEach(({ kind }, k) => { if (kind === 'fract') assert.equal(movable[k + 4], false) })
})

test('参照なしの直接計算は、組の精度に収まる倍率と短い履歴だけに使う', () => {
  const task = (iterationFunction, requiredPrecision) => ({ iterationFunction, requiredPrecision, fractalType: 'custom' })
  assert.ok(canRenderPaired(task('z*z + c + 0.2*zDelay(5)', 46)))
  assert.ok(canRenderPaired(task('rotate(c,-n)*(z+1/z)', 40)))
  assert.equal(canRenderPaired(task('z*z + c + 0.2*zDelay(5)', 47)), null)
  assert.equal(canRenderPaired(task('z*z + c + 0.2*zDelay(100)', 40)), null)
  assert.equal(canRenderPaired(task('z*z + c + 0.1*zDelay(n/2)', 40)), null)
  assert.equal(canRenderPaired(task(newton, 40)), null)
  for (const value of [0.1, -Math.PI, 1e-30, 12345.6789]) {
    const [high, low] = splitPair(value)
    assert.equal(Math.fround(high), high)
    assert.ok(Math.abs(high + low - value) <= Math.abs(value) * 2 ** -47)
  }
})

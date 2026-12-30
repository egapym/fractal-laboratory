import assert from 'node:assert/strict'
import test from 'node:test'
import { CustomDeepZoom } from '../customDeepZoom.mjs'
import { deltaShader, parameterOnly } from '../customDeltaShader.mjs'
import { fixedFormula } from '../customFixedFormula.mjs'
import { deltaProgram, kernelProgram, makeDelta, makeDeltas, perturbationProgram } from '../customPerturbation.mjs'
import { functionPresets } from '../functionPresets.mjs'
import { FxP } from '../fxp.mjs'
import { canRenderPaired } from '../pairedDirectGpu.mjs'
import { splitPair, staysPaired } from '../pairedFloatWgsl.mjs'
import { canRebase, prepareRebase } from '../rebasedPerturbation.mjs'
import { rebasedShader } from '../rebasedPerturbationGpu.mjs'

const stopped = () => false
const PRECISION = 220
const fixed = (value) => BigInt(Math.round(value * 2 ** 60)) << BigInt(PRECISION - 60)

// 演算列から求めた差分を、固定小数点の評価器で 2 点を引いた差と比べる。
function deltaError(formula, z, c, size, terms) {
  const program = deltaProgram(formula, terms)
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

test('項数を増やしたゼータの差分は、虚部が項数の数倍でも正しい', () => {
  // 補正の段数が 6 のままだと、96 項では虚部 350 で 7e-5 ずれる。
  for (const [y, terms] of [[40, 24], [350, 96]])
    for (const size of [0.2, 1e-6]) {
      const error = deltaError('zeta(z) + c', [0.5, y], [0.1, 0.2], size, terms)
      assert.ok(error < 1e-8, `${y} ${terms} ${size}: ${error}`)
    }
})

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

test('複数の点をまとめて進めた差分は、一点ずつ進めた差分とビット単位で一致する', () => {
  const formulas = [
    ...functionPresets.map(({ expr }) => expr), 'z^2.5 + c', '3*mod(c*c, 1+i) + 0.4*z', 'iflt(Re(z),0,z*z+c,z*z-c) + 0.1*|Re(z)|',
    '0.5*z + c + 0.2*zDelay(2)', '0.5*z + c + 0.1*zDelay(n/2) + 0.1*zAt(1)', 'z*z + c + 0.01*sin(n*z)',
  ]
  const points = [[1e-9, -3e-9], [-0.4, 0.3], [0.31, -0.02], [2e-3, 5e-4], [0, 0]]
  const c = [-0.4, 0.35], shift = points.map(([x, y]) => [y / 2, x])
  const columns = (list) => [0, 1].map((i) => Float64Array.from(list, (v) => v[i]))
  let checked = 0
  for (const formula of formulas) {
    const program = deltaProgram(formula)
    if (!program) continue
    const orbit = [[0.31, 0.22]], single = points.map(() => makeDelta(program)), many = makeDeltas(program, points.length)
    // 渡した配列へ書いても、同じ値を返す。
    const reused = makeDeltas(program, points.length), spare = columns(points)
    let each = points, all = columns(points)
    const dc = columns(shift)
    for (let n = 0; n < 8; n++) {
      each = each.map((d, k) => single[k](orbit[n], c, d, shift[k], n, orbit))
      const before = all
      all = many(orbit[n], c, all, dc, n, orbit)
      assert.equal(reused(orbit[n], c, before, dc, n, orbit, spare), spare)
      assert.deepEqual(spare, all, `${formula} ${n}`)
      orbit.push(single[0].value())
      assert.deepEqual(each, points.map((_, k) => all.map((part) => part[k])), `${formula} ${n}`)
    }
    checked++
  }
  assert.ok(checked > 40, String(checked))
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
  for (const gpu of [true, false]) {
    // 虚部が大きいと標準の項数では収束しないので、固定小数点の軌道と合うまで項数を増やす。
    const grown = new CustomDeepZoom(scene('zeta(z+200*i)+c', 0.2, 0.3), stopped, gpu)
    assert.ok(grown.program.terms > inside.program.terms)
    if (gpu) assert.ok(prepareRebase(grown, grown.references[0]))
    // 上限の項数でも合わない級数は使わず、局所モデルか画素ごとの計算へ進む。
    const outside = new CustomDeepZoom(scene('zeta(z+5000*i)+c', 0.2, 0.3), stopped, gpu)
    assert.ok(!outside.program?.special && !outside.rebasable)
    for (const deep of [grown, outside])
      for (const [x, y] of [[0, 0], [5, 9]]) assert.deepEqual(deep.sample(x, y)[0], deep.direct(x, y)[0])
  }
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
  assert.equal(canRenderPaired(task('zeta(z) + c/(n+1)', 40)), null)
  for (const value of [0.1, -Math.PI, 1e-30, 12345.6789]) {
    const [high, low] = splitPair(value)
    assert.equal(Math.fround(high), high)
    assert.ok(Math.abs(high + low - value) <= Math.abs(value) * 2 ** -47)
  }
})

test('途中の値が組の範囲に収まると確かめた式だけ、指数を分けた演算を省く', () => {
  const corner = (size) => [size, size].map((v) => new FxP(BigInt(Math.round(v * 2 ** 20)), 20))
  const bounded = (formula, { size = 2, ...task } = {}) => staysPaired(kernelProgram(deltaProgram(formula)),
    { frameTopLeft: corner(-size), frameBottomRight: corner(size), maxIter: 1e5, escapeRadius: 4, z0: [0, 0], ...task })
  for (const formula of ['z^2 + c', 'z^4 + 0.3*z^2 + c', '(|Re(z)| - i*|Im(z)|)^2 + c', 'sin(z) + c', 'cos(z) + c', 'z^2.5 + c', 'z*z + c + 0.2*zDelay(5)', 'c*exp(z)'])
    assert.ok(bounded(formula), formula)
  // 0 に近い値での除算、偏角、大きな指数、収束式は、範囲を越えないとは言えない。
  for (const formula of ['z^2 + c/z', 'tan(z) + c', 'z^c + c', 'exp(90*z) + c', 'exp(z^4) + c', '(z+3)^60 + c', newton])
    assert.ok(!bounded(formula), formula)
  // 同じ式でも、脱出円、画面、始点、固定した c が大きければ省かない。
  for (const task of [{ escapeRadius: 1e8 }, { size: 1e8 }, { z0Real: 1e8 }, { juliaIm: -1e8 }]) assert.ok(!bounded('z^4 + c', task), Object.keys(task)[0])
  const shader = (bounded) => rebasedShader(deltaProgram('sin(z) + c'), { hasTable: false, period: 256, converging: true, exact: true, bounded })
  assert.match(shader(false), /pairAdvanceWide/)
  assert.doesNotMatch(shader(true), /pairAdvanceWide|\bq(Add|Mul|Fit)\(/)
})

test('履歴を読む式でも、c だけで決まる値は宣言した後に使う', () => {
  for (const formula of [
    '0.61*z+0.13*zDelay(n/2)+0.25*cos(8*c)+c', '0.6*z+0.05*zAt(n/2)+0.1*exp(c)+c', '0.4*z*z+0.1*zDelay(n/3)*(0.2*sin(6*c)+0.1*exp(c))+c',
  ]) {
    const program = kernelProgram(deltaProgram(formula))
    assert.ok(program.ops.some(({ kind }) => kind === 'read'), formula)
    const shader = deltaShader(program, 0, false, false, 0, true)
    const [, body] = shader.match(/fn holdParameter\([^)]*\)\{([\s\S]*?\n\s*\{let v2=actual[\s\S]*?\}\s*\})/) ?? []
    assert.ok(body, formula)
    // 差分用と実座標用のブロックは、互いの変数を参照できない。
    for (const block of body.split(/(?=\{let v2=)/).filter((part) => part.includes('let v2='))) {
      const declared = new Set()
      for (const line of block.split(';')) {
        const [, name, value] = line.match(/let (\w+)\s*(?::\s*f32)?\s*=([\s\S]*)/) ?? [null, null, line]
        for (const [used] of value.matchAll(/\b[vd]\d+\b/g)) assert.ok(declared.has(used), `${formula}: ${used}`)
        if (name) declared.add(name)
      }
    }
  }
})

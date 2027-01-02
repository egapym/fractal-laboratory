// 吸引域の形と乗数を画面で一度だけ求め、画素の内側を決める処理の検査。軌道を直接進めた結果、または乗数の式と照合する。
import assert from 'node:assert/strict'
import test from 'node:test'
import { addFamily, buildFamily, buildRates, familiesFor, startsAtSoleCritical } from '../basinShape.mjs'
import { deltaProgram, kernelProgram } from '../customPerturbation.mjs'
import { basinValues, findBasins } from '../gpuBasin.mjs'
import { followOrbits } from '../orbitCapture.mjs'
import { compileOrbit, ESCAPED, ORBIT, RESTED } from '../orbitWasm.mjs'

const program = (formula) => kernelProgram(deltaProgram(formula)), never = () => false
const BAILOUT = 16
// z²+c の、周期 1 と周期 2 の乗数が λ になる c。
const firstAt = ([x, y]) => [(x - (x * x - y * y) / 2) / 2, (y - x * y) / 2], secondAt = ([x, y]) => [x / 4 - 1, y / 4]
const polar = (turns, size) => [size * Math.cos(2 * Math.PI * turns), size * Math.sin(2 * Math.PI * turns)]
// 周期点のまわりの小さな円。形を求める処理の出発点にする。
const seed = (period, [re, im]) => {
  // 周期 1 は z²-z+c=0、周期 2 は z²+z+c+1=0 の解。
  const sign = period === 1 ? 1 : -1, [a, b] = period === 1 ? [1 - 4 * re, -4 * im] : [-3 - 4 * re, -4 * im]
  const size = Math.hypot(a, b), u = Math.sqrt((size + a) / 2), v = (Math.sign(b) || 1) * Math.sqrt((size - a) / 2), hx = new Float64Array(64)
  hx[1] = 0.02
  return { period, a: (sign - u) / 2, b: -v / 2, n: 64, hx, hy: new Float64Array(64) }
}

test('only formulas that start at their sole critical point are decided by the multiplier alone', () => {
  const view = { start: [0, 0], center: [0.1, 0.2], reach: 1e-6 }
  const check = (formula, start = [0, 0], bailout = BAILOUT) => startsAtSoleCritical(program(formula), compileOrbit(program(formula)), { ...view, start }, bailout)
  for (const formula of ['z^2 + c', 'z^3 + c', 'z^4 + c', 'z^5 + c']) assert.equal(check(formula), true, formula)
  assert.equal(check('c*z*(1-z)', [0.5, 0], 1e4), true)
  assert.equal(check('c*z^2 + 1', [0, 0], 1e4), true)
  // 臨界点が二つ以上ある式、初期値が臨界点でない式、多項式でない式、正則でない式。
  for (const formula of ['z^3 + c*z', 'z^2 + z + c', 'c*z*(1-z)', 'exp(z) + c', 'z^2/(1+z^3) + c', 'conj(z)^2 + c', 'z^4 + 0.001*z + c']) assert.equal(check(formula), false, formula)
  assert.equal(check('z^2 + c', [1e-6, 0]), false)
  // 引き寄せられる軌道でも、小さな脱出半径なら脱出と数える。
  assert.equal(check('z^2 + c', [0, 0], 1), false)
})

test('multipliers interpolated over a view match the exact ones', () => {
  const formula = program('z^2 + c'), kernel = compileOrbit(formula)
  for (const [at, period] of [[firstAt, 1], [secondAt, 2]]) {
    for (const reach of [1e-9, 1e-6, 1e-4]) {
      const center = at(polar(0.381, 1)), inside = at(polar(0.381, 1 - 1e-6)), shape = seed(period, inside)
      const rates = buildRates(kernel, inside, BAILOUT, period, shape, center, Math.max(reach, 2e-6))
      assert.ok(rates, `${period} ${reach}`)
      for (let k = 0; k < 400; k++) {
        const r = rates.reach * Math.sqrt((k + 0.5) / 400), c = [center[0] + r * Math.cos(2.4 * k), center[1] + r * Math.sin(2.4 * k)]
        // 1-√(1-4c) と 4(c+1)。
        const [a, b] = [1 - 4 * c[0], -4 * c[1]], h = Math.hypot(a, b), u = Math.sqrt((h + a) / 2), v = Math.sign(b) * Math.sqrt((h - a) / 2)
        const exact = period === 1 ? [1 - u, -v] : [4 * (c[0] + 1), 4 * c[1]], [x, y] = rates.multiplier(c)
        assert.ok(Math.hypot(x - exact[0], y - exact[1]) <= rates.pull, `${period} ${reach} ${Math.hypot(x - exact[0], y - exact[1])} ${rates.pull}`)
        if (Math.hypot(...exact) >= 1) assert.equal(rates.covers(c), false)
      }
    }
  }
})

test('a disk that holds a branch point gives no multiplier', () => {
  const kernel = compileOrbit(program('z^2 + c')), c = [0.2499, 1e-5]
  assert.equal(buildRates(kernel, c, BAILOUT, 1, { a: 0.49, b: 0 }, [0.25, 0], 1e-3), null)
})

test('a basin shape shared by a view agrees with the orbits', () => {
  // 臨界点から始まらない式と初期値でも、形を使う判定は軌道の行き先だけで決まる。
  for (const [formula, start, at, period] of [['z^2 + c', [0.01, 0.02], firstAt, 1], ['z^2 + c', [0.01, 0.02], secondAt, 2], ['z^2 + c', [0, 0], firstAt, 1]]) {
    const ops = program(formula), kernel = compileOrbit(ops), center = at(polar(0.381966, 1 - 2e-5)), reach = 2e-6, shape = seed(period, center)
    const family = buildFamily(kernel, center, BAILOUT, shape.period, shape, center, reach)
    assert.ok(family, formula)
    let held = 0, out = 0
    for (let k = 0; k < 60; k++) {
      const r = reach * Math.sqrt((k + 0.5) / 60), c = [center[0] + r * Math.cos(2.4 * k), center[1] + r * Math.sin(2.4 * k)], [p, q] = family.multiplier([...c])
      // 領域の点は、いつまでも領域に留まる。外の点は含めない。
      const { words, run } = kernel
      words.fill(0)
      words.set([...start, ...c, BAILOUT])
      run(2 ** 18)
      assert.equal(words[ORBIT.STATE], 0)
      const point = [words[ORBIT.X], words[ORBIT.Y]]
      assert.ok(Math.hypot(p, q) < 1 && family.covers(c))
      // 周期点から外れた位相にある軌道も、一周期のうちに領域へ入る。
      if (family.captures(...point, c)) {
        while (!family.holds(words[ORBIT.X], words[ORBIT.Y], c)) run(1)
        held++
        for (let n = 0; n < 50; n++) {
          run(family.period * 97)
          assert.ok(family.holds(words[ORBIT.X], words[ORBIT.Y], c))
        }
      }
      if (!family.holds(1.5, 1.5, c)) out++
    }
    assert.ok(held > 50, `${formula} ${held}`)
    assert.equal(out, 60)
  }
})

test('sharing the shape changes no result of followOrbits', () => {
  for (const [formula, start, center, reach, bailout, kind] of [
    ['z^2 + c', [0, 0], firstAt(polar(0.00107, 1)), 3e-7, 16, 'rate'],
    ['z^2 + c', [0.01, 0.02], firstAt(polar(0.00107, 1)), 3e-8, 16, 'shape'],
    ['z^2 + c', [0, 0], firstAt(polar(0.381966, 1)), 1e-5, 16, 'rate'],
    ['z^2 + c', [0, 0], secondAt(polar(0.381966, 1)), 1e-5, 16, 'rate'],
    ['z^2 + c', [0.01, 0.02], firstAt(polar(0.381966, 1)), 1e-5, 16],
    // w = z² の周期 1 に当たる z³+c の縁。z = ρe^(iθ)、3z² = λ、c = z - z³。
    ['z^3 + c', [0, 0], (([x, y]) => [x - x ** 3 + 3 * x * y * y, y - 3 * x * x * y + y ** 3])(polar(0.19, 3 ** -0.5)), 1e-5, 16, 'rate'],
    ['exp(z) + c', [0, 0], (([x, y]) => [Math.log(1) - x, 2 * Math.PI * 0.381966 - y])(polar(0.381966, 1)), 1e-5, 1e4],
  ]) {
    const ops = program(formula), go = (view) => {
      const orbits = Array.from({ length: 96 }, (_, k) => {
        // 大半を縁のそばに置く。
        const r = reach * ((k + 0.5) / 96) ** 2
        return { x: start[0], y: start[1], n: 0, c: [center[0] + r * Math.cos(2.4 * k), center[1] + r * Math.sin(2.4 * k)] }
      })
      followOrbits(ops, orbits, { bailout, max: 2 ** 22, limit: 2 ** 22, analytic: true, view }, never)
      return orbits
    }
    const plain = go(null), shared = go({ start, center, reach }), known = familiesFor(compileOrbit(ops), bailout, { start, center, reach })
    // 初期値がただ一つの臨界点なら、乗数だけの判定が使われる。中立に近い画素が残る画面では、領域の形が使われる。
    if (kind) assert.equal(!!known.list[0]?.curves, kind === 'shape', `${formula} ${start} ${kind}`)
    shared.forEach(({ state, n }, k) => {
      assert.equal(state, plain[k].state, `${formula} ${start} ${k}`)
      if (state === ESCAPED) assert.equal(n, plain[k].n)
    })
    assert.ok(shared.some(({ state }) => state === RESTED), formula)
  }
})

test('the page finds the same shapes without WebAssembly and packs them for the GPU', () => {
  for (const [start, curves] of [[[0, 0], false], [[0.01, 0.02], true]]) {
    const center = firstAt(polar(0.00107, 1 - 1e-6)), view = { center, reach: 2e-10 }
    const [basin] = findBasins('z^2 + c', program('z^2 + c'), { view, bailout: BAILOUT, limit: 1e7, place: (k, count) => ({ z: start, c: [center[0] + view.reach * (k / count - 0.5), center[1]] }) })
    assert.ok(basin.covers(center))
    assert.equal(!!basin.curves, curves)
    const values = basinValues([basin], center), row = 4 * values[4]
    assert.equal(values.length % 4, 0)
    assert.equal(values[row + 12 + 2], curves ? 0 : 1)
    assert.ok(values.every(Number.isFinite))
  }
})

test('giving up on shapes is remembered per view', () => {
  const ops = program('z^2 + c'), kernel = compileOrbit(ops), view = { start: [0.1, 0], center: [0.25, 0], reach: 0.5 }, known = familiesFor(kernel, BAILOUT, view)
  for (let k = 0; k < 10; k++) addFamily(known, kernel, [3, 3], BAILOUT, { period: 1, a: 0, b: 0, n: 64, hx: new Float64Array(64), hy: new Float64Array(64) }, view, ops)
  assert.equal(known.list.length, 0)
  assert.equal(familiesFor(kernel, BAILOUT, view), known)
  assert.notEqual(familiesFor(kernel, BAILOUT, { ...view, reach: 0.25 }), known)
})

// 相似形の中を z^d + c の面に直して調べる計算を、浅い面の既知の核と、一反復ずつの全桁の軌道で確かめる。
import assert from 'node:assert/strict'
import test from 'node:test'
import { coilOf, makeTool, searchShown, unroll } from '../coiledOrbit.mjs'
import { fixedFormula } from '../customFixedFormula.mjs'
import { rescale, runHere } from '../cyclePassage.mjs'
import { findNearestNucleus, findNuclei, logOf } from '../nucleusSearch.mjs'
import { TRAP_MODE, TRAP_SHAPE } from '../orbitTrap.mjs'
import { summarizeLap, trapMeasure } from '../rebasedTrap.mjs'
import { escapeCount, floats, nucleusWithin, returnMap } from '../renormalizedOrbit.mjs'

const number = floats(256)
const at = (x, y = 0) =>
  number.read(
    [x, y].map((v) => BigInt(Math.round(v * 2 ** 50))),
    50,
  )
const plain = (a) => number.write(a, 60).map((v) => Number(v) * 2 ** -60)
const sizeOf = (z, bits) => Math.max(...z.map((v) => logOf(v, bits)))

test('values with a separate exponent keep their precision at any size', () => {
  const tiny = { m: at(0.7, -0.4).m, e: -5e6 },
    a = at(1.5, 0.25)
  assert.deepEqual(
    plain(number.over(number.mul(tiny, a), tiny)).map((v) => Math.round(v * 2 ** 40)),
    [1.5, 0.25].map((v) => v * 2 ** 40),
  )
  assert.equal(number.plus(a, tiny), a)
  assert.equal(number.plus(a, number.minus(a)).e, -Infinity)
  assert.ok(Math.abs(number.log(number.power(tiny, 3)) - 3 * number.log(tiny)) < 1e-6)
})

test('the smallest period in a disc is found in the plane of z^d + c', () => {
  for (const [degree, near, period, exact] of [
    [2, [-1.02, 0.01], 2, [-1, 0]],
    [2, [-1.7548, 0.0001], 3, [-1.7548776662466927, 0]],
    [2, [-0.1226, 0.7449], 3, [-0.12256116687665361, 0.7448617666197442]],
    [3, [0.01, 0.99], 2, [0, 1]],
  ]) {
    const found = nucleusWithin(number, degree, at(...near), -4, 1000)
    assert.equal(found?.period, period)
    for (const [i, v] of plain(found.c).entries())
      assert.ok(Math.abs(v - exact[i]) < 1e-15, `${v} instead of ${exact[i]}`)
    assert.equal(found.returns.length, period - 1)
  }
  assert.equal(nucleusWithin(number, 2, at(1, 1), -4, 1000), null)
  // 脱出半径 8 を越えるまでの回数。
  assert.equal(escapeCount(number, 2, at(-1), 50), 50)
  const count = escapeCount(number, 2, at(0.3, 0.6), 500)
  let [x, y, n] = [0.3, 0.6, 1]
  for (; Math.max(Math.abs(x), Math.abs(y)) < 8 && n < 500; n++) [x, y] = [x * x - y * y + 0.3, 2 * x * y + 0.6]
  assert.ok(Math.abs(count - n) <= 1, `${count} instead of ${n}`)
})

for (const [formula, digits, seed, spot] of [
  ['z^2+c', 4200, 1, [-1.7548, 0.0001]],
  ['z^3+c', 2300, 2, [0.0571, 1.2028]],
])
  test(`the nearest copy inside a deep copy of ${formula} returns to the start`, () => {
    const start = [0, 0],
      copy = findNuclei({ formula, z0: start, depth: digits * Math.log2(10), seed, approach: 8, later: true }).next()
        .value,
      { c, bits } = copy.work ? runHere(copy.work()) : copy,
      coil = coilOf({ formula, start, c, bits })
    const { number: inside, unit, degree } = returnMap(makeTool(formula, start), coil, 256, unroll)
    const target = inside.over(
        inside.read(
          spot.map((v) => BigInt(Math.round(v * 2 ** 50))),
          50,
        ),
        unit,
      ),
      center = inside.write(target, bits).map((v, i) => v + c[i]),
      view = inside.log(unit) + 7
    assert.equal(degree, Number(formula[2]))
    const found = runHere(
      searchShown({ formula, start, center, bits, depth: view, known: coil }, 1, findNearestNucleus),
    )
    // 浅い面の同じ場所にある相似形と、周期がそろう。
    const shallow = findNearestNucleus({
      formula,
      center: spot.map((v) => BigInt(Math.round(v * 2 ** 50)) << 78n),
      bits: 128,
      depth: 7,
    })
    assert.ok(shallow.period > 1)
    assert.equal(found.period, shallow.period * coil.period)
    const wide = found.bits + 128,
      { evaluate } = fixedFormula(formula, wide),
      parameter = rescale(found.c, found.bits, wide)
    let z = [0n, 0n]
    for (let n = 0; n < found.period; n++) z = evaluate({ z, c: parameter, n: 0, history: [] })
    // 始点から見た相似形の大きさより、十分に近くへ戻る。
    assert.ok(sizeOf(z, wide) < -found.depth / degree - 30, `Returns to 2^${sizeOf(z, wide)}`)
  })

test('one turn of a repeated cycle sums up the same trap values as the single points', () => {
  const points = [
      [0.1, 0.2],
      [-0.5, 0.3],
      [0.9, -0.7],
    ],
    c = [0.1, 0.2],
    trap = { shape: TRAP_SHAPE.POINT, threshold: 10 }
  const lap = (mode) => summarizeLap({ ...trap, mode }, 3, (k) => points[k], c)
  const distances = points.map(([x, y]) => trapMeasure({ ...trap, mode: TRAP_MODE.DISTANCE_CLOSEST }, c)(x, y))
  const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, `${a} instead of ${b}`)
  const average = lap(TRAP_MODE.DISTANCE_AVERAGE)
  close(
    average[4],
    distances.reduce((a, b) => a + b, 0),
  )
  close(average[0], 3)
  close(lap(TRAP_MODE.DISTANCE_CLOSEST)[4], Math.min(...distances))
})

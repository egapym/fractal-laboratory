// ゆっくり進む区間をまとめた多項式を、一反復ずつの計算と比べる。
import assert from 'node:assert/strict'
import test from 'node:test'
import { compileIterationFunction } from '../customFunctionParser.mjs'
import { buildPassage, crossTile, findPassage, passageValues } from '../slowPassage.mjs'

const scatter = (k, by) => ((k + 0.5) * by) % 1 - 0.5
// 画面を、中心 c、半分の幅 half で表す。
function prepare(formula, start, c, half, options) {
  const place = (k) => ({ z: start, c: [c[0] + 2 * half * scatter(k, 0.6180339887), c[1] + 2 * half * scatter(k, 0.7548776662)] })
  return buildPassage(formula, { start, c, view: 1.5 * half, bailout: 16, limit: 100000, pixels: 500000, place, ...options })
}
const run = (formula, z, c, count) => {
  const next = compileIterationFunction(formula)
  for (let n = 0; n < count; n++) z = [...next(...z, ...c, n)]
  return z
}
const views = [
  ['z^2 + c', [0, 0], [0.2500113052, 6.32e-8], 2e-8],
  ['z^3 + c', [0, 0], [2 / 3 / Math.sqrt(3) + 1.13e-5, 6e-8], 4e-9],
  ['c*z*(1-z)', [0.5, 0], [1267625257133194566317150673305 / 2 ** 100, 8493217464703996764437558067 / 2 ** 100], 4e-9],
  // 初期値からの軌道は区間の途中から始まるので、入口は画素の軌道から見つける。
  ['exp(z) + c', [0, 0], [-0.9999886623745678, 3.13e-8], 4e-9],
]

for (const [formula, start, c, half] of views) {
  test(`${formula} の区間の写像は、一反復ずつの計算と一致する`, () => {
    const passage = prepare(formula, start, c, half)
    assert(passage, '写像を作れない')
    const { tiles, reach, heading, span, step, radius, spread } = passage
    assert(tiles.length >= 3 && span >= 256)
    for (const [k, tile] of tiles.entries()) {
      for (let i = 0; i < 12; i++) {
        const [along, across] = [2 * reach * scatter(i, 0.569840291), 2 * reach * scatter(i, 0.7548776662)]
        const u = [along * heading[0] - across * heading[1], along * heading[1] + across * heading[0]]
        const w = [2 * half * scatter(i + k, 0.6180339887), 2 * half * scatter(i + k, 0.3141592)]
        const truth = run(formula, [tile.point[0] + u[0], tile.point[1] + u[1]], [c[0] + w[0], c[1] + w[1]], span)
        const value = crossTile(tile, u.map((v) => v / radius), w.map((v) => v / spread))
        assert(Math.hypot(value[0] - truth[0], value[1] - truth[1]) < 2 ** -24 * step, `${k} 番目の写像のずれが大きい`)
      }
    }
  })
}

test('GPU の表は、並びの全写像の位置と係数を指す', () => {
  const passage = prepare(...views[0]), values = passageValues(passage)
  assert.equal(values.length % 4, 0)
  assert(values.every(Number.isFinite))
  passage.tiles.forEach(({ rows, point }, k) => {
    const at = values[12 + k]
    assert(Math.abs(values[4 * at] + values[4 * at + 1] - point[0]) < 1e-14)
    assert.equal(values[4 * at + 11], rows.length)
    const [first, count] = values.slice(4 * (at + 3))
    assert.equal(count, rows[0].length)
    const unit = values[4 * at + 10]
    assert(Math.abs((values[4 * (at + first)] + values[4 * (at + first) + 1]) * unit - rows[0][0][0] * passage.step) < 1e-15)
  })
})

test('ゆっくり進む区間がない画角、通る画素が少ない画角、中断した描画では作らない', () => {
  assert.equal(prepare('z^2 + c', [0, 0], [-0.1, 0.1], 1e-8), null)
  assert.equal(prepare('z^2 + c', [0, 0], [0.3, 0.5], 1e-8), null)
  assert.equal(prepare(...views[0], { pixels: 100 }), null)
  assert.equal(prepare(...views[0], { stopped: () => true }), null)
})

test('多項式で表せない広い画面では、誤差の検査で外れて作らない', () => {
  assert.equal(prepare('z^2 + c', [0, 0], [0.2500113052, 6.32e-8], 1e-5), null)
})

test('周期が 1 より長い区間も、周期を単位に見つける', () => {
  const next = compileIterationFunction('z^2 + c'), orbit = [[0, 0]]
  // 周期 3 の折り目のすぐ外。
  for (let n = 0; n < 4000 && Math.hypot(...orbit.at(-1)) < 4; n++) orbit.push([...next(...orbit.at(-1), -1.75 + 1e-6, 0, n)])
  const found = findPassage(orbit)
  assert.equal(found.period, 3)
  assert.equal(found.span % 3, 0)
})

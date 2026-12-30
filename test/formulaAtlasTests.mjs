import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import test from 'node:test'
import { CustomDeepZoom } from '../customDeepZoom.mjs'
import { fixedFormula } from '../customFixedFormula.mjs'
import { functionPresets } from '../functionPresets.mjs'
import { deltaProgram, kernelProgram } from '../customPerturbation.mjs'
import { hasAtlas, prepareAtlas } from '../formulaAtlas.mjs'
import { fromNumber, toNumber } from '../fxp.mjs'
import { prepareRebase } from '../rebasedPerturbation.mjs'

const NEWTON = 'slope(s) = ((s+0.002)!-(s-0.002)!)/0.004;\nconverge(z+c,res,(z)!-2,z-res/slope(z),2e-5)', BITS = 160
const programOf = (formula) => kernelProgram(deltaProgram(formula))
// 中心の周りに並べた c の、軌道が通るマスを用意する。
function survey(formula, [re, im], half, together = false) {
  const starts = Array.from({ length: 200 }, (_, k) => [[0, 0], [re + half * (((k * 37) % 200) / 100 - 1), im + half * (k / 100 - 1)]])
  return prepareAtlas(programOf(formula), [formula], [re, im], starts, { limit: 400, bailout: 1e6, together, stopped: () => false })
}
// 固定小数点で求めた、z から一反復で進む幅。収束式では、残差を除いた次の点になる。
function stepOf(formula) {
  const { evaluate } = fixedFormula(formula, BITS), c = [0n, 0n]
  return (x, y) => {
    const z = [x, y].map((v) => fromNumber(v, BITS).bigInt), next = evaluate({ z, c, n: 1, history: [] })
    return next.map((v) => toNumber(v, BITS))
  }
}

test('写像の表は、演算が多く、折り目も履歴もない式だけに使う', () => {
  assert.ok(hasAtlas(programOf(NEWTON), false))
  assert.ok(hasAtlas(programOf('(z+0.5)! + c'), false), 'c を足すだけの式')
  assert.ok(!hasAtlas(programOf('(z+c)!'), false) && hasAtlas(programOf('(z+c)!'), true), '画素ごとに写像が変わる式')
  assert.ok(!hasAtlas(programOf('z*z + c'), true))
  assert.ok(!hasAtlas(programOf('(z+0.5)! + zAt(3) + c'), true))
})

test('マスの多項式は、固定小数点の一反復と一致する', () => {
  for (const [formula, center, half] of [[NEWTON, [-0.765, 1.927], 0.05], ['0.5*(z+0.5)! + c', [0.3, 0.4], 0.2]]) {
    const atlas = survey(formula, center, half), step = stepOf(formula), out = [0, 0]
    let worst = 0, checked = 0
    for (const leaf of atlas.leaves.filter(({ x, y, thrown }) => !thrown && Math.hypot(x, y) < 40).slice(0, 60)) for (const [u, v] of [[0.4, -0.3], [-0.2, 0.45]]) {
      const x = leaf.x + u * leaf.h, y = leaf.y + v * leaf.h, [re, im] = step(x, y), move = Math.hypot(re - x, im - y)
      atlas.advance(leaf, x, y, out)
      // 分母が 0 に近い点では、わずかな差も大きな幅で拡大される。
      worst = Math.max(worst, Math.hypot(out[0] - re, out[1] - im) / (Math.hypot(x, y) + move + move * move))
      checked++
    }
    assert.ok(checked >= 16 && worst < 2 ** -36, `${formula}: ${checked} points, 2^${Math.log2(worst)}`)
  }
})

test('実軸について対称な写像は、実軸に近い点の虚部も桁を保って進める', () => {
  const atlas = survey(NEWTON, [-0.765, 1.927], 0.05), step = stepOf(NEWTON), out = [0, 0]
  let checked = 0
  for (const x of [1.98, 2.03, 2.4, 3.2]) for (const y of [1e-9, -1e-13]) {
    const leaf = atlas.find(x, y, true)
    assert.ok(leaf, `(${x}, ${y})`)
    atlas.advance(leaf, x, y, out)
    const [, im] = step(x, y)
    assert.ok(Math.abs(out[1] / im - 1) < 1e-4, `(${x}, ${y}): ${out[1]} / ${im}`)
    checked++
  }
  assert.equal(checked, 8)
})

test('式の分岐にある小さな段差を、多項式でならさない', () => {
  const formula = 'iflt(abs2(z),4,1,1.00000001)*0.5*(z+0.5)! + c', atlas = survey(formula, [0.3, 0.4], 0.2), out = [0, 0]
  let checked = 0
  for (let k = 0; k < 400; k++) {
    const turn = k * 0.0157, size = 2 + (k % 2 ? 1 : -1) * 0.02, x = size * Math.cos(turn), y = size * Math.sin(turn), leaf = atlas.find(x, y, true)
    if (!leaf) continue
    atlas.sample(x, y)
    const [re, im] = atlas.out
    atlas.advance(leaf, x, y, out)
    assert.ok(Math.hypot(out[0] - re, out[1] - im) < 1e-10 * (1 + Math.hypot(re, im)), `(${x}, ${y})`)
    checked++
  }
  assert.ok(checked > 200, `${checked} points`)
})

test('まとめた写像は、一反復ずつ進めた点と一致する', () => {
  const { expr } = functionPresets.find(({ label }) => label === 'Newton · Zeta Zeros'), out = [0, 0]
  // まとめる途中で円周上の点が上書きされると、別の場所の写像ができる。隣のマスがまだない画面で起きやすい。
  const atlas = survey(expr, [-0.721192, 18.163993], 0.1, true), joined = atlas.leaves.filter(({ many }) => many)
  let worst = 0
  for (const { x, y, h, span, many } of joined) for (const [u, v] of [[0.3, 0.2], [-0.35, 0.1], [0.05, -0.4]]) {
    const start = [x + u * h, y + v * h]
    let point = start, re = 0, im = 0
    for (let n = 0; n < span; n++) {
      atlas.advance(atlas.find(...point, false), ...point, out)
      point = [...out]
    }
    for (let k = many.length - 2; k >= 0; k -= 2) [re, im] = [re * u - im * v + many[k], re * v + im * u + many[k + 1]]
    worst = Math.max(worst, Math.hypot(start[0] + re - point[0], start[1] + im - point[1]))
  }
  assert.ok(joined.length > 10 && worst < 2 ** -28, `${joined.length} maps, 2^${Math.log2(worst)}`)
})

test('軌道が数反復で終わる画面と、表を扱えない描画では、表を使わない', () => {
  const atlasOf = (center, mapped = true) => {
    const w = 64, h = 36, corner = (sign) => center.map((value, i) => fromNumber(value + sign * 2 ** -3 * (i ? h / w : 1), 96))
    const deep = new CustomDeepZoom({ fractalType: 'custom', iterationFunction: '0.5*(z+0.5)! + c', w, h, frameWidth: w, frameHeight: h, xOffset: 0, yOffset: 0, smooth: true,
      supersampling: 0, maxIter: 200, escapeRadius: 4, z0: [0, 0], requiredPrecision: 14, precision: 96, frameTopLeft: corner(-1), frameBottomRight: corner(1) }, () => false, true, undefined, true)
    deep.mapped = mapped
    const data = prepareRebase(deep, deep.references[0])
    assert.ok(data)
    return data.atlas
  }
  assert.ok(atlasOf([0.3, 0.4]))
  assert.ok(!atlasOf([3, 1]), '数反復で脱出する画面')
  assert.ok(!atlasOf([0.3, 0.4], false), 'CPU の描画')
})

test('公開ページの CSP が禁じる、文字列からの関数の生成を使わない', () => {
  const root = new URL('../', import.meta.url)
  for (const name of readdirSync(root).filter((name) => /\.m?js$/.test(name) && !name.includes('.min.')))
    assert.doesNotMatch(readFileSync(new URL(name, root), 'utf8'), /\bnew Function\(|\beval\(/, name)
})

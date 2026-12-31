import assert from 'node:assert/strict'
import test from 'node:test'
import { prepareDeltaBuddhabrot } from '../buddhabrotDeltaGpu.mjs'
import { fixedFormula } from '../customFixedFormula.mjs'
import { FxP, fromNumber } from '../fxp.mjs'
import { COLOR_PARAMETERS } from '../rebasedPerturbationGpu.mjs'

const WIDTH = 320, HEIGHT = 200
// シェーダーへ渡す値の並び。区間の表の位置は、描画ごとの値の後に続く。
const SETTINGS = COLOR_PARAMETERS, BASES = SETTINGS + 36, FIRST_LEVEL = 2, UNUSABLE = -(2 ** 27)
const decimal = (text, bits) => {
  const [whole, digits = ''] = text.replace('-', '').split('.')
  const value = (BigInt(whole + digits) << BigInt(bits)) / 10n ** BigInt(digits.length)
  return text.startsWith('-') ? -value : value
}
const bitsFor = (depth) => Math.ceil(depth * 3.33) + 160
// 複素平面の点を中心とする画面。画面の座標では虚部の符号が逆になる。
const screen = ([x, y], depth, bits) => ({
  center: [new FxP(x, bits).toJSON(), new FxP(-y, bits).toJSON()],
  zoom: new FxP((10n ** BigInt(depth)) << BigInt(bits), bits).toJSON(),
})

function prepare(iterationFunction, maxIter, view, sampling = view) {
  const params = { width: WIDTH, height: HEIGHT, iterationFunction, fractalType: 'custom', maxIter, mode: 'buddha', escapeRadius: 4,
    z0Components: 'both', z0Real: 0, z0Imag: 0, center: { x: 0, y: 0 }, zoom: 1, fixedView: view, fixedSampling: sampling }
  const data = prepareDeltaBuddhabrot(params, { width: WIDTH, height: HEIGHT })
  assert(data, `${iterationFunction}: no reference orbit`)
  return data
}

// 区間の途中の点を画面の中心へ運ぶ差分を固定小数点で逆算し、どれも有効半径の外にあることを確かめる。
function checkIntervals({ buffers: { table, settings }, stride, cubic }, iterationFunction, { source, target, depth, bits }) {
  const { evaluate } = fixedFormula(iterationFunction, bits), unit = 1n << BigInt(bits)
  const [exponent, last, levels] = [settings[8], settings[13], settings[16]]
  const scaled = (value, power) => {
    const shift = bits + power - 50, wide = BigInt(Math.round(value * 2 ** 50))
    return shift >= 0 ? wide << BigInt(shift) : wide >> BigInt(-shift)
  }
  const at = (k) => settings[SETTINGS + k], size = (v) => (v < 0n ? -v : v)
  const log2 = (v) => { const digits = v.toString(2); return digits.length - 1 + Math.log2(Number(`0b${digits.slice(0, 50)}`) / 2 ** (Math.min(50, digits.length) - 1)) - bits }
  const c = source.map((v, i) => v - scaled(at(8 + 2 * i), -exponent) - scaled(at(9 + 2 * i), -exponent))
  const orbit = [[0n, 0n]]
  while (orbit.length <= last) orbit.push(evaluate({ z: orbit.at(-1), c, n: orbit.length - 1, history: [] }))
  const half = (2n * unit) / 10n ** BigInt(depth), step = 1n << BigInt(bits >> 2)
  // 差分 d の標本と、そこから各軸へわずかにずらした標本を並べて進め、点ごとに画面の中心までの残りと補正量を求める。
  const trace = (d, sample, m, count, visit) => {
    let lines = [[0n, 0n], [step, 0n], [0n, step]].map((move) => orbit[m].map((v, i) => v + d[i] + move[i]))
    for (let k = 1; k <= count; k++) {
      lines = lines.map((z) => evaluate({ z, c: sample, n: m + k - 1, history: [] }))
      if (visit(k, lines[0], () => {
        const [here, ...sides] = lines, [across, along] = sides.map((z) => z.map((v, i) => v - here[i]))
        const rest = target.map((v, i) => v - here[i]), turn = across[0] * along[1] - along[0] * across[1]
        return turn && [d[0] + (step * (rest[0] * along[1] - along[0] * rest[1])) / turn, d[1] + (step * (across[0] * rest[1] - rest[0] * across[1])) / turn]
      })) return
    }
  }
  // シェーダーは、成分の大きい方に 0.5 を足した log2 を有効半径と比べる。
  const reaches = (d) => { const top = d.map(size).reduce((a, b) => (a > b ? a : b)); return top ? log2(top) + 0.5 : -Infinity }
  let checked = 0, longest = 0
  for (let l = 0; l < levels; l++) {
    const length = 2 ** (l + FIRST_LEVEL)
    for (let m = 1; m + length <= last; m += length) {
      const base = 4 * (settings[BASES + l] + stride * ((m - 1) / length))
      const radius = Math.max(table[base + 10], cubic ? table[base + 34] : -Infinity)
      if (radius < UNUSABLE) continue
      longest = Math.max(longest, length)
      for (const corner of [-1n, 1n]) {
        const sample = c.map((v) => v + corner * half), close = []
        trace([0n, 0n], sample, m, length, (count, here, aim) => {
          const d = aim()
          checked++
          if (d && reaches(d) < radius + 2) close.push([count, d])
        })
        // 有効半径に近い点だけ、曲がりの分を補正する。
        for (let [count, d] of close.slice(0, 8)) {
          for (let k = 0; k < 3 && d; k++) trace(d, sample, m, count, (n, here, aim) => { if (n === count) d = aim() })
          if (!d || reaches(d) >= radius) continue
          trace(d, sample, m, count, (n, [x, y]) => {
            if (n === count) assert(size(x - target[0]) >= half || size(y - target[1]) >= half / 2n, `${iterationFunction}, 1e${depth}: the leap ${m}+${length} hides the visit at ${m + count}`)
          })
        }
      }
    }
  }
  return { checked, longest }
}

test('まとめて進める区間の途中には、画面に入る点がない（小さい相似形の核）', () => {
  for (const [depth, x, y] of [
    [28, '-0.000000000000006372794313245092838325', '1.000000000000003179948156937617312508'],
    [90, '-0.0000000000000000000000000000000000000000000003148389386370923066889292120480739453391545623486991882', '1.0000000000000000000000000000000000000000000009419731340463869563236319362046612034659243345781261122'],
  ]) {
    const bits = bitsFor(depth), point = [decimal(x, bits), -decimal(y, bits)], view = screen(point, depth, bits)
    const { checked, longest } = checkIntervals(prepare('z^2 + c', 2000, view), 'z^2 + c', { source: point, target: point, depth, bits })
    // ほとんどの点は画面から遠いので、長い区間が残る。
    assert(checked > 100 && longest >= 16, `1e${depth}: only short leaps (${longest})`)
    // 標本は核のまわりに置いたまま、軌道の途中の点を画面の中心にする。
    const { evaluate } = fixedFormula('z^2 + c', bits)
    let passing = [0n, 0n]
    for (let n = 0; n < 8; n++) passing = evaluate({ z: passing, c: point, n, history: [] })
    checkIntervals(prepare('z^2 + c', 2000, screen(passing, depth, bits), view), 'z^2 + c', { source: point, target: passing, depth, bits })
  }
})

test('まとめて進める区間の途中には、画面に入る点がない（標本域と画面が別の場所）', () => {
  for (const [iterationFunction, steps, depth] of [
    ['z^2 + c', 6, 20], ['z^2 + c', 7, 60], ['z^3 + 0.2*z + c', 9, 60], ['(|Re(z)| - i*|Im(z)|)^2 + c', 8, 25],
  ]) {
    const bits = bitsFor(depth), { evaluate } = fixedFormula(iterationFunction, bits)
    const source = [-0.52, 0.31].map((v) => fromNumber(v, bits).bigInt)
    let target = [0n, 0n]
    for (let n = 0; n < steps; n++) target = evaluate({ z: target, c: source, n, history: [] })
    // 参照の点は画面の外にあり、近くの標本だけが画面に入る。
    for (const aside of [0n, 21n]) {
      const place = target.map((v) => v + (aside << BigInt(bits)) / 10n ** BigInt(depth + 1))
      const data = prepare(iterationFunction, 400, screen(place, depth, bits), screen(source, depth, bits))
      const { checked } = checkIntervals(data, iterationFunction, { source, target: place, depth, bits })
      assert(checked > 100, `${iterationFunction}: no leap to check`)
    }
  }
})

import assert from 'node:assert/strict'
import test from 'node:test'
import { CustomDeepZoom } from '../customDeepZoom.mjs'
import { FxP } from '../fxp.mjs'
import { calculatePixelOrbitTrap } from '../orbitTrap.mjs'
import { extended, FIRST_LEVEL, NEVER, prepareRebase } from '../rebasedPerturbation.mjs'
import { summarizeTrap, trapMargin } from '../rebasedTrap.mjs'
import { fixedZoomFrame, renderCases } from './renderPerformanceBrowser.mjs'

function prepare(name, changes = {}) {
  const spec = renderCases[name], w = 64, h = 36
  const task = {
    fractalType: 'custom', iterationFunction: spec.expression ?? 'z^2 + c', w, h, frameWidth: w, frameHeight: h,
    xOffset: 0, yOffset: 0, smooth: true, supersampling: 0, maxIter: spec.maxIter, escapeRadius: 4, z0: [0, 0],
    ...fixedZoomFrame(spec, w, h, FxP), ...changes,
  }
  const deep = new CustomDeepZoom(task, () => false, true, undefined, true)
  const reference = deep.references[0]
  return { deep, reference, data: prepareRebase(deep, reference) }
}

test('固定小数点の値を仮数と指数へ分けても桁を失わない', () => {
  for (const value of [1n, -3n, 5n << 700n, -(123456789n << 40n), (1n << 53n) - 1n]) {
    const [m, k] = extended(value, 400)
    // 対数の丸めにより、仮数は 1 をわずかに下回ることがある。
    assert.ok(Math.abs(m) > 1 - 2 ** -50 && Math.abs(m) < 2)
    assert.equal(Math.sign(m), value < 0n ? -1 : 1)
    const digits = BigInt(m * 2 ** 60), shift = BigInt(k + 400 - 60)
    assert.equal(shift < 0n ? digits >> -shift : digits << shift, value)
  }
  assert.deepEqual(extended(0n, 400), [0, NEVER])
})

test('区間をまとめて進める一次式は、有効半径の端でも固定小数点の反復と一致する', () => {
  for (const name of ['boundary-cubic-15', 'boundary-ship-15', 'boundary-cosine-15', 'boundary-sinh2-15', 'boundary-quartic-50']) {
    const { deep, reference, data } = prepare(name)
    const { precision } = deep, { fixed, fixedC } = reference.orbit
    // 2 の指数を分けた実数を固定小数点へ戻す。
    const place = (m, k) => {
      const digits = BigInt(Math.round(m * 2 ** 50)), shift = BigInt(Math.round(k) + precision - 50)
      return shift < 0n ? digits >> -shift : digits << shift
    }
    let checked = 0, worst = 0
    data.bases.forEach((base, l) => {
      const length = 1 << (l + FIRST_LEVEL), count = Math.floor((data.last - 1) / length)
      for (let k = 0, used = 0; k < count && used < 6; k++) {
        const at = (base + data.stride * k) * 4, row = data.table.subarray(at, at + 11), n = 1 + k * length
        // 固定小数点の丸めより十分大きい差だけを比べる。
        if (!(row[10] > 60 - precision) || !(n + length < fixed.length)) continue
        used++
        const angle = k + l, reach = Math.floor(row[10]) - 1
        const d = [place(Math.cos(angle), reach), place(Math.sin(angle), reach)]
        const dc = deep.span.map((v, i) => (i ? -v : v) / 3n)
        let z = fixed[n].map((v, i) => v + d[i])
        const c = fixedC.map((v, i) => v + dc[i])
        for (let j = 0; j < length; j++) z = deep.evaluate({ z, c, n: n + j, history: [] })
        const exact = z.map((v, i) => extended(v - fixed[n + length][i], precision))
        const top = Math.max(...exact.map(([, e]) => e))
        const [a, b] = [d, dc].map((v) => v.map((x) => extended(x, precision)))
        const error = exact.map(([m, e], i) => {
          let sum = 0
          for (let j = 0; j < 2; j++) {
            sum += row[2 * i + j] * a[j][0] * 2 ** (row[8] + a[j][1] - top)
            sum += row[4 + 2 * i + j] * b[j][0] * 2 ** (row[9] + b[j][1] - top)
          }
          return sum - m * 2 ** (e - top)
        })
        worst = Math.max(worst, Math.hypot(...error))
        checked++
      }
    })
    assert.ok(checked >= 12, `${name}: ${checked} blocks`)
    assert.ok(worst < 2 ** -14, `${name}: ${worst}`)
  }
})

test('画面全体が脱出した後は、参照軌道を延ばし続けない', () => {
  // tan は発散しないため、脱出円を越えた後も軌道は続く。隣の画素の差も小さいままになる。
  const { reference, data } = prepare('boundary-tangent-15', {
    maxIter: 10000,
    ...fixedZoomFrame({
      fixedCenter: [
        '289000697429024144574589252006923991576768093427134979923289418638443853137944524645555149131385075090720283107009124777801015228161',
        '122327571738010655004322500774549942328185798828483582283478199316975468594822339758125744709028208030610424781596231833368911823276',
      ],
      fixedScale: 437, fixedZoom: String(48610000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000n << 437n),
    }, 64, 36, FxP),
  })
  assert.ok(reference.orbit.length < 1000)
  assert.ok(data.last < reference.orbit.length + 10, String(data.last))
})

test('中断した前計算は結果を返さない', () => {
  const { deep, reference } = prepare('boundary-cubic-15')
  deep.stopped = () => true
  assert.equal(prepareRebase(deep, reference), null)
})

test('飛ばした区間の Orbit Trap は、参照軌道を一反復ずつ集計した値と一致する', () => {
  const c = [-0.12, 0.75], orbit = [[0, 0]], count = 512
  for (let i = 0; i < 1024; i++) {
    const [x, y] = orbit.at(-1)
    orbit.push([x * x - y * y + c[0], 2 * x * y + c[1]])
  }
  for (const shape of ['cross', 'ring', 'point', 'line', 'parabola', 'triangle', 'square']) {
    for (const mode of ['distance_closest', 'distance_farthest', 'distance_average', 'capture_first', 'tia']) {
      const trap = { mode, shape, size: 0.6, angle: 0.3, threshold: 0.3, tx: 0.1, ty: 0.15 }
      const s = summarizeTrap(trap, count, (k) => orbit[k + 2], c, 8).at(-1)
      assert.equal(s.length, 5)
      // TIA は最初の一反復を数えない。最遠距離の -1 は、しきい値内の点がないことを表す。
      const first = mode === 'tia' ? 0 : 1
      let i = first
      const expected = calculatePixelOrbitTrap(...c, ...orbit[first], () => orbit[++i], count + 1 - first, trap, 4, -1)
      const actual = { distance_average: s[1] && s[0] / s[1], capture_first: s[0] && s[0] + s[1], tia: s[0] / count }[mode] ?? Math.max(0, s[0])
      assert.ok(Math.abs(actual - expected) < 1e-9, `${shape} ${mode}: ${actual} ${expected}`)
    }
  }
})

test('三角形の折り返しを通る点の近くは、画素ごとに距離を求める', () => {
  const trap = { mode: 'distance_closest', shape: 'triangle', size: 0.6, angle: 0, tx: 0, ty: 0 }
  assert.equal(trapMargin(trap, 0, 0), 0)
  assert.ok(trapMargin(trap, 0.3, 0.4) > 0.01)
  assert.equal(trapMargin({ ...trap, shape: 'ring' }, 0, 0), Infinity)
})

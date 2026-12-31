import assert from 'node:assert/strict'
import test from 'node:test'
import { canPerturbOnGpu, canUseDeepOrbits, CustomDeepZoom } from '../customDeepZoom.mjs'
import { MandelbrotCustom } from '../mandelbrotCustom.mjs'
import { canRenderPaired } from '../pairedDirectGpu.mjs'
import { canClassifyPeriod } from '../rebasedOrbitGpu.mjs'
import { FxP, toNumber } from '../fxp.mjs'
import { calculatePixelOrbitTrap } from '../orbitTrap.mjs'
import { buildSeries, hasSeries } from '../referenceSeries.mjs'
import { deltaProgram, kernelProgram } from '../customPerturbation.mjs'
import { canCarryRebase, directLead, extended, FIRST_LEVEL, NEVER, prefixPowers, prefixStride, prepareCarriedRebase, prepareRebase, prepareSharedRebase, RebaseCarry, UNRECORDED } from '../rebasedPerturbation.mjs'
import { rebasedShader } from '../rebasedPerturbationGpu.mjs'
import { summarizeTrap, trapAggregate, trapMargin, trapMeasure, trapShader } from '../rebasedTrap.mjs'
import { makeSeries, SERIES_VALUES } from '../rebasedTrapSeries.mjs'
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

test('画像の Orbit Trap は、飛ばした区間も GPU の一反復ごとの計算と同じ f32 の距離で比べる', () => {
  const step = Math.fround(1 / 255), trap = { mode: 'distance_farthest', shape: 'bitmap', size: 2, angle: 0, tx: 0, ty: 0, bitmapWidth: 1, bitmapHeight: 1 }
  assert.ok(trapShader({ ...trap, bitmapData: Uint8ClampedArray.of(0, 0, 0, 255) }, 0).includes(`let d=f32(255u-alpha)*${step};`))
  for (let alpha = 10; alpha < 256; alpha++) {
    const distance = Math.fround((255 - alpha) * step), bitmapData = Uint8ClampedArray.of(0, 0, 0, alpha)
    // 閾値がちょうど画像の距離に当たる場合も、内外の判定は f32 で決まる。
    for (const threshold of [0.2, 0.4, 0.6, 0.8, 1]) {
      const [, visible] = summarizeTrap({ ...trap, threshold, bitmapData }, 4, () => [0, 0], [0, 0], 1).at(-1)
      assert.equal(visible, distance < Math.fround(threshold) ? distance : -1, `alpha ${alpha}, threshold ${threshold}`)
    }
  }
})

test('三角形の折り返しを通る点の近くは、画素ごとに距離を求める', () => {
  const trap = { mode: 'distance_closest', shape: 'triangle', size: 0.6, angle: 0, tx: 0, ty: 0 }
  assert.equal(trapMargin(trap, 0, 0), 0)
  assert.ok(trapMargin(trap, 0.3, 0.4) > 0.01)
  assert.equal(trapMargin({ ...trap, shape: 'ring' }, 0, 0), Infinity)
})

// 周期 88 の小さい相似形を写す約 2e32 倍の画角。中心は核から少し外れている。
const nucleusView = (changes = {}) => {
  const bits = 167, w = 48, h = 30, half = (2n << BigInt(bits)) / (2n * 10n ** 32n)
  const x = 30807005024791583738653590703651550221959224780375n + half * 137n / 1000n
  const y = -117911956464491921749814954214718363251025253246136n + half * 71n / 1000n
  const corner = (sign) => [new FxP(x + sign * half, bits), new FxP(y + sign * half * BigInt(h) / BigInt(w), bits)]
  return {
    fractalType: 'custom', iterationFunction: 'z^2 + c', w, h, frameWidth: w, frameHeight: h, xOffset: 0, yOffset: 0, smooth: true,
    supersampling: 0, maxIter: 1000000, escapeRadius: 4, z0: [0, 0], precision: bits, requiredPrecision: bits - 48,
    frameTopLeft: corner(-1n), frameBottomRight: corner(1n), ...changes,
  }
}

test('最大反復回数が大きくても、参照軌道は小さい相似形の一周期で閉じる', () => {
  const task = nucleusView(), deep = new CustomDeepZoom(task, () => false, true, undefined, true)
  const [reference] = deep.references, { orbit } = reference
  assert.equal(orbit.period, 88)
  assert.equal(orbit.length, 89)
  assert.deepEqual(orbit.fixed.at(-1), orbit.fixed[0])
  assert.ok(reference.x > 0 && reference.x < task.w && reference.y > 0 && reference.y < task.h)
  // 求めた c から計算し直した軌道も、画素の間隔よりはるかに小さいずれで始点へ戻る。
  const frame = { c: orbit.fixedC, z: [0n, 0n], n: 0, history: [] }
  for (; frame.n < 88; frame.n++) frame.z = deep.evaluate(frame)
  assert.ok(frame.z.every((v) => Math.abs(deep.number(v)) < 1e-25))
  assert.ok(Math.hypot(reference.x - task.w / 2, reference.y - task.h / 2) > 1)
  // 画素の位置に直した参照は、同じ c を指す。
  reference.c.forEach((v, i) => assert.ok(Math.abs(v - deep.number(orbit.fixedC[i])) < 1e-15))
  const data = prepareRebase(deep, reference)
  assert.equal(data.last, 88)
  assert.ok(data.table.length < 2 ** 14)
  // 準備を使い回した描画でも、参照の位置は変わらない。
  const again = new CustomDeepZoom(task, () => false, true, undefined, true).references[0]
  assert.deepEqual([again.x, again.y, again.orbit.period], [reference.x, reference.y, 88])
})

test('核が近くにない画角、短い反復、全点を読む経路では、閉じた参照を使わない', () => {
  const center = (x, y) => {
    const bits = 167, unit = 1n << 167n, half = unit >> 100n
    const place = (v) => BigInt(Math.round(v * 2 ** 44)) * (unit >> 44n)
    const corner = (sign) => [new FxP(place(x) + sign * half, bits), new FxP(place(-y) + sign * half, bits)]
    return { frameTopLeft: corner(-1n), frameBottomRight: corner(1n) }
  }
  const orbitOf = (task, color = true) => new CustomDeepZoom(task, () => false, true, undefined, color).references[0]?.orbit
  assert.equal(orbitOf(nucleusView({ maxIter: 20000, ...center(-0.7436438870371587, 0.13182590420531197) })).period, undefined)
  assert.equal(orbitOf(nucleusView({ maxIter: 1000 })).period, undefined)
  // 通常配色で閉じた参照を保存した後も、全点を読む経路には最大反復までの軌道を渡す。
  assert.equal(orbitOf(nucleusView({ maxIter: 20000 })).period, 88)
  const full = orbitOf(nucleusView({ maxIter: 20000, recordOrbit: true }), false)
  assert.equal(full.period, undefined)
  assert.ok(full.length > 89)
  // GPU だけで集計する配色は、閉じた参照で描ける。
  assert.equal(orbitOf(nucleusView({ recordOrbit: true, closeOrbit: true }), false).period, 88)
  const stopped = new CustomDeepZoom(nucleusView(), () => true, true, undefined, true)
  assert.ok(!stopped.references.some(({ orbit }) => orbit.period))
})

test('長い反復の GPU 描画は、参照の先頭へ戻せる式の深い画角だけに使い、軌道の集計は軽い多項式に限る', () => {
  const view = (iterationFunction, maxIter) => ({ fractalType: 'custom', iterationFunction, requiredPrecision: 200, maxIter })
  for (const formula of ['z^2 + c', 'z^3 + c', '(|Re(z)| - i*|Im(z)|)^2 + c', 'exp(z) + c', 'z - (z^3-1)/(3*z^2)']) {
    assert.equal(canPerturbOnGpu(view(formula, 1000000)), true, formula)
    assert.equal(canPerturbOnGpu(view(formula, 1e120)), true, formula)
    assert.equal(canPerturbOnGpu(view(formula, 1e301)), false, formula)
  }
  for (const formula of ['z*z + c + 0.2*zDelay(5)']) assert.equal(canPerturbOnGpu(view(formula, 1000000)), false, formula)
  for (const supported of [canUseDeepOrbits, canClassifyPeriod]) {
    assert.equal(supported({ ...view('z^2 + c', 1000000), periodRotation: 0 }), true)
    assert.equal(supported({ ...view('z^2 + c', 2 ** 24), periodRotation: 0 }), false)
    assert.equal(supported({ ...view('exp(z) + c', 1000000), periodRotation: 0 }), false)
  }
  for (const mode of ['tia', 'distance_closest']) {
    const trapSpec = { mode, shape: 'ring', size: 0.5 }
    assert.equal(canUseDeepOrbits({ ...view('z^2 + c', 1000000), trapSpec }), true)
    assert.equal(canUseDeepOrbits({ ...view('z^2 + c', 2 ** 24), trapSpec }), false)
    assert.equal(canUseDeepOrbits({ ...view('exp(z) + c', 1000000), trapSpec }), false)
    assert.equal(canUseDeepOrbits({ ...view('z^2 + c', 1000000), requiredPrecision: 20, trapSpec }), false)
  }
})

test('形の大きさと閾値が等しくても、0 の近くを通る点を含む区間を飛ばせる', () => {
  // 0 の近くの点は、リングでは閾値のちょうど外、三角形では値が不連続になる中心のすぐ横にある。
  const point = [1e-29, -2e-29], out = new Float64Array(SERIES_VALUES)
  for (const [mode, shape, value] of [
    ['distance_average', 'ring', 0], ['distance_farthest', 'ring', 0], ['distance_closest', 'triangle', 0.5 / Math.sqrt(3)],
  ]) {
    const trap = { mode, shape, size: 0.5, threshold: 0.5 }
    makeSeries(mode, trapMeasure(trap, [0, 0])).expand(...point, out)
    assert.ok(Math.abs(out[0] - value) < 1e-12, shape)
    // 二次式と判定の範囲。リングでは、閾値の内側になる幅より狭い。
    for (const range of [out[6], out[8]]) assert.ok(range > 2 ** -60, `${mode} ${shape}: ${range}`)
    if (shape === 'ring') assert.ok(out[8] < 2 ** -53)
  }
})

// 中心の整数（小数部は depth + 40 bit）で表した画角。
function viewTask(iterationFunction, depth, center, maxIter, changes = {}) {
  const w = 64, h = 36, precision = depth + 80, half = (2n << BigInt(precision)) >> BigInt(depth)
  const corner = (sign) => center.map((v, i) => new FxP((BigInt(v) << 40n) + sign * half * BigInt(i ? h : w) / BigInt(w), precision))
  return {
    fractalType: 'custom', iterationFunction, w, h, frameWidth: w, frameHeight: h, xOffset: 0, yOffset: 0, smooth: true, supersampling: 0,
    maxIter, escapeRadius: 4, z0: [0, 0], z0Real: 0, z0Imag: 0, precision, requiredPrecision: depth + 14, skipTopLeft: false,
    frameTopLeft: corner(-1n), frameBottomRight: corner(1n), ...changes,
  }
}

test('参照を使わない直接計算で先頭を飛ばす点は、履歴の点も含めて画素の間隔よりずっと近い', () => {
  const place = ['-856990212672', '-567711830016'].map((v) => String(BigInt(v)))
  for (const [formula, depth, changes, least] of [
    ['z*z + c + 0.2*zDelay(5)', 25, {}, 5],
    ['z*z + c - 0.15*zAt(20)', 25, {}, 1],
    ['z*z + c + 0.2*zDelay(5)', 15, { frameWidth: 96, frameHeight: 50, xOffset: 20, yOffset: 8 }, 5],
    ['z*z + c + 0.2*zDelay(5)', 25, { z0Components: 'real' }, 5],
    ['z*z + c + 0.2*zDelay(5)', 25, { fractalType: 'julia-custom', juliaRe: -0.6, juliaIm: 0.2 }, 5],
    ['rotate(c,-n)*(z+1/z)', 25, { z0: [1, 0], z0Real: 1 }, 0],
  ]) {
    const task = viewTask(formula, depth, place, 600, changes), name = `${formula} ${JSON.stringify(changes)}`
    const lead = directLead(task, canRenderPaired(task), () => false)
    assert.ok(lead?.n > 1, `${name}: ${lead?.n}`)
    assert.ok(lead.rows.length > least && lead.rows.at(-1).n === lead.n, name)
    const deep = new CustomDeepZoom({ ...task, directOnly: true }, () => false), { xOffset, yOffset, w, h } = task
    const trace = (x, y) => {
      const frame = deep.frame(x, y), points = [frame.z]
      for (; frame.n < lead.n; frame.n++) points.push(frame.z = deep.evaluate(frame))
      return points.map((z) => z.map((v) => deep.number(v)))
    }
    for (const [x, y] of [[0, 0], [w - 1, h - 1], [w >> 2, h - 3], [w - 5, 7]]) {
      const exact = trace(x, y), beside = trace(x ? x - 1 : 1, y)
      const place = [x + xOffset, y + yOffset].map((v, i) => (v - lead.center[i]) / lead.reach[i])
      for (const { n, point, terms } of lead.rows) {
        const found = point.map((v, axis) => prefixPowers(5).reduce((sum, [i, j], k) => sum + terms[2 * k + axis] * place[0] ** i * place[1] ** j, v))
        const pixel = Math.hypot(beside[n][0] - exact[n][0], beside[n][1] - exact[n][1])
        const off = Math.hypot(found[0] - exact[n][0], found[1] - exact[n][1])
        assert.ok(off <= 1e-3 * pixel + 1e-15, `${name}: n=${n} (${x},${y}) ${off / pixel} 画素`)
      }
    }
  }
})

test('履歴式で先頭の反復を飛ばすとき、後で読む過去の点も固定小数点の軌道と一致する', () => {
  for (const [formula, depth, center, maxIter, kept] of [
    ['z*z + c + 0.2*zDelay(5)', 45, ['-19955649293093730434903479', '-13219497228013919709467210'], 1110, (n, known) => n >= known - 5],
    ['z*z + c + 0.1*zAt(n-3) + 0.05*zAt(4)', 45, ['-18621440793787497371926528', '18594026777126569620312649'], 1110, (n, known) => n === 4 || n >= known - 3],
    ['z*z + c + 0.1*zDelay(n/2)', 100, ['-278354323418881937287338835644176597815882', '1046953829068722847963461969865690489665243'], 2100, (n, known) => 2 * n >= known],
  ]) {
    const deep = new CustomDeepZoom(viewTask(formula, depth, center, maxIter), () => false, true, undefined, true)
    const reference = deep.references[0], data = prepareRebase(deep, reference), { table } = data
    assert.ok(data.leap, formula)
    const [reachX, reachY, known, count] = table.subarray(4 * data.prefix), stride = 4 * prefixStride(data.degree), powers = prefixPowers(data.degree)
    assert.ok(known > 50, `${formula}: 飛ばす反復 ${known}`)
    const rows = Array.from({ length: count + 1 }, (_, k) => table.subarray(4 * (data.prefix + 1) + k * stride, 4 * (data.prefix + 1) + (k + 1) * stride))
    const at = rows.map((row) => row[2 * powers.length + 1])
    assert.equal(at[count], known)
    assert.deepEqual(at.slice(0, -1), Array.from({ length: known }, (_, n) => n).filter((n) => kept(n, known)), formula)
    for (const [x, y] of [[51, 11], [3, 32]]) {
      const frame = deep.frame(x, y), points = [frame.z], u = (x - reference.x) / reachX, v = (y - reference.y) / reachY
      for (; frame.n < known; frame.n++) points.push((frame.z = deep.evaluate({ ...frame, history: points })))
      rows.forEach((row, k) => {
        const exponent = row[2 * powers.length], n = at[k]
        const exact = points[n].map((value, i) => toNumber(value - reference.orbit.fixed[n][i], deep.precision - exponent))
        const fitted = [0, 1].map((part) => powers.reduce((sum, [i, j], t) => sum + row[2 * t + part] * u ** i * v ** j, 0))
        assert.ok(Math.hypot(fitted[0] - exact[0], fitted[1] - exact[1]) < 2e-6, `${formula}: ${n} 番目の点の差 ${fitted} / ${exact}`)
      })
    }
  }
})

test('先頭の反復を飛ばすとき、その間の軌道配色も固定小数点の軌道の集計と一致する', () => {
  const shape = { shape: 'ring', tx: 0.1, ty: -0.1, size: 0.7 }
  const views = [
    ['z*z + c + 0.2*zDelay(5)', 45, ['-19955649293093730434903479', '-13219497228013919709467210'], 1110],
    ['converge(z+c, (2/3)*z + 1/(3*z^2), z^3-1, 1e-5)', 45, ['-50736020897841520618204599', '1999665640950983038224676'], 1110],
  ]
  for (const view of views) for (const trap of [
    { mode: 'tia' }, { mode: 'distance_average', ...shape, threshold: 10 }, { mode: 'distance_average', ...shape, threshold: 0.5 },
    { mode: 'distance_closest', ...shape }, { mode: 'distance_farthest', ...shape, threshold: 10 },
    { mode: 'capture_first', ...shape, threshold: 0.5, startIter: 20 }, { mode: 'capture_step', ...shape, captureStep: 7 },
  ]) {
    const deep = new CustomDeepZoom(viewTask(...view), () => false, true, undefined, true), name = `${view[0]} ${JSON.stringify(trap)}`
    const reference = deep.references[0], data = prepareRebase(deep, reference, trap), { table } = data
    assert.ok(data.leap && data.prefix, name)
    const [reachX, reachY, known, past] = table.subarray(4 * data.prefix), powers = prefixPowers(data.degree)
    assert.ok(known > 5, `${name}: 飛ばす反復 ${known}`)
    const [base, count, , , ...terms] = table.subarray(4 * (data.prefix + 1 + prefixStride(data.degree) * (past + 1)))
    for (const [x, y] of [[51, 11], [3, 32]]) {
      const frame = deep.frame(x, y), points = [frame.z], u = (x - reference.x) / reachX, v = (y - reference.y) / reachY
      for (; frame.n < known; frame.n++) points.push((frame.z = deep.evaluate({ ...frame, history: points })))
      const measure = trapMeasure(trap, frame.c.map((part) => deep.number(part))), found = []
      points.forEach((z, n) => {
        const value = n < (trap.mode === 'tia' ? 2 : 1) ? null : measure(...z.map((part) => deep.number(part)))
        if (value !== null) found.push([value, n])
      })
      const values = found.map(([value]) => value), sum = values.reduce((a, b) => a + b, 0)
      const first = found.find(([, n]) => n > trap.startIter)
      const [expected, size] = {
        tia: [sum, values.length], distance_average: [sum, values.length],
        distance_closest: [Math.min(...values)], distance_farthest: [Math.max(...values)],
        capture_first: first ?? [0, 0], capture_step: [found.find(([, n]) => n === trap.captureStep)?.[0]],
      }[trap.mode]
      if (size !== undefined) assert.equal(count, size, name)
      const fitted = powers.reduce((total, [i, j], k) => total + terms[k] * u ** i * v ** j, base)
      if (count) assert.ok(Math.abs(fitted - expected) < 1e-6 * Math.max(1, count, expected), `${name}: ${fitted} / ${expected}`)
    }
  }
})

test('しきい値の内外が画素によって分かれ得る反復は、まとめて飛ばさない', () => {
  const c = [new Float64Array(3), new Float64Array(3)], xs = Float64Array.of(0.29, 0.295, 0.3), ys = new Float64Array(3)
  const shape = { shape: 'point', tx: 0, ty: 0 }
  for (const mode of ['distance_average', 'distance_farthest', 'capture_first']) {
    const add = (threshold, n = 1) => trapAggregate({ mode, ...shape, threshold }, c, 3).add(n, xs, ys)
    // 調べた点の間、またはそのすぐ外にしきい値がある場合。
    for (const threshold of [0.292, 0.3, 0.305, 0.285]) assert.equal(add(threshold), false, `${mode} ${threshold}`)
    for (const threshold of [0.2, 0.4]) assert.equal(add(threshold), true, `${mode} ${threshold}`)
  }
  // しきい値を使わない集計と、判定の対象外の反復は飛ばせる。
  assert.equal(trapAggregate({ mode: 'distance_closest', ...shape, threshold: 0.295 }, c, 3).add(1, xs, ys), true)
  assert.equal(trapAggregate({ mode: 'capture_first', ...shape, threshold: 0.295, startIter: 5 }, c, 3).add(5, xs, ys), true)
})

test('全画素が飛ばす反復の区間を省いても、残りの反復で使う区間は変わらない', () => {
  const task = viewTask('z*z + c', 45, ['-28714590491687565121889427', '-4055729896539312840020554'], 1110)
  const make = (changes) => {
    const deep = new CustomDeepZoom({ ...task, ...changes }, () => false, true, undefined, true)
    return prepareRebase(deep, deep.references[0], { mode: 'tia' })
  }
  // cycle を渡すと先頭を飛ばさず、すべての区間を作る。
  const data = make(), whole = make({ cycle: [0, 1] }), known = data.table[4 * data.prefix + 2], left = task.maxIter - known
  assert.ok(data.leap && left + 100 < known, `飛ばす反復 ${known}`)
  assert.ok(!whole.leap && data.bases.length > 0)
  const counts = { kept: 0, dropped: 0 }
  data.bases.forEach((base, l) => {
    const length = 1 << (l + FIRST_LEVEL)
    for (let k = 0; k < Math.floor((data.last - 1) / length); k++) {
      const start = 1 + k * length, end = start + length
      const [row, full] = [[data, base], [whole, whole.bases[l]]].map(([{ table, stride }, from]) => table.slice(4 * (from + stride * k), 4 * (from + stride * (k + 1))))
      if (end <= left || start >= known) {
        assert.deepEqual(row, full, `${start} から ${length} 反復`)
        if (full[10] > NEVER) counts.kept++
      } else if (start > left + 2 && end < known) {
        assert.ok(row[10] <= NEVER, `${start} から ${length} 反復`)
        if (full[10] > NEVER) counts.dropped++
      }
    }
  })
  assert.ok(counts.kept > 4 && counts.dropped > 4, JSON.stringify(counts))
})

test('どの画素も反発的な周期にちょうど乗る式は、その周期を全画素の周期とする', async () => {
  const center = ['68262556532056709468033609', '-42060333130042795644569893']
  for (const [formula, z0, expected] of [
    ['c/z^(c/z)', [0, 0], 2], ['z*z / c*c', [1, 0], 1], ['z*z + z/c', [-1, 0], 1],
    ['z*z + c', [0, 0], 0], ['z*z + c + 0.2*zDelay(5)', [0, 0], 0],
  ]) {
    const task = viewTask(formula, 45, center, 600, { z0, z0Real: z0[0], z0Imag: z0[1], w: 8, h: 6 })
    assert.equal(new CustomDeepZoom(task, () => false, true).exactCycle(), expected, formula)
    if (!expected) continue
    const cpu = new MandelbrotCustom({ shouldStop: () => false })
    const { rgba, orbitPeriods } = await cpu.process({ ...task, periodRotation: 0, showPeriodLabels: true })
    assert.deepEqual([...new Set(orbitPeriods)], [expected], formula)
    assert.equal(new Set(new Uint32Array(rgba.buffer)).size, 1, formula)
  }
  // 一画素だけの補正では調べる点が重なるので、その画素の軌道が動かなくても画面全体の等式とはみなさない。
  const one = viewTask('1.02*z+c', 85, ['0', '0'], 600, { w: 1, h: 1, xOffset: 32, yOffset: 18, directOnly: true })
  assert.equal(new CustomDeepZoom(one, () => false).exactCycle(), 0)
})

test('高次の級数は、使える半径の縁まで固定小数点の反復と一致する', () => {
  const formula = 'slope(s) = ((s+0.002)!-(s-0.002)!)/0.004;\nconverge(z+c,res,(z)!-2,z-res/slope(z),2e-5)'
  const fits = (expression, still = false) => hasSeries(kernelProgram(deltaProgram(expression)), still)
  assert.ok(fits(formula))
  // 軽い式、c を読みながら画素ごとに c が変わる式、折り目のある式には使わない。
  assert.ok(!fits('z*z + c'))
  assert.ok(!fits(formula.replace('z-res/slope(z)', 'z-res/slope(z)+c')) && fits(formula.replace('z-res/slope(z)', 'z-res/slope(z)+c'), true))
  assert.ok(!fits(formula.replace('z-res/slope(z)', 'z-res/slope(|Re(z)|+i*Im(z))')))
  // 級数で進める反復は展開係数を記録しない。先頭を飛ばさない表でも、範囲を外れた画素が記録のない行を読まないようにする。
  const shader = (distant) => rebasedShader(kernelProgram(deltaProgram(formula)), { hasTable: true, distant })
  assert.ok(shader(true).includes(UNRECORDED.toExponential()) && !shader(false).includes(UNRECORDED.toExponential()))
  // 倍精度の指数の範囲を越える桁数でも、同じように表せる。
  for (const precision of [100, 1200]) {
    const place = (value) => BigInt(value) << BigInt(precision - 55), half = (2n << BigInt(precision)) >> 15n
    const corner = (sign) => [new FxP(place('-27564756508344320') + sign * half, precision), new FxP(place('69434159294054400') + sign * half, precision)]
    const task = { fractalType: 'custom', iterationFunction: formula, w: 16, h: 16, frameWidth: 16, frameHeight: 16, xOffset: 0, yOffset: 0, smooth: true,
      supersampling: 0, maxIter: 40, escapeRadius: 4, z0: [0, 0], z0Real: 0, z0Imag: 0, precision, requiredPrecision: 31, frameTopLeft: corner(-1n), frameBottomRight: corner(1n) }
    const deep = new CustomDeepZoom(task, () => false, true, undefined, true), { orbit, c } = deep.references[0], last = orbit.length - 1
    const { values, covers } = buildSeries(deep, { orbit, c }, last, () => true, true), order = 16, unit = 2 ** 40
    let checked = 0, worst = 0
    for (let n = values[0]; n < values[0] + values[1]; n++) {
      if (!covers(n)) continue
      const row = 4 + 4 * (order + 1) * (n - values[0]), radius = values[row]
      for (const turn of [0.3, 2.9, 5.1]) for (const share of [0.99, 0.4]) {
        const d = [Math.cos(turn), Math.sin(turn)].map((v) => Math.round(v * share * radius * unit) / unit), u = d.map((v) => v / radius)
        let re = 0, im = 0
        for (let k = order; k > 0; k--) {
          re += values[row + 4 + 2 * (k - 1)]
          im += values[row + 5 + 2 * (k - 1)]
          ;[re, im] = [re * u[0] - im * u[1], re * u[1] + im * u[0]]
        }
        const z = orbit.fixed[n].map((v, k) => v + (BigInt(d[k] * unit) << BigInt(deep.precision - 40)))
        const actual = deep.evaluate({ z, c: orbit.fixedC, n, history: [] }).map((v, k) => toNumber(v - orbit.fixed[n + 1][k], deep.precision))
        worst = Math.max(worst, Math.hypot(re - actual[0], im - actual[1]) / Math.hypot(...actual))
        checked++
      }
    }
    assert.ok(checked >= 60, `${precision}: ${checked}`)
    assert.ok(worst < 2 ** -18, `${precision}: 2^${Math.log2(worst)}`)
  }
})

test('途中の値から差分を求める式は、その記録を持つ表のカーネルにだけ入れる', () => {
  for (const [formula, depth, center, maxIter, expected] of [
    ['fract(z) + c*2', 15, ['47109361057511131', '-18057122389875566'], 570, true],
    ['z*z + c', 15, ['-26742635956947237', '-3777293660679607'], 570, false],
  ]) {
    const deep = new CustomDeepZoom(viewTask(formula, depth, center, maxIter), () => false, true, undefined, true)
    const data = prepareRebase(deep, deep.references[0])
    const recorded = data.points.some((value, k) => k % 4 === 3 && value > 0 && value !== UNRECORDED)
    assert.equal(recorded, expected, formula)
    assert.equal(data.precise, recorded, formula)
    const code = rebasedShader(kernelProgram(deep.program), { hasTable: data.bases.length > 0, precise: data.precise, valued: !!data.valued })
    assert.equal(code.includes('preciseDelta('), recorded, formula)
    assert.ok(code.includes('expandedDelta('), formula)
  }
})

test('前の群の計算を持ち越した共有の表は、最初から作った表と同じ値になる', () => {
  const w = 64, h = 36, bits = (values) => new Uint32Array(values.buffer, values.byteOffset, values.length)
  // c の二乗を足す式では、一反復の写像にも δc の二乗の項がある。中心は c^2 = -1.5 になる点。
  const cubic = renderCases['boundary-cubic-15']
  const square = { ...cubic, expression: 'z*z + c*c', fixedCenter: [0n, BigInt(Math.sqrt(1.5) * 2 ** 52) << BigInt(cubic.fixedScale) >> 52n] }
  for (const [name, view] of [...['boundary-cubic-15', 'boundary-ship-15', 'boundary-sinh2-15', 'boundary-quartic-50'].map((name) => [name, renderCases[name]]), ['square', square]]) {
    const { fixedCenter, fixedScale, fixedZoom, ...spec } = view, carry = new RebaseCarry()
    const at = (depth, maxIter, sharedReference) => {
      const view = { ...spec, fixedCenter: fixedCenter.map((v) => BigInt(v) << 140n), fixedScale: fixedScale + 140, fixedZoom: BigInt(fixedZoom) << BigInt(depth + 130) }
      return new CustomDeepZoom({
        fractalType: 'custom', iterationFunction: spec.expression ?? 'z^2 + c', w, h, frameWidth: w, frameHeight: h,
        xOffset: 0, yOffset: 0, smooth: true, supersampling: 0, maxIter, escapeRadius: 4, z0: [0, 0], ...fixedZoomFrame(view, w, h, FxP), sharedReference,
      }, () => false, true, undefined, true)
    }
    let tables = 0, reused = 0
    // 反復の上限が伸びた群では、残した行と新しい行を一つの区間にまとめる。
    for (const [depth, maxIter] of [[0, 1500], [8, 1500], [16, 1500], [60, 1500], [24, 1500], [0, 1500], [4, 90], [9, 333], [15, 701], [22, 1500], [5, 1500]]) {
      const deepest = at(depth + 8, maxIter), [reference] = deepest.references, wide = at(depth, maxIter, reference), before = carry.turn
      const kept = prepareSharedRebase(wide, reference, deepest, carry), first = new RebaseCarry(), fresh = prepareSharedRebase(wide, reference, deepest, first)
      for (const data of ['points', 'table']) assert.deepEqual(bits(kept[data]), bits(fresh[data]), `${name} ${depth} ${data}`)
      assert.deepEqual([kept.bases, kept.last, kept.exponent, kept.prefix], [fresh.bases, fresh.last, fresh.exponent, fresh.prefix])
      // 区間にまとめる前の行も、次の群で使うので同じ値にしておく。
      const rows = [carry, first].map(({ steps }) => steps.cubic?.slice(0, 24 * (kept.last - 2)))
      // 三次式を使える差分の下限（各行の最後）は、δc の大きさの変化を対数で足すので、末尾の桁だけ違ってよい。
      rows[0]?.forEach((v, i) => v === rows[1][i] || (i % 24 === 23 && Math.abs(v - rows[1][i]) < 1e-9) || assert.fail(`${name} ${depth} steps ${i}: ${v} ${rows[1][i]}`))
      assert.ok(first.steps.settled.subarray(0, kept.last - 2).every((limit) => limit !== 0), `${name} ${depth} settled`)
      tables += kept.bases.length
      reused += before ? carry.steps.when.subarray(0, kept.last - 1).filter((turn) => turn && turn <= before).length : 0
    }
    assert.ok(tables > 0 && reused > 0, `${name}: nothing was carried over`)
  }
})

test('前のフレームの計算を持ち越した表は、最初から作った表と同じ値になる', () => {
  const traps = {
    distance: { mode: 'distance_closest', shape: 'cross', size: 0.1, threshold: 0.5, position: [0.1, 0] },
    tia: { mode: 'tia', threshold: 1, position: [0, 0] },
  }
  const w = 64, h = 36, bits = (values) => new Uint32Array(values.buffer, values.byteOffset, values.length)
  for (const name of ['boundary-cubic-15', 'boundary-ship-15', 'boundary-cosine-15', 'boundary-sinh2-15', 'boundary-quartic-50', 'boundary-power-13']) {
    const { fixedCenter, fixedScale, fixedZoom, ...spec } = renderCases[name]
    for (const trapSpec of Object.values(traps)) {
      const carry = new RebaseCarry()
      let reused = 0, levels = 0
      // 拡大、縮小、離れた倍率への移動を混ぜる。
      for (const depth of [0, 1, 2, 9, 30, 31, 90, 91, 32, 3, 0]) {
const zoom = (BigInt(fixedZoom) * BigInt(Math.round(1024 * 1.7 ** (depth % 3)))) << BigInt(depth + 130)
        const view = { ...spec, fixedCenter: fixedCenter.map((v) => BigInt(v) << 140n), fixedScale: fixedScale + 140, fixedZoom: zoom }
        const task = {
          fractalType: 'custom', iterationFunction: spec.expression ?? 'z^2 + c', w, h, frameWidth: w, frameHeight: h,
          xOffset: 0, yOffset: 0, smooth: true, supersampling: 0, maxIter: 1500, escapeRadius: 4, z0: [0, 0],
          ...fixedZoomFrame(view, w, h, FxP), recordOrbit: true, closeOrbit: true,
        }
        const deep = new CustomDeepZoom(task, () => false, true), [reference] = deep.references
        assert.ok(canCarryRebase(deep), name)
        const before = carry.turn
        const kept = prepareCarriedRebase(deep, reference, trapSpec, carry), fresh = prepareCarriedRebase(deep, reference, trapSpec, new RebaseCarry())
        const plain = prepareRebase(deep, reference, trapSpec)
        for (const data of ['points', 'table']) assert.deepEqual(bits(kept[data]), bits(fresh[data]), `${name} ${trapSpec.mode} ${depth} ${data}`)
        assert.deepEqual([kept.bases, kept.last, kept.exponent], [fresh.bases, fresh.last, fresh.exponent])
        // 通常の表は先頭をまとめて飛ばす分の行を省くので、使える行だけを比べる。
        plain.bases.forEach((base, l) => {
          for (let i = 0; i < Math.floor((plain.last - 1) / 2 ** (l + FIRST_LEVEL)); i++) {
            const [a, b] = [[plain, base], [kept, kept.bases[l]]].map(([data, at]) => data.table.subarray(4 * (at + i * data.stride), 4 * (at + (i + 1) * data.stride)))
            if (a[10] > NEVER) assert.deepEqual(bits(a), bits(b), `${name} ${trapSpec.mode} ${depth} level ${l} ${i}`)
          }
        })
        reused += before ? carry.steps.when.subarray(0, kept.last - 1).filter((turn) => turn && turn <= before).length : 0
        levels += kept.bases.length
      }
      assert.ok(reused > 0 && levels > 0, `${name}: nothing was carried over`)
    }
  }
})

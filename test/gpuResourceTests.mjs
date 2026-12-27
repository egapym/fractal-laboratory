import { renderDeepOrbits } from '../customOrbitGpu.mjs'
import { functionPresets } from '../functionPresets.mjs'
import { MandelbrotCustom } from '../mandelbrotCustom.mjs'
import { MandelbrotFloat } from '../mandelbrotFloat.mjs'
import { canRenderTiaGpu, renderTiaWebGPU } from '../orbitTiaWebGPU.mjs'
import { CustomDeepZoom } from '../customDeepZoom.mjs'
import { isConvergenceIteration } from '../customFunctionParser.mjs'
import { renderCustomDeepGpu } from '../customDeepWebGPU.mjs'
import { getPalette, initPallet, OrbitTrapPalette, makeOrbitTrapColorFn } from '../palette.js'
import { OrbitTrapWebGPU } from '../orbitTrapBitmapWebGPU.mjs'
import { MandelbrotCustomWebGPU } from '../mandelbrotCustomWebGPU.mjs'
import { MandelbrotWebGPU } from '../mandelbrotWebGPU.mjs'
import { WorkerContext } from '../workerContext.mjs'
import * as fxp from '../fxp.mjs'
import { withoutRebase } from './rebaseTestHelpers.mjs'
import { checkPerturbationShaderParity, checkCustomShaderParity } from './shaderParityChecks.mjs'

const assert = (condition, message) => { if (!condition) throw new Error(message) }
const equal = (a, b) => {
  for (const name of ['values', 'smooth', 'signs', 'zreal', 'zimag']) {
    if (a[name] === null && b[name] === null) continue
    assert(a[name]?.length === b[name]?.length, `${name}: length`)
    assert(a[name].every((value, i) => Object.is(value, b[name][i])), `${name}: changed output`)
  }
}

async function checkCustomDeepZoom(device) {
  const w = 32, h = 24, precision = 176
  const unit = 1n << BigInt(precision)
  const half = 2n * unit / 10n ** 45n
  const stopped = () => false
  const cpu = new MandelbrotCustom({ shouldStop: stopped })
  const palette = getPalette('blue_gold')
  const lookup = initPallet(palette, 20, 0, 0, 256)
  // 最終描画と同様に補間色を合成し、量子化を含めて比較する。
  function image(result) {
    const base = new ImageData(w, h), overlay = new ImageData(w, h)
    palette.renderPixels(base.data, overlay.data, result.values, result.smooth, result.signs, lookup, !!result.smooth)
    const ctx = new OffscreenCanvas(w, h).getContext('2d')
    ctx.putImageData(base, 0, 0)
    if (result.smooth) {
      const colors = new OffscreenCanvas(w, h)
      colors.getContext('2d').putImageData(overlay, 0, 0)
      ctx.drawImage(colors, 0, 0)
    }
    return ctx.getImageData(0, 0, w, h).data
  }
  for (const [iterationFunction, re, im, smooth, supersampling] of [
    ['z^2+2*c', 0n, unit / 2n, true, 2],
    ['z*z-2*c', 0n, -unit / 2n, true, 2],
    ['conj(z)^2+c', -2n * unit, 0n, false, 0],
    ['(|Re(z)| - i*|Im(z)|)^2 + c', -2n * unit, 0n, true, 0],
    ['cos(z)+c', 2n * unit, unit, true, 0],
    ['sin(z)*(1+|z|)+c', 0n, unit, true, 0],
  ]) {
    const edge = sign => [new fxp.FxP(re + sign * half, precision), new fxp.FxP(-im + sign * half * 3n / 4n, precision)]
    const task = { w, h, frameWidth: w, frameHeight: h, xOffset: 0, yOffset: 0,
      frameTopLeft: edge(-1n), frameBottomRight: edge(1n), precision, requiredPrecision: 162,
      iterationFunction, fractalType: 'custom', smooth, supersampling, maxIter: 256, escapeRadius: 4 }
    if (supersampling === 2) {
      // 初期値を判定境界に置いて全サンプルの再計算を要求し、次の描画でも同じデバイスを使う。
      let dispatches = 0
      const counted = new Proxy(device, {
        get(target, key) {
          const value = Reflect.get(target, key, target)
          if (key === 'createCommandEncoder') return (...args) => {
            dispatches++
            return value.apply(target, args)
          }
          return typeof value === 'function' ? value.bind(target) : value
        },
      })
      const fallback = await renderCustomDeepGpu(counted, { ...task, z0Real: 4, supersampling: 4 }, stopped)
      assert(dispatches >= 2 && dispatches <= 4, 'Expected bounded GPU reference retries')
      assert(fallback.customCpuFallback, 'Expected CPU refinement of the whole frame')
      const cancelled = await renderCustomDeepGpu(device, task, () => true)
      assert(cancelled === null, 'Cancelled deep render returned an image')
    }
    const deep = new CustomDeepZoom(task, stopped)
    const expected = cpu.renderDeepSamples(task, (x, y) => deep.direct(x, y))
    if (iterationFunction === 'cos(z)+c') {
      const full = await renderCustomDeepGpu(device, { ...task, readEscapeZ: true }, stopped)
      assert(full.zreal?.length === w*h && full.zimag?.length === w*h, 'Missing terminal coordinates')
    }
    const pixels = image(expected)
    for (const actual of [await cpu.process(task), await renderCustomDeepGpu(device, task, stopped)]) {
      for (const key of ['values', 'smooth', 'signs']) {
        if (!expected[key]) assert(!actual[key], key)
        else assert(expected[key].every((v, i) => v === actual[key][i]), iterationFunction + ' ' + key)
      }
      assert(image(actual).every((v, i) => v === pixels[i]), iterationFunction + ' RGBA')
    }
  }
  const edge = sign => [new fxp.FxP(unit / 10n + sign * half, precision), new fxp.FxP(-2n * unit / 5n + sign * half, precision)]
  const scene = { w: 2, h: 2, frameWidth: 2, frameHeight: 2, xOffset: 0, yOffset: 0,
    frameTopLeft: edge(-1n), frameBottomRight: edge(1n), precision, requiredPrecision: 162,
    fractalType: 'custom', smooth: true, supersampling: 2, maxIter: 16, escapeRadius: 4 }
  // f32 の指数範囲を超える画素差と、長い BLA の後に差分が成長する経路を比較する。
  for (const iterationFunction of ['z^3+3*z+c', 'conj(z)^2+c']) {
    const precision = 544, unit = 1n << 544n
    const half = 2n * unit / 10n ** 150n
    const center = iterationFunction.startsWith('conj') ? -2n * unit : 0n
    const edge = sign => [new fxp.FxP(center + sign * half, precision), new fxp.FxP(sign * half, precision)]
    const task = { ...scene, iterationFunction, w: 10, h: 8, frameWidth: 10, frameHeight: 8,
      precision, requiredPrecision: 512, frameTopLeft: edge(-1n), frameBottomRight: edge(1n), maxIter: 510 }
    const deep = new CustomDeepZoom(task, stopped)
    const expected = cpu.renderDeepSamples(task, (x, y) => deep.direct(x, y))
    const actual = await renderCustomDeepGpu(device, task, stopped)
    for (const key of ['values', 'signs', 'smooth']) {
      assert(expected[key].every((v, i) => v === actual[key]?.[i]), iterationFunction + ' 512 bits ' + key)
    }
  }
  // 旧上限を超える座標でも、中心を挟む画素を区別して GPU が実際に計算する。
  for (const power of [6, 45, 350]) {
    const precision = Math.ceil(power * Math.log2(10)) + 68, unit = 1n << BigInt(precision)
    const half = 2n * unit / 10n ** BigInt(power)
    const edge = sign => [new fxp.FxP(unit + sign * half, precision), new fxp.FxP(sign * half, precision)]
    for (const iterationFunction of ['iflt(Re(c),1,iflt(Im(c),0,5,6),0)', 'zAt(n)+c+0.1*zDelay(n/2)', '5*zAt(Re(c))+c']) {
      const task = { ...scene, iterationFunction, w: 8, h: 6, frameWidth: 8, frameHeight: 6,
        precision, requiredPrecision: precision - 51, frameTopLeft: edge(-1n), frameBottomRight: edge(1n),
        supersampling: 0, maxIter: 32 }
      const deep = new CustomDeepZoom({ ...task, directOnly: true }, stopped)
      const expected = cpu.renderDeepSamples(task, (x, y) => deep.direct(x, y))
      const actual = await renderCustomDeepGpu(device, task, stopped)
      assert(actual.values && !actual.customCpuFallback, 'Unexpected CPU fallback at 1e' + power)
      for (const key of ['values', 'signs', 'smooth']) {
        assert(expected[key].every((v, i) => v === actual[key]?.[i]), iterationFunction + ' 1e' + power + ' ' + key)
      }
    }
  }
  // 特殊関数を含む中間倍率の経路も、全画面を CPU に戻さず描く。
  for (const iterationFunction of ['zeta(c)+z', '0.5*(z+0.5)!+c']) {
    const corner = sign => [new fxp.FxP(unit/10n + sign*unit/500000n, precision), new fxp.FxP(-2n*unit/5n + sign*unit/500000n, precision)]
    const task = { ...scene, w: 80, h: 64, frameWidth: 80, frameHeight: 64,
      iterationFunction, frameTopLeft: corner(-1n), frameBottomRight: corner(1n), maxIter: 64,
      requiredPrecision: 32, supersampling: 0 }
    const actual = await renderCustomDeepGpu(device, task, stopped)
    assert(actual.values?.length === task.w * task.h, iterationFunction + ' missing medium zoom result')
    const deep = new CustomDeepZoom({ ...task, directOnly: true }, stopped)
    for (const [x, y] of [[0, 0], [40, 32], [79, 63]]) {
      const expected = deep.direct(x, y)
      assert((actual.values[y*task.w+x] === 2) === (expected[0] === 2), iterationFunction + ' classification')
    }
  }
  // 中間倍率で収束条件を共有できない画角では、f32 から再開せず CPU へ戻す。
  // 同じ式でも収束域の内部に局所モデルを作れれば WebGPU を使い続けられる。
  const newton = 'converge(z+c,z-(z^3-1)/(3*z^2),z^3-1,1e-5)'
  const medium = sign => [
    new fxp.FxP(unit / 10n + sign * unit / 500000n, precision),
    new fxp.FxP(-2n * unit / 5n + sign * unit / 500000n, precision),
  ]
  const unsafe = { ...scene, w: 80, h: 64, frameWidth: 80, frameHeight: 64, iterationFunction: newton,
    frameTopLeft: medium(-1n), frameBottomRight: medium(1n), maxIter: 64, requiredPrecision: 32, supersampling: 0 }
  assert((await renderCustomDeepGpu(device, unsafe, stopped)).customCpuFallback, 'Uncertain Newton frame did not fall back')
  const interior = sign => [
    new fxp.FxP(71n * unit / 100n + sign * half, precision),
    new fxp.FxP(-32n * unit / 100n + sign * half, precision),
  ]
  const safe = { ...unsafe, frameTopLeft: interior(-1n), frameBottomRight: interior(1n), requiredPrecision: 162 }
  const safeDeep = new CustomDeepZoom({ ...safe, directOnly: true }, stopped)
  const safeExpected = cpu.renderDeepSamples(safe, (x, y) => safeDeep.direct(x, y))
  const safeActual = await renderCustomDeepGpu(device, safe, stopped)
  for (const key of ['values', 'signs', 'smooth']) {
    assert(safeExpected[key].every((value, i) => value === safeActual[key]?.[i]), 'Newton basin interior ' + key)
  }
  for (const { expr } of functionPresets) {
    const task = { ...scene, iterationFunction: expr }
    const deep = new CustomDeepZoom(task, stopped)
    const expected = cpu.renderDeepSamples(task, (x, y) => deep.direct(x, y))
    const result = await renderCustomDeepGpu(device, task, stopped)
    if (isConvergenceIteration(expr) && !new CustomDeepZoom(task, stopped, true).references.length) {
      assert(result.customCpuFallback, expr + ' missing CPU fallback')
      continue
    }
    for (const key of ['values', 'signs', 'smooth']) {
      assert(expected[key].every((v, i) => v === result[key]?.[i]), expr + ' ' + key)
    }
  }
  // 虚部だけを折り返す式。単精度の絶対座標で反復を再開すると非発散域に縦縞が生じる。
  // 元の画角と、非発散画素が大部分を占める拡大先で高精度の直接計算と照合する。
  for (const [precision, x, y, zoom, width] of [
    [87, -37925802726909515151922587n, 113173847219368349693697288n, 3662778792569409234897085146163170n, 96],
    [90, -303406421815276121215380696n, 905390769672494241204208111n, 263065934005544714012537121814993432n, 48],
  ]) {
    const height = width * 5 / 8
    const span = (2n << BigInt(2 * precision)) / zoom
    const corner = sign => [new fxp.FxP(x + sign * span, precision), new fxp.FxP(y + sign * (span * 5n / 8n), precision)]
    const task = { ...scene, w: width, h: height, frameWidth: width, frameHeight: height, precision,
      requiredPrecision: precision - 48, iterationFunction: '(Re(z) - i*|Im(z)|)^2 + c',
      maxIter: 1000, supersampling: 0, frameTopLeft: corner(-1n), frameBottomRight: corner(1n) }
    const deep = new CustomDeepZoom(task, stopped)
    const expected = cpu.renderDeepSamples(task, (px, py) => deep.direct(px, py))
    const actual = await renderCustomDeepGpu(device, task, stopped)
    assert(!actual.customCpuFallback && actual.values?.length === width * height, 'Fold Im: CPU fallback')
    for (const key of ['values', 'signs', 'smooth']) {
      assert(expected[key].every((v, i) => Math.abs(v - actual[key][i]) <= (key === 'smooth' ? 1 : 0)),
        'Fold Im ' + precision + ' ' + key)
    }
  }
  // 参照が 102 で脱出し、それ以降も滞留する画素が多い Burning Ship の境界。
  // 旧実装は画面全体を CPU へ戻していた。直接計算で反復値と象限、Smooth の差を検証する。
  {
    const center = [-4707305793869401297105611545301504986n, -93804078832300246994209757403861620n]
    const span = (2n << 242n) / 813082245154623842945682061024066273280000000000000000n
    const corner = sign => center.map((v, i) => new fxp.FxP(v + sign * (i ? span * 2n / 3n : span), 121))
    const task = { ...scene, w: 96, h: 64, frameWidth: 96, frameHeight: 64, precision: 121, requiredPrecision: 73,
      iterationFunction: '(|Re(z)| - i*|Im(z)|)^2 + c', maxIter: 1000, smooth: true, supersampling: 0,
      frameTopLeft: corner(-1n), frameBottomRight: corner(1n) }
    const deep = new CustomDeepZoom(task, stopped)
    const expected = cpu.renderDeepSamples(task, (x, y) => deep.direct(x, y))
    const actual = await renderCustomDeepGpu(device, task, stopped)
    assert(!actual.customCpuFallback && actual.values?.length === task.w * task.h, 'Burning Ship 73 bits: CPU fallback')
    for (const key of ['values', 'signs']) {
      assert(expected[key].every((v, i) => v === actual[key][i]), 'Burning Ship 73 bits: ' + key)
    }
    assert(expected.smooth.every((v, i) => Math.abs(v - actual.smooth[i]) <= 1), 'Burning Ship 73 bits: Smooth')
    const small = { ...task, w: 24, h: 16, frameWidth: 24, frameHeight: 16 }
    for (const mode of [{ periodRotation: 0, showPeriodLabels: true },
      { trapSpec: { mode: 'distance_closest', shape: 'ring', size: 0.5 } }, { trapSpec: { mode: 'tia' } }]) {
      const orbitTask = { ...small, ...mode }
      const gpu = await renderDeepOrbits(device, orbitTask, stopped)
      const direct = await cpu.process({ ...orbitTask, directOnly: true })
      for (const key of mode.trapSpec ? ['otData', 'values', 'signs'] : ['rgba', 'orbitPeriods']) {
        // TIA は単精度で読み戻した途中座標全体の総和を使う。
        const tolerance = key !== 'otData' ? 0 : mode.trapSpec.mode === 'tia' ? 1e-5 : 1e-6
        assert(direct[key].every((v, i) => Math.abs(v - gpu[key]?.[i]) <= tolerance),
          'Burning Ship orbit ' + key)
      }
    }
  }
  // 長い動的履歴でも、GPU の作業領域を再利用した次の画素に前の軌道を混ぜない。
  {
    const task = { ...scene, w: 80, h: 64, frameWidth: 80, frameHeight: 64,
      iterationFunction: 'z*z+c+0.1*zDelay(n/2)', maxIter: 3000, supersampling: 0,
      frameTopLeft: [new fxp.FxP(unit-half, precision),new fxp.FxP(-half, precision)],
      frameBottomRight: [new fxp.FxP(unit+half, precision),new fxp.FxP(half, precision)] }
    const deep = new CustomDeepZoom(task, stopped)
    const expected = cpu.renderDeepSamples(task, (x, y) => deep.direct(x, y))
    const actual = await renderCustomDeepGpu(device, task, stopped)
    assert(expected.values.every((v, i) => v === actual.values?.[i]), 'Buffered history')
    const orbit = await renderDeepOrbits(device, { ...task, periodRotation: 0, showPeriodLabels: true }, stopped)
    assert(orbit.orbitPeriods?.length === task.w * task.h, 'Buffered orbit history')
    // 設定値だけでなく、実際に 2049 番目の点を参照する。
    const late = { ...task, w: 8, h: 6, frameWidth: 8, frameHeight: 6, smooth: false,
      iterationFunction: 'iflt(n,2050,c,5*zAt(n-1))' }
    const delayed = await renderCustomDeepGpu(device, late, stopped)
    assert(delayed.values?.length === 48 && delayed.values.every(v => v === 2054), 'Late history lookup')
  }
  const trapSpec = { mode: 'distance_closest', shape: 'ring', size: 0.5 }
  for (const fractalType of ['custom', 'julia-custom']) {
    for (const mode of [{ trapSpec }, { trapSpec: { mode: 'tia' } }, { periodRotation: 0, showPeriodLabels: true }]) {
      const task = { ...scene, ...mode, fractalType, iterationFunction: 'z^2+c', juliaRe: -1, maxIter: 96 }
      const expected = await cpu.process({ ...task, directOnly: true })
      const result = await renderDeepOrbits(device, task, stopped)
      for (const key of mode.trapSpec ? ['values', 'signs', 'smooth', 'otData'] : ['rgba', 'orbitPeriods']) {
        assert(expected[key].every((v, i) => v === result[key]?.[i]), fractalType + ' ' + key)
      }
      assert(await renderDeepOrbits(device, task, () => true) === null, 'Cancelled orbit returned an image')
    }
  }
}

async function checkDeepOrbitReadback(device) {
  const copies = []
  const counted = new Proxy(device, {
    get(target, key) {
      const value = Reflect.get(target, key, target)
      if (key === 'createCommandEncoder') return (...args) => new Proxy(value.apply(target, args), {
        get(encoder, method) {
          const operation = Reflect.get(encoder, method, encoder)
          if (method === 'copyBufferToBuffer') return (...args) => {
            copies.push(args[4])
            return operation.apply(encoder, args)
          }
          return typeof operation === 'function' ? operation.bind(encoder) : operation
        },
      })
      return typeof value === 'function' ? value.bind(target) : value
    },
  })
  const w = 7, h = 5, precision = 128
  const point = sign => [fxp.fromNumber(0.1 + sign * 2e-13, precision), fxp.fromNumber(-0.4 + sign * 1e-13, precision)]
  const task = { w, h, frameWidth: w, frameHeight: h, xOffset: 0, yOffset: 0,
    frameTopLeft: point(-1), frameBottomRight: point(1), precision, requiredPrecision: 60,
    iterationFunction: '0.5*z+0.125*zDelay(n/2)+c', fractalType: 'custom',
    smooth: true, supersampling: 0, maxIter: 512, escapeRadius: 4, finalOnly: true }
  const stopped = () => false
  const cpu = new MandelbrotCustom({ shouldStop: stopped })
  const period = { ...task, periodRotation: 39, showPeriodLabels: true }
  const expected = await cpu.process({ ...period, directOnly: true })
  for (const share of [false, true]) {
    copies.length = 0
    const actual = await renderDeepOrbits(counted, period, stopped, share)
    const bytes = copies.reduce((a, b) => a + b, 0)
    // 反復が 4,096 回に満たなければ、軌道全体を周期の判定に使う。
    assert(bytes === w*h*8*(share ? 1 : task.maxIter + 2), 'Unexpected deep period transfer size')
    for (const key of ['rgba', 'orbitPeriods'])
      assert(expected[key].every((value, i) => value === actual[key]?.[i]), 'Deep period readback parity ' + key)
  }
  // 周期128の中心を深く拡大し、共有経路と末尾転送の両方で最短周期を確認する。
  const bits = 176, unit = 1n << BigInt(bits)
  const re = fxp.fromNumber(-1.4011138049397753, bits).bigInt
  const span = unit / 10n ** 45n
  const deep128 = {
    ...period, iterationFunction: 'z*z+c', precision: bits, requiredPrecision: 156, maxIter: 1000,
    frameTopLeft: [new fxp.FxP(re - span, bits), new fxp.FxP(-span, bits)],
    frameBottomRight: [new fxp.FxP(re + span, bits), new fxp.FxP(span, bits)],
  }
  const direct = await cpu.process({ ...deep128, directOnly: true })
  assert(direct.orbitPeriods.every((p) => p === 128), 'Deep reference period 128')
  for (const share of [false, true]) {
    const actual = await renderDeepOrbits(counted, deep128, stopped, share)
    for (const key of ['rgba', 'orbitPeriods'])
      assert(direct[key].every((v, i) => actual[key]?.[i] === v), `Deep period 128 / ${share} ${key}`)
  }

  for (const [shape, captureStep] of [['ring', 5], ['bitmap', 8], ['ring', 512]]) {
    const trapTask = { ...task, trapSpec: { mode: 'capture_step', captureStep, shape, size: 1,
      bitmapWidth: 1, bitmapHeight: 1, bitmapData: Uint8ClampedArray.of(255, 0, 0, 255) } }
    copies.length = 0
    const actual = await renderDeepOrbits(counted, trapTask, stopped)
    assert(copies.reduce((a, b) => a + b, 0) === w*h*8, 'Unexpected shared capture size')
    copies.length = 0
    const full = await renderDeepOrbits(counted, trapTask, stopped, false)
    assert(full.otData.every((v, i) => Object.is(v, actual.otData[i])), 'Shared capture differs from replay')
    const bytes = copies.reduce((a, b) => a + b, 0)
    assert(bytes === w*h*8*(captureStep === task.maxIter ? task.maxIter + 2 : captureStep + 3), 'Unexpected trap capture size')
    const reference = await cpu.process({ ...trapTask, directOnly: true })
    for (const key of ['values', 'signs', 'smooth', 'otData'])
      assert(reference[key].every((value, i) => value === actual[key]?.[i]), 'Deep capture parity ' + key)
  }
  for (const [spec, supersampling] of [
    [{ mode: 'distance_average', shape: 'ring', size: 0.5 }, 0],
    [{ mode: 'distance_average', shape: 'triangle', size: 0.5, angle: 0.37 }, 2],
    [{ mode: 'distance_farthest', shape: 'parabola', size: 0.5, angle: 0.37 }, 0],
    [{ mode: 'distance_farthest', shape: 'point', threshold: 1.2 }, 0],
    [{ mode: 'distance_closest', shape: 'point' }, 0],
    [{ mode: 'capture_first', shape: 'point', threshold: 0.7 }, 0],
    [{ mode: 'tia' }, 0],
    [{ mode: 'distance_average', shape: 'bitmap', size: 3, bitmapWidth: 2, bitmapHeight: 2,
      bitmapData: new Uint8ClampedArray(16).fill(255), threshold: 0.9 }, 2],
  ]) {
    const trapTask = { ...task, trapSpec: spec, supersampling }
    copies.length = 0
    const actual = await renderDeepOrbits(counted, trapTask, stopped)
    const bytes = copies.reduce((a, b) => a + b, 0)
    assert(bytes === w*h*8*(supersampling || 1)**2, 'Unexpected certified trap transfer size: ' + spec.mode)
    const reference = await renderDeepOrbits(counted, trapTask, stopped, false)
    for (const key of ['values', 'signs', 'smooth', 'otData'])
      assert(reference[key].every((value, i) => Object.is(value, actual[key]?.[i])), 'Certified trap parity ' + key)
  }
  // 軌道が脱出しても平均が同じなら、標本ごとに必要なのは成否と終点だけ。
  for (const shape of ['point', 'bitmap']) {
    const trapTask = { ...task, iterationFunction: 'z+0.05*c', supersampling: 2,
      trapSpec: { mode: 'distance_average', shape, size: 2.5, bitmapWidth: 1, bitmapHeight: 1,
        bitmapData: Uint8ClampedArray.of(255, 0, 0, 255) } }
    copies.length = 0
    const actual = await renderDeepOrbits(counted, trapTask, stopped)
    assert(actual.values.every(v => v > 3), 'Expected escape')
    assert(copies.reduce((a, b) => a + b, 0) === w*h*4*16, 'Unexpected terminal readback')
    const full = await renderDeepOrbits(counted, trapTask, stopped, false)
    for (const key of ['values', 'signs', 'smooth', 'otData'])
      assert(full[key].every((v, i) => Object.is(v, actual[key]?.[i])), 'Escaped average ' + key)
  }
  // 物理テクセルをまたぐ場合と、量子化が別テクセルの色を選ぶ場合を別に検査する。
  const bitmapWidth = 4096, bitmapHeight = 2
  for (const [kind, expectedStride] of [['uv', 16], ['alpha', 8], ['fallback', 8 * (task.maxIter + 2)], ['escaped', 24]]) {
    const escaped = kind === 'escaped'
    const texel = kind === 'uv' || escaped ? 1000.5 / 4095 : 1001 / bitmapWidth
    const bitmapData = new Uint8ClampedArray(bitmapWidth * bitmapHeight * 4)
    for (let i = 0; i < bitmapWidth * bitmapHeight; i++) {
      const left = i % bitmapWidth < 1001
      bitmapData.set([left ? 12 : 248, 80, 191, kind === 'fallback' && left ? 127 : 255], i * 4)
    }
    const centered = sign => [point(sign)[0], fxp.fromNumber(sign * 1e-13, precision)]
    const trapTask = { ...task, ...(escaped ? { frameTopLeft: centered(-1), frameBottomRight: centered(1), maxIter: 1000 } : {}),
      iterationFunction: escaped ? 'z+0.04991*c' : 'c', trapSpec: { mode: kind === 'fallback' ? 'capture_first' : 'distance_closest', threshold: 0.4,
        shape: 'bitmap', size: 2.5, tx: (escaped ? 0.04991 * 0.1 : 0.1) + (0.5 - texel) * 2.5, ty: escaped ? 0.0001 : -0.3999,
        bitmapData, bitmapWidth, bitmapHeight } }
    copies.length = 0
    const actual = await renderDeepOrbits(counted, trapTask, stopped)
    assert(copies.reduce((a, b) => a + b, 0) === w * h * expectedStride, 'Bitmap visit transfer: ' + kind)
    if (kind === 'uv' || kind === 'fallback' || escaped) assert(new Set(actual.otData).size === 2, 'Expected nonuniform bitmap: ' + kind)
    if (escaped) assert(actual.values.every(v => v > 3), 'Expected visible escaped trap colors')
    const reference = await renderDeepOrbits(counted, trapTask, stopped, false)
    for (const key of ['values', 'signs', 'smooth', 'otData'])
      assert(reference[key].every((value, i) => Object.is(value, actual[key]?.[i])), 'Bitmap visit parity ' + kind + ' ' + key)
  }

}

async function checkDeepScratchReuse(device) {
  const counts = { readback: 0, submissions: 0 }
  let injectMapFailure = false
  const queue = new Proxy(device.queue, {
    get(target, key) {
      const value = Reflect.get(target, key, target)
      if (key === 'submit') return (...args) => {
        counts.submissions++
        return value.apply(target, args)
      }
      return typeof value === 'function' ? value.bind(target) : value
    },
  })
  const counted = new Proxy(device, {
    get(target, key) {
      if (key === 'queue') return queue
      const value = Reflect.get(target, key, target)
      if (key === 'createBuffer') return (settings) => {
        const buffer = value.call(target, settings)
        if (settings.usage & GPUBufferUsage.MAP_READ) {
          counts.readback++
          const map = buffer.mapAsync.bind(buffer)
          buffer.mapAsync = (...args) => {
            if (injectMapFailure) throw new Error('injected deep mapping failure')
            return map(...args)
          }
        }
        return buffer
      }
      return typeof value === 'function' ? value.bind(target) : value
    },
  })
  const precision = 176, unit = 1n << 176n, half = 2n * unit / 10n ** 45n
  const box = (center, direction) => [
    new fxp.FxP(center + direction * half, precision),
    new fxp.FxP(direction * half, precision),
  ]
  const task = { w: 13, h: 9, frameWidth: 13, frameHeight: 9, xOffset: 0, yOffset: 0,
    precision, requiredPrecision: 162, iterationFunction: '0.5*z+0.125*zDelay(n/2)+c',
    fractalType: 'custom', smooth: true, supersampling: 2, maxIter: 96, escapeRadius: 4,
    frameTopLeft: box(unit / 8n, -1n), frameBottomRight: box(unit / 8n, 1n), finalOnly: true, readEscapeZ: true }
  const outside = { ...task, frameTopLeft: box(unit * 5n, -1n), frameBottomRight: box(unit * 5n, 1n) }
  const stopped = () => false
  const inside = await renderCustomDeepGpu(counted, task, stopped)
  const outsideResult = await renderCustomDeepGpu(counted, outside, stopped)
  assert(inside.values.every(v => v === 2) && outsideResult.values.every(v => v >= 4),
    'Reusing scratch retained the previous frame')
  assert(counts.readback === 1, 'Deep sequential frames should reuse readback storage')
  const [a, b] = await Promise.all([
    renderCustomDeepGpu(counted, outside, stopped), renderCustomDeepGpu(counted, task, stopped),
  ])
  equal(a, outsideResult)
  equal(b, inside)
  assert(counts.readback === 2, 'Concurrent deep frames must not share active readback storage')
  const beforeCancel = counts.submissions
  assert(await renderCustomDeepGpu(counted, task, () => counts.submissions > beforeCancel) === null,
    'Stopped GPU frame returned stale output')
  equal(inside, await renderCustomDeepGpu(counted, task, stopped))
  injectMapFailure = true
  let rejected = false
  try {
    await renderCustomDeepGpu(counted, outside, stopped)
  } catch (error) {
    rejected = error.message === 'injected deep mapping failure'
  }
  injectMapFailure = false
  const readbacksBeforeRecovery = counts.readback
  equal(outsideResult, await renderCustomDeepGpu(counted, outside, stopped))
  assert(rejected && counts.readback > readbacksBeforeRecovery, 'Failed deep readback was retained')
}

async function checkMandelbrotReadback() {
  const renderer = new MandelbrotWebGPU({ onGpuUpdate() {} }, new WorkerContext(), error => { throw new Error(error) })
  const device = await renderer.devicePromise
  const pipeline = renderer.mandelbrotPipeline
  const buffers = []
  const fixtures = [
    ['values', 'Values', new Int32Array([2, 4, 17, 100, 9])],
    ['signs', 'Signs', new Uint32Array([0, 1, 128, 255, 2])],
    ['zreal', 'Zreal', new Float32Array([-1.25, 0, 2.5, 3, -7])],
    ['zimag', 'Zimag', new Float32Array([4, -2, 0, 1.5, 6])],
    ['smooth', 'Smooth', new Int32Array([0, 255, 256, -1, 127])],
  ]
  try {
    for (const [name, suffix, data] of fixtures) {
      const source = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
      const target = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
      buffers.push(source, target)
      pipeline[`${name}Buffer`] = source
      pipeline[`result${suffix}Buffer`] = target
      device.queue.writeBuffer(source, 0, data)
    }
    for (const doSmooth of [true, false, true]) {
      const output = await pipeline.readResults({ doSmooth })
      for (const [name, , data] of fixtures) {
        const expected = name === 'signs' ? new Int8Array(data)
          : name === 'smooth' ? (doSmooth ? new Uint8ClampedArray(data) : new Uint8ClampedArray(data.length)) : data
        assert(expected.every((value, i) => Object.is(value, output[name][i])), `Mandelbrot ${name}: readback changed`)
      }
      assert(buffers.every(buffer => buffer.mapState === 'unmapped'), 'Mandelbrot left a mapped buffer')
    }
    const selective = await pipeline.readResults({ doSmooth: true, readEscapeZ: false })
    assert(selective.zreal === null && selective.zimag === null, 'Unused escape channels were returned')
    for (const [name, , data] of fixtures.filter(([name]) => !['zreal', 'zimag'].includes(name))) {
      const expected = name === 'signs' ? new Int8Array(data)
        : name === 'smooth' ? new Uint8ClampedArray(data) : data
      assert(expected.every((value, i) => Object.is(value, selective[name][i])), `Selective Mandelbrot ${name} changed`)
    }
    assert(buffers.every(buffer => buffer.mapState === 'unmapped'), 'Selective readback left a mapped buffer')
  } finally {
    for (const buffer of buffers) buffer.destroy()
  }
}

async function checkMandelbrotReuse() {
  const renderer = new MandelbrotWebGPU({ onGpuUpdate() {} }, new WorkerContext(), error => { throw new Error(error) })
  const device = await renderer.devicePromise
  const errors = []
  device.addEventListener('uncapturederror', event => errors.push(event.error.message))
  const pipeline = renderer.mandelbrotPipeline
  const params = { w: 7, h: 5, indices: Uint32Array.from({ length: 35 }, (_, i) => i), max_iter: 32, doSmooth: true, bailout: 16, supersampling: 0 }
  try {
    await pipeline.beforeRun(params)
    const original = new Map(pipeline.buffers)
    for (const name of ['valuesBuffer', 'smoothBuffer', 'signsBuffer', 'zrealBuffer', 'zimagBuffer']) {
      device.queue.writeBuffer(pipeline[name], 0, new Uint32Array(35).fill(123))
    }
    await pipeline.finish()
    await pipeline.beforeRun(params)
    assert([...original].every(([name, buffer]) => pipeline.buffers.get(name) === buffer), 'Mandelbrot recreated buffers')
    const cleared = await pipeline.readResults(params)
    assert(Object.values(cleared).every(channel => channel.every(value => value === 0)), 'Previous render leaked into new output')

    await pipeline.beforeRun({ ...params, max_iter: 64 })
    assert(pipeline.zBuffer !== original.get('zBuffer'), 'Reference storage did not resize')
    assert(pipeline.valuesBuffer === original.get('valuesBuffer'), 'Iteration change reallocated pixel storage')
    await pipeline.beforeRun({ ...params, doSmooth: false, supersampling: 2 })
    assert(pipeline.valuesBuffer === original.get('valuesBuffer'), 'Shader change reallocated pixel storage')
    await pipeline.beforeRun({ ...params, w: 3, h: 3, indices: new Uint32Array(9) })
    assert(pipeline.valuesBuffer.size === 36 && pipeline.indexBuffer.size === 36 + 8, 'Resize retained wrong buffer size')
    await device.queue.onSubmittedWorkDone()
    assert(errors.length === 0, errors.join('\n'))
  } finally {
    pipeline.dispose()
    assert(pipeline.buffers.size === 0, 'Disposed pipeline retained resources')
  }
}

async function checkReferenceBoundaryAndFinalReadback() {
  let output
  const renderer = new MandelbrotWebGPU({ onGpuUpdate(answer) { if (answer.isFinished) output = answer } }, new WorkerContext(), error => { throw new Error(error) })
  const device = await renderer.devicePromise
  const pipeline = renderer.mandelbrotPipeline
  device.pushErrorScope('validation')
  try {
    renderer.max_iter = 1000
    // 許容される最後の反復で脱出し、脱出値を示す点を追加する。
    const ref = await renderer.calculate_reference(fxp.fromNumber(0.2500098571777344, 64).bigInt, 0n, 64n, 64, 256)
    assert(ref.zBuffer.byteLength === 8016, 'Fixture no longer reproduces the reported 8016-byte orbit')
    const params = { w: 7, h: 5, indices: new Uint32Array(35), max_iter: 1000, doSmooth: true, bailout: 256, supersampling: 0 }
    await pipeline.beforeRun(params)
    assert(pipeline.zBuffer.size === 8016 && pipeline.zqErrorBoundBuffer.size === 4008, 'Missing final reference point capacity')
    device.queue.writeBuffer(pipeline.zBuffer, 0, ref.zBuffer)
    device.queue.writeBuffer(pipeline.zqErrorBoundBuffer, 0, ref.zqErrorBoundBuffer)
    await device.queue.onSubmittedWorkDone()
    let rejected = false
    try { await pipeline.run({ ...params, zBuffer: new Float32Array(2006), zqErrorBoundBuffer: ref.zqErrorBoundBuffer }) }
    catch (error) { rejected = error instanceof RangeError }
    assert(rejected, 'Oversized reference reached writeBuffer')

    let reads = 0
    const readResults = pipeline.readResults.bind(pipeline)
    pipeline.readResults = async data => { reads++; return readResults(data) }
    const stats = []
    for (const zoom of [1, 1e6, 1e10]) {
      const cx = fxp.fromNumber(-0.743643887037151, 80)
      const cy = fxp.fromNumber(0.13182590420533, 80)
      const half = fxp.fromNumber(2 / zoom, 80)
      const task = { w: 127, h: 95, frameWidth: 127, frameHeight: 95, xOffset: 0, yOffset: 0,
        frameTopLeft: [cx.subtract(half), cy.subtract(half)], frameBottomRight: [cx.add(half), cy.add(half)],
        maxIter: 1000, precision: 80, smooth: true, supersampling: 0, escapeRadius: 4,
        fractalType: 'mandelbrot', resetCaches: true, paramHash: 'parity', skipTopLeft: false }
      let baseline
      for (const finalOnly of [false, true]) {
        reads = 0
        await renderer.process({ ...task, finalOnly, jobToken: crypto.randomUUID(), jobId: crypto.randomUUID() })
        assert(output?.isFinished && !output.error, 'Deep zoom render failed')
        if (!finalOnly) baseline = output
        else { equal(baseline, output); assert(reads === 1, 'Preparation must read full channels only once') }
        stats.push({ zoom, finalOnly, reads })
      }
    }
    // 参照列の周期から集合内を早く確定しても、反復上限まで計算した場合と全チャンネルが一致すること。
    const calculate = renderer.calculate_reference
    let cycles = 0
    for (const [re, im, zoom, supersampling] of [[-1.0001, 0.0001, 1e6, 0], [-0.7436423, 0.1318265, 1.5e5, 0], [-0.7436423, 0.1318265, 1.5e5, 2]]) {
      const cx = fxp.fromNumber(re, 80), cy = fxp.fromNumber(im, 80), half = fxp.fromNumber(2 / zoom, 80)
      const task = { w: 95, h: 95, frameWidth: 95, frameHeight: 95, xOffset: 0, yOffset: 0,
        frameTopLeft: [cx.subtract(half), cy.subtract(half)], frameBottomRight: [cx.add(half), cy.add(half)],
        maxIter: 3000, precision: 80, smooth: true, supersampling, escapeRadius: 4,
        fractalType: 'mandelbrot', resetCaches: true, paramHash: 'cycle', skipTopLeft: false, finalOnly: true }
      const outputs = []
      for (const shortcut of [true, false]) {
        renderer.calculate_reference = async (...args) => {
          const ref = await calculate.apply(renderer, args)
          if (shortcut && ref.cycle) cycles++
          return shortcut ? ref : { ...ref, cycle: null }
        }
        await renderer.process({ ...task, jobToken: crypto.randomUUID(), jobId: crypto.randomUUID() })
        assert(output?.isFinished && !output.error, 'Reference cycle render failed')
        outputs.push(output)
      }
      equal(outputs[0], outputs[1])
      if (zoom === 1e6) assert(outputs[0].values.every(value => value === 2), 'Interior view must stay inside')
    }
    renderer.calculate_reference = calculate
    assert(cycles > 0, 'Fixture no longer has a periodic reference')
    console.info('Preparation readback comparison', stats)
    globalThis.animationReadbackComparison = stats
  } finally {
    const error = await device.popErrorScope()
    pipeline.dispose()
    assert(!error, error?.message)
  }
}

async function checkOrbitTrapCapture(device) {
  const trap = new OrbitTrapWebGPU(null, { devicePromise: Promise.resolve(device) })
  const point = (x, y) => [fxp.fromNumber(x, 80), fxp.fromNumber(y, 80)]
  const bitmap = {
    shape: 'bitmap', size: 1, tx: 2.5, ty: 0.25, bitmapWidth: 2, bitmapHeight: 2, bitmapBackgroundColor: '#ffffff',
    bitmapData: Uint8ClampedArray.of(255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 255, 0, 0, 0, 0),
  }
  const task = {
    w: 1, h: 1, frameWidth: 1, frameHeight: 1, xOffset: 0, yOffset: 0,
    frameTopLeft: point(2, -0.25), frameBottomRight: point(3, 0.75),
    smooth: false, escapeRadius: 4, maxIter: 1000, supersampling: 2, iterationFunction: 'z*z+c',
  }
  try {
    for (const fractalType of ['mandelbrot', 'custom']) {
      for (const trapSpec of [
        { ...bitmap, mode: 'capture_step', captureStep: 1 },
        { ...bitmap, mode: 'capture_first', startIter: 0, threshold: 1 },
      ]) {
        const { rgba } = await trap.render({ ...task, trapSpec, fractalType })
        assert(rgba.length === 4 && rgba.every((v, i) => v === [159, 128, 159, 255][i]),
          `Orbit Trap bitmap ${fractalType} ${trapSpec.mode}: got ${rgba}`)
      }
    }
    // z+c では第1点が画像に入り、第2点で脱出する。透明画素・不透明画素を同じ軌道から合成する。
    const { rgba } = await trap.render({
      ...task, fractalType: 'custom', iterationFunction: 'z+c',
      trapSpec: { ...bitmap, mode: 'distance_closest' },
    })
    assert(rgba.length === 4 && rgba.every((v, i) => v === [159, 128, 159, 255][i]),
      `Orbit Trap fused closest/escape: got ${rgba}`)
    // +0*n は数値を保ちつつ内部判定を外す。境界では全標本の結果が必要。
    const history = {
      ...task, fractalType: 'custom', w: 17, h: 9, frameWidth: 17, frameHeight: 9,
      frameTopLeft: point(-2, -1), frameBottomRight: point(2, 1),
      trapSpec: { shape: 'ring', mode: 'distance_average', size: 0.5 },
    }
    const fast = await trap.render({ ...history, iterationFunction: '0.5*z+0.125*zAt(n/2)+c' })
    const full = await trap.render({ ...history, iterationFunction: '0.5*z+0.125*zAt(n/2+0)+c+0*n' })
    assert(fast.rgba.every((value, i) => value === full.rgba[i]), 'Orbit Trap history SS')
    assert(new Set(new Uint32Array(fast.rgba.buffer)).size > 1, 'Orbit Trap history boundary')
  } finally {
    trap._destroyOutputResources()
    trap._destroyBitmapBuffer()
  }
}

// 実UIと同じ16pxタイルで、CPUのFloat32格納から最終RGBAまで完全一致を確認する。
async function checkTia(device) {
  const w=39,h=27,base={w,h,frameWidth:w,frameHeight:h,xOffset:0,yOffset:0,maxIter:96,escapeRadius:4,
    z0Real:0,z0Imag:0,z0Components:'both',juliaComponents:'both',juliaRe:-0.8,juliaIm:0.156,trapSpec:{mode:'tia'},
    colorPatternId:'tia_triangle',patternCycles:4,inSetColor:[13,26,53],skipTopLeft:false}
  const conditions=[
    ['Mandelbrot','mandelbrot','z^2+c',0,true,0,-.5,0],
    ['Cubic SS2','custom','z^3+c',2,true,0,0,0],
    ['Burning Ship','custom','(|Re(z)|-i*|Im(z)|)^2+c',0,false,0,-.5,0],
    ['Julia SS2','julia','z^2+c',2,true,0,0,0],
    ['Real Julia SS2','julia','z^2+c',2,true,0,0,0],
    ['Shifted cubic','custom','z^3+c',0,true,0,0,.125],
    ['Custom TIA colors','custom','z^3+c',3,true,0,0,0,'tia_triangle',12.7],
    ['Zero TIA cycles','mandelbrot','z^2+c',0,true,0,-.5,0,'tia_triangle',0],
    ['History','custom','0.5*z+c+0.125*zDelay(2)',0,true,0,1.5,0],
    ['Division','custom','z^2+c/(1+z^2)',0,true,0,0,0],
    ['Branch','custom','iflt(Re(z),0,z^2-c,z^2+c)',0,true,0,0,0],
    ['Sine','custom','sin(z)+c',0,false,0,1.5,0],
    ['Mixed Exp','custom','0.5*exp(z)+c',0,true,0,0,0],
    ['Mixed Sine','custom','z^2+0.25*sin(z+c)',0,true,0,0,0],
    ['Deep cubic','custom','z^3+c',0,true,350,1.5,.25],
    ['Deep history','custom','2*z+c+0.25*zDelay(2)',0,true,100,1.5,.25],
    ['Subnormal branch','custom','iflt(Re(c),0,5,0)',0,false,350,0,0],
    ['Cosine palette','mandelbrot','z^2+c',3,false,0,-.5,0,'cosine_rgb',64],
    ['Custom Cosine','custom','z^3+c',2,true,0,0,0,'cosine_rgb',8.7],
    ['HSL palette','mandelbrot','z^2+c',0,true,0,-.5,0,'hsl_capture',1],
  ]
  const reports=[]
  for(const [name,fractalType,iterationFunction,supersampling,smooth,depth,cx,cy,pattern='tia_triangle',cycles=4] of conditions){
    const precision=Math.max(80,depth*4+100),unit=1n<<BigInt(precision),half=depth?unit/10n**BigInt(depth):2n*unit
    const x=BigInt(Math.round(cx*1024))*unit/1024n,y=BigInt(Math.round(cy*1024))*unit/1024n
    const corner=sign=>[new fxp.FxP(x+sign*half,precision),new fxp.FxP(y+sign*half*BigInt(h)/BigInt(w),precision)]
    const task={...base,fractalType,iterationFunction,supersampling,smooth,precision,requiredPrecision:depth?Math.ceil(depth*Math.log2(10))+10:15,
      frameTopLeft:corner(-1n),frameBottomRight:corner(1n),colorPatternId:pattern,patternCycles:cycles,
      ...(name==='Real Julia SS2'?{juliaIm:0}:{}),...(name==='Custom TIA colors'?{patternColors:[[251,8,19],[6,220,128],[31,17,234]]}:name==='Custom Cosine'?{patternColors:[[201,6,231],[11,245,37]]}:{})}
    assert(canRenderTiaGpu(task),'TIA admission '+name)
    const render=new OrbitTrapWebGPU(null,{devicePromise:Promise.resolve(device)})
    const actual=await render.render(task)
    const cpu=depth||fractalType==='custom'?new MandelbrotCustom({shouldStop:()=>false}):new MandelbrotFloat({shouldStop:()=>false}),
      palette=new OrbitTrapPalette('test',name,task.trapSpec,makeOrbitTrapColorFn(pattern,task.patternColors,cycles),{inSetColor:task.inSetColor}),expected=new Uint8ClampedArray(w*h*4)
    for(let yy=0;yy<h;yy+=16)for(let xx=0;xx<w;xx+=16){
      const tw=Math.min(16,w-xx),th=Math.min(16,h-yy),value=await cpu.process({...task,w:tw,h:th,xOffset:xx,yOffset:yy}),tile=new Uint8ClampedArray(tw*th*4)
      palette.renderPixels(tile,null,value.values,value.smooth,value.signs,null,false,value.zreal,value.zimag,value.otData)
      for(let j=0;j<th;j++)expected.set(tile.subarray(j*tw*4,(j+1)*tw*4),4*((yy+j)*w+xx))
    }
    assert(expected.every((v,i)=>v===actual.rgba[i]),name+' TIA RGBA differs')
    const counts=actual.tiaDiagnostics;assert(counts.gpuColored+counts.gpuInside+counts.corrected===w*h,name+' pixel count')
    if(['Mandelbrot','Cubic SS2','Burning Ship','Julia SS2','History','Deep cubic','Deep history'].includes(name))assert(counts.gpuColored>0,name+' no GPU TIA work')
    if(['Mandelbrot','Cubic SS2','Real Julia SS2','Custom TIA colors','Zero TIA cycles'].includes(name)){
      assert(counts.gpuEvaluatedPixels<w*h,name+' conjugate row certificate not used')
      assert(counts.gpuPacked>0,name+' GPU palette not used')
    }
    if(['Burning Ship','Julia SS2','Shifted cubic','Deep cubic','Deep history'].includes(name))
      assert(counts.gpuEvaluatedPixels===w*h,name+' unjustified mirrored result')
    if(['Cosine palette','Custom Cosine'].includes(name))assert(counts.gpuPacked>0,name+' GPU cosine color not certified')
    if(name.startsWith('Deep'))assert(counts.corrected===0,name+' expected fully certified')
    if(name==='Subnormal branch')assert(counts.corrected>0,'Fixed point sign underflow must not be guessed')
    assert(await renderTiaWebGPU(device,task,()=>true)===null,'TIA cancellation')
    reports.push({name,...counts})
  }
  // 377×440の実UIで標準CPUのmaxIter+1回目にだけ脱出した対称2画素。
  // TIAを96回に保ちつつ通常脱出判定の差を検出する。
  const precision=58,point=(re,im)=>[new fxp.FxP(BigInt(re),precision),new fxp.FxP(BigInt(im),precision)]
  for(const yOffset of [208,224]){
    const task={...base,w:16,h:16,frameWidth:377,frameHeight:440,xOffset:112,yOffset,precision,requiredPrecision:13,maxIter:96,
      frameTopLeft:point('-720575940379279360','-672792389956250224'),frameBottomRight:point('432345564227567616','672792389956250224'),
      fractalType:'mandelbrot',iterationFunction:'z^2+c',smooth:true,supersampling:0,patternCycles:12.7,inSetColor:[0,0,0]}
    const expected=await new MandelbrotFloat({shouldStop:()=>false}).process(task),gpu=await renderTiaWebGPU(device,task),rgba=new Uint8ClampedArray(16*16*4),
      palette=new OrbitTrapPalette('tia','TIA',task.trapSpec,makeOrbitTrapColorFn('tia_triangle',undefined,12.7))
    palette.renderPixels(rgba,null,expected.values,expected.smooth,expected.signs,null,false,expected.zreal,expected.zimag,expected.otData)
    assert(rgba.every((v,i)=>v===gpu.rgba[i]),'Standard last escape regression '+yOffset)
    reports.push({name:'Standard last escape '+yOffset,...gpu.tiaDiagnostics})
  }
  assert(!canRenderTiaGpu({...base,fractalType:'custom',iterationFunction:'converge(z+c,z/2,z,0.01)'}),'Convergence needs independent proof')
  return 'PASS: TIA CPU/GPU RGBA parity, GPU outcomes, exact deep zoom, palette, cancellation\n'+JSON.stringify(reports,null,2)
}

async function run() {
  const errors = []
  const renderer = new MandelbrotCustomWebGPU({ onGpuUpdate() {} }, new WorkerContext(), error => errors.push(error))
  const device = await renderer.devicePromise
  assert(device, 'WebGPU is required; this test must not silently pass on CPU')
  if(new URLSearchParams(location.search).get('case')==='tia') {try{return await checkTia(device)}finally{renderer.pipeline.dispose()}}
  device.addEventListener('uncapturederror', event => errors.push(event.error.message))
  const params = {
    w: 63, h: 35, max_iter: 120, refr: -2, refi: -1, ddr0: 0, ddi0: 0,
    ddr: 3 / 63, ddi: 2 / 35, doSmooth: true, bailout: 256,
    supersampling: 0, iterationFunction: 'z*z + c', z0: [0, 0],
  }
  try {
    const reference = await renderer.renderDirect(params)
    assert(reference.values.some(value => value > 4), 'Expected escaping pixels')
    for (const variant of [
      {},
      { iterationFunction: 'z*z + c + 0.2*zDelay(5)', supersampling: 2 },
      { iterationFunction: 'z*z + c + 0.2*zDelay(n/2)', supersampling: 2 },
      { isJulia: true, juliaC: [-0.7, 0.2] },
      { iterationFunction: 'converge(z+c,z/2,z,0.01)', supersampling: 2 },
    ]) for (const doSmooth of [true, false]) {
      const selectedParams = { ...params, ...variant, doSmooth }
      const full = await renderer.renderDirect(selectedParams)
      const reduced = await renderer.renderDirect({ ...selectedParams, readEscapeZ: false })
      for (const name of ['values', 'smooth', 'signs']) {
        if (full[name] === null) assert(reduced[name] === null, `${name} should be absent`)
        else assert(full[name].every((value, i) => Object.is(value, reduced[name][i])), `Reduced ${name} changed`)
      }
      assert(reduced.zreal === null && reduced.zimag === null, 'Direct readback returned escape channels')
      const reducedResources = renderer.pipeline.resources
      assert(reducedResources.packed && reducedResources.readBuffers[0].size === reducedResources.stride, 'One word per pixel')
      assert(!reducedResources.signsBuffer && !reducedResources.smoothBuffer &&
        !reducedResources.zrealBuffer && !reducedResources.zimagBuffer, 'Unexpected storage for packed results')
      await renderer.renderDirect({ ...selectedParams, readEscapeZ: false })
      assert(renderer.pipeline.resources === reducedResources, 'Reduced readback did not reuse resources')
    }
    equal(reference, await renderer.renderDirect(params))
    const resources = renderer.pipeline.resources
    equal(reference, await renderer.renderDirect(params))
    assert(renderer.pipeline.resources === resources, 'Repeated render must reuse resources')
    for (const change of [{ doSmooth: false }, { w: 37, h: 19 }, { supersampling: 2 }, { iterationFunction: 'z*z + c + 0.2*zDelay(5)' }]) {
      await renderer.renderDirect({ ...params, ...change })
      equal(reference, await renderer.renderDirect(params))
    }
    const pipeline = renderer.pipeline.pipeline
    await renderer.renderDirect({ ...params, bailout: 64 })
    assert(renderer.pipeline.pipeline === pipeline, 'Uniform-only change recompiled the shader')
    equal(reference, await renderer.renderDirect(params))

    // 巨大な画像を確保せず、小さいサイズでデバイスのバッファ上限に対する代替経路を検証する。
    renderer.pipeline.disposeResources()
    const limitedDevice = new Proxy(device, {
      get(target, key) {
        if (key === 'limits') return { maxBufferSize: params.w * params.h * 4 + 8 }
        const value = Reflect.get(target, key, target)
        return typeof value === 'function' ? value.bind(target) : value
      },
    })
    renderer.pipeline.devicePromise = Promise.resolve(limitedDevice)
    equal(reference, await renderer.renderDirect(params))
    assert(renderer.pipeline.resources.readBuffers.length === 5, 'Large readback must split at device limit')
    const reducedLimited = await renderer.renderDirect({ ...params, readEscapeZ: false })
    assert(renderer.pipeline.resources.readBuffers.length === 1, 'Packed readback must fit a single channel')
    assert(reference.values.every((value, i) => value === reducedLimited.values[i]), 'Split reduced readback changed values')
    // 21 ビットに収まらない上限では反復値を切り詰めず、従来の分割読み戻しを使う。
    const wide = await renderer.renderDirect({ ...params, iterationFunction: '5', max_iter: 2 ** 22,
      bailout: 16, readEscapeZ: false, doSmooth: true })
    assert(!renderer.pipeline.resources.packed && renderer.pipeline.resources.readBuffers.length === 3, 'Wide readback')
    assert(wide.values.every(v => v === 4), 'Wide iterations')
    renderer.pipeline.devicePromise = Promise.resolve(device)
    equal(reference, await renderer.renderDirect(params))

    // マッピング失敗時にキャッシュを解放し、次の描画で復旧できること。
    renderer.pipeline.resources.readBuffers[0].mapAsync = async () => { throw new Error('injected mapping failure') }
    let rejected = false
    try { await renderer.renderDirect(params) } catch { rejected = true }
    assert(rejected && renderer.pipeline.resources === null, 'Failed mapping retained cached resources')
    equal(reference, await renderer.renderDirect(params))

    equal(reference, await renderer.renderDirect(params))
    await checkMandelbrotReadback()
    await checkMandelbrotReuse()
    await checkReferenceBoundaryAndFinalReadback()
    await checkPerturbationShaderParity(device)
    // 転送量とビット単位の一致は、共通カーネルを使わない従来の計算の契約。共通カーネルは rebased-deep-zoom で検査する。
    await withoutRebase(() => checkCustomDeepZoom(device))
    await checkDeepScratchReuse(device)
    await withoutRebase(() => checkDeepOrbitReadback(device))
    await checkCustomShaderParity(device)
    await checkOrbitTrapCapture(device)
    await device.queue.onSubmittedWorkDone()
    assert(errors.length === 0, errors.join('\n'))
    return 'PASS: selective escape-channel readback (standard/history/Julia, Smooth OFF/ON, SS OFF/2), reduced staging reuse and device-limit fallback, repeated renders, odd dimensions, resize, smooth, supersampling, history, bailout, map failure recovery, Mandelbrot channel readback, buffer reuse, 8016-byte reference boundary, deep-zoom final-only readback parity, optimized shader parity (SS OFF/2/4/8/16/32), custom iteration-limit parity, custom deep zoom and composited RGBA, deep scratch reuse/concurrency/stop/recovery, compact/short deep period and Orbit Trap transfers, Orbit Trap bitmap capture and nearest-color parity'
  } finally {
    renderer.pipeline.dispose()
  }
}

try {
  document.querySelector('#result').textContent = await run()
  document.documentElement.dataset.result = 'passed'
} catch (error) {
  document.querySelector('#result').textContent = error.stack
  document.documentElement.dataset.result = 'failed'
  console.error(error)
}

import { checkComplexRotateCpu, checkComplexRotateGpu } from './complexRotateTests.mjs'
import { checkFormulaFormsCpu, checkFormulaFormsGpu, formulaCases } from './formulaFormsCases.mjs'
import { BuddhabrotWebGPU } from '../buddhabrotWebGPU.mjs'
import { functionPresets } from '../functionPresets.mjs'
import * as fxp from '../fxp.mjs'
import { MandelbrotCustom } from '../mandelbrotCustom.mjs'
import { MandelbrotCustomWebGPU } from '../mandelbrotCustomWebGPU.mjs'
import { renderOrbitPeriodWebGPU } from '../orbitPeriodWebGPU.mjs'
import { OrbitTrapWebGPU } from '../orbitTrapBitmapWebGPU.mjs'
import { convergenceRgb } from '../palette.js'
import { CONVERGED_FLAG } from '../sharedCalculations.mjs'
import { WorkerContext } from '../workerContext.mjs'

const assert = (condition, message) => {
  if (!condition) throw new Error(message)
}
const context = { shouldStop: () => false }

async function run() {
  const adapter = await navigator.gpu?.requestAdapter()
  const device = await adapter?.requestDevice()
  assert(device, 'WebGPU device unavailable')
  checkComplexRotateCpu()
  await checkComplexRotateGpu(device)
  checkFormulaFormsCpu()
  await checkFormulaFormsGpu(device)
  const gpu = new MandelbrotCustomWebGPU(
    { onGpuUpdate() {} },
    new WorkerContext(),
    (error) => {
      throw new Error(error)
    },
    { devicePromise: Promise.resolve(device) },
  )
  class TestBuddhabrot extends BuddhabrotWebGPU {
    initGpu() {
      return Promise.resolve(device)
    }
  }
  const buddha = new TestBuddhabrot({ width: 32, height: 32 })
  class FixedSampleBuddhabrot extends TestBuddhabrot {
    async _startGpu(params, originalDevice) {
      // 実際のシェーダーで既知の c を固定し、乱数サンプリングと独立に投影を検証する。式の評価と密度の読み戻しには通常の処理を使う。
      const fixedDevice = new Proxy(originalDevice, {
        get(target, key) {
          if (key === 'createShaderModule')
            return (descriptor) =>
              target.createShaderModule({
                ...descriptor,
                code: descriptor.code.replace(
                  'let sample = vec2<f32>(rx, ry);',
                  `let sample = vec2<f32>(${params.fixedSample[0].toFixed(8)}, ${params.fixedSample[1].toFixed(8)});`,
                ),
              })
          const value = Reflect.get(target, key, target)
          return typeof value === 'function' ? value.bind(target) : value
        },
      })
      await super._startGpu(params, fixedDevice)
    }
  }
  const fixedBuddha = new FixedSampleBuddhabrot({ width: 32, height: 32 })
  const trap = new OrbitTrapWebGPU(null, { devicePromise: Promise.resolve(device) })
  // 配色で分類の誤りが隠れる前に、実際のシェーダーから反復の印を読む。座標変換やユニフォームは通常どおり使う。
  const trapShader = trap._shaderCode.bind(trap)
  trap._shaderCode = (...args) =>
    trapShader(...args).replace(
      'outPixels[idx] = colorFromTrap(iterValue, trapValue);',
      'outPixels[idx] = u32(iterValue);',
    )
  let checks = 0
  device.pushErrorScope('validation')
  try {
    // 左右対称な Mandelbrot では上下反転を見落とすため、Burning Ship の非対称点を使う。
    const ship = functionPresets.find((preset) => preset.label === 'Burning Ship')
    const shipTask = {
      w: 1, h: 2, frameWidth: 1, frameHeight: 2, xOffset: 0, yOffset: 0,
      frameTopLeft: [fxp.fromNumber(-1), fxp.fromNumber(-0.5)],
      frameBottomRight: [fxp.fromNumber(-1), fxp.fromNumber(1.5)],
      maxIter: 128, escapeRadius: 4, smooth: false, supersampling: 0,
      fractalType: 'custom', iterationFunction: ship.expr, z0: [0, 0],
      trapSpec: { mode: 'distance_closest', shape: 'ring', size: 0.5 },
    }
    gpu.iterationFunction = ship.expr
    const shipCpu = await new MandelbrotCustom(context).process(shipTask)
    const shipGpu = await gpu.calculate(1, 2, shipTask)
    const shipTrap = await trap.render(shipTask)
    for (const [upper, lower] of [shipCpu.values, shipGpu.values, [shipTrap.rgba[0], shipTrap.rgba[4]]]) {
      assert(upper === 2 && lower >= 4, 'Burning Ship: -1 + 0.5i must be inside and -1 - 0.5i outside')
      checks++
    }

    // ζ の零点を求める反復は、傾きの桁落ちと、左半平面で値が単精度を超える点を含む。
    const zeros = functionPresets.find((preset) => preset.label === 'Newton · Zeta Zeros').expr
    for (const [name, x, y, agreement] of [['origin', 0, 0, 0.95], ['far left', 0.5, -17.5, 0.8]]) {
      const task = { ...shipTask, w: 64, h: 36, frameWidth: 64, frameHeight: 36, maxIter: 384, trapSpec: null, iterationFunction: zeros,
        frameTopLeft: [fxp.fromNumber(x - 2), fxp.fromNumber(y - 1.125)],
        frameBottomRight: [fxp.fromNumber(x + 2), fxp.fromNumber(y + 1.125)] }
      const cpu = await new MandelbrotCustom(context).process(task)
      gpu.iterationFunction = zeros
      const actual = await gpu.calculate(64, 36, task)
      const equal = actual.values.filter((value, i) => value === cpu.values[i]).length / actual.values.length
      assert(equal >= agreement, `Zeta zeros ${name}: only ${(100 * equal).toFixed(1)}% of the counts agree`)
      checks++
    }

    // z0=0 の偏角が不定値になると、GPU では全画素が初回で脱出して単色になる。
    // z*arg(z) は丸め誤差だけでも約 2 割の画素が変わるため、下限を低くする。
    // 平方根と対数は、負の実数の虚部と、初回で脱出する ln(0) の扱いも CPU とそろえる。
    for (const [iterationFunction, agreement] of [
      ['z*arg(z) + c', 0.7], ['z*z + arg(z) + c', 0.98], ['arg(z) + c', 0.98],
      ['z*sqrt(z-1) + c', 0.98], ['z*z + 0.1*ln(Re(c)) + c', 0.98], ['z*ln(z) + c', 1],
    ]) {
      const task = { ...shipTask, w: 64, h: 48, frameWidth: 64, frameHeight: 48, maxIter: 200, iterationFunction,
        frameTopLeft: [fxp.fromNumber(-2.5), fxp.fromNumber(-1.5)],
        frameBottomRight: [fxp.fromNumber(1.5), fxp.fromNumber(1.5)] }
      const cpu = await new MandelbrotCustom(context).process({ ...task, trapSpec: null })
      gpu.iterationFunction = iterationFunction
      const actual = await gpu.calculate(64, 48, { ...task, trapSpec: null })
      const trapped = await trap.render(task)
      for (const [name, value] of [['escape', (i) => actual.values[i]], ['Orbit Trap', (i) => trapped.rgba[i * 4]]]) {
        const equal = cpu.values.filter((expected, i) => value(i) === expected).length / cpu.values.length
        assert(equal >= agreement, `${iterationFunction} ${name}: only ${(100 * equal).toFixed(1)}% of the counts agree`)
        checks++
      }
    }

    // カスタム式を埋め込む周期パレットのシェーダーでも、特殊関数で脱出した画素を分類する。
    const periodTask = {
      ...shipTask, w: 1, h: 1, frameWidth: 1, frameHeight: 1,
      frameTopLeft: [fxp.fromNumber(5), fxp.fromNumber(0)],
      frameBottomRight: [fxp.fromNumber(5), fxp.fromNumber(0)],
      iterationFunction: 'let(q,-z*z/4,sum(k,0,16,q^k/(k!)^2))+c',
      periodRotation: 0,
      showPeriodLabels: true,
    }
    const periodCpu = await new MandelbrotCustom(context).process(periodTask)
    const periodGpu = await renderOrbitPeriodWebGPU(device, periodTask)
    assert(periodGpu?.rgba?.every((component, i) => component === periodCpu.rgba[i]), 'Special function Orbit Period colors differ')
    checks++

    // 実部の符号を残す式で、-1 ± 0.125i の周期を区別する。
    const folded = { ...shipTask, iterationFunction: '(Re(z) - i*|Im(z)|)^2 + c',
      frameTopLeft: [fxp.fromNumber(-1), fxp.fromNumber(-0.125)],
      frameBottomRight: [fxp.fromNumber(-1), fxp.fromNumber(0.375)],
      trapSpec: null, periodRotation: 0, showPeriodLabels: true }
    const foldedCpu = await new MandelbrotCustom(context).process(folded)
    const foldedGpu = await renderOrbitPeriodWebGPU(device, folded)
    assert(foldedCpu.orbitPeriods[0] !== foldedCpu.orbitPeriods[1], 'Fold Im: expected asymmetric orbits')
    assert(foldedGpu?.orbitPeriods?.every((v, i) => v === foldedCpu.orbitPeriods[i]), 'Fold Im: Orbit Period differs')
    checks++

    // 短周期、CPU 補正、上下の共役対称性、Julia の非対称な固定値をまとめて照合する。
    for (const iterationFunction of ['sin(z)+c', 'cos(z)+c', 'tan(z)^2+c', 'exp((z^2*Im(z)))+c']) {
      for (const [fractalType, supersampling, juliaIm, showPeriodLabels] of [
        ['custom', 0, 0, true], ['custom', 2, 0, false], ['julia-custom', 0, 0.2, true],
      ]) {
        const task = { ...periodTask, trapSpec: null, iterationFunction, fractalType, supersampling,
          showPeriodLabels, juliaRe: -0.5, juliaIm, maxIter: 512, w: 41, h: 32, frameWidth: 41, frameHeight: 32,
          frameTopLeft: [fxp.fromNumber(-2), fxp.fromNumber(-1.5)],
          frameBottomRight: [fxp.fromNumber(2), fxp.fromNumber(1.5)] }
        const cpu = await new MandelbrotCustom(context).process(task)
        const actual = await renderOrbitPeriodWebGPU(device, task)
        assert(actual.rgba.every((v, i) => v === cpu.rgba[i]), iterationFunction + ' period colors')
        assert(showPeriodLabels ? actual.orbitPeriods.every((v, i) => v === cpu.orbitPeriods[i]) :
          !actual.orbitPeriods, iterationFunction + ' period labels')
        checks++
      }
    }

    // 収束式の初回と n を含むステップで、状態が同じでも反復を打ち切らない。
    for (const iterationFunction of ['converge(z,z,20-n,0.01)', 'converge(z,z/2,z,0.01)']) {
      const task = { ...shipTask, iterationFunction, z0: [0, 0], maxIter: 48 }
      gpu.iterationFunction = iterationFunction
      const expected = await new MandelbrotCustom(context).process(task)
      const actual = await gpu.calculate(1, 2, task)
      const trapped = await trap.render(task)
      assert(expected.values.every((v,i) => v === actual.values[i] && v === trapped.rgba[i * 4]), 'Convergence repeated state')
      checks++
    }

    // 画素の座標は 0.75 + 0.5i。各モードの初期値を直接指定した結果と比較する。
    for (const [z0Components, z0Real, z0Imag] of [['real', -0.25, 0.5], ['imag', 0.75, -0.125], ['none', 0.75, 0.5]]) {
      const point = [fxp.fromNumber(0.75), fxp.fromNumber(-0.5)]
      const task = {
        ...shipTask, h: 1, frameHeight: 1, frameTopLeft: point, frameBottomRight: point,
        iterationFunction: 'z*z+c', z0: [-0.25, -0.125], z0Components,
      }
      gpu.iterationFunction = task.iterationFunction
      const expected = await new MandelbrotCustom(context).process({ ...task, z0Components: 'both', z0Real, z0Imag })
      const actual = await gpu.calculate(1, 1, task)
      const trapped = await trap.render(task)
      assert(actual.values[0] === expected.values[0] && trapped.rgba[0] === expected.values[0], 'z0 escape: ' + z0Components)
      assert(actual.zreal[0] === expected.zreal[0] && actual.zimag[0] === expected.zimag[0], 'z0 endpoint: ' + z0Components)
      const origin = [fxp.fromNumber(0), fxp.fromNumber(0)]
      const period = {
        ...task, frameTopLeft: origin, frameBottomRight: origin, periodRotation: 0,
        z0Real: z0Components === 'real' ? 0 : 5, z0Imag: z0Components === 'imag' ? 0 : 5,
      }
      const cpu = await new MandelbrotCustom(context).process({ ...period, z0Components: 'both', z0Real: 0, z0Imag: 0 })
      const result = await renderOrbitPeriodWebGPU(device, period)
      assert(result?.rgba?.every((v, i) => v === cpu.rgba[i]), 'z0 period: ' + z0Components)
      checks += 3
    }

    // 未固定成分の参照値だけを脱出半径の外に置き、原点の軌道が動かないことを確認する。
    for (const juliaComponents of ['real', 'imag']) {
      const task = {
        ...shipTask, h: 1, frameHeight: 1, fractalType: 'julia-custom', iterationFunction: 'z*z+c',
        frameTopLeft: [fxp.fromNumber(0), fxp.fromNumber(0)], frameBottomRight: [fxp.fromNumber(0), fxp.fromNumber(0)],
        juliaComponents, juliaRe: juliaComponents === 'real' ? 0 : 5, juliaIm: juliaComponents === 'imag' ? 0 : 5,
      }
      gpu.iterationFunction = task.iterationFunction
      const actual = await gpu.calculate(1, 1, task)
      const trapped = await trap.render(task)
      assert(actual.values[0] === 2 && trapped.rgba[0] === 2, `Julia ${juliaComponents} escaped at the origin`)
      const period = { ...task, periodRotation: 0 }
      const cpu = await new MandelbrotCustom(context).process(period)
      const result = await renderOrbitPeriodWebGPU(device, period)
      assert(result?.rgba?.every((v, i) => v === cpu.rgba[i]), `Julia ${juliaComponents} period differs`)
      checks += 3
    }

    const roots = [[1, 0], [-0.5, Math.sqrt(3) / 2], [-0.5, -Math.sqrt(3) / 2]]
    const newton = functionPresets.find((preset) => preset.label === 'Newton · Cube Roots of Unity').expr
    for (const [real, imag] of roots) {
      const point = [fxp.fromNumber(0.9 * real), fxp.fromNumber(-0.9 * imag)]
      for (const fractalType of ['custom', 'julia-custom']) {
        const task = {
          ...shipTask, w: 1, h: 1, frameWidth: 1, frameHeight: 1,
          frameTopLeft: point, frameBottomRight: point, fractalType, iterationFunction: newton,
          juliaRe: 0, juliaIm: 0, smooth: true,
        }
        gpu.iterationFunction = newton
        const cpu = await new MandelbrotCustom(context).process(task)
        const actual = await gpu.calculate(1, 1, task)
        const gpuTrap = await trap.render(task)
        for (const result of [cpu, actual]) {
          assert(result.signs[0] & CONVERGED_FLAG, 'Newton orbit should converge')
          assert(Math.hypot(result.zreal[0] - real, -result.zimag[0] - imag) < 1e-5, 'Incorrect Newton root')
        }
        assert(cpu.values[0] === actual.values[0] && cpu.values[0] === gpuTrap.rgba[0], 'Newton iteration counts differ')
        checks++
      }
    }

    // 極の近くと保存済みの更新式を、現在のプリセット一覧に依存せず検証する。
    const copy = functionPresets.find(({ label }) => label === 'Newton · Mandelbrot Copy')
    const fifthRoots = 'converge(z+c, (4/5)*z + 1/(5*z^4), z^5-1, 1e-5)'
    const sineBasins = 'converge(z+c, z - tan(z-i), sin(z-i), 1e-5)'
    const fifthRoot = [Math.cos(2 * Math.PI / 5), Math.sin(2 * Math.PI / 5)]
    const newtonCases = [
      [newton, 0.2, 0, null, roots[0]],
      [newton, 1e-7, 0, null, roots[0]],
      ['converge(z+c, (2*z^3+1)/(3*z^2), z^3-1, 1e-5)', 0.00001, 0, null, roots[0]],
      [newton, 0, 0, null, null],
      [fifthRoots, 0.3, 0.8, null, fifthRoot],
      [fifthRoots, 0.3, 0.8, 0, fifthRoot],
      [sineBasins, -3, 1.2, null, [-Math.PI, 1]],
      [sineBasins, 3, 0.8, 0, [Math.PI, 1]],
      [functionPresets.find(({ label }) => label === 'Newton · Bessel Zeros').expr, 2.2, 0.15, null, [2.4048255577, 0]],
      [functionPresets.find(({ label }) => label === 'Newton · Zeta Zeros').expr, 0.45, 14, null, [0.5, 14.1347251417]],
      [copy.expr, 1.01, 0, null, roots[0]],
      [copy.expr, 1, 0, null, null],
      [copy.expr, 1e-7, 0, 1, roots[0]],
    ]
    for (const [iterationFunction, re, im, juliaRe, root] of newtonCases) {
      const point = [fxp.fromNumber(re), fxp.fromNumber(-im)]
      const task = {
        ...shipTask, w: 1, h: 1, frameWidth: 1, frameHeight: 1,
        frameTopLeft: point, frameBottomRight: point, iterationFunction,
        fractalType: juliaRe === null ? 'custom' : 'julia-custom', juliaRe, juliaIm: 0,
        readEscapeZ: true,
      }
      gpu.iterationFunction = iterationFunction
      const cpu = await new MandelbrotCustom(context).process(task)
      const actual = await gpu.calculate(1, 1, task)
      const gpuTrap = await trap.render(task)
      const description = `${iterationFunction} @ ${re} + ${im}i, c=${juliaRe}`
      for (const result of [cpu, actual]) {
        assert(Boolean(result.signs[0] & CONVERGED_FLAG) === Boolean(root), `Incorrect convergence: ${description}`)
        if (root) {
          const error = Math.hypot(result.zreal[0] - root[0], -result.zimag[0] - root[1])
          assert(error < 1e-5 * Math.hypot(...root), `Incorrect root (${result.zreal[0]}, ${-result.zimag[0]}): ${description}`)
        } else {
          assert(result.values[0] === 5, `The pole must stop the orbit immediately: ${description}`)
        }
      }
      assert(gpuTrap.rgba[0] === actual.values[0], `Orbit Trap stopped at a different step: ${description}`)
      checks += 3
    }
    // 全幅と一部のタイルのどちらでも、中央画素は極そのものを指す。
    for (const [w, xOffset] of [[800, 0], [3, 399]]) {
      const task = {
        ...shipTask, w, h: 1, frameWidth: 800, frameHeight: 1, xOffset,
        frameTopLeft: [fxp.fromNumber(-2), fxp.fromNumber(0)],
        frameBottomRight: [fxp.fromNumber(2), fxp.fromNumber(0)],
        iterationFunction: newton, trapSpec: null,
      }
      gpu.iterationFunction = newton
      const result = await gpu.calculate(w, 1, task)
      assert(result.values[400 - xOffset] === 5, 'The center pixel must hit the pole')
      assert(result.signs[401 - xOffset] & CONVERGED_FLAG, 'The pixel next to the pole must converge')
      checks += 2
    }

    for (const [fractalType, saturation] of [['custom', 0.82], ['julia-custom', 0.82], ['custom', 0.35], ['julia-custom', 0]]) {
      const iterationFunction = fractalType === 'custom' ? 'converge(c, z, 0, 0)' : 'converge(z, z, 0, 0)'
      const task = {
        ...shipTask, w: 1, h: 1, frameWidth: 1, frameHeight: 1,
        frameTopLeft: [fxp.fromNumber(0), fxp.fromNumber(0)],
        frameBottomRight: [fxp.fromNumber(1), fxp.fromNumber(0)],
        fractalType, iterationFunction, juliaRe: 0, juliaIm: 0, supersampling: 2, trapSpec: null,
        convergenceSupersampling: { density: 0, rotate: 0, saturation },
      }
      gpu.iterationFunction = iterationFunction
      const expectedLeft = convergenceRgb(true, -0.25, 0, 220, 0, saturation)
      const expectedRight = convergenceRgb(true, 0.25, 0, 220, 0, saturation)
      const expected = [...expectedLeft.map((v, i) => Math.round((v + expectedRight[i]) / 2)), 255]
      const cpu = await new MandelbrotCustom(context).process(task)
      const actual = await gpu.calculate(1, 1, task)
      for (const result of [cpu, actual]) {
        assert(result.rgba?.every((value, i) => value === expected[i]), `Expected mixed basin colors: ${result.rgba}`)
      }
      checks += 2
    }

    for (const [real, imag, converges] of [[0.319, 1.633, false], [0.42, 1.66, true]]) {
      const point = [fxp.fromNumber(real), fxp.fromNumber(-imag)]
      const task = {
        ...shipTask, w: 1, h: 1, frameWidth: 1, frameHeight: 1, maxIter: 400,
        frameTopLeft: point, frameBottomRight: point, iterationFunction: copy.expr, trapSpec: null,
      }
      gpu.iterationFunction = copy.expr
      const cpu = await new MandelbrotCustom(context).process(task)
      const actual = await gpu.calculate(1, 1, task)
      for (const result of [cpu, actual]) {
        assert(Boolean(result.signs[0] & CONVERGED_FLAG) === converges, 'Unexpected Newton copy orbit classification')
        assert((result.values[0] === 2) === !converges, 'Newton copy orbit stopped for the wrong reason')
      }
      checks += 2
    }

    const expressions = [
      '4+Im(c)',
      '4+Im(z)',
      '4+Im(z)+Re(zAt(0))+Re(zDelay(1))',
      '4+Re(c)+Re(ZAT (00))+Re(zDelay(02))',
      '3+|Z|+||c|-1|+1e-3',
      'z^1e+0+1e-3+i',
      'z+i',
      'c*i',
      'c+i',
      'z*z+c*i',
      '0.5*(z+0.5)! + c',
      'z*z + rotate(c, i*|Im(z)|)',
      'z*z + rotate(c, i*|Re(z)|)',
      'z*z+c+i',
      'z*z+i+c/i',
      'exp(1000+Re(c))*i+c',
      'exp(1000+Re(c))',
      '1e21+i',
      '1e20+i',
      '0.5*i',
    ]
    for (const expr of expressions) {
      for (const maxIter of [0, 4, 5, 64]) {
        for (const escapeRadius of [0.25, 4, 8]) {
          for (const smooth of [false, true]) {
            for (const isJulia of [false, true]) {
              const z0Imag = expr === '4+Im(z)' ? 0.5 : 0
              const task = {
                w: 1,
                h: 1,
                frameWidth: 1,
                frameHeight: 1,
                xOffset: 0,
                yOffset: 0,
                frameTopLeft: [fxp.fromNumber(0.25), fxp.fromNumber(0.5)],
                frameBottomRight: [fxp.fromNumber(0.25), fxp.fromNumber(0.5)],
                maxIter,
                smooth,
                supersampling: 0,
                fractalType: isJulia ? 'julia-custom' : 'custom',
                iterationFunction: expr,
                z0: [0, z0Imag],
                z0Real: 0,
                z0Imag,
                escapeRadius,
                juliaRe: 0.25,
                juliaIm: 0.5,
              }
              const cpu = await new MandelbrotCustom(context).process(task)
              gpu.iterationFunction = expr
              const actual = await gpu.calculate(1, 1, task)
              assert(gpu.pipeline.pipeline, 'Ordinary test did not run on GPU')
              assert(!actual.error, actual.error)
              assert(
                (actual.values[0] === 2) === (cpu.values[0] === 2),
                `CPU/GPU escape mismatch: ${expr}, N=${maxIter}, R=${escapeRadius}, smooth=${smooth}, Julia=${isJulia}`,
              )
              assert(actual.values[0] === 2 || actual.values[0] >= 4, `Invalid escaped marker: ${expr}`)
              if (expr === '4+Im(c)' && maxIter > 0 && escapeRadius === 4) {
                assert((actual.values[0] !== 2) === isJulia, 'Im(c) read the wrong side of the real axis')
              }
              if (expr === '4+Im(z)' && maxIter > 0 && escapeRadius === 4) {
                assert((actual.values[0] !== 2) === !isJulia, 'Im(z) read the wrong side of the real axis')
              }
              checks++
            }
          }
        }
      }
    }

    const rationalExpression = '(z+1-i)(z-1+i)/(z+1i)(z-1-i) + c'
    for (const [real, inSet] of [
      [-3, false],
      [-2.5, true],
    ]) {
      const point = [fxp.fromNumber(real), fxp.fromNumber(0)]
      const task = {
        w: 1,
        h: 1,
        frameWidth: 1,
        frameHeight: 1,
        xOffset: 0,
        yOffset: 0,
        frameTopLeft: point,
        frameBottomRight: point,
        maxIter: 64,
        smooth: false,
        supersampling: 0,
        fractalType: 'custom',
        iterationFunction: rationalExpression,
        z0: [0, 0],
        z0Real: 0,
        z0Imag: 0,
        escapeRadius: 4,
      }
      const cpu = await new MandelbrotCustom(context).process(task)
      gpu.iterationFunction = rationalExpression
      const actual = await gpu.calculate(1, 1, task)
      assert(gpu.pipeline.pipeline, 'Rational expression test did not run on GPU')
      assert(!actual.error, actual.error)
      assert((cpu.values[0] === 2) === inSet, `Unexpected CPU escape classification at c=${real}`)
      assert(actual.values[0] === cpu.values[0], `CPU/GPU rational expression mismatch at c=${real}`)
      checks++
    }

    for (const expr of ['z+i', 'c+i', 'z*z+c', '1e21+i', '0.5*i', 'zDelay(n/2)+i']) {
      for (const maxIter of [4, 5]) {
        for (const escapeRadius of [0.25, 4]) {
          for (const smooth of [false, true]) {
            for (const isJulia of [false, true]) {
              const task = {
                w: 1,
                h: 1,
                frameWidth: 1,
                frameHeight: 1,
                xOffset: 0,
                yOffset: 0,
                frameTopLeft: [fxp.fromNumber(0), fxp.fromNumber(isJulia ? 0 : 5)],
                frameBottomRight: [fxp.fromNumber(0), fxp.fromNumber(isJulia ? 0 : 5)],
                maxIter,
                smooth,
                supersampling: 0,
                escapeRadius,
                fractalType: isJulia ? 'julia-custom' : 'custom',
                iterationFunction: expr,
                z0Real: 0,
                z0Imag: 0,
                juliaRe: 0,
                juliaIm: 5,
                trapSpec: { mode: 'distance_closest', shape: 'ring', size: 0.5 },
              }
              const cpu = await new MandelbrotCustom(context).process(task)
              const actual = await trap.render(task)
              assert(
                (actual.rgba[0] === 2) === (cpu.values[0] === 2),
                `Orbit Trap escape mismatch: ${expr}, N=${maxIter}, R=${escapeRadius}, smooth=${smooth}, Julia=${isJulia}`,
              )
              checks++
            }
          }
        }
      }
    }

    // ランダムな密度画像の比較に頼らず、軌道が通る位置を直接検証する。
    // サンプルしたすべての c は同じ z+i の軌道をたどる。
    const base = {
      width: 32,
      height: 32,
      samples: 64,
      maxIter: 5,
      gpu: true,
      fractalType: 'custom',
      iterationFunction: 'z+i',
      center: { x: 0, y: 0 },
      zoom: 0.25,
      escapeRadius: 4,
      z0Real: 0,
      z0Imag: 0,
      palette: { bands: [{ color: [255, 255, 255], cum: 1, ratio: 1 }] },
    }
    async function density(options, expectedIndices, runner = buddha) {
      let completion
      runner.onComplete = (result) => {
        completion = result
      }
      device.pushErrorScope('validation')
      await runner.start({ ...base, ...options })
      const error = await device.popErrorScope()
      assert(!error, error?.message)
      assert(!runner._cpuRunner, 'Buddhabrot unexpectedly fell back to CPU')
      assert(completion && !completion.error, completion?.error || 'Missing GPU completion')
      const actual = Array.from(runner.densityR.keys()).filter((i) => runner.densityR[i] > 0)
      assert(
        JSON.stringify(actual) === JSON.stringify(expectedIndices),
        `Buddhabrot orbit mismatch: ${JSON.stringify(options)}, got ${actual}, expected ${expectedIndices}`,
      )
      checks++
    }
    const convergingOrbit = 'converge(1, z/2, z, 0.25)'
    await density({ iterationFunction: convergingOrbit, mode: 'buddha', escapeRadius: 0.1 }, [16 * 32 + 16, 16 * 32 + 17, 16 * 32 + 18])
    await density({ iterationFunction: convergingOrbit, mode: 'antibuddha', escapeRadius: 0.1 }, [])
    // 1 → erf(1)/2 → erf(erf(1)/2)/2。最後の2点は同じセルに入る。
    await density({ iterationFunction: 'converge(1, integral(t,0,z,8,exp(-t*t))/sqrt(pi), z, 0.25)', mode: 'buddha' }, [16 * 32 + 16, 16 * 32 + 18])
    // 原点から始まる軌道の偏角。arg(0)=0 なので 0 → 1 → 2 と進み、次で脱出する。
    await density({ iterationFunction: 'z+arg(z)+1', escapeRadius: 2.5, mode: 'buddha' }, [16 * 32 + 18, 16 * 32 + 20])
    const vertical = [8, 10, 12, 14].map((y) => y * 32 + 16)
    await density({ mode: 'buddha' }, vertical)
    await density({ iterationFunction: 'Z+I+1e-3*Re(zDelay (02))', mode: 'buddha' }, vertical)
    await density({ iterationFunction: 'zAt(n)+i', mode: 'buddha' }, vertical)
    await density({ mode: 'antibuddha' }, [])
    await density({ maxIter: 4, mode: 'buddha' }, [])
    await density({ maxIter: 4, mode: 'antibuddha' }, vertical)
    for (const iterationFunction of ['c*i', 'c+i', 'exp(1000+Re(c))*i+c', 'exp(1000+Re(c))', '1e21+i', '1e20+i']) {
      await density({ iterationFunction, mode: 'buddha' }, [])
      if (!iterationFunction.startsWith('c')) await density({ iterationFunction, mode: 'antibuddha' }, [])
    }
    await density({ iterationFunction: '0', z0Imag: 5, mode: 'buddha' }, [])
    await density({ iterationFunction: '0', z0Imag: 5, mode: 'antibuddha' }, [])
    // f32 で表せない係数を持つ式は、CPU の密度で完了する。
    const fallbackParams = {
      ...base,
      iterationFunction: 'z+i+1e40*mod(n,2)',
      mode: 'buddha',
      sampleSeed: 42,
    }
    const fallback = new TestBuddhabrot({ width: 32, height: 32 })
    try {
      const runFallback = (gpu) => new Promise((resolve, reject) => {
        fallback.onComplete = (result) => {
          if (result.error) reject(result.error)
          else resolve(fallback.densityR.slice())
        }
        fallback.start({ ...fallbackParams, gpu }).catch(reject)
      })
      const gpuRequested = await runFallback(true)
      const cpuRequested = await runFallback(false)
      assert(cpuRequested.some((value) => value > 0), 'CPU fallback did not draw any orbit')
      // Worker の完了順で Float32 の加算順が変わる。描画セルは一致させ、密度の丸めだけを許容する。
      assert(gpuRequested.every((value, i) => {
        const expected = cpuRequested[i]
        return Math.abs(value - expected) <= Math.max(Math.abs(value), Math.abs(expected)) * 4 * 2 ** -23
      }), 'CPU fallback drew a different Buddhabrot orbit')
      checks++
    } finally {
      fallback.dispose()
    }
    // 大きな半径の二乗は f32 であふれる。成分ごとの上限判定で番兵値を除き、対角方向の有限な点を保持することを確認する。
    for (const mode of ['buddha', 'antibuddha']) {
      await density(
        { iterationFunction: '1e20+i', escapeRadius: 2e20, center: { x: 1e20, y: 0 }, zoom: 1e-20, mode },
        [],
      )
      await density(
        { iterationFunction: '8e19+8e19*i', escapeRadius: 2e20, zoom: 1e-20, mode },
        mode === 'antibuddha' ? [9 * 32 + 22] : [],
      )
    }
    await density(
      {
        iterationFunction: 'z+60000*i',
        escapeRadius: 200000,
        center: { x: 0, y: -111000 },
        zoom: 0.00001,
        maxIter: 4,
        mode: 'buddha',
      },
      [10, 15, 20].map((y) => y * 32 + 16),
    )
    for (const [iterationFunction, fixedSample, points] of [
      [
        'z*z+c*i',
        [0, -1],
        [
          [0, -1],
          [0, -2],
        ],
      ],
      [
        'z*z+c/i',
        [0, 1],
        [
          [0, 1],
          [0, 2],
        ],
      ],
      [
        'z*z+c+i',
        [1, -1],
        [
          [1, -1],
          [2, -1],
        ],
      ],
      [
        'z*z+i+c/i',
        [1, 1],
        [
          [1, 1],
          [1, 2],
        ],
      ],
      [
        'z*z+2*c+1+i',
        [0, -0.5],
        [
          [0, -0.5],
          [0.5, -0.5],
        ],
      ],
      [
        'z*z+(c+i)*i',
        [0, -2],
        [
          [0, -2],
          [0, -3],
        ],
      ],
    ]) {
      const indices = points.map(([x, y]) => Math.floor(16 - y * 2) * 32 + Math.floor(x * 2 + 16)).sort((a, b) => a - b)
      await density({ iterationFunction, fixedSample, mode: 'buddha' }, indices, fixedBuddha)
      await density({ iterationFunction, fixedSample, mode: 'antibuddha', maxIter: 2 }, indices, fixedBuddha)
    }
    await density(
      {
        iterationFunction: 'z*z+c*i',
        fractalType: 'julia-custom',
        fixedSample: [0, 0],
        juliaRe: 0,
        juliaIm: -1,
        mode: 'buddha',
      },
      [16, 18, 20].map((x) => 16 * 32 + x),
      fixedBuddha,
    )
    for (const juliaComponents of ['real', 'imag']) {
      await density({
        iterationFunction: 'z*z+c', fractalType: 'julia-custom', fixedSample: [0, 0],
        juliaComponents, juliaRe: juliaComponents === 'real' ? 0 : 5, juliaIm: juliaComponents === 'imag' ? 0 : 5,
        mode: 'antibuddha',
      }, [16 * 32 + 16], fixedBuddha)
    }
    for (const z0Components of ['real', 'imag', 'none']) {
      await density({
        iterationFunction: 'z*z+c', fixedSample: [0, 0], z0Components,
        z0Real: z0Components === 'real' ? 0 : 5, z0Imag: z0Components === 'imag' ? 0 : 5,
        mode: 'antibuddha',
      }, [16 * 32 + 16], fixedBuddha)
    }
    // 同じ画角で CPU/GPU の実画像を描き、投影の数値検証に加えてブラウザー上で向きとクリッピングを確認できるようにする。
    const width = 400
    const height = 300
    const preview = {
      width,
      height,
      maxIter: 256,
      samples: 500000,
      palette: {
        bands: [
          { color: [0, 0, 0], cum: 0.01 },
          { color: [255, 100, 25], cum: 0.1 },
          { color: [60, 170, 255], cum: 1 },
        ],
      },
      iterationFunction: 'z*z+c*i',
      fractalType: 'custom',
      mode: 'buddha',
      center: { x: 0, y: 0.5 },
      zoom: 0.8,
      escapeRadius: 4,
      z0Real: 0,
      z0Imag: 0,
      gpu: true,
    }
    const ordinary = await new MandelbrotCustom(context).process({
      w: width,
      h: height,
      frameWidth: width,
      frameHeight: height,
      xOffset: 0,
      yOffset: 0,
      frameTopLeft: [fxp.fromNumber(-2.5), fxp.fromNumber(-1.375)],
      frameBottomRight: [fxp.fromNumber(2.5), fxp.fromNumber(2.375)],
      maxIter: preview.maxIter,
      iterationFunction: preview.iterationFunction,
      fractalType: 'custom',
      escapeRadius: 4,
      smooth: false,
      supersampling: 0,
    })
    const normalImage = new ImageData(width, height)
    for (let i = 0; i < ordinary.values.length; i++) {
      const value = ordinary.values[i]
      normalImage.data[i * 4] = value === 2 ? 0 : Math.min(255, value * 3)
      normalImage.data[i * 4 + 1] = value === 2 ? 0 : Math.min(255, value * 5)
      normalImage.data[i * 4 + 2] = value === 2 ? 0 : Math.min(255, 70 + value * 6)
      normalImage.data[i * 4 + 3] = 255
    }
    document.querySelector('#ordinary').getContext('2d').putImageData(normalImage, 0, 0)
    await buddha.start(preview)
    assert(!buddha._cpuRunner, 'Preview must render on GPU')
    const channels = [buddha.densityR, buddha.densityG, buddha.densityB]
    const maxima = channels.map((channel) => channel.reduce((maximum, value) => Math.max(maximum, value), 1))
    const densityImage = new ImageData(width, height)
    for (let i = 0; i < width * height; i++) {
      for (let ch = 0; ch < 3; ch++) {
        densityImage.data[i * 4 + ch] = 255 * Math.sqrt(channels[ch][i] / maxima[ch])
      }
      densityImage.data[i * 4 + 3] = 255
    }
    document.querySelector('#buddha').getContext('2d').putImageData(densityImage, 0, 0)
    const error = await device.popErrorScope()
    assert(!error, error?.message)
    document.querySelector('#result').textContent = `PASS: complex-angle rotation, ${formulaCases.length} formula values, and ${checks} escape and Buddhabrot orbit checks (CPU/WebGPU)`
  } finally {
    gpu.pipeline.dispose()
    buddha.stop()
    fixedBuddha.stop()
    trap._destroyOutputResources()
    trap._destroyBitmapBuffer()
    device.destroy()
  }
}

try {
  await run()
} catch (error) {
  document.querySelector('#result').textContent = 'FAIL: ' + (error.stack || error)
  console.error(error)
}

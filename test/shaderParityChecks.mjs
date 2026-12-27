import { MandelbrotCustomWebGPU } from '../mandelbrotCustomWebGPU.mjs'
import { WorkerContext } from '../workerContext.mjs'
import { legacyCustomShader } from './fixtures/legacyCustomShader.mjs'

import { MandelbrotWebGPU } from '../mandelbrotWebGPU.mjs'
import * as fxp from '../fxp.mjs'
import { legacyPerturbationShader } from './fixtures/legacyPerturbationShader.mjs'

const assert = (condition, message) => { if (!condition) throw new Error(message) }

export async function checkCustomShaderParity(device) {
  const create = () => new MandelbrotCustomWebGPU({ onGpuUpdate() {} }, new WorkerContext(),
    error => { throw new Error(error) }, { devicePromise: Promise.resolve(device) })
  const baseline = create()
  // スケジューリングの基準には固定版のループを使い、脱出と配色の意図的な修正は比較する両方に適用する。
  baseline.pipeline.generateShader = function (iteration, doSmooth, supersampling, historyRequirements) {
    return legacyCustomShader.call(this, iteration.step, doSmooth, undefined, supersampling, historyRequirements)
      .replace('if (!is_valid) {',
        'if (!is_valid) {\n      z = vec2<f32>(1e20, 0.0);\n      zq = 1e30;')
      .replace('iter >= 0 && zq > 4.0', 'iter >= 0 && zq > 1.0')
      .replace('iter = i32(floor(f32(iter) + 1.0 - nu));',
        'iter = max(0, i32(floor(f32(iter) + 1.0 - nu)));')
      // 現在の投入は一列のレーンなので、固定版の画素番号をレーン番号から求める。
      .replace(/@workgroup_size\([^)]*\)\s*fn main\(@builtin\(global_invocation_id\) gid: vec3<u32>\) \{/,
        '@workgroup_size(64)\nfn main(@builtin(global_invocation_id) lane: vec3<u32>) {\n  let gid = vec3u(lane.x % spec.width, lane.x / spec.width, 0u);')
      .replaceAll('u32(iter + 4)', 'u32(max(0, iter) + 4)')
      .replace('(z.y >= 0.0)', '((0.0 - z.y) >= 0.0)')
      .replaceAll('signVal, z.x, z.y)', 'signVal, z.x, 0.0 - z.y)')
  }
  // 固定版は1画素を1レーンで計算する。
  Object.defineProperty(baseline.pipeline, 'lockstep', { get: () => true, set() {} })
  const optimized = create()
  const expressions = [
    'z*z + c', 'sin(z) + c', 'exp(z) + c', 'exp((z^2*Im(z))) + c', 'conj(z)^2 + c',
    'z*z + c + 0.01*sin(n)', 'z*z + c + 0.2*zDelay(5)',
    '0.5*z+0.125*zDelay(5)+c', 'z*z + c - 0.15*zAt(20)', 'z/(c+1) + c',
    'z*z + 0.01*zeta(c)', 'z*1e21 + c',
  ]
  let cases = 0
  device.pushErrorScope('validation')
  try {
    for (const iterationFunction of expressions) {
      // 既存のスーパーサンプリング経路でも共通の iterate() を検証する。
      for (const supersampling of [0, 2]) for (const doSmooth of [false, true]) {
        for (const [max_iter, z0] of [[1, [0, 0]], [2, [0.25, -0.1]], [1000, [0, 0]], [1000, [32, 0]]]) {
          const params = {
            w: 63, h: 35, max_iter, refr: -2, refi: -1, ddr0: 0, ddi0: 0,
            ddr: 3 / 63, ddi: 3 / 63, doSmooth, bailout: doSmooth ? 256 : 16,
            supersampling, iterationFunction, z0,
          }
          const expected = await baseline.renderDirect(params)
          const actual = await optimized.renderDirect(params)
          assert(baseline.pipeline.pipeline && optimized.pipeline.pipeline, 'Parity test did not render on GPU')
          for (const key of ['values', 'smooth', 'signs', 'zreal', 'zimag']) {
            if (expected[key] === null && actual[key] === null) continue
            assert(expected[key]?.length === actual[key]?.length &&
              expected[key].every((value, i) => Object.is(value, actual[key][i])),
              `Custom shader parity: ${key}, ${iterationFunction}, SS=${supersampling}, smooth=${doSmooth}, maxIter=${max_iter}, z0=${z0}`)
          }
          cases++
        }
      }
    }
    console.info('Custom iteration-limit shader parity', { cases })
  } finally {
    const error = await device.popErrorScope()
    baseline.pipeline.dispose()
    optimized.pipeline.dispose()
    assert(!error, error?.message)
  }
}

export async function checkPerturbationShaderParity(device) {
  const makeRenderer = () => {
    const renderer = new MandelbrotWebGPU({ onGpuUpdate(answer) {
      if (answer.isFinished) renderer.output = answer
    } }, new WorkerContext(), error => { throw new Error(error) }, { devicePromise: Promise.resolve(device) })
    const calculateReference = renderer.calculate_reference.bind(renderer)
    renderer.calculate_reference = async (...args) => {
      const ref = await calculateReference(...args)
      const failure = renderer.failNextReference
      renderer.failNextReference = null
      if (failure === 'length') {
        // 最初のパスで参照列を強制的に使い切り、その後は通常どおり再試行する。
        // 元のデータを保ち、シェーダーから見える長さだけを変える。
        return { ...ref, size: 1 }
      }
      if (failure === 'tie') return { ...ref, size: renderer.max_iter }
      if (failure === 'error-bound') {
        return { ...ref, zqErrorBoundBuffer: new Float32Array(ref.size).fill(1e30) }
      }
      return ref
    }
    return renderer
  }
  const baseline = makeRenderer()
  baseline.mandelbrotPipeline.getShadercode = legacyPerturbationShader
  const optimized = makeRenderer()
  const cases = []
  device.pushErrorScope('validation')
  try {
    // 端数のある寸法で最後の不完全なワークグループを検証する。UI の全サンプル数、平滑化の有無、集合内と脱出する画素、複数の参照パスを含める。
    for (const supersampling of [0, 2, 4, 8, 16, 32]) {
      for (const smooth of [false, true]) {
        for (const [zoom, failure] of [[1, null], [1e4, null], [1e10, null], [1, 'length'], [1, 'error-bound'], [1e10, 'tie']]) {
          const cx = fxp.fromNumber(-0.743643887037151, 80)
          const cy = fxp.fromNumber(0.13182590420533, 80)
          const half = fxp.fromNumber(2 / zoom, 80)
          const task = {
            w: 17, h: 13, frameWidth: 17, frameHeight: 13, xOffset: 0, yOffset: 0,
            frameTopLeft: [cx.subtract(half), cy.subtract(half)],
            frameBottomRight: [cx.add(half), cy.add(half)],
            maxIter: 1000, precision: 80, smooth, supersampling, escapeRadius: 4,
            fractalType: 'mandelbrot', resetCaches: true, paramHash: 'shader-parity',
            skipTopLeft: false, finalOnly: true,
          }
          for (const renderer of [baseline, optimized]) {
            renderer.failNextReference = failure
            await renderer.process({ ...task, jobToken: crypto.randomUUID(), jobId: crypto.randomUUID() })
            assert(renderer.output?.isFinished && !renderer.output.error, 'Shader parity render failed')
          }
          for (const name of ['values', 'smooth', 'signs', 'zreal', 'zimag']) {
            const expected = baseline.output[name]
            const actual = optimized.output[name]
            assert(expected.length === actual.length && expected.every((v, i) => Object.is(v, actual[i])),
              `Shader parity: ${name}, SS=${supersampling}, smooth=${smooth}, zoom=${zoom}, failure=${failure}`)
          }
          assert(baseline.referencePoints.length === optimized.referencePoints.length, 'Reference retry behavior changed')
          if (failure && failure !== 'tie') assert(optimized.referencePoints.length > 1, `Missing ${failure} retry coverage`)
          cases.push({ supersampling, smooth, zoom, failure, references: optimized.referencePoints.length })
        }
      }
    }
    assert(cases.some(test => test.supersampling && test.references > 1), 'Missing failed-sample/retry coverage')
    console.info('Perturbation shader parity', cases)
  } finally {
    const error = await device.popErrorScope()
    baseline.mandelbrotPipeline.dispose()
    optimized.mandelbrotPipeline.dispose()
    assert(!error, error?.message)
  }
}

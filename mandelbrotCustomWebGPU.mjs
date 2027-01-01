/**
 * Based on bertbaron/mandelbrot by Bert Baron
 * Fractal Laboratory プロジェクトの一部。
 * Licensed under GPL-3.0.
 */


import { getIterationHistoryRequirements, isAutonomousStep, isConvergenceIteration, isQuadraticIteration } from './customFunctionParser.mjs'
import { prepareOrbitIteration, orbitHistoryShader, compileIterationToWGSL, CONVERGENCE_WGSL, getCustomFunctionWgslHelpers, wgslIterationStep } from './wgslCompiler.mjs'
import { CONVERGED_FLAG, MAIN_BULBS_WGSL, coordinateMask } from './sharedCalculations.mjs'
import { WorkerContext } from './workerContext.mjs'
import { historyDiskTest } from './customDeltaShader.mjs'
import { renderDeepOrbits } from './customOrbitGpu.mjs'
import { canUseDeepOrbits, MAX_REFERENCE_LENGTH, needsCustomDeepZoom } from './customDeepZoom.mjs'
import { renderCustomDeepGpu, usePathReference } from './customDeepWebGPU.mjs'
import { closeCycle, shortenCycle } from './exactCycle.mjs'
import { borrowIdleWorker } from './longPixels.mjs'
import { renderOrbitPeriodWebGPU } from './orbitPeriodWebGPU.mjs'
import { canClassifyPeriod, renderRebasedPeriod } from './rebasedOrbitGpu.mjs'

// ============================================================================
// 定数
// ============================================================================

const USE_GPU = true
const MAX_DIRECT_ITERATIONS = 2 ** 24 - 256
const TOO_LONG = 'Max iterations is too large for this view'

// 空いたレーンが次の画素を取りに行く数。小さな画面では、余るレーンの起動を省く。
const MAX_LANES = 16384
const WORKGROUP_SIZE = 64
// 終わったかどうかは塊ごとに確かめ、分岐の回数を減らす。周期の照合も同じ間隔で行う。
const BLOCK_STEPS = 16
const TILE = { WIDTH: 8, HEIGHT: 4 }

// シェーダー用定数
const SHADER_CONSTANTS = {
  SPEC_SIZE: 20 * 4, // Uniforms 構造体サイズ（byte）
  MAX_VALID_VALUE: 1e20, // 座標の上限値（NaN / Inf 判定用）
  MAX_VALID_VALUE_WGSL: '1e20', // WGSL 向け表記
  IN_SET_INDEX: 2, // 集合内を表す値
  ESCAPE_OFFSET: 4, // 反復回数に加えるオフセット
  SMOOTH_SCALE: 255.0, // smooth 値のスケール
}

function convergenceAxis(origin, step, offset, pixels) {
  // 原点に最も近い画素を基準にして、大きい値同士の差で極の座標がずれるのを防ぐ。
  const anchor = step === 0 ? 0 : Math.max(0, Math.min(pixels - 1, Math.round(-origin / step - offset)))
  return [origin + (offset + anchor) * step, anchor]
}

// ============================================================================
// エラー処理ユーティリティ
// ============================================================================

const ErrorHelpers = {
  /**
   * エラーメッセージを文字列に整える
   */
  format(error) {
    return error?.message ? error.message : String(error)
  },

  /**
   * 文脈付きのエラーを出力する
   */
  logError(context, error) {
    console.error(`[${context}]`, this.format(error))
  },

  /**
   * 文脈付きの警告を出力する
   */
  logWarn(context, error) {
    console.warn(`[${context}]`, this.format(error))
  },

}

// ============================================================================
// バッファ管理ユーティリティ
// ============================================================================

const BufferHelpers = {
  /**
   * 標準設定で GPU バッファを作る
   */
  createBuffer(device, size, usage) {
    return device.createBuffer({ size, usage })
  },

  /**
   * 読み書き用の storage buffer を作る
   */
  createStorageBuffer(device, size) {
    return this.createBuffer(device, size, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
  },

  /**
   * 結果読み出し用の buffer を作る
   */
  createReadBuffer(device, size) {
    return this.createBuffer(device, size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
  },

  /**
   * buffer を安全に破棄する
   */
  destroyBuffer(buffer) {
    if (buffer && typeof buffer.destroy === 'function') {
      buffer.destroy()
    }
  },
}

const USE_GPU_LEGACY = USE_GPU // 後方互換用

/**
 * WebGPU を使うカスタムフラクタルレンダラー
 *
 * ユーザー定義の反復関数を WGSL に変換し、GPU 上で実行します。
 */
export class MandelbrotCustomWebGPU {
  /**
   * @param {Object} p - 親の mandelbrot インスタンス
   * @param {WorkerContext} ctx - worker の実行コンテキスト
   * @param {Function} errorCallback - エラー通知関数
   */
  constructor(p, ctx, errorCallback, options = {}) {
    this.p = p
    this.ctx = ctx
    this.errorCallback = errorCallback
    this.iterationFunction = 'z^2 + c' // 既定値
    // 実際に使える GPU / device があるかどうかを保持する
    this.available = true
    this.devicePromise = options.devicePromise || this.initGpu()
    this.pipeline = this.createPipeline()
    this.running = Promise.resolve()
    this.currentTask = null
    this.newTask = null
  }

  async initGpu() {
    const adapter = await navigator.gpu?.requestAdapter({
      powerPreference: 'high-performance',
    })
    const device = await adapter?.requestDevice()
    if (!device) {
      // CPU へ安全にフォールバックできるよう利用不可にする
      this.available = false
      this.errorCallback('need a browser that supports WebGPU')
      return null
    }

    // GPU が利用可能
    this.available = true

    try {
      const info = await device?.adapterInfo
      console.log(`Custom Fractal GPU Adapter: ${info.vendor}:${info.architecture}:${info.device} ${info.description}`)
    } catch (error) {
      ErrorHelpers.logWarn('GPU Adapter Info', error)
    }

    device.lost.then(() => {
      console.log('GPU lost, reloading')
      this.devicePromise = this.initGpu()
      this.available = false
      this.pipeline.dispose()
      this.pipeline = this.createPipeline()
    })
    return device
  }

  /**
   * 新しい描画パイプラインを作る
   * @returns {CustomFractalPipeline|null}
   */
  createPipeline() {
    return USE_GPU_LEGACY ? new CustomFractalPipeline(this, this.devicePromise) : null
  }

  shouldStop() {
    return this.currentTask !== this.newTask
  }

  async process(task, onProgress) {
    this.newTask = task.jobToken
    await this.running
    if (task.jobToken !== this.newTask) {
      return
    }
    this.currentTask = task.jobToken

    task = shortenCycle(task)
    this.iterationFunction = task.iterationFunction || 'z^2 + c'
    this.max_iter = task.maxIter
    const w = task.w
    const h = task.h

    this.running = this.calculate(w, h, task, onProgress)
    await this.running
  }

  // Worker は、通常描画に使っていないものだけを補正のために借りる。
  borrowWorker() {
    return borrowIdleWorker(this.p)
  }

  async calculate(w, h, task, onProgress) {
    // 周期の配色は、式と倍率によらず共通カーネルを先に試す。確定できない画素が多いときだけ従来の経路へ進む。
    if (task.periodRotation != null && canClassifyPeriod(task)) {
      try {
        const stopped = () => this.shouldStop()
        const device = await this.devicePromise
        const result = await renderRebasedPeriod(device, await usePathReference(task, stopped), stopped, () => this.borrowWorker(), onProgress)
        if (stopped()) return null
        if (result) {
          this.p.onGpuUpdate({ ...result, jobToken: task.jobToken, renderedPixels: w * h, isFinished: true })
          return result
        }
      } catch (error) {
        console.warn('Shared Orbit Period kernel failed:', error)
      }
    }
    if (task.periodRotation != null) task = closeCycle(task)
    const deepOrbit = canUseDeepOrbits(task)
    if (deepOrbit || needsCustomDeepZoom(task, true)) {
      try {
        const device = await this.devicePromise
        const stopped = () => this.shouldStop()
        const result = deepOrbit
          ? await renderDeepOrbits(device, { ...(await usePathReference(task, stopped)), colorOnly: true }, stopped, true, onProgress)
          : await renderCustomDeepGpu(device, task, stopped, onProgress, () => this.borrowWorker())
        // CPU は一反復ずつ進めるので、長い反復を任せられない。
        if (result?.customCpuFallback && task.maxIter > MAX_REFERENCE_LENGTH) throw new RangeError(TOO_LONG)
        if (!this.shouldStop() && result) {
          this.p.onGpuUpdate({ ...result, jobToken: task.jobToken, renderedPixels: w * h, isFinished: true })
        }
        return result
      } catch (error) {
        const message = ErrorHelpers.format(error)
        if (!this.shouldStop()) {
          const key = task.maxIter > MAX_REFERENCE_LENGTH ? 'error' : 'customGpuError'
          this.p.onGpuUpdate({ jobToken: task.jobToken, isFinished: true, [key]: message })
        }
        return { error: message }
      }
    }
    if (task.periodRotation != null) {
      try {
        const stopped = () => task.jobToken !== this.newTask
        const result = await renderOrbitPeriodWebGPU(
          await this.devicePromise, task, stopped, () => this.borrowWorker(), onProgress)
        if (result && !stopped()) {
          this.p.onGpuUpdate({ ...result, jobToken: task.jobToken, renderedPixels: w * h, isFinished: true })
        }
        return result
      } catch (error) {
        if (task.jobToken === this.newTask) {
          this.p.onGpuUpdate({ jobToken: task.jobToken, isFinished: true, periodGpuError: ErrorHelpers.format(error) })
        }
        return null
      }
    }
    // フレーム境界は task 側ですでに fxp 形式になっている
    const rmin = task.frameTopLeft[0]
    const rmax = task.frameBottomRight[0]
    const imin = task.frameTopLeft[1]
    const imax = task.frameBottomRight[1]

    // GPU へ渡すため、ピクセル差分を number に変換する
    const cWidth = rmax.subtract(rmin).toNumber()
    const cHeight = imax.subtract(imin).toNumber()

    const ddr = cWidth / task.frameWidth
    const ddi = cHeight / task.frameHeight
    const ddr0 = task.xOffset * ddr
    const ddi0 = task.yOffset * ddi

    // 左上座標は f64 で保持する
    const refr = rmin.toNumber()
    const refi = imin.toNumber()
    const convergence = isConvergenceIteration(this.iterationFunction)
    const [realOrigin, realOffset] = convergence ? convergenceAxis(refr, ddr, task.xOffset, w) : [refr, ddr0]
    const [imagOrigin, imagOffset] = convergence ? convergenceAxis(refi, ddi, task.yOffset, h) : [refi, ddi0]

    const bailout = (task.escapeRadius ?? 4.0) ** 2

    let result
    try {
      result = await this.renderDirect({
        w,
        h,
        // 浅い画角は画素ごとに一反復ずつ進める。反復数を 24 bit で返せる長さで打ち切る。
        max_iter: Math.min(task.maxIter, MAX_DIRECT_ITERATIONS),
        refr: realOrigin,
        refi: imagOrigin,
        ddr0: realOffset,
        ddi0: imagOffset,
        ddr,
        ddi,
        doSmooth: task.smooth,
        bailout,
        supersampling: task.supersampling,
        iterationFunction: this.iterationFunction,
        z0Components: task.z0Components,
        z0: task.z0 || [0, 0],
        isJulia: task.fractalType === 'julia' || task.fractalType === 'julia-custom',
        juliaComponents: task.juliaComponents,
        juliaC: [task.juliaRe ?? 0.0, task.juliaIm ?? 0.0],
        escapeRadius: task.escapeRadius !== undefined ? task.escapeRadius : 4.0,
        readEscapeZ: task.readEscapeZ,
        convergenceSupersampling: task.convergenceSupersampling,
      })
      if (result.error) throw new Error(result.error)
    } catch (error) {
      const message = ErrorHelpers.format(error)
      if (!this.shouldStop()) {
        this.p.onGpuUpdate({ jobToken: task.jobToken, isFinished: true, customGpuError: message })
      }
      return { error: message }
    }

    if (result.rgba) {
      if (this.shouldStop()) return { error: 'Stopped' }
      this.p.onGpuUpdate({ jobToken: task.jobToken, rgba: result.rgba, renderedPixels: w * h, isFinished: true })
      return result
    }

    const values = result.values
    const smooth = result.smooth
    const signs = result.signs
    const zreal = result.zreal || null
    const zimag = result.zimag || null

    if (this.shouldStop()) {
      this.p.onGpuUpdate({
        jobToken: task.jobToken,
        values,
        smooth,
        signs,
        zreal,
        zimag,
        renderedPixels: values.length,
        isFinished: true,
      })
      return {
        values,
        smooth,
        signs,
        zreal,
        zimag,
        error: 'Stopped',
      }
    }

    this.p.onGpuUpdate({
      jobToken: task.jobToken,
      values,
      smooth,
      signs,
      zreal,
      zimag,
      renderedPixels: values.length,
      isFinished: true,
    })
    return { values, smooth, signs, zreal, zimag }
  }

  async renderDirect(params) {
    const device = await this.devicePromise
    // 反復値 21 ビット、象限・収束フラグ 3 ビット、Smooth 8 ビット。大きな上限は従来の配列を使う。
    const packed = params.readEscapeZ === false && !params.convergenceSupersampling &&
      params.max_iter <= 0x1fffff - 256 // Smooth の補正と標本の加算時の丸めに余裕を持たせる
    const pipeline = await this.pipeline.getPipeline(
      device,
      params.doSmooth,
      params.bailout,
      params.supersampling,
      params.iterationFunction,
      !!params.convergenceSupersampling,
      params.max_iter,
      packed,
    )
    // パイプライン生成に失敗したらエラーを返す
    if (!pipeline) {
      const errorMsg = this.pipeline.lastError || 'Invalid iteration function - cannot compile to GPU shader'
      ErrorHelpers.logError('Pipeline Creation', errorMsg)
      return { error: errorMsg }
    }

    // 行方向の座標を描画開始時に変換し、シェーダーでは複素平面のまま反復する。
    const ddi0 = isConvergenceIteration(params.iterationFunction) ? params.ddi0 : 0 - params.ddi0
    const result = await this.pipeline.run({ ...params, packed, refi: 0 - params.refi, ddi0, ddi: 0 - params.ddi })
    await this.pipeline.finish()
    return result
  }
}

/**
 * カスタムフラクタル描画用の GPU compute パイプライン
 */
class CustomFractalPipeline {
  constructor(ctx, devicePromise) {
    this.ctx = ctx
    this.devicePromise = devicePromise
    this.pipeline = null
    this.pipelineKey = null
    this.resources = null
    this.pipelineCache = new Map()
  }

  async getPipeline(device, doSmooth, _bailout, supersampling, iterationFunction, colorSamples = false, maxIter, packed = false) {
    const historyRequirements = getIterationHistoryRequirements(iterationFunction, maxIter)
    this.lockstep = !!historyRequirements.historySize || isConvergenceIteration(iterationFunction)
    const key = `${historyRequirements.historySize ?? 0}:${doSmooth}:${supersampling}:${colorSamples}:${packed}:${iterationFunction}`
    if (this.pipelineKey === key && this.pipeline) {
      return this.pipeline
    }

    const cached = this.pipelineCache.get(key)
    if (cached) {
      this.pipelineCache.delete(key)
      this.pipelineCache.set(key, cached)
      this.pipelineKey = key
      this.pipeline = cached.pipeline
      this.bindGroupLayout = cached.bindGroupLayout
      return this.pipeline
    }

    if (!historyRequirements.supportedOnGpu) {
      throw new Error('GPU history exceeds the supported iteration count')
    }

    // カスタム反復関数を WGSL へ変換する
    const iteration = compileIterationToWGSL(iterationFunction, { orbitHistory: !!historyRequirements.historySize })

    const shaderCode = this.generateShader(iteration, doSmooth, supersampling, historyRequirements, colorSamples,
      isAutonomousStep(iterationFunction), isQuadraticIteration(iterationFunction), packed, iterationFunction)

    try {
      const shaderModule = device.createShaderModule({
        label: 'custom fractal shader',
        code: shaderCode,
      })

      // シェーダーコンパイル情報を記録する
      if (shaderModule.getCompilationInfo) {
        shaderModule.getCompilationInfo().then((info) => {
          if (info.messages.length > 0) {
            ErrorHelpers.logWarn('Shader Compilation', info.messages)
          }
        })
      }

      const bindGroupLayoutEntries = [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' },
        },
        {
          binding: 6,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' },
        },
      ]

      if (!packed && !colorSamples) {
        for (const binding of doSmooth ? [2, 3, 4, 5] : [3, 4, 5]) {
          bindGroupLayoutEntries.push({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } })
        }
      }

      const bindGroupLayout = device.createBindGroupLayout({
        entries: bindGroupLayoutEntries,
      })

      const pipelineLayout = device.createPipelineLayout({
        bindGroupLayouts: [bindGroupLayout],
      })

      this.pipeline = await device.createComputePipelineAsync({
        label: 'custom fractal pipeline',
        layout: pipelineLayout,
        compute: {
          module: shaderModule,
          entryPoint: 'main',
        },
      })

      this.bindGroupLayout = bindGroupLayout
      this.pipelineKey = key
      this.pipelineCache.set(key, { pipeline: this.pipeline, bindGroupLayout })
      if (this.pipelineCache.size > 4) this.pipelineCache.delete(this.pipelineCache.keys().next().value)
      return this.pipeline
    } catch (e) {
      ErrorHelpers.logError('Pipeline Creation Failed', e)
      console.error('Iteration function:', iterationFunction)

      // 異なる式で再試行できるよう、パイプラインのキーをリセットする。
      this.pipelineKey = null
      this.pipeline = null

      // 利用者への通知用にエラーメッセージを保存する。
      this.lastError = ErrorHelpers.format(e)

      // 例外を投げず呼び出し元にエラーを返す。
      return null
    }
  }

  generateShader(iteration, doSmooth, supersampling, historyRequirements, colorSamples, detectCycle, quadratic, packed, iterationFunction) {
    const ssScale = supersampling > 0 ? supersampling : 1
    const ssSamples = ssScale * ssScale
    // 次の2つは1レーンに1画素だけ割り当てる。動的な履歴は、レーンの反復番号をそろえないと配列の読み書きが遅い。
    // 収束式は反復数がそろいやすく、補充の手間の方が高くつく。
    const lockstep = !!historyRequirements.historySize || !!iteration.seed
    const prepared = prepareOrbitIteration(iteration, { privateScope: true })
    // 一反復が高価な自律式は、反復ごとに周期を照合して早く終える。軽い式では照合の方が高くつく。
    const costly = !quadratic && !iteration.seed &&
      (!!iteration.helpers || /\b(?:sin|cos|tan|exp|sinh|cosh|complexZeta|complexFactorial)\(/.test(prepared.iteration.step))
    const historyDeclarations = [
      ...historyRequirements.zAt.map((index) => `  var historyZAt_${index}: vec2<f32> = vec2<f32>(0.0, 0.0);`),
      ...historyRequirements.zDelay
        .filter((index) => index > 0)
        .map((index) => `  var historyZDelayStorage_${index}: array<vec2<f32>, ${index}>;`),
    ].join('\n')
    // レーンは次の標本へ使い回すため、前の軌道の履歴を消し、履歴不足を必ず (0, 0) にする。
    const historyInitialize = [
      ...historyRequirements.zAt.map((index) => `  historyZAt_${index} = vec2<f32>(0.0, 0.0);`),
      ...historyRequirements.zDelay
        .filter((index) => index > 0)
        .map(
          (index) =>
            `  for (var historyInit_${index}: u32 = 0u; historyInit_${index} < ${index}u; historyInit_${index} = historyInit_${index} + 1u) { historyZDelayStorage_${index}[historyInit_${index}] = vec2<f32>(0.0, 0.0); }`,
        ),
    ].join('\n')
    const historyBefore = [
      ...historyRequirements.zAt.map((index) => `    if (iter == ${index}) { historyZAt_${index} = z; }`),
      ...historyRequirements.zDelay.map((index) =>
        index === 0
          ? `    let historyZDelay_0 = z;`
          : `    let historyZDelay_${index} = select(vec2<f32>(0.0, 0.0), historyZDelayStorage_${index}[u32(iter) % ${index}u], iter >= ${index});`,
      ),
    ].join('\n')
    const historyAfter = historyRequirements.zDelay
      .filter((index) => index > 0)
      .map((index) => `    historyZDelayStorage_${index}[u32(iter) % ${index}u] = z;`)
      .join('\n')

    // 収束式は原点に最も近い画素を基準にして、極の近くの桁落ちを避ける。
    const axis = (origin, step, component) => {
      const position = `f32(gid.${component})`
      const offset = supersampling > 0 ? ` + offset_${component}` : ''
      return iteration.seed
        ? `spec.${origin} + ((${position} - spec.${step}0)${offset}) * spec.${step}`
        : `spec.${origin} + spec.${step}0 + (${position}${offset}) * spec.${step}`
    }
    let totals = '', resetTotals = '', finishSample
    if (colorSamples) {
      totals = 'var total_rgb = vec3<f32>(0.0);'
      resetTotals = 'total_rgb = vec3<f32>(0.0);'
      finishSample = `total_rgb += convergenceSampleColor(result);
    if (sampleIndex == ${ssSamples}u) {
      let rgb = vec3<u32>(floor(total_rgb / ${ssSamples}.0 + 0.5));
      values[idx] = bitcast<i32>(rgb.r | (rgb.g << 8u) | (rgb.b << 16u) | 0xff000000u);
    }`
    } else {
      const store = (iterVal, smoothVal) => packed
        ? `values[idx] = bitcast<i32>(${iterVal} | (result.signVal << 21u)${doSmooth ? ` | (${smoothVal} << 24u)` : ''});`
        : `values[idx] = i32(${iterVal});
      ${doSmooth ? `smoothValues[idx] = ${smoothVal};` : ''}
      signsBuffer[idx] = result.signVal;
      zrealBuffer[idx] = result.escZr;
      zimagBuffer[idx] = result.escZi;`
      if (supersampling > 0) {
        // Mandelbrot の WebGPU 描画と同じ浮動小数点の平均を使うスーパーサンプリング。符号と脱出時の z は最初の標本から取る。
        totals = 'var total_iter = 0.0;\n  var total_smooth = 0.0;\n  var captured = IterResult(0u, 0u, 0u, 0.0, 0.0);'
        resetTotals = 'total_iter = 0.0;\n      total_smooth = 0.0;'
        finishSample = `total_iter += f32(result.iterVal);
    ${doSmooth ? 'total_smooth += f32(result.smoothVal);' : ''}
    if (sampleIndex == 1u) { captured = result; }
    if (sampleIndex == ${ssSamples}u) {
      result = captured;
      ${store(`u32(round(total_iter / ${ssSamples}.0))`, `u32(round(total_smooth / ${ssSamples}.0))`)}
    }`
      } else {
        finishSample = store('result.iterVal', 'result.smoothVal')
      }
    }

    return `
struct Spec {
  width: u32,
  height: u32,
  max_iter: u32,
  bailout: f32,
  refr: f32,
  refi: f32,
  ddr0: f32,
  ddi0: f32,
  ddr: f32,
  ddi: f32,
  z0x: f32,
  z0y: f32,
  ssScale: u32,
  coordinateMask: u32,
  juliaCr: f32,
  juliaCi: f32,
  ${colorSamples ? 'paletteDensity: f32, paletteRotation: f32, paletteSaturation: f32,' : ''}
};

@group(0) @binding(0) var<uniform> spec: Spec;
@group(0) @binding(1) var<storage, read_write> values: array<i32>;
${packed || colorSamples ? '' : `
${doSmooth ? '@group(0) @binding(2) var<storage, read_write> smoothValues: array<u32>;' : ''}
@group(0) @binding(3) var<storage, read_write> signsBuffer: array<u32>;
@group(0) @binding(4) var<storage, read_write> zrealBuffer: array<f32>;
@group(0) @binding(5) var<storage, read_write> zimagBuffer: array<f32>;
`}

${historyRequirements.historySize ? orbitHistoryShader(historyRequirements.historySize, iterationFunction) : ''}
${getCustomFunctionWgslHelpers(iteration)}
${iteration.seed ? CONVERGENCE_WGSL : ''}
${quadratic ? MAIN_BULBS_WGSL : ''}

${prepared.declarations}

struct IterResult {
  iterVal: u32,
  smoothVal: u32,
  signVal: u32,
  escZr: f32,
  escZi: f32,
}

// IterResult(iterValue, smoothValue, signValue, escapeZr, escapeZi) を返す。
// signValue は集合内なら0、脱出時の両成分が同符号なら1、異符号なら2。
fn escapeResult(last: i32, z: vec2<f32>, zq: f32) -> IterResult {
  var iter = max(0, last);
  var smoothVal: u32 = 0u;
  // 脱出点の z の符号を求める。
  let screenY = 0.0 - z.y;
  let sameSign = (z.x >= 0.0) == (screenY >= 0.0);
  let signVal = select(2u, 1u, sameSign);
  ${doSmooth ? `
  // 滑らかな配色では正規化した反復回数を使う。
  if (last >= 0 && zq > 1.0) {
    let nu = log2(log2(zq)) - 1.0;
    let nuFloor = floor(nu);
    iter = max(0, i32(floor(f32(last) + 1.0 - nu)));
    smoothVal = u32(floor(${SHADER_CONSTANTS.SMOOTH_SCALE} - ${SHADER_CONSTANTS.SMOOTH_SCALE} * (nu - nuFloor)));
  }` : ''}
  return IterResult(u32(iter + ${SHADER_CONSTANTS.ESCAPE_OFFSET}), smoothVal, signVal, z.x, screenY);
}

${colorSamples ? `
fn convergenceSampleColor(result: IterResult) -> vec3<f32> {
  let count = f32(result.iterVal) - 4.0;
  let light = select(0.0, floor(220.0 / (1.0 + max(0.0, spec.paletteDensity * count - 1.0) / 18.0) + 0.5), count >= 0.0);
  if ((result.signVal & ${CONVERGED_FLAG}u) == 0u) {
    return vec3<f32>(floor(light * 0.24 + 0.5));
  }
  var hue = spec.paletteRotation;
  if (result.escZr != 0.0 || result.escZi != 0.0) {
    hue += atan2(-result.escZi, result.escZr) / 6.283185307179586;
  }
  let phase = vec3<f32>(0.0, 4.0, 2.0) + 6.0 * fract(hue);
  let wrapped = phase - 6.0 * floor(phase / 6.0);
  let weight = clamp(abs(wrapped - 3.0) - 1.0, vec3<f32>(0.0), vec3<f32>(1.0));
  let luminance = 0.12 + light / 560.0;
  let rgb = vec3<f32>(luminance) + spec.paletteSaturation * (weight - 0.5) * (1.0 - abs(2.0 * luminance - 1.0));
  return floor(rgb * 255.0 + 0.5);
}
` : ''}
@group(0) @binding(6) var<storage, read_write> nextPixel: atomic<u32>;

const RUNNING = 0u;
const ESCAPED = 1u;
const CONVERGED = 2u;
const INSIDE = 3u;

// 1画素を1レーンに固定すると、SIMD の一組が最も長い軌道を待って空回りする。
// 標本が終わったレーンは、同じ画素の次の標本か、次の画素をすぐに始める。
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main() {
  // ユニフォームだけで決まる変換は反復の外で一度だけ評価する。
  let iterationLimit = i32(spec.max_iter);
  // 反復数の近い画素を続けて渡すため、小さな矩形の順に進む。
  let tiles = vec2u((spec.width + ${TILE.WIDTH - 1}u) / ${TILE.WIDTH}u, (spec.height + ${TILE.HEIGHT - 1}u) / ${TILE.HEIGHT}u);
  let slots = tiles.x * tiles.y * ${TILE.WIDTH * TILE.HEIGHT}u;
  var gid = vec2u(0u);
  var idx = 0u;
  var sampleIndex = ${ssSamples}u;
  var held = false;
  var c = vec2<f32>(0.0);
  var z = vec2<f32>(0.0);
  var zq = 0.0;
  var iter = 0;
  ${detectCycle ? 'var checkpoint = vec2<f32>(0.0);' : ''}
  ${lockstep ? 'var taken = false;' : ''}
${historyDeclarations}
  ${totals}
  loop {
    if (sampleIndex == ${ssSamples}u) {
      ${lockstep ? 'if (taken) { break; }' : ''}
      let slot = atomicAdd(&nextPixel, 1u);
      if (slot >= slots) { break; }
      ${lockstep ? 'taken = true;' : ''}
      let tile = slot / ${TILE.WIDTH * TILE.HEIGHT}u;
      let inner = slot % ${TILE.WIDTH * TILE.HEIGHT}u;
      gid = vec2u(tile % tiles.x, tile / tiles.x) * vec2u(${TILE.WIDTH}u, ${TILE.HEIGHT}u) + vec2u(inner % ${TILE.WIDTH}u, inner / ${TILE.WIDTH}u);
      if (gid.x >= spec.width || gid.y >= spec.height) { continue; }
      idx = gid.y * spec.width + gid.x;
      sampleIndex = 0u;
      ${resetTotals}
    }
    var state = RUNNING;
    if (!held) {
      ${supersampling > 0 ? `let ss_step = 1.0 / f32(spec.ssScale);
      let offset_x = (f32(sampleIndex % spec.ssScale) + 0.5) * ss_step - 0.5;
      let offset_y = (f32(sampleIndex / spec.ssScale) + 0.5) * ss_step - 0.5;` : ''}
      let pixel = vec2<f32>(${axis('refr', 'ddr', 'x')}, ${axis('refi', 'ddi', 'y')});
      c = select(pixel, vec2<f32>(spec.juliaCr, spec.juliaCi), (vec2u(spec.coordinateMask) & vec2u(1u, 2u)) != vec2u(0u));
      z = select(vec2<f32>(spec.z0x, spec.z0y), pixel, (vec2u(spec.coordinateMask) & vec2u(4u, 8u)) != vec2u(0u));
      zq = z.x * z.x + z.y * z.y;
      iter = 0;
      held = true;
      ${detectCycle ? 'checkpoint = z;' : ''}
      ${prepared.setup}
${historyInitialize}
      ${iteration.seed ? '' : 'if (!(zq <= spec.bailout)) { state = ESCAPED; iter = -1; }'}
      ${quadratic ? 'if (all(z == vec2<f32>(0.0)) && spec.bailout >= 4.0 && insideMainBulbs(c)) { state = INSIDE; }' : ''}
      ${historyDiskTest(iterationFunction, historyRequirements, 'z', 'spec.bailout', 'state = INSIDE;')}
    }
    ${lockstep ? 'loop {' : ''}
    if (state == RUNNING) {
      // 回数を固定した塊にすると展開されて速い。上限を越えて進めた分は、下の判定で捨てる。
      for (var k = 0u; k < ${BLOCK_STEPS}u; k++) {
        // カスタム反復式
        let n = f32(iter);
${historyRequirements.historySize ? 'storeOrbitPoint(u32(iter), z);' : historyBefore}
        ${wgslIterationStep(prepared.iteration, 'z_next')}
        ${iteration.seed ? 'if (converged) { state = CONVERGED; break; }' : ''}
${historyAfter}

        // WGSL には isFinite がないため、自身との比較で NaN を検出し、無限大も確認する。
        let is_valid = (z_next.x == z_next.x) && (z_next.y == z_next.y) &&
                       abs(z_next.x) < ${SHADER_CONSTANTS.MAX_VALID_VALUE_WGSL} && abs(z_next.y) < ${SHADER_CONSTANTS.MAX_VALID_VALUE_WGSL};
        if (!is_valid) {
          // 直前の軌道点に戻さず脱出結果を保持する。
          z = vec2<f32>(${SHADER_CONSTANTS.MAX_VALID_VALUE_WGSL}, 0.0);
          zq = 1e30;
          state = ESCAPED;
          break;
        }
        ${detectCycle && iteration.seed ? `if (iter == 0) {
          checkpoint = z_next;
        } else if (all(bitcast<vec2u>(z_next) == bitcast<vec2u>(z))) {
          state = INSIDE;
          break;
        }` : ''}
        ${detectCycle && costly ? `if (all(bitcast<vec2u>(z_next) == bitcast<vec2u>(checkpoint))) {
          state = INSIDE;
          break;
        }
        if ((iter & (iter + 1)) == 0) { checkpoint = z_next; }` : ''}
        z = z_next;
        zq = z.x * z.x + z.y * z.y;
        ${iteration.seed ? '' : 'if (!(zq <= spec.bailout)) { state = ESCAPED; break; }'}
        iter++;
      }
      if (iter >= iterationLimit) {
        state = INSIDE;
      }${detectCycle && !costly ? ` else if (state == RUNNING) {
        if (all(bitcast<vec2u>(z) == bitcast<vec2u>(checkpoint))) { state = INSIDE; }
        if ((iter & (iter - 1)) == 0) { checkpoint = z; }
      }` : ''}
    }
    ${lockstep ? 'if (state != RUNNING) { break; } }' : 'if (state == RUNNING) { continue; }'}

    var result = IterResult(${SHADER_CONSTANTS.IN_SET_INDEX}u, 0u, 0u, 0.0, 0.0);
    if (state == ESCAPED) { result = escapeResult(iter, z, zq); }
    ${iteration.seed ? `if (state == CONVERGED) {
      let sameSign = (z.x >= 0.0) == (z.y <= 0.0);
      result = IterResult(u32(iter + ${SHADER_CONSTANTS.ESCAPE_OFFSET}), 0u, (select(2u, 1u, sameSign) | ${CONVERGED_FLAG}u), z.x, -z.y);
    }` : ''}
    held = false;
    sampleIndex++;
    ${finishSample}
  }
}
`
  }

  /**
   * コンピュートシェーダーを実行して結果を取得する。
   * @param {Object} params - 描画パラメーター
   * @returns {Promise<{values: Int32Array, smooth: Uint8ClampedArray|null}>}
   */
  async run(params) {
    const device = await this.devicePromise
    const w = params.w
    const h = params.h

    const colorSamples = !!params.convergenceSupersampling
    const resources = this.getResources(device, w * h, params.doSmooth, params.readEscapeZ !== false, colorSamples, params.packed)
    const { specBuffer, valuesBuffer, smoothBuffer, signsBuffer, zrealBuffer, zimagBuffer, readBuffers } = resources
    const specData = new ArrayBuffer(SHADER_CONSTANTS.SPEC_SIZE)
    const specView = new DataView(specData)
    let offset = 0
    specView.setUint32(offset, w, true)
    offset += 4
    specView.setUint32(offset, h, true)
    offset += 4
    specView.setUint32(offset, params.max_iter, true)
    offset += 4
    specView.setFloat32(offset, params.bailout, true)
    offset += 4
    specView.setFloat32(offset, params.refr, true)
    offset += 4
    specView.setFloat32(offset, params.refi, true)
    offset += 4
    specView.setFloat32(offset, params.ddr0, true)
    offset += 4
    specView.setFloat32(offset, params.ddi0, true)
    offset += 4
    specView.setFloat32(offset, params.ddr, true)
    offset += 4
    specView.setFloat32(offset, params.ddi, true)
    offset += 4
    specView.setFloat32(offset, params.z0[0], true)
    offset += 4
    specView.setFloat32(offset, params.z0[1], true)
    offset += 4
    specView.setUint32(offset, params.supersampling || 1, true)
    offset += 4
    specView.setUint32(offset, coordinateMask(params.isJulia, params), true)
    offset += 4
    specView.setFloat32(offset, params.juliaC?.[0] ?? 0.0, true)
    offset += 4
    specView.setFloat32(offset, params.juliaC?.[1] ?? 0, true)

    if (colorSamples) {
      specView.setFloat32(offset + 4, 2 ** (params.convergenceSupersampling.density / 10), true)
      specView.setFloat32(offset + 8, params.convergenceSupersampling.rotate / 360, true)
      specView.setFloat32(offset + 12, params.convergenceSupersampling.saturation ?? 0.82, true)
    }
    device.queue.writeBuffer(specBuffer, 0, specData)

    // バインドグループを作成する。
    const bindGroupEntries = [
      { binding: 0, resource: { buffer: specBuffer } },
      { binding: 1, resource: { buffer: valuesBuffer } },
      { binding: 6, resource: { buffer: resources.nextBuffer } },
    ]

    if (smoothBuffer) bindGroupEntries.push({ binding: 2, resource: { buffer: smoothBuffer } })
    if (signsBuffer) {
      bindGroupEntries.push({ binding: 3, resource: { buffer: signsBuffer } })
      bindGroupEntries.push({ binding: 4, resource: { buffer: zrealBuffer } })
      bindGroupEntries.push({ binding: 5, resource: { buffer: zimagBuffer } })
    }

    if (resources.layout !== this.bindGroupLayout) {
      resources.bindGroup = device.createBindGroup({ layout: this.bindGroupLayout, entries: bindGroupEntries })
      resources.layout = this.bindGroupLayout
    }
    const bindGroup = resources.bindGroup

    try {
      const commandEncoder = device.createCommandEncoder()
      commandEncoder.clearBuffer(resources.nextBuffer)
      const passEncoder = commandEncoder.beginComputePass()
      passEncoder.setPipeline(this.pipeline)
      passEncoder.setBindGroup(0, bindGroup)
      const slots = Math.ceil(w / TILE.WIDTH) * Math.ceil(h / TILE.HEIGHT) * TILE.WIDTH * TILE.HEIGHT
      const lanes = this.lockstep ? slots : Math.min(MAX_LANES, slots / 2)
      const groups = Math.ceil(lanes / WORKGROUP_SIZE)
      const rows = Math.ceil(groups / (device.limits.maxComputeWorkgroupsPerDimension ?? 65535))
      passEncoder.dispatchWorkgroups(Math.ceil(groups / rows), rows)
      passEncoder.end()

      // 全チャンネルを一度にマッピングする。型付きビューのために各区間を8バイト境界にそろえる。
      const { stride, byteSize } = resources
      const outputs = [valuesBuffer]
      if (signsBuffer) {
        outputs.push(signsBuffer)
        if (resources.readEscapeZ) outputs.push(zrealBuffer, zimagBuffer)
        if (params.doSmooth) outputs.push(smoothBuffer)
      }
      for (const [i, buffer] of outputs.entries()) {
        commandEncoder.copyBufferToBuffer(
          buffer,
          0,
          readBuffers.length === 1 ? readBuffers[0] : readBuffers[i],
          readBuffers.length === 1 ? i * stride : 0,
          byteSize,
        )
      }
      device.queue.submit([commandEncoder.finish()])
      const results = await Promise.allSettled(readBuffers.map((buffer) => buffer.mapAsync(GPUMapMode.READ)))
      const failure = results.find((result) => result.status === 'rejected')
      if (failure) throw failure.reason
      const mapped = readBuffers.map((buffer) => buffer.getMappedRange())
      const count = w * h
      const channel = (Type, index) =>
        new Type(mapped.length === 1 ? mapped[0] : mapped[index], mapped.length === 1 ? index * stride : 0, count)
      // ステージングバッファはマッピング解除後に再利用するため、返す配列は独立させる。
      if (colorSamples) return { rgba: new Uint8ClampedArray(channel(Uint32Array, 0).slice().buffer) }
      if (params.packed) {
        const data = channel(Uint32Array, 0)
        const values = new Int32Array(count)
        const signs = new Int8Array(count)
        const smooth = params.doSmooth ? new Uint8ClampedArray(count) : null
        for (let i = 0; i < count; i++) {
          const word = data[i]
          values[i] = word & 0x1fffff
          signs[i] = (word >>> 21) & 7
          if (smooth) smooth[i] = word >>> 24
        }
        return { values, smooth, signs, zreal: null, zimag: null }
      }
      const values = new Int32Array(channel(Int32Array, 0))
      const signsData = channel(Uint32Array, 1)
      const signs = new Int8Array(count)
      for (let i = 0; i < count; i++) signs[i] = signsData[i] & 0xff
      const zreal = resources.readEscapeZ ? new Float32Array(channel(Float32Array, 2)) : null
      const zimag = resources.readEscapeZ ? new Float32Array(channel(Float32Array, 3)) : null
      let smooth = null
      if (params.doSmooth) {
        const smoothData = channel(Uint32Array, resources.readEscapeZ ? 4 : 2)
        smooth = new Uint8ClampedArray(count)
        for (let i = 0; i < count; i++) smooth[i] = smoothData[i] & 0xff
      }
      return { values, smooth, signs, zreal, zimag }
    } catch (error) {
      // マッピングやデバイスの失敗後に無効なリソースをキャッシュに残さない。
      this.disposeResources()
      throw error
    } finally {
      for (const buffer of readBuffers) if (buffer.mapState === 'mapped') buffer.unmap()
    }
  }

  getResources(device, count, doSmooth, readEscapeZ = true, colorSamples = false, packed = false) {
    if (this.resources?.device === device && this.resources.count === count &&
      this.resources.doSmooth === doSmooth && this.resources.readEscapeZ === readEscapeZ &&
      this.resources.colorSamples === colorSamples && this.resources.packed === packed) {
      return this.resources
    }
    this.disposeResources()
    const byteSize = count * 4
    const stride = Math.ceil(byteSize / 8) * 8
    const resources = { device, count, doSmooth, readEscapeZ, colorSamples, packed, byteSize, stride }
    this.resources = resources
    try {
      resources.specBuffer = BufferHelpers.createBuffer(
        device,
        SHADER_CONSTANTS.SPEC_SIZE,
        GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      )
      resources.valuesBuffer = BufferHelpers.createStorageBuffer(device, byteSize)
      resources.nextBuffer = BufferHelpers.createBuffer(device, 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
      if (!packed && !colorSamples) {
        for (const name of ['signsBuffer', 'zrealBuffer', 'zimagBuffer']) {
          resources[name] = BufferHelpers.createStorageBuffer(device, byteSize)
        }
        if (doSmooth) resources.smoothBuffer = BufferHelpers.createStorageBuffer(device, byteSize)
      }
      const channels = colorSamples || packed ? 1 : 2 + (readEscapeZ ? 2 : 0) + (doSmooth ? 1 : 0)
      const combinedSize = stride * channels
      // 全チャンネルの合計がデバイスのバッファ上限を超える場合も大画像を描画できるようにする。
      resources.readBuffers = []
      const combined = combinedSize <= device.limits.maxBufferSize
      for (let i = 0; i < (combined ? 1 : channels); i++) {
        resources.readBuffers.push(BufferHelpers.createReadBuffer(device, combined ? combinedSize : byteSize))
      }
      return resources
    } catch (error) {
      this.disposeResources()
      throw error
    }
  }

  disposeResources() {
    if (!this.resources) return
    for (const name of ['specBuffer', 'valuesBuffer', 'nextBuffer', 'signsBuffer', 'zrealBuffer', 'zimagBuffer', 'smoothBuffer']) {
      BufferHelpers.destroyBuffer(this.resources[name])
    }
    for (const buffer of this.resources.readBuffers || []) BufferHelpers.destroyBuffer(buffer)
    this.resources = null
  }

  dispose() {
    this.disposeResources()
    this.pipelineCache.clear()
    this.pipeline = null
    this.pipelineKey = null
  }

  async finish() {
    // 直接描画では処理不要。
  }
}

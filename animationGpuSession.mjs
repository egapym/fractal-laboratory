import { ANALYSIS_LONG_EDGE, checkSignal, IMAGE_BUDGET, validateAnimationSize } from './animation.mjs'
import { MandelbrotCustomWebGPU } from './mandelbrotCustomWebGPU.mjs'
import { MandelbrotWebGPU } from './mandelbrotWebGPU.mjs'
import { OrbitTrapWebGPU } from './orbitTrapBitmapWebGPU.mjs'
import { getConvergenceSupersampling, initPallet } from './palette.js'
import { WorkerContext } from './workerContext.mjs'

// デバイスを共有し、バッファとコールバックは分ける。準備途中の画像の表示や CPU への切り替えをメインの描画処理に任せない。
export class AnimationGpuSession {
  constructor({ view, sources, select, createScreen, z0, z0Components, colorPatternId }) {
    Object.assign(this, { view, sources, select, createScreen, z0, z0Components, colorPatternId })
    view.paletteComponent = { ...view.paletteComponent }
    this.targetMaxIter = view.max_iter
    this.targetDensity = Number(view.paletteComponent.density)
    this.paletteKey = `${view.max_iter}:${this.targetDensity}`
    this.renderers = new Map()
    this.listeners = []
    this.closed = false
  }

  async rendererFor(kind) {
    if (this.renderers.has(kind)) return this.renderers.get(kind)
    const device = await this.sources[kind].devicePromise
    if (!device || !this.sources[kind].available) throw new Error('WebGPU is unavailable for this animation')
    const onError = (error) => {
      this.error = new Error(String(error))
    }
    const onGpuUpdate = (answer) => {
      if (answer.jobToken !== this.token) return
      if (answer.error || answer.customGpuError) onError(answer.error || answer.customGpuError)
      if (answer.isFinished) this.result = answer
    }
    const options = { devicePromise: Promise.resolve(device) }
    const renderer =
      kind === 'orbit'
        ? new OrbitTrapWebGPU(onError, options)
        : new (kind === 'direct' ? MandelbrotCustomWebGPU : MandelbrotWebGPU)(
            { onGpuUpdate },
            new WorkerContext(),
            onError,
            options,
          )
    const errorListener = (event) => {
      onError(event.error.message)
      renderer.newTask = null
    }
    device.addEventListener('uncapturederror', errorListener)
    this.listeners.push(() => device.removeEventListener('uncapturederror', errorListener))
    device.lost.then(() => {
      if (!this.closed) {
        onError('WebGPU device lost')
        renderer.newTask = null
      }
    })
    // JavaScript の参照軌道列の容量も含め、摂動用の参照キャッシュに上限を設ける。
    if (kind === 'perturbation') {
      const calculateReference = renderer.calculate_reference.bind(renderer)
      const references = new Map()
      let cachedBytes = 0
      this.referenceCache = references
      renderer.calculate_reference = async (...args) => {
        // 条件が完全に一致する参照計算だけを再利用する。参照点は毎フレーム選び直して計算結果を保つ。
        const key = `${args.join(':')}:${renderer.max_iter}`
        const cached = references.get(key)
        if (cached) {
          references.delete(key)
          references.set(key, cached)
          return cached
        }
        const bytes = renderer.referencePoints.reduce(
          (sum, ref) => sum + ref.zBuffer.byteLength + ref.zqErrorBoundBuffer.byteLength,
          0,
        )
        if (bytes + (renderer.max_iter + 2) * 64 > IMAGE_BUDGET)
          throw new Error('Animation reference memory limit reached')
        const reference = await calculateReference(...args)
        const size = reference.zBuffer.byteLength + reference.zqErrorBoundBuffer.byteLength
        // キャッシュ容量は処理中のフレームの参照計算用メモリとは別に管理する。
        while (references.size && (cachedBytes + size > IMAGE_BUDGET / 4 || references.size >= 64)) {
          const oldest = references.keys().next().value
          const value = references.get(oldest)
          cachedBytes -= value.zBuffer.byteLength + value.zqErrorBoundBuffer.byteLength
          references.delete(oldest)
        }
        if (size <= IMAGE_BUDGET / 4) { references.set(key, reference); cachedBytes += size }
        return reference
      }
    }
    const entry = { renderer, device, onGpuUpdate }
    this.renderers.set(kind, entry)
    return entry
  }

  async compute(frame, signal, { analysis = false } = {}) {
    checkSignal(signal)
    const view = this.view
    view.setZoom(frame.zoom)
    view.setCenter([...frame.center])
    view.max_iter = analysis ? this.targetMaxIter : frame.maxIter ?? this.targetMaxIter
    const kind = this.select(view, { analysis })
    if (!kind) throw new Error('This frame cannot be rendered with WebGPU')
    const { renderer, device, onGpuUpdate } = await this.rendererFor(kind)
    checkSignal(signal)
    if (this.error) throw this.error
    const trapSpec = analysis ? null : view.paletteComponent.palette.trapSpec ?? null
    const scale = analysis ? Math.min(1, ANALYSIS_LONG_EDGE / Math.max(view.width, view.height)) : 1
    const width = Math.max(1, Math.round(view.width * scale))
    const height = Math.max(1, Math.round(view.height * scale))
    validateAnimationSize(
      {
        width,
        height,
        maxIter: view.max_iter,
        bitmapBytes: trapSpec?.bitmapData?.byteLength || 4,
        perturbation: kind === 'perturbation',
      },
      device.limits,
    )
    this.result = null
    this.token = crypto.randomUUID()
    const task = {
      jobToken: this.token,
      jobId: this.token,
      viewRevision: 0,
      w: width,
      h: height,
      frameWidth: width,
      frameHeight: height,
      xOffset: 0,
      yOffset: 0,
      pixelSize: 1,
      skipTopLeft: false,
      frameTopLeft: view.canvas2complex(0, 0),
      frameBottomRight: view.canvas2complex(view.width, view.height),
      maxIter: view.max_iter,
      smooth: analysis ? false : view.smooth,
      supersampling: analysis ? 0 : view.supersampling,
      precision: view.precision,
      requiredPrecision: view.requiredPrecision,
      fractalType: view.fractalType,
      iterationFunction: view.iterationFunction,
      escapeRadius: view.escapeRadius,
      z0Components: this.z0Components,
      z0: this.z0,
      z0Real: this.z0[0],
      z0Imag: this.z0[1],
      trapSpec,
      colorPatternId: this.colorPatternId,
      patternColors: view.paletteComponent.palette.patternColors,
      patternCycles: view.paletteComponent.palette.patternCycles,
      inSetColor: view.paletteComponent.palette.inSetColor,
      animationQuick: false,
      finalOnly: true,
      readEscapeZ: !analysis && !!view.paletteComponent.palette.convergence,
      convergenceSupersampling: analysis ? null : getConvergenceSupersampling(
        view.paletteComponent, view.iterationFunction, view.supersampling, frame.paletteDensity ?? this.targetDensity,
      ),
      // フレームごとに参照点を選び直し、同一の参照計算を再利用する。
      paramHash: this.token,
      resetCaches: true,
      onUpdate: onGpuUpdate,
    }
    const cancel = () => {
      renderer.newTask = null
    }
    signal.addEventListener('abort', cancel, { once: true })
    device.pushErrorScope('out-of-memory')
    device.pushErrorScope('validation')
    let failure
    try {
      // 停止を要求されても、読み戻しとマッピング解除後に process が完了する。
      await renderer.process(task)
    } catch (error) {
      failure = error
    } finally {
      signal.removeEventListener('abort', cancel)
      const validation = await device.popErrorScope()
      const allocation = await device.popErrorScope()
      failure ||= validation || allocation
    }
    checkSignal(signal)
    if (failure || this.error) throw failure || this.error
    const result = this.result
    if (result?.customCpuFallback || result?.customGpuError) throw new Error(result.customGpuError || 'GPU precision limit reached')
    if (!result?.isFinished || result.error) throw new Error(result?.error || 'GPU did not finish the animation frame')
    this.result = null
    return result
  }

  async probe(frame, signal) {
    const result = await this.compute(frame, signal, { analysis: true })
    if (!result.values) throw new Error('GPU did not return animation analysis data')
    return result
  }

  async render(frame, signal) {
    return (await this.prepareFrame(frame, signal)).blob
  }

  async prepareFrame(frame, signal) {
    const result = await this.compute(frame, signal)
    const view = this.view
    const density = frame.paletteDensity ?? this.targetDensity
    const paletteKey = `${view.max_iter}:${density}`
    if (paletteKey !== this.paletteKey) {
      view.paletteComponent.density = String(density)
      view.palette = initPallet(
        view.paletteComponent.palette, density, view.paletteComponent.rotate, view.paletteComponent.exp, view.max_iter,
      )
      this.paletteKey = paletteKey
    }
    if (!this.screen) this.screen = this.createScreen()
    const screen = this.screen
    if (result.rgba) screen.renderRgba(result.rgba)
    else {
      for (const key of ['values', 'smooth', 'signs', 'zreal', 'zimag', 'otData']) {
        if (result[key]) screen[key].set(result[key])
      }
      screen.render(view.palette, view.max_iter, view.smooth, view.paletteComponent.palette, view.paletteComponent.rotate)
    }
    return { blob: new Promise((resolve, reject) =>
      screen.canvas.toBlob((blob) => {
        if (blob) resolve(blob)
        else reject(new Error('Could not encode animation frame'))
      }, 'image/png'),
    ) }
  }

  dispose() {
    // prepare の終了後、バッファの処理が完了してから呼ぶ。
    this.closed = true
    for (const remove of this.listeners) remove()
    for (const { renderer } of this.renderers.values()) {
      renderer.pipeline?.dispose?.()
      renderer.mandelbrotPipeline?.dispose()
      renderer._destroyOutputResources?.()
      renderer._destroyBitmapBuffer?.()
      renderer.referencePoints = []
    }
    this.renderers.clear()
    this.referenceCache?.clear()
    if (this.screen) {
      for (const canvas of [this.screen.canvas, this.screen.offscreen, this.screen.smoothscreen])
        canvas.width = canvas.height = 1
    }
    this.screen = null
  }
}

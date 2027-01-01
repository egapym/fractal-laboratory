import { checkSignal, IMAGE_BUDGET, validateAnimationSize } from './animation.mjs'
import { canPerturbOnGpu } from './customDeepZoom.mjs'
import { MandelbrotCustomWebGPU } from './mandelbrotCustomWebGPU.mjs'
import { MandelbrotWebGPU } from './mandelbrotWebGPU.mjs'
import { OrbitTrapWebGPU } from './orbitTrapBitmapWebGPU.mjs'
import { WorkerContext } from './workerContext.mjs'

// フレームの計算だけを受け持つ。配色と DOM に依存せず、メインスレッドと Worker で同じ描画器を使う。
export class AnimationFrameRenderer {
  constructor(sources) {
    this.sources = sources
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

  // 一度に一つのフレームだけを計算する。続けて呼ぶ側が順番を管理する。
  async run(kind, frameTask, signal) {
    checkSignal(signal)
    const { renderer, device, onGpuUpdate } = await this.rendererFor(kind)
    checkSignal(signal)
    if (this.error) throw this.error
    validateAnimationSize(
      {
        width: frameTask.w,
        height: frameTask.h,
        maxIter: frameTask.maxIter,
        bitmapBytes: frameTask.trapSpec?.bitmapData?.byteLength || 4,
        // 共通の摂動計算で描ける画角では、反復の上限と同じ長さの参照を持たない。
        perturbation: kind === 'perturbation' && !canPerturbOnGpu({ ...frameTask, fractalType: 'custom', iterationFunction: 'z^2 + c' }),
      },
      device.limits,
    )
    this.result = null
    this.token = crypto.randomUUID()
    // フレームごとに参照点を選び直し、同一の参照計算を再利用する。
    const task = {
      ...frameTask, jobToken: this.token, jobId: this.token, paramHash: this.token, resetCaches: true, onUpdate: onGpuUpdate,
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

  dispose() {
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
  }
}

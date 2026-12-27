/**
 * @author Bert Baron
 * @modified
 */

import * as fxp from './fxp.mjs'
import { renderCustomDeepGpu } from './customDeepWebGPU.mjs'
import { borrowIdleWorker } from './longPixels.mjs'
import { canPerturbOnGpu, MAX_REFERENCE_LENGTH } from './customDeepZoom.mjs'
import { BAILOUT_SMOOTH } from './sharedCalculations.mjs'
import { smoothen, WorkerContext } from './workerContext.mjs'

const USE_GPU = true
// 空いたレーンが次の画素を取りに行く数。
const MAX_LANES = 16384
// 終わったかどうかは塊ごとに確かめ、分岐の回数を減らす。短いと次の画素を取る手間が、長いと待ち時間が勝る。
const BLOCK_STEPS = 64
const MAX_REFERENCE_PERIOD = 4096
// 一反復ずつ進めても、区間を飛ばす計算より速いことがある精度の上限。
const SHORT_PRECISION = 64
// 従来の摂動計算は差分の単位 2^-precision を f32 で持つ。これより深いと 0 になり、全画素が内側になる。
const MAX_SINGLE_PRECISION = 126

/** 参照列の末尾がビット単位で繰り返す周期と、その始まり。 */
export function referenceCycle(points, bounds) {
  const z = new Uint32Array(points.buffer, points.byteOffset, points.length)
  const b = new Uint32Array(bounds.buffer, bounds.byteOffset, bounds.length)
  const last = b.length - 1
  const same = (i, j) => b[i] === b[j] && z[2 * i] === z[2 * j] && z[2 * i + 1] === z[2 * j + 1]
  for (let period = 1; period <= Math.min(MAX_REFERENCE_PERIOD, last >> 1); period++) {
    if (!same(last, last - period)) continue
    let i = last - 1
    while (i >= period && same(i, i - period)) i--
    // 一周以上続けて一致した列だけを周期とみなす。
    if (last - i >= period) return { period, start: Math.max(0, i + 1 - period) }
  }
  return null
}

export class MandelbrotWebGPU {
  /**
   * @param {WorkerContext} ctx
   */
  constructor(p, ctx, errorCallback, options = {}) {
    this.p = p
    this.ctx = ctx
    this.errorCallback = errorCallback
    this.paramHash = null
    this.jobId = null
    this.referencePoints = []
    this.fractalType = 'mandelbrot' // 既定のフラクタル種別
    // 利用可能な GPU / device があるかどうかを表す
    this.available = true
    this.devicePromise = options.devicePromise || this.initGpu()
    this.mandelbrotPipeline = this.createPipeline()
    this.running = Promise.resolve()
    this.currentTask = null
    this.newTask = null
    // 前回描画時のフレームサイズを保持し、大きなズームアウトを検出する
    this.lastFrameWidth = null
    this.lastFrameHeight = null
  }

  async initGpu() {
    const adapter = await navigator.gpu?.requestAdapter({
      powerPreference: 'high-performance',
      // powerPreference: 'low-power'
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
      console.log(`GPU Adapter: ${info.vendor}:${info.architecture}:${info.device} ${info.description}`)
    } catch (error) {
      console.log(`Failed to get adapter info: ${error}`)
    }

    device.lost.then(() => {
      console.log('GPU lost, reloading')
      // TODO: 実際にこの再初期化で十分か確認する
      this.devicePromise = this.initGpu()
      // 再初期化完了までは一時的に利用不可とみなす
      this.available = false
      this.mandelbrotPipeline.dispose()
      this.mandelbrotPipeline = this.createPipeline()
    })
    return device
  }

  createPipeline() {
    // 常に GPU パイプラインを使う。現在はスーパーサンプリングにも対応している
    return USE_GPU ? new MandelbrotPipeline(this, this.devicePromise) : new MandelbrotReference()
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

    // タスクからフラクタル種別を受け取る
    this.fractalType = task.fractalType || 'mandelbrot'

    this.max_iter = task.maxIter
    const w = task.w
    const h = task.h

    this.running = this.calculate(w, h, task.skipTopLeft, task, onProgress)
    await this.running
  }

  async calculate(w, h, skipTopLeft, task, onProgress) {
    // 長い反復は、浅めの画角でも周期をまとめて進める経路で描く。
    if (task.requiredPrecision > (task.maxIter > MAX_REFERENCE_LENGTH ? 27 : SHORT_PRECISION)) {
      const result = await this.calculateDeep(task, onProgress)
      if (this.shouldStop()) return { error: 'Stopped' }
      if (result) return result
      if (task.precision > MAX_SINGLE_PRECISION) {
        // CPU は Worker ごとに参照軌道の全点を持つ。長い反復ではメモリーが足りず画面ごと止まるので、描画を中止する。
        const answer = task.maxIter > MAX_REFERENCE_LENGTH
          ? { error: `Max iterations ${task.maxIter} is too large for this view`, isFinished: true }
          : { customCpuFallback: true }
        this.p.onGpuUpdate({ ...answer, jobToken: task.jobToken })
        return answer
      }
    }
    const scale = task.precision
    const bigScale = BigInt(scale)
    const rmin = task.frameTopLeft[0]
    const rmax = task.frameBottomRight[0]
    const imin = task.frameTopLeft[1]
    const imax = task.frameBottomRight[1]

    // 暗黙の指数 2^-scale を持つ複素平面上の描画範囲サイズ
    const cWidth = Number(rmax.subtract(rmin).bigInt)
    const cHeight = Number(imax.subtract(imin).bigInt)
    const refr = rmin.bigInt
    const refi = imin.bigInt

    const bailout = task.smooth ? BAILOUT_SMOOTH : task.escapeRadius !== undefined ? task.escapeRadius ** 2 : 16

    this.updateCache(task)
    // this.referencePoints = []  // デバッグ用

    if (this.referencePoints.length === 0) {
      const x = Math.trunc(w / 2)
      const y = Math.trunc(h / 2)
      const rr = refr + BigInt(Math.trunc((x / w) * cWidth))
      const ri = refi + BigInt(Math.trunc((y / h) * cHeight))
      this.referencePoints.push(await this.calculate_reference(rr, ri, bigScale, scale, bailout))
      if (this.shouldStop()) {
        // 空の結果を返しつつ完了扱いにして、進捗表示だけは確実に閉じる
        const values = new Int32Array(w * h)
        const smooth = task.smooth ? new Uint8ClampedArray(w * h) : null
        const signs = new Int8Array(w * h)
        const zreal = new Float32Array(w * h)
        const zimag = new Float32Array(w * h)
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
    }
    // 参照が脱出しない画角は一本の参照でほぼ描けるので、一反復の軽い従来の計算が速い。脱出する画角は参照の追加が続く。
    if (task.requiredPrecision > 27 && task.requiredPrecision <= SHORT_PRECISION && this.referencePoints[0].iter !== 2) {
      const result = await this.calculateDeep(task, onProgress)
      if (this.shouldStop()) return { error: 'Stopped' }
      if (result) return result
    }
    const ddr = cWidth / task.frameWidth
    const ddi = cHeight / task.frameHeight
    const ddr0 = task.xOffset * ddr
    const ddi0 = task.yOffset * ddi

    let solved = false
    let refIdx = 0
    let passnr = 0
    let indices = this.getInitialIndices(w, h)
    const refValues = []
    let values = []
    let smooth = []
    let signs = []
    let zreal = null
    let zimag = null
    // アニメーション中は更新間隔を短くして、見た目の追従性を上げる
    const animationQuick = !!task.animationQuick
    const updateIntervalMs = animationQuick ? 16 : 100
    let lastUpdate = Date.now()
    const readDisplayResults = async () => {
      const result = await this.mandelbrotPipeline.readResults({
        doSmooth: task.smooth, readEscapeZ: task.readEscapeZ,
      })
      ;({ values, smooth, signs, zreal, zimag } = result)
    }
    while (!solved) {
      const ref = this.referencePoints[refIdx]
      const result = await this.perturbationPass({
        passnr,
        w,
        h,
        indices,
        zBuffer: ref.zBuffer,
        zqErrorBoundBuffer: ref.zqErrorBoundBuffer,
        max_iter: task.maxIter,
        dExp: -task.precision,
        refr: Number(ref.rr - refr),
        refi: Number(ref.ri - refi),
        refsize: ref.size,
        cycle: ref.cycle,
        ddr0,
        ddi0,
        ddr,
        ddi,
        doSmooth: task.smooth,
        bailout,
        skipTopLeft,
        supersampling: task.supersampling,
        // 未解決の画素番号は毎パスで必要だが、全画素のチャンネルは画面更新、完了、停止時だけ必要。
        deferReadback: true,
      })
      const remainingIndices = result.indices
      if (this.shouldStop()) {
        if (task.finalOnly) return { error: 'Stopped' }
        await readDisplayResults()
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
      // スーパーサンプリングが高いほど必要な pass 数も増える
      // const maxPasses = task.supersampling > 0 ? 200 : 100;
      // if (passnr > maxPasses) {
      //   console.log(`Too many passes (${passnr}), giving up`);
      //   this.p.onGpuUpdate({
      //     jobToken: task.jobToken,
      //     values,
      //     smooth,
      //     renderedPixels: values.length,
      //     isFinished: true,
      //   });
      //   return {
      //     values,
      //     smooth,
      //     // 未解決の画素が残っていても描画は成功なので、エラーフィールドを設定しない。
      //   };
      // }
      indices = remainingIndices

      if (indices.length > 0) {
        const newRefPoint = indices[Math.trunc(indices.length / 2)]
        refIdx++
        if (refIdx >= this.referencePoints.length) {
          const x = newRefPoint % w
          const y = Math.floor(newRefPoint / w)
          const rr = refr + BigInt(Math.trunc((x / w) * cWidth))
          const ri = refi + BigInt(Math.trunc((y / h) * cHeight))
          const ref = await this.calculate_reference(rr, ri, bigScale, scale, bailout)
          if (this.shouldStop()) {
            if (task.finalOnly) return { error: 'Stopped' }
            await readDisplayResults()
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
          this.referencePoints.push(ref)

          // 摂動計算が失敗しても前進できるよう、参照点候補は一度 indices から外す
          // 実際の値は refValues に保持して後で戻す
          indices = indices.filter((idx) => idx !== newRefPoint)
          refValues.push([newRefPoint, ref.iter, ref.zq, ref.escZr || 0, ref.escZi || 0])
        }
        // this.ctx.stats.numberOfLowPrecisionMisses += indices.length
      }
      solved = indices.length === 0
      // もともと読み戻している未解決の画素数から、参照点を含む確定数を求める。
      onProgress?.('pixels', w * h - indices.length, w * h)
      const now = Date.now()
      if (!task.finalOnly && !solved && now - lastUpdate > updateIntervalMs) {
        await readDisplayResults()
        this.intermediateUpdate(values, smooth, signs, zreal, zimag)
        lastUpdate = Date.now()
      }
      passnr++
    }
    await readDisplayResults()
    await this.mandelbrotPipeline.finish()

    for (const [offset, iter, zq, escZr, escZi] of refValues) {
      values[offset] = smoothen(smooth, offset, iter, zq)
      if (zreal) zreal[offset] = escZr
      if (zimag) zimag[offset] = escZi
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

  getInitialIndices(w, h) {
    const key = `${w}:${h}`
    if (this.initialIndicesKey === key) {
      return this.initialIndices
    }
    const indices = this.createZOrderCurve(w, h)
    this.initialIndicesKey = key
    this.initialIndices = indices
    return indices
  }

  createZOrderCurve(w, h) {
    const withZValue = []
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const index = y * w + x
        const z = this.interleaveBits(x, y)
        withZValue.push([index, z])
      }
    }
    withZValue.sort((a, b) => a[1] - b[1])
    return new Uint32Array(withZValue.map(([index, _]) => index))
  }

  interleaveBits(x, y) {
    let z = 0
    for (let i = 0; i < 32; i++) {
      z |= ((x & (1 << i)) << i) | ((y & (1 << i)) << (i + 1))
    }
    return z
  }

  intermediateUpdate(values, smooth, signs, zreal, zimag) {
    this.p.onGpuUpdate({
      jobToken: this.currentTask,
      values,
      smooth,
      signs,
      zreal,
      zimag,
      isFinished: false,
    })
  }

  updateCache(task) {
    if (task.jobId !== this.jobId) {
      this.jobId = task.jobId
      if (this.paramHash !== task.paramHash || this.referencePoints.length === 0 || task.resetCaches) {
        this.paramHash = task.paramHash
        this.referencePoints = []
      } else {
        // ジョブ条件が変わらない場合は、表示範囲内の参照点だけを再利用する
        const oldReferencePoints = this.referencePoints
        this.referencePoints = []
        const oldPrecision = this.precision
        const newPrecision = task.precision
        if (newPrecision === oldPrecision) {
          // 大きなズームアウトを検出する。
          // 前回よりフレーム幅が 2 倍以上に広がると、深いズーム用の参照点は使えない。
          const newFrameWidth = task.frameBottomRight[0].bigInt - task.frameTopLeft[0].bigInt
          const zoomedOutSignificantly = this.lastFrameWidth !== null && newFrameWidth > this.lastFrameWidth * 2n

          if (!zoomedOutSignificantly) {
            // 暗黙スケールの補正は未対応なので、範囲内の参照点だけを残す
            for (const ref of oldReferencePoints) {
              if (
                ref.rr >= task.frameTopLeft[0].bigInt &&
                ref.rr <= task.frameBottomRight[0].bigInt &&
                ref.ri >= task.frameTopLeft[1].bigInt &&
                ref.ri <= task.frameBottomRight[1].bigInt
              ) {
                this.referencePoints.push(ref)
              }
            }
          }
          // } else {
          //     console.log(`Clearing caches because precision changed ${oldPrecision} -> ${newPrecision}`)
        }
      }
      this.precision = task.precision
      // 次回のズームアウト判定に使うため、今回のフレーム幅を記録する
      this.lastFrameWidth = task.frameBottomRight[0].bigInt - task.frameTopLeft[0].bigInt
      this.lastFrameHeight = task.frameBottomRight[1].bigInt - task.frameTopLeft[1].bigInt
    }
  }

  /**
   * 深いズームは任意の式と共通の摂動計算で描く。この計算は指数を分けて持つため、参照軌道が 0 の近くへ戻る
   * 画角でも差分を失わず、参照点の追加も要らない。続けられないときは null を返し、従来の摂動計算に任せる。
   */
  async calculateDeep(task, onProgress) {
    if (!canPerturbOnGpu({ ...task, fractalType: 'custom', iterationFunction: 'z^2 + c' })) return null
    const result = await renderCustomDeepGpu(await this.devicePromise, {
      ...task,
      fractalType: 'custom',
      iterationFunction: 'z^2 + c',
      z0: [0, 0],
      z0Real: 0,
      z0Imag: 0,
      z0Components: null,
      juliaComponents: null,
      // 滑らかな配色では、従来の摂動計算と同じ大きさで脱出を判定する。
      escapeRadius: task.smooth ? Math.sqrt(BAILOUT_SMOOTH) : task.escapeRadius ?? 4,
      finalOnly: false,
    }, () => this.shouldStop(), onProgress, () => borrowIdleWorker(this.p))
    if (this.shouldStop() || !result || result.customCpuFallback) return null
    this.p.onGpuUpdate({ ...result, jobToken: task.jobToken, renderedPixels: task.w * task.h, isFinished: true })
    return result
  }

  async perturbationPass(data) {
    if (data.passnr === 0) {
      await this.mandelbrotPipeline.beforeRun(data)
    }
    return await this.mandelbrotPipeline.run(data)
  }

  /**
   * @param {BigInt} rr 参照点の実部
   * @param {BigInt} ri 参照点の虚部
   * @param {BigInt} bigScale
   * @param {number} scale
   * @param {number} bailout
   */
  async calculate_reference(rr, ri, bigScale, scale, bailout) {
    const [iter, zq, seq] = this.mandelbrot_high_precision(rr, ri, this.max_iter, bailout, bigScale, scale)

    const iterations = seq.length
    const zBuffer = new Float32Array(iterations * 2)
    const zqErrorBoundBuffer = new Float32Array(iterations)

    seq.forEach(([zr, zi, zq], idx) => {
      zBuffer[idx * 2] = zr
      zBuffer[idx * 2 + 1] = zi
      zqErrorBoundBuffer[idx] = zq * 0.000001
    })
    const lastPair = seq.length > 0 ? seq[seq.length - 1] : [0, 0, 0]
    const cycle = iter === 2 ? referenceCycle(zBuffer, zqErrorBoundBuffer) : null
    const escZr = iter !== 2 ? lastPair[0] : 0
    const escZi = iter !== 2 ? lastPair[1] : 0
    // this.ctx.stats.numberOfHighPrecisionPoints++
    return {
      rr,
      ri,
      iter,
      zq,
      size: zqErrorBoundBuffer.length,
      cycle,
      zBuffer,
      zqErrorBoundBuffer,
      signBuffer: null, // Mandelbrot には符号バッファが不要。
      escZr,
      escZi,
    }
  }

  /**
   * @param {BigInt} re
   * @param {BigInt} im
   * @param {number} max_iter
   * @param {number} bailout
   * @param {BigInt} bigScale
   * @param {number} scale
   * @returns {[number, BigInt, [number, number, zq][]]} [iterations, zq, sequence]。sequence の要素は [zr, zi, zq]。
   */
  mandelbrot_high_precision(re, im, max_iter, bailout, bigScale, scale) {
    const scale_1 = bigScale - 1n
    let zr = 0n
    let zi = 0n
    let iter = -1
    let zrq = 0n
    let ziq = 0n
    let zq = 0
    const seq = []
    while (zq <= bailout) {
      if (iter++ === max_iter) {
        return [2, 0, seq]
      }
      zi = ((zr * zi) >> scale_1) + im
      zr = zrq - ziq + re
      zrq = (zr * zr) >> bigScale
      ziq = (zi * zi) >> bigScale
      const z_real = fxp.toNumber(zr, scale)
      const z_imag = fxp.toNumber(zi, scale)
      zq = z_real * z_real + z_imag * z_imag
      seq.push([z_real, z_imag, zq])
    }
    zi = ((zr * zi) >> scale_1) + im
    zr = zrq - ziq + re
    const z_real = fxp.toNumber(zr, scale)
    const z_imag = fxp.toNumber(zi, scale)
    seq.push([z_real, z_imag, z_real * z_real + z_imag * z_imag])
    return [iter + 4, zq, seq]
  }
}

const SPEC_SIZE = 16 * 4
class MandelbrotPipeline {
  constructor(ctx, devicePromise) {
    this.ctx = ctx
    this.devicePromise = devicePromise
    this.pipeline = null
    this.pipelineKey = null

    this.workgroupSize = 64 // 推奨する既定値
    this.testsem = 0
    this.buffers = new Map()
    this.bufferDevice = null
  }

  /**
   * 新しい描画用のバインドグループを作成し、パス間で変わらないバッファに値を設定する。
   * @param data
   * @returns {Promise<void>}
   */
  async beforeRun(data) {
    // max_iter は有限の正整数に制限する。
    // 入力欄が空だと NaN が届くことがある。createBuffer に無効なサイズを渡して TypeError になるのを防ぐ。
    if (!Number.isFinite(data.max_iter) || data.max_iter < 1) {
      data.max_iter = 1000
    }
    const device = await this.devicePromise
    if (this.bufferDevice !== device) {
      this.dispose()
      this.bufferDevice = device
    }
    const referenceBytes = (data.max_iter + 2) * 8
    if (!Number.isSafeInteger(referenceBytes) || referenceBytes > device.limits.maxBufferSize ||
        referenceBytes > device.limits.maxStorageBufferBindingSize) {
      throw new RangeError('Reference orbit exceeds the GPU buffer limit')
    }
    const pipeline = await this.getPipeline(
      device,
      this.workgroupSize,
      data.doSmooth,
      data.bailout,
      data.supersampling,
      this.ctx.fractalType,
    )
    this.doSmooth = data.doSmooth

    this.specBuffer = this.reuseBuffer(device, 'specBuffer', {
      size: SPEC_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })

    this.indexBuffer = this.reuseBuffer(device, 'indexBuffer', {
      label: 'index buffer',
      // 末尾の2語は、レーンが次に取る番号と、この参照で決まった画素数。
      size: data.indices.byteLength + 8,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    })
    this.valuesBuffer = this.reuseBuffer(device, 'valuesBuffer', {
      label: 'values buffer',
      size: data.w * data.h * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    })

    this.zBuffer = this.reuseBuffer(device, 'zBuffer', {
      label: 'zr buffer',
      // 最終反復でも脱出し得るため、参照列には脱出値を表す点がさらに追加される。追加の2点分を確保する。
      size: 4 * (data.max_iter + 2) * 2,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    this.zqErrorBoundBuffer = this.reuseBuffer(device, 'zqErrorBoundBuffer', {
      label: 'zq error bound buffer',
      size: 4 * (data.max_iter + 2),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    this.smoothBuffer = this.reuseBuffer(device, 'smoothBuffer', {
      label: 'smooth buffer',
      size: data.w * data.h * 4, // WebGPU には u8 がないため u32 を使う。
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    })
    this.signsBuffer = this.reuseBuffer(device, 'signsBuffer', {
      label: 'signs buffer',
      size: data.w * data.h * 4, // 画素ごとに u32 を使う。0 は集合内、1 は同符号、2 は異符号。
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    })
    this.zrealBuffer = this.reuseBuffer(device, 'zrealBuffer', {
      label: 'zreal buffer',
      size: data.w * data.h * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    })
    this.zimagBuffer = this.reuseBuffer(device, 'zimagBuffer', {
      label: 'zimag buffer',
      size: data.w * data.h * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    })

    // 結果のコピー先バッファをあらかじめ作成する。
    this.resultIndexBuffer = this.reuseBuffer(device, 'resultIndexBuffer', {
      label: 'result index buffer',
      size: data.indices.byteLength + 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    this.resultValuesBuffer = this.reuseBuffer(device, 'resultValuesBuffer', {
      label: 'result buffer',
      size: data.w * data.h * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    this.resultSmoothBuffer = this.reuseBuffer(device, 'resultSmoothBuffer', {
      label: 'smooth result buffer',
      size: data.w * data.h * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    this.resultSignsBuffer = this.reuseBuffer(device, 'resultSignsBuffer', {
      label: 'signs result buffer',
      size: data.w * data.h * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    this.resultZrealBuffer = this.reuseBuffer(device, 'resultZrealBuffer', {
      label: 'zreal result buffer',
      size: data.w * data.h * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    this.resultZimagBuffer = this.reuseBuffer(device, 'resultZimagBuffer', {
      label: 'zimag result buffer',
      size: data.w * data.h * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })

    // WebGPU の新規バッファはゼロで初期化される。摂動で未解決の画素も含め、再利用時に同じ初期状態に戻す。
    const clear = device.createCommandEncoder()
    for (const buffer of [this.valuesBuffer, this.smoothBuffer, this.signsBuffer, this.zrealBuffer, this.zimagBuffer]) {
      clear.clearBuffer(buffer)
    }
    device.queue.submit([clear.finish()])

    const bindGroupEntries = [
      { binding: 0, resource: { buffer: this.specBuffer } },
      { binding: 1, resource: { buffer: this.indexBuffer } },
      { binding: 2, resource: { buffer: this.valuesBuffer } },
      { binding: 3, resource: { buffer: this.zBuffer } },
      { binding: 4, resource: { buffer: this.zqErrorBoundBuffer } },
      { binding: 5, resource: { buffer: this.smoothBuffer } },
      { binding: 6, resource: { buffer: this.signsBuffer } },
      { binding: 7, resource: { buffer: this.zrealBuffer } },
      { binding: 8, resource: { buffer: this.zimagBuffer } },
    ]

    this.bindGroup = device.createBindGroup({
      label: 'bindGroup for work buffer',
      layout: pipeline.getBindGroupLayout(0),
      entries: bindGroupEntries,
    })
  }

  /**
   * @param data
   * @returns {Promise<{indices: Uint32Array, values: Int32Array, smooth: Uint8ClampedArray}>}
   */
  async run(data) {
    const device = await this.devicePromise
    // writeBuffer の前に検証する。失敗が非同期で通知されると、無効な参照データで摂動ループを続けるおそれがある。
    if (data.zBuffer.byteLength > this.zBuffer.size || data.zqErrorBoundBuffer.byteLength > this.zqErrorBoundBuffer.size) {
      throw new RangeError('Reference orbit exceeds the allocated GPU buffer capacity')
    }
    device.queue.writeBuffer(this.zBuffer, 0, data.zBuffer)
    device.queue.writeBuffer(this.zqErrorBoundBuffer, 0, data.zqErrorBoundBuffer)

    // 応答性を保つため data.indices を小分けにする。
    // 対話的なアニメーション中はチャンクを小さくして応答性を上げる。
    // 軽い描画は読み戻しの往復を減らすため、一度にまとめて投入する。
    const light = data.max_iter * Math.max(1, data.supersampling ?? 0) ** 2 <= 10000
    const maxWorkersCount = data.animationQuick ? 1 << 16 : light ? 2 ** 20 : 2 ** 18
    const indices = data.indices
    const remainingIndices = []
    for (let i = 0; i < indices.length; i += maxWorkersCount) {
      const chunk = indices.slice(i, i + maxWorkersCount)
      const remainingChunk = await this.doRun(data, chunk)
      // 必要ならここで別スレッドによる次の参照点の計算を開始できる。
      for (const element of remainingChunk) {
        remainingIndices.push(element)
      }
      if (this.ctx.shouldStop()) {
        const result = data.deferReadback ? {} : await this.readResults(data)
        await this.finish()
        return {
          indices: [],
          ...result,
        }
      }
    }
    const result = data.deferReadback ? {} : await this.readResults(data)
    return {
      indices: new Uint32Array(remainingIndices),
      ...result,
    }
  }

  async doRun(data, indices) {
    const device = await this.devicePromise

    const workgroupCount = Math.ceil(Math.min(MAX_LANES, indices.length) / this.workgroupSize)
    const specSize = SPEC_SIZE // max_iter, size, refSize, w, h, refr, refi, dExp
    const specArray = new Int32Array(specSize / 4)
    const specFloatView = new Float32Array(specArray.buffer)
    specArray.set([data.max_iter, indices.length, data.refsize, data.w, data.h, 0], 0)
    specFloatView.set(
      [
        data.refr,
        data.refi,
        data.ddr0,
        data.ddi0,
        data.ddr,
        data.ddi,
        data.dExp,
        2 ** data.dExp, // 事前に計算可能。
      ],
      6,
    )
    specArray.set([data.cycle?.period ?? 0, data.cycle?.start ?? 0], 14)
    device.queue.writeBuffer(this.specBuffer, 0, specArray)
    device.queue.writeBuffer(this.indexBuffer, 0, indices)
    // device.queue.writeBuffer(this.debugBuffer, 0, new Float32Array(data.w * data.h))

    const encoder = device.createCommandEncoder({
      label: 'mandelbrot encoder',
    })
    encoder.clearBuffer(this.indexBuffer, this.indexBuffer.size - 8, 8)
    const pass = encoder.beginComputePass({
      label: 'mandelbrot compute pass',
    })
    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, this.bindGroup)
    // 各次元のワークグループ数がデバイス上限を超えないよう分割して投入する。
    const maxPerDim = (device.limits?.maxComputeWorkgroupsPerDimension) || 65535
    let remainingWg = workgroupCount
    while (remainingWg > 0) {
      const chunk = Math.min(remainingWg, maxPerDim)
      pass.dispatchWorkgroups(chunk, 1, 1)
      remainingWg -= chunk
      // 同じパスとパイプラインを使う。多くのドライバーはパス内の複数回の投入に対応するが、個別のパスを必要とするものもある。
    }
    pass.end()

    encoder.copyBufferToBuffer(this.indexBuffer, this.indexBuffer.size - 4, this.resultIndexBuffer, 0, 4)
    encoder.copyBufferToBuffer(this.indexBuffer, 0, this.resultIndexBuffer, 4, indices.length * 4)
    const commandBuffer = encoder.finish()
    device.queue.submit([commandBuffer])

    await this.resultIndexBuffer.mapAsync(GPUMapMode.READ)
    const remainingIndices = []
    const resultIndex = new Int32Array(this.resultIndexBuffer.getMappedRange())
    // 全画素が決まれば、番号の一覧は調べない。
    for (let i = resultIndex[0] === indices.length ? indices.length + 1 : 1; i <= indices.length; i++) {
      if (resultIndex[i] !== -1) {
        remainingIndices.push(resultIndex[i])
      }
    }
    this.resultIndexBuffer.unmap()

    return remainingIndices
  }

  async readResults(data) {
    const device = await this.devicePromise
    const encoder = device.createCommandEncoder({ label: 'mandelbrot result encoder' })
    const pairs = [
      [this.valuesBuffer, this.resultValuesBuffer],
      [this.signsBuffer, this.resultSignsBuffer],
    ]
    if (data.readEscapeZ !== false) {
      pairs.push([this.zrealBuffer, this.resultZrealBuffer], [this.zimagBuffer, this.resultZimagBuffer])
    }
    if (data.doSmooth) pairs.push([this.smoothBuffer, this.resultSmoothBuffer])
    for (const [source, target] of pairs) encoder.copyBufferToBuffer(source, 0, target, 0, target.size)
    device.queue.submit([encoder.finish()])

    // すべてのマッピングを同時に開始し、失敗時も全件の終了を待ってから後始末する。
    try {
      const results = await Promise.allSettled(pairs.map(([, target]) => target.mapAsync(GPUMapMode.READ)))
      const failure = results.find((result) => result.status === 'rejected')
      if (failure) throw failure.reason
      const values = new Int32Array(new Int32Array(this.resultValuesBuffer.getMappedRange()))
      const signs = new Int8Array(new Uint32Array(this.resultSignsBuffer.getMappedRange()))
      const smooth = new Uint8ClampedArray(this.resultSmoothBuffer.size / 4)
      if (data.doSmooth) smooth.set(new Int32Array(this.resultSmoothBuffer.getMappedRange()))
      const zreal = data.readEscapeZ !== false ? new Float32Array(new Float32Array(this.resultZrealBuffer.getMappedRange())) : null
      const zimag = data.readEscapeZ !== false ? new Float32Array(new Float32Array(this.resultZimagBuffer.getMappedRange())) : null
      return { values, smooth, signs, zreal, zimag }
    } finally {
      for (const [, target] of pairs) if (target.mapState === 'mapped') target.unmap()
    }
  }

  reuseBuffer(device, name, descriptor) {
    const cached = this.buffers.get(name)
    if (cached?.size === descriptor.size && cached.usage === descriptor.usage) return cached
    cached?.destroy()
    this.buffers.delete(name)
    const buffer = device.createBuffer(descriptor)
    this.buffers.set(name, buffer)
    return buffer
  }

  async finish() {
    // バッファは次に順次実行する描画でも再利用する。beforeRun でジョブごとに一度だけ出力をクリアし、後続の摂動パスには結果を引き継ぐ。
  }

  dispose() {
    for (const buffer of this.buffers.values()) buffer.destroy()
    this.buffers.clear()
    this.bufferDevice = null
    this.bindGroup = null
    this.pipeline = null
    this.pipelineKey = null
  }

  async getPipeline(device, workgroupSize, smooth, bailout, supersampling, fractalType = 'mandelbrot') {
    const key = `${workgroupSize}:${smooth}:${bailout}:${supersampling}:${fractalType}`
    if (this.pipelineKey === key) {
      return this.pipeline
    }

    const module = device.createShaderModule({
      code: this.getShadercode(workgroupSize, smooth, bailout, supersampling, fractalType),
    })
    // const module = device.createShaderModule({code: this.originalGetShadercode(workgroupSize, smooth, bailout)})
    const pipeline = device.createComputePipeline({
      label: 'mandelbrot',
      layout: 'auto',
      compute: {
        module,
      },
    })
    this.pipelineKey = key
    this.pipeline = pipeline
    return pipeline
  }

  getShadercode(workgroupSize, smooth, bailout, supersampling) {
    const samples = supersampling > 0 ? supersampling : 1
    const count = samples * samples
    const single = !(supersampling > 0)
    const computeFunction = `
            @compute @workgroup_size(${workgroupSize}) fn computeSomething() {
                let next = arrayLength(&indexBuffer) - 2u;
                // 先に達した上限で集合内か別の参照点が必要かを決める。同時なら max_iter を優先する。
                let iterationLimit = min(spec.max_iter, spec.refSize);
                var iid = 0u;
                var i = 0u;
                var xy = vec2f(0.0);
                var sampleIndex = ${count};
                var held = false;
                var dc = vec2f(0.0);
                var eExp = 0.0;
                var eExpFactor = 0.0;
                var ez = vec2f(0.0);
                var lastZz = vec2f(0.0);
                var iter = 0;
                var zzq = 0.0;
                var solved = 0;
                var checkpoint = vec3f(0.0);
                var checkpointIter = 0;
                var nextCheckpoint = 0;
                ${single ? '' : `var totalIter = 0.0;
                var totalSmooth = 0.0;
                var capturedSign = 0u;
                var capturedZr = 0.0;
                var capturedZi = 0.0;`}
                // 1画素を1レーンに固定すると、SIMD の一組が最も長い軌道を待って空回りする。
                // 標本が終わったレーンは、同じ画素の次の標本か、次の画素をすぐに始める。
                loop {
                    if (sampleIndex == ${count}) {
                        iid = u32(atomicAdd(&indexBuffer[next], 1));
                        if (iid >= spec.size) { break; }
                        i = u32(atomicLoad(&indexBuffer[iid]));  // 入力は常にゼロ以上
                        xy = vec2f(f32(i % spec.w), f32(i / spec.w));
                        sampleIndex = 0;
                        ${single ? '' : 'totalIter = 0.0; totalSmooth = 0.0; capturedSign = 0u; capturedZr = 0.0; capturedZi = 0.0;'}
                    }
                    if (!held) {
                        ${single ? 'dc = fma(xy, spec.dd, spec.dd0) - spec.reff;' : `let offset = vec2f((f32(sampleIndex % ${samples}) + 0.5) / ${samples}.0, (f32(sampleIndex / ${samples}) + 0.5) / ${samples}.0);
                        dc = fma(xy + offset, spec.dd, spec.dd0) - spec.reff;`}
                        eExp = spec.dExp;
                        eExpFactor = spec.dExpFactor;
                        ez = dc;
                        iter = 0;
                        held = true;
                        nextCheckpoint = select(0x7fffffff, max(spec.periodStart, 16), spec.period > 0);
                        checkpointIter = 0x7fffffff;
                    }
                    // 0 は計算中、1 は脱出、2 は別の参照点が必要、3 は集合内。
                    var ended = 0;
                    for (var k = 0; k < ${BLOCK_STEPS}; k++) {
                        while (max(abs(ez.x), abs(ez.y)) > 2) {
                            eExp = eExp + 1.0;
                            ez = ez * 0.5;
                            dc = dc * 0.5;
                            eExpFactor = eExpFactor * 2.0;
                            if (eExp == -126.0) {
                                eExpFactor = 0x1.0p-126;
                            }
                        }

                        let z = zBuffer[iter];
                        let zqErrorBound = zqErrorBoundBuffer[iter];

                        // Mandelbrot の摂動計算
                        let zz = z + ez * eExpFactor;
                        lastZz = zz;
                        zzq = dot(zz, zz);
                        if (zzq < zqErrorBound) { ended = 2; break; }

                        let ez_2z = z + zz;
                        ez = vec2f(dot(ez_2z, vec2f(ez.x, -ez.y)), dot(ez_2z, vec2f(ez.y, ez.x))) + dc;
                        if (!(zzq <= ${bailout})) { ended = 1; break; }
                        iter++;
                    }
                    if (iter >= iterationLimit) { ended = select(2, 3, iterationLimit == spec.max_iter); }
                    if (ended == 0) {
                        // 参照が一周して同じ値に戻り、差分もビット単位で同じなら、以後は永久に同じ点を回る。
                        if (spec.period == 0) { continue; }
                        // 剰余は高価なので、値が一致したときだけ周期の位置を確かめる。
                        if (iter > checkpointIter && all(bitcast<vec3u>(vec3f(ez, eExp)) == bitcast<vec3u>(checkpoint))) {
                            if ((iter - checkpointIter) % spec.period == 0) { ended = 3; }
                        }
                        if (ended == 0) {
                            if (iter >= nextCheckpoint) {
                                checkpoint = vec3f(ez, eExp);
                                checkpointIter = iter;
                                nextCheckpoint = select(2 * iter, 0x7fffffff, iter > 0x3fffffff);
                            }
                            continue;
                        }
                    }
                    held = false;
                    if (ended == 2) {
                        // 全サンプルが成功してから各チャンネルを反映する。一つでも失敗したら次の参照点で計算し直す。
                        sampleIndex = ${count};
                        continue;
                    }
                    var fraction = 0.0;
                    if (ended == 1) {
                        ${smooth ? `let nu = modf(log2(log2(zzq)) - 1);
                        // 脱出した画素を、内側の色の番号（2 と 3）まで下げない。
                        iter = max(0, iter - i32(nu.whole));
                        fraction = 255.0 * (1.0 - nu.fract);` : ''}
                    }
                    let value = select(iter + 4, 2, ended == 3);
                    let sign = select(2u, 1u, (lastZz.x >= 0.0) == (lastZz.y >= 0.0));
                    sampleIndex++;
                    ${single ? `values[i] = value;
                    smoothBuffer[i] = u32(fraction);
                    if (ended == 1) {
                        signsBuffer[i] = sign;
                        zrealBuffer[i] = lastZz.x;
                        zimagBuffer[i] = lastZz.y;
                    }
                    atomicStore(&indexBuffer[iid], -1);
                    solved++;` : `totalIter += f32(value);
                    totalSmooth += fraction;
                    // 最初のサンプル（sy=0、sx=0）から符号を取得する。
                    if (sampleIndex == 1 && ended == 1) {
                        capturedSign = sign;
                        capturedZr = lastZz.x;
                        capturedZi = lastZz.y;
                    }
                    if (sampleIndex == ${count}) {
                        values[i] = i32(round(totalIter / ${count}.0));
                        smoothBuffer[i] = ${smooth ? `u32(round(totalSmooth / ${count}.0))` : '0'};
                        signsBuffer[i] = capturedSign;
                        zrealBuffer[i] = capturedZr;
                        zimagBuffer[i] = capturedZi;
                        atomicStore(&indexBuffer[iid], -1);
                        solved++;
                    }`}
                }
                atomicAdd(&indexBuffer[next + 1u], solved);
            }
            `

    //language=WGSL
    return `
            struct Spec {
                max_iter: i32,
                size: u32,
                refSize: i32,
                w: u32,
                h: u32,
                padd0: u32,
                reff: vec2f,
                dd0: vec2f,
                dd: vec2f,
                dExp: f32,
                dExpFactor: f32,
                period: i32,
                periodStart: i32,
            };
            @group(0) @binding(0) var<uniform> spec: Spec;
            @group(0) @binding(1) var<storage, read_write> indexBuffer: array<atomic<i32>>;
            @group(0) @binding(2) var<storage, read_write> values: array<i32>;
            @group(0) @binding(3) var<storage, read> zBuffer: array<vec2f>;
            @group(0) @binding(4) var<storage, read> zqErrorBoundBuffer: array<f32>;
            @group(0) @binding(5) var<storage, read_write> smoothBuffer: array<u32>;
            @group(0) @binding(6) var<storage, read_write> signsBuffer: array<u32>;
            @group(0) @binding(7) var<storage, read_write> zrealBuffer: array<f32>;
            @group(0) @binding(8) var<storage, read_write> zimagBuffer: array<f32>;

            /**
             * このコードと、暗黙の拡張指数で float32 の範囲を超える手法は原作者の考案です。
             * ご自身のプロジェクトで自由に利用・改変できます。その際は原典を明記していただけると幸いです。
             */

            ${computeFunction}
        `
  }
}

/**
 * JavaScript による参照実装
 */
class MandelbrotReference {
  constructor() {}

  async beforeRun(data) {
    this.values = new Int32Array(data.w * data.h)

    // 交互に格納された zBuffer を実部と虚部のバッファに分ける。
    const size = data.zBuffer.length / 2
    this.zrBuffer = new Float32Array(size)
    this.ziBuffer = new Float32Array(size)
    for (let i = 0; i < size; i++) {
      this.zrBuffer[i] = data.zBuffer[i * 2]
      this.ziBuffer[i] = data.zBuffer[i * 2 + 1]
    }
  }

  /**
   * @param data
   * @returns {Promise<{indices: Uint32Array, values: Int32Array, smooth: Uint8ClampedArray}>}
   */
  async run(data) {
    const indices = data.indices
    const smooth = data.doSmooth ? new Uint8ClampedArray(data.w * data.h) : null
    const remainingIndices = []

    if (data.supersampling > 0) {
      // 画素ごとに data.supersampling の二乗個のサンプルを取る。
      for (const offset of indices) {
        const x = offset % data.w
        const y = Math.floor(offset / data.w)

        const samples = data.supersampling
        let totalIter = 0
        let totalZq = 0
        let sampleCount = 0
        let allPositive = true

        for (let sy = 0; sy < samples; sy++) {
          for (let sx = 0; sx < samples; sx++) {
            const offsetX = (sx + 0.5) / samples
            const offsetY = (sy + 0.5) / samples
            const dcr = data.ddr0 + (x + offsetX) * data.ddr - data.refr
            const dci = data.ddi0 + (y + offsetY) * data.ddi - data.refi
            const [iter, zq] = this.mandlebrot_perturbation(
              offset,
              data.dExp,
              dcr,
              dci,
              data.max_iter,
              data.bailout,
              data.refsize,
              this.zrBuffer,
              this.ziBuffer,
              data.zqErrorBoundBuffer,
            )

            if (iter >= 0) {
              totalIter += iter
              totalZq += zq
              sampleCount++
            } else {
              allPositive = false
            }
          }
        }

        if (allPositive && sampleCount > 0) {
          const avgIter = Math.floor(totalIter / sampleCount)
          const avgZq = totalZq / sampleCount
          this.values[offset] = smoothen(smooth, offset, avgIter, avgZq)
        } else {
          remainingIndices.push(offset)
        }
      }
    } else {
      // スーパーサンプリングを使わない通常描画
      for (const offset of indices) {
        const x = offset % data.w
        const y = Math.floor(offset / data.w)
        const dcr = data.ddr0 + x * data.ddr - data.refr
        const dci = data.ddi0 + y * data.ddi - data.refi
        const [iter, zq] = this.mandlebrot_perturbation(
          offset,
          data.dExp,
          dcr,
          dci,
          data.max_iter,
          data.bailout,
          data.refsize,
          this.zrBuffer,
          this.ziBuffer,
          data.zqErrorBoundBuffer,
        )
        if (iter >= 0) {
          this.values[offset] = smoothen(smooth, offset, iter, zq)
        } else {
          remainingIndices.push(offset)
        }
      }
    }

    return {
      indices: new Uint32Array(remainingIndices),
      values: this.values,
      smooth,
    }
  }

  /**
   * @param {number} idx 画素番号
   * @param {number} dExp
   * @param {number} dcr
   * @param {number} dci
   * @param {number} max_iter
   * @param {number} bailout
   * @param {number} refsize
   * @param {Float32Array} zrBuffer
   * @param {Float32Array} ziBuffer
   * @param {Float32Array} zqErrorBoundBuffer
   * @param {Float32Array} eExpFactorBuffer
   * @param {Float32Array} eEzpDeltaFactorBuffer
   * @returns {[number, number]} [iter, zq]
   */
  mandlebrot_perturbation(idx, dExp, dcr, dci, max_iter, bailout, refsize, zrBuffer, ziBuffer, zqErrorBoundBuffer) {
    dcr = f32(dcr)
    dci = f32(dci)

    let eExp = dExp
    let eExpFactor = f32(2 ** eExp)

    // ε₀ = δ
    let ezr = dcr
    let ezi = dci

    let iter = -1
    let zzq = 0
    const debug = []
    while (zzq <= bailout) {
      if (iter++ === max_iter) {
        return [2, 0]
      }

      if (iter >= refsize) {
        return [-1, zzq]
      }

      while (Math.max(ezr, ezi) > 2) {
        eExp += 1
        if (eExp === -126) {
          eExpFactor = 2 ** -126
        } else {
          eExpFactor *= 2
        }
        ezr = f32(ezr * 0.5)
        ezi = f32(ezi * 0.5)
        dcr = f32(dcr * 0.5)
        dci = f32(dci * 0.5)
      }

      // Zₙ
      const zr = f32(zrBuffer[iter])
      const zi = f32(ziBuffer[iter])
      const zqErrorBound = f32(zqErrorBoundBuffer[iter])

      // Z'ₙ = Zₙ + εₙ
      const zzr = f32(zr + f32(ezr * eExpFactor))
      const zzi = f32(zi + f32(ezi * eExpFactor))
      zzq = f32(f32(zzr * zzr) + f32(zzi * zzi))
      if (zzq < zqErrorBound) {
        return [-1, 0]
      }

      // εₙ₊₁ = 2·zₙ·εₙ + εₙ² + δ = (2·zₙ + εₙ)·εₙ + δ
      const zr_ezr_2 = f32(zr + zzr)
      const zi_ezi_2 = f32(zi + zzi)
      const _ezr = f32(f32(zr_ezr_2 * ezr) - f32(zi_ezi_2 * ezi))
      const _ezi = f32(f32(zr_ezr_2 * ezi) + f32(zi_ezi_2 * ezr))
      ezr = f32(_ezr + dcr)
      ezi = f32(_ezi + dci)
      if (idx === 0) {
        debug.push(eExp)
      }
    }
    if (idx === 0) {
      console.log(`debug: ${debug}`)
    }
    return [iter + 4, zzq]
  }

  async finish() {
    // 処理不要
  }
}

const _f32buf = new Float32Array(1)
function f32(f) {
  _f32buf[0] = f
  const result = _f32buf[0]
  // f が有効な float32 か確認する（±Infinity と NaN は除外）。
  // if (!Number.isFinite(result)) {
  //     console.error(`Invalid float32: ${result}`)
  // }
  return result
}

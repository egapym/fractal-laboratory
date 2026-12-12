/**
 * Based on bertbaron/mandelbrot by Bert Baron
 * This file is part of the Mandelbrot Formula Explorer project.
 * Licensed under GPL-3.0.
 */

import { DEFAULT_RENDER_POINT_BATCH_SIZE, normalizeRenderPointBatchSize } from './buddhabrotRenderConfig.mjs'
import { compileIterationFunction, isConvergenceIteration } from './customFunctionParser.mjs'
import { getBuddhabrotProjection } from './buddhabrotProjection.mjs'
import { mixBuddhabrotSampleWord } from './buddhabrotSampling.mjs'

// ============================================================================
// 定数
// ============================================================================

const SAMPLING_CONFIG = {
  DEFAULT_SAMPLES: 10000,
  DEFAULT_MAX_ITER: 1000,
  DEFAULT_CENTER_X: -0.5,
  DEFAULT_CENTER_Y: 0,
  DEFAULT_ZOOM: 1,
  DEFAULT_MODE: 'buddha',
  DEFAULT_BAND_MODE: 'perPoint',
  FULL_SPEED_DISPLAY_INTERVAL_MS: 100,
  COOPERATIVE_SAMPLE_INTERVAL: 100,
  COOPERATIVE_TIME_SLICE_MS: 8,
  VIEW_SPAN: 2.0,
  MAX_ITER_FLOAT32_THRESHOLD: 5000,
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
   * 文脈付きの警告を出力する
   */
  warn(context, error) {
    console.warn(`[${context}]`, this.format(error))
  },

  /**
   * エラーをメインスレッドへ送る
   */
  sendError(message) {
    try {
      postMessage({ type: 'error', message })
    } catch (e) {
      this.warn('Send Error Message', e)
    }
  },

  /**
   * コンパイル結果を送る
   */
  sendCompileStatus(ok, message = null) {
    try {
      postMessage({ type: 'compile', ok, message })
    } catch (e) {
      this.warn('Send Compile Status', e)
    }
  },
}

// ============================================================================
// ジョブコンテキスト
// ============================================================================

/**
 * 1 件の描画ジョブの状態を管理する
 * job ID の検証とメッセージ送信をまとめて扱う
 */
class JobContext {
  constructor(jobId) {
    this.jobId = jobId
    this.globalRunning = () => running
    this.globalCurrentJobId = () => currentJobId
  }

  /**
   * このジョブがまだ有効か確認する
   * @returns {boolean} 続行できるなら true
   */
  isActive() {
    return this.globalRunning() && this.globalCurrentJobId() === this.jobId
  }

  /**
   * ジョブが有効なときだけ進捗を送る
   * @param {number} done - 完了サンプル数
   * @param {number} total - 総サンプル数
   */
  sendProgress(done, total) {
    if (this.isActive()) {
      postMessage({ type: 'progress', jobId: this.jobId, done, total })
    }
  }

  /**
   * ジョブが有効なときだけチャンクを送る
   * @param {Object} chunk - チャンクデータ
   * @param {Array<ArrayBuffer>} transfers - 必要なら transferable を渡す
   */
  sendChunk(chunk, transfers = null) {
    if (!this.isActive()) return

    const message = {
      type: 'chunk',
      jobId: this.jobId,
      chunk,
    }

    try {
      if (transfers) {
        postMessage(message, transfers)
      } else {
        postMessage(message)
      }
    } catch (_e) {
      // transfer に失敗した場合は通常送信に戻す
      postMessage(message)
    }
  }

  /**
   * ジョブを止めるべきか確認する
   * @returns {boolean} 停止すべきなら true
   */
  shouldStop() {
    return !this.isActive()
  }
}

let running = false
let preparedOrbitCache = null
let renderDelay = 0 // 描画点のバッチごとの待ち時間（ミリ秒）
let renderPointBatchSize = DEFAULT_RENDER_POINT_BATCH_SIZE
let trajectorySlots = null
let wakeSlots = null
function releaseSlotWait() {
  wakeSlots?.()
  wakeSlots = null
}
const activeSlotCount = () => trajectorySlots ?? renderPointBatchSize
let currentJobId = 0 // メッセージ検証用の現在の job ID
let nextPresentationId = 0
const pendingPresentations = new Map()

function releasePresentations() {
  for (const resolve of pendingPresentations.values()) resolve()
  pendingPresentations.clear()
}

self.onmessage = (e) => {
  const data = e.data
  if (data.cmd === 'start') {
    releasePresentations()
    releaseSlotWait()
    running = true
    renderDelay = data.renderDelay ?? 0 // start 時に待ち時間を初期化する
    renderPointBatchSize = normalizeRenderPointBatchSize(data.renderPointBatchSize)
    trajectorySlots = data.trajectorySlots ?? null
    currentJobId = data.jobId ?? 0 // この描画セッションの job ID を保持する
    const jobId = currentJobId
    const iterFnStr = data.iterationFunction || null
    let compiledIter = null
    if (iterFnStr) {
      try {
        compiledIter = compileIterationFunction(iterFnStr)
        ErrorHelpers.sendCompileStatus(true)
      } catch (err) {
        compiledIter = null
        ErrorHelpers.sendError('Failed to compile iteration function in worker: ' + ErrorHelpers.format(err))
        ErrorHelpers.sendCompileStatus(false, ErrorHelpers.format(err))
      }
    }
    // 本番ではデバッグメッセージは出さない
    runSampling({ ...data, iterationFunctionCompiled: compiledIter }).then(() => {
      // An old async sampling loop can resume after a newer start message.
      // It must not emit completion for the newer job.
      if (running && currentJobId === jobId) {
        postMessage({ type: 'done', jobId })
      }
    })
  } else if (data.cmd === 'stop') {
    preparedOrbitCache = null
    releasePresentations()
    releaseSlotWait()
    running = false
    // 古いメッセージを無視できるよう job ID を無効化する
    currentJobId = -1
  } else if (data.cmd === 'setSpeed') {
    // 実行中に待ち時間を更新する
    renderDelay = data.renderDelay ?? 0
    releaseSlotWait()
  } else if (data.cmd === 'setPointBatchSize') {
    renderPointBatchSize = normalizeRenderPointBatchSize(data.renderPointBatchSize)
    trajectorySlots = data.trajectorySlots ?? null
    releaseSlotWait()
  } else if (data.cmd === 'presented' && data.jobId === currentJobId) {
    pendingPresentations.get(data.presentationId)?.()
    pendingPresentations.delete(data.presentationId)
  }
}

/**
 * Buddhabrot 軌道生成のメインサンプリング処理
 * @param {Object} opts - サンプリング設定
 */
async function runSampling(opts) {
  // 今回の実行用ジョブコンテキストを作る
  const jobCtx = new JobContext(currentJobId)

  const samples = opts.samples ?? SAMPLING_CONFIG.DEFAULT_SAMPLES
  const maxIter = opts.maxIter ?? SAMPLING_CONFIG.DEFAULT_MAX_ITER
  const width = opts.width
  const height = opts.height
  const center = opts.center || {
    x: SAMPLING_CONFIG.DEFAULT_CENTER_X,
    y: SAMPLING_CONFIG.DEFAULT_CENTER_Y,
  }
  const zoom = opts.zoom || SAMPLING_CONFIG.DEFAULT_ZOOM
  const mode = opts.mode || SAMPLING_CONFIG.DEFAULT_MODE
  const paletteStops = opts.paletteStops || null
  // band の色分け方法。
  // 'perPoint' は各点ごと、'perTrajectory' は軌道全体に 1 つの band を使う。
  const buddhaBandMode = opts.buddhaBandMode || SAMPLING_CONFIG.DEFAULT_BAND_MODE
  const compiledIter = opts.iterationFunctionCompiled || null
  const convergence = compiledIter && isConvergenceIteration(opts.iterationFunction)
  const escapeRadiusSq = convergence ? Infinity : (opts.escapeRadius ?? 4) ** 2
  const fractalType = opts.fractalType || 'mandelbrot'
  const isJulia = fractalType === 'julia' || fractalType === 'julia-custom'
  const projection = getBuddhabrotProjection(opts.iterationFunction, fractalType)
  const projectPoints = !projection.identity
  const { xx, xy, yx, yy, tx, ty } = projection
  // Only unusually large radii need separate component-limit checks. For
  // normal radii the squared-magnitude comparison rejects huge values too.
  const checkComponentLimit = escapeRadiusSq >= 1e40
  const fixedJuliaRe = typeof opts.juliaRe === 'number' ? opts.juliaRe : 0
  const fixedJuliaIm = typeof opts.juliaIm === 'number' ? opts.juliaIm : 0
  const initialIm = typeof opts.z0Imag === 'number' ? opts.z0Imag : 0

  // パレット入力を正規化する。対応形式は { bands: [{ color, ratio }, ...] } のみ
  let bands = null
  if (paletteStops?.bands && Array.isArray(paletteStops.bands) && paletteStops.bands.length > 0) {
    bands = paletteStops.bands.map((b) => ({
      color: b.color.slice(),
      ratio: Number(b.ratio) || 0,
    }))
    const bsum = bands.reduce((a, b) => a + b.ratio, 0)
    if (bsum <= 0) {
      bands = null
    } else {
      // 正規化して累積値を作る
      let acc = 0
      for (let i = 0; i < bands.length; i++) {
        bands[i].ratio = bands[i].ratio / bsum
        acc += bands[i].ratio
        bands[i].cum = acc
      }
      // 正規化完了
    }
  }
  // メイン描画と同じ表示範囲を使う。半幅は 2 / zoom
  const left = center.x - (1 / zoom) * SAMPLING_CONFIG.VIEW_SPAN
  const right = center.x + (1 / zoom) * SAMPLING_CONFIG.VIEW_SPAN
  const aspect = height / width
  // 表示の上端から下端に向けて、虚部は減る。
  const top = -center.y + (1 / zoom) * SAMPLING_CONFIG.VIEW_SPAN * aspect
  const bottom = -center.y - (1 / zoom) * SAMPLING_CONFIG.VIEW_SPAN * aspect
  // Sampling may use the initial view while orbit hits still map to the current view.
  const samplingCenter = opts.samplingCenter || center
  const samplingRadius = Number.isFinite(opts.samplingRadius) && opts.samplingRadius > 0 ? opts.samplingRadius : 0
  const samplingZoom = opts.samplingZoom || zoom
  const samplingAspect = opts.samplingAspect ?? aspect
  const sampleLeft = samplingCenter.x - SAMPLING_CONFIG.VIEW_SPAN / samplingZoom
  const sampleCenterIm = 0 - samplingCenter.y
  const sampleTop = sampleCenterIm + (SAMPLING_CONFIG.VIEW_SPAN / samplingZoom) * samplingAspect
  const sampleRight = samplingCenter.x + SAMPLING_CONFIG.VIEW_SPAN / samplingZoom
  const sampleBottom = sampleCenterIm - (SAMPLING_CONFIG.VIEW_SPAN / samplingZoom) * samplingAspect
  const sampleWidth = sampleRight - sampleLeft
  const sampleHeight = sampleBottom - sampleTop

  // Fixed/Initial sampling can replay exact accepted points and skip rejected
  // orbits across animation frames. View projection and coloring still run for
  // every point. A bounded cache falls back to recomputing uncached trajectories.
  const cacheBudget = Math.min(32 * 1024 ** 2, Math.max(0, Number(opts.orbitCacheBytes) || 0))
  const cacheKey = cacheBudget && renderDelay === 0 && Number.isSafeInteger(samples) &&
    samples > 0 && samples <= cacheBudget / 2 && opts.sampleSeed !== undefined
    ? JSON.stringify([cacheBudget, samples, maxIter, sampleLeft, sampleTop, sampleWidth, sampleHeight,
      opts.sampleSeed, samplingRadius, mode, fractalType, opts.iterationFunction, opts.z0Real, opts.z0Imag,
      opts.escapeRadius, fixedJuliaRe, fixedJuliaIm]) : null
  if (!cacheKey || preparedOrbitCache?.key !== cacheKey) {
    preparedOrbitCache = cacheKey ? { key: cacheKey, flags: new Uint8Array(samples),
      points: new Map(), bytes: samples, flushes: new Set(), complete: false } : null
  }
  const orbitCache = preparedOrbitCache
  const rememberOrbit = (index, points) => {
    if (!orbitCache || orbitCache.flags[index]) return
    if (!points) { orbitCache.flags[index] = 1; return }
    const bytes = points.byteLength + 96
    if (orbitCache.bytes + bytes <= cacheBudget) {
      orbitCache.points.set(index, points.slice())
      orbitCache.flags[index] = 2
      orbitCache.bytes += bytes
    } else orbitCache.flags[index] = 3
  }

  const chunkW = width
  const chunkH = height
  let localR = new Float32Array(chunkW * chunkH)
  let localG = new Float32Array(chunkW * chunkH)
  let localB = new Float32Array(chunkW * chunkH)
  const isDirty = new Uint8Array(chunkW * chunkH)
  let dirtyList = []
  // 非ゼロセル数を追跡し、毎回バッファ全体を走査しないようにする
  let pendingNonzeroCount = 0
  let presentationWait = null
  // 再利用可能な軌道バッファ。通常は Float32 を使い、
  // 反復回数が非常に大きいときだけ Float64 に切り替える。
  const trajBuf =
    maxIter <= SAMPLING_CONFIG.MAX_ITER_FLOAT32_THRESHOLD
      ? new Float32Array((maxIter + (isJulia ? 1 : 0)) * 2)
      : new Float64Array((maxIter + (isJulia ? 1 : 0)) * 2)

  const seed = opts.sampleSeed === undefined
    ? ((Math.random() * 0xffffffff) | 0) >>> 0 : (opts.sampleSeed >>> 0) || 1
  let streamKey = mixBuddhabrotSampleWord(seed)
  let nextStreamStart = 0x100000000

  /**
   * 疎な更新ピクセルだけを送る補助関数
   */
  const flushSparse = (jobCtx) => {
    if (dirtyList.length === 0 || !jobCtx.isActive()) return false

    const n = dirtyList.length
    const indices = new Uint32Array(n)
    const rvals = new Float32Array(n)
    const gvals = new Float32Array(n)
    const bvals = new Float32Array(n)
    // 黒の band は密度に値を加えない。初回表示を待たせないため、
    // 実際に可視の寄与を含むチャンクだけを描画側へ渡す。
    let hasVisibleDensity = false

    for (let i = 0; i < n; i++) {
      const idx = dirtyList[i]
      indices[i] = idx
      rvals[i] = localR[idx]
      gvals[i] = localG[idx]
      bvals[i] = localB[idx]
      if (rvals[i] !== 0 || gvals[i] !== 0 || bvals[i] !== 0) hasVisibleDensity = true
      // 転送後はローカル値を 0 に戻す
      localR[idx] = 0
      localG[idx] = 0
      localB[idx] = 0
      if (isDirty[idx]) {
        isDirty[idx] = 0
        pendingNonzeroCount--
      }
    }
    dirtyList = []

    if (!hasVisibleDensity) return false

    const presentationId = opts.waitForPresentation && renderDelay > 0 ? ++nextPresentationId : undefined
    presentationWait = presentationId === undefined ? null : new Promise((resolve) => {
      pendingPresentations.set(presentationId, resolve)
    })

    jobCtx.sendChunk(
      {
        x: 0,
        y: 0,
        w: chunkW,
        h: chunkH,
        indices: indices,
        r: rvals,
        g: gvals,
        b: bvals,
        presentationId,
      },
      [indices.buffer, rvals.buffer, gvals.buffer, bvals.buffer],
    )
    return true
  }

  /**
   * 密度バッファ全体を送る補助関数
   */
  const flushFull = (jobCtx) => {
    if (!jobCtx.isActive()) return

    jobCtx.sendChunk(
      {
        x: 0,
        y: 0,
        w: chunkW,
        h: chunkH,
        r: localR,
        g: localG,
        b: localB,
      },
      [localR.buffer, localG.buffer, localB.buffer],
    )

    // 転送後に再確保する
    localR = new Float32Array(chunkW * chunkH)
    localG = new Float32Array(chunkW * chunkH)
    localB = new Float32Array(chunkW * chunkH)
    // バッファを空にしたので dirty 状態もリセットする
    isDirty.fill(0)
    pendingNonzeroCount = 0
  }

  // 内側ループで頻繁に使う値をローカルへ退避する
  const invWSpan = 1 / (right - left)
  const invHSpan = 1 / (bottom - top)
  const chunkW_local = chunkW
  const chunkH_local = chunkH
  const width_local = width
  const height_local = height

  // band 情報を typed array 化し、内側ループの参照を軽くする
  let bandsLen = 0
  let bandColors = null
  let bandCums = null
  if (Array.isArray(bands) && bands.length > 0) {
    bandsLen = bands.length
    bandColors = new Float32Array(bandsLen * 3)
    bandCums = new Float32Array(bandsLen)
    for (let bi = 0; bi < bandsLen; bi++) {
      const b = bands[bi]
      const col = b.color || [255, 255, 255]
      bandColors[bi * 3 + 0] = (col[0] || 0) / 255
      bandColors[bi * 3 + 1] = (col[1] || 0) / 255
      bandColors[bi * 3 + 2] = (col[2] || 0) / 255
      bandCums[bi] = Number(b.cum) || 0
    }
  }

  const useBands = bandsLen > 0
  const gradient = paletteStops?.gradient === true
  // Each band starts at its configured color and blends to the next color.
  // Keep the final color constant, and skip zero-width bands via band selection.
  const gradientColor = (bi, frac, channel) => {
    const offset = bi * 3
    if (bandColors[offset] === 0 && bandColors[offset + 1] === 0 && bandColors[offset + 2] === 0) return 0
    const start = bi === 0 ? 0 : bandCums[bi - 1]
    const end = bandCums[bi]
    const next = Math.min(bi + 1, bandsLen - 1)
    const t = end > start ? Math.max(0, Math.min(1, (frac - start) / (end - start))) : 0
    const color = bandColors[bi * 3 + channel]
    return (color + (bandColors[next * 3 + channel] - color) * t) * 1.2
  }
  const perTrajectory = buddhaBandMode === 'perTrajectory'
  const iterationDenominator = Math.max(1, maxIter)
  const band1 = Math.max(1, Math.floor(maxIter * 0.01))
  const band2 = Math.max(band1 + 1, Math.floor(maxIter * 0.1))

  function* drawTrajectory(stepped = false) {
    const sampleIndex = nextSample - 1
    // 上位語の混合は下位語が一周したときだけ更新する。
    if (sampleIndex >= nextStreamStart) {
      const high = Math.floor(sampleIndex / 0x100000000)
      streamKey = mixBuddhabrotSampleWord(high ^ seed)
      nextStreamStart = (high + 1) * 0x100000000
    }
    const x = mixBuddhabrotSampleWord(sampleIndex ^ streamKey)
    const randomX = x / 0x100000000
    const randomY = mixBuddhabrotSampleWord(streamKey ^ x ^ 0x9e3779b9) / 0x100000000
    // sqrt(u) gives uniform area density throughout the disk, without rejection.
    const radius = samplingRadius ? samplingRadius * Math.sqrt(randomX) : 0
    const angle = samplingRadius ? 2 * Math.PI * randomY : 0
    const sampleRe = samplingRadius ? samplingCenter.x + radius * Math.cos(angle) : sampleLeft + randomX * sampleWidth
    // 上端から下端への標本順を維持しつつ、虚数軸で標本座標を生成する。
    const sampleIm = samplingRadius ? sampleCenterIm - radius * Math.sin(angle) : sampleTop + randomY * sampleHeight
    const cr = isJulia ? fixedJuliaRe : sampleRe
    const ci = isJulia ? fixedJuliaIm : sampleIm

    if (orbitCache?.flags[sampleIndex] === 1) return
    const cachedPoints = orbitCache?.points.get(sampleIndex)
    let trajLen = cachedPoints ? cachedPoints.length / 2 : 0
    if (!cachedPoints) {
      // 反復を開始
      // Julia は画素側を z0 とし、Mandelbrot / Custom は従来どおり固定 z0 から始める
      let zx = isJulia ? sampleRe : typeof opts.z0Real === 'number' ? opts.z0Real : 0
      let zy = isJulia ? sampleIm : initialIm
      if (
        !(zx * zx + zy * zy <= escapeRadiusSq) ||
        (checkComponentLimit && (Math.abs(zx) >= 1e20 || Math.abs(zy) >= 1e20))
      ) { rememberOrbit(sampleIndex, null); return }
      let escaped = false
      trajLen = 0
      const history = { z: [] }
      if (isJulia) {
        trajBuf[0] = sampleRe
        trajBuf[1] = sampleIm
        trajLen = 1
      }
      // trajBuf を再利用し、長さを trajLen で管理する
      for (let iter = 0; iter < maxIter; iter++) {
        // コンパイル済み反復関数があればそれを使い、なければ z^2 + c を使う
        let x2, y2
        if (compiledIter) {
          try {
            const res = compiledIter(zx, zy, cr, ci, iter, history)
            if (res[2]) {
              // 収束した軌道を Buddhabrot に集計し、終点の重複は加えない。
              escaped = true
              break
            }
            x2 = Number(res[0])
            y2 = Number(res[1])
          } catch (_e) {
            escaped = true
            break
          }
        } else {
          // z = z^2 + c  (実部/虚部)
          x2 = zx * zx - zy * zy + cr
          y2 = 2 * zx * zy + ci
        }
        // Negating <= rejects NaN as well as out-of-radius values, without
        // separate finite/absolute-value checks on every ordinary iteration.
        if (
          !(x2 * x2 + y2 * y2 <= escapeRadiusSq) ||
          (checkComponentLimit && (Math.abs(x2) >= 1e20 || Math.abs(y2) >= 1e20))
        ) {
          // 次の z が発散する場合は脱出とみなし、脱出点自体は含めない
          escaped = true
          break
        }
        zx = x2
        zy = y2
        // 再利用可能なバッファに保存する
        const ti = trajLen * 2
        trajBuf[ti] = zx
        trajBuf[ti + 1] = zy
        trajLen++
      }

      const keep = (mode === 'buddha' && escaped) || (mode === 'antibuddha' && !escaped)
      if (!keep || trajLen === 0) { rememberOrbit(sampleIndex, null); return }
      if (orbitCache && !orbitCache.flags[sampleIndex])
        rememberOrbit(sampleIndex, trajBuf.subarray(0, trajLen * 2))
    }

    // Color components retain the original Float32 palette rounding, followed
    // by double-precision multiplication and Float32 density accumulation.
    let colorR = 0
    let colorG = 0
    let colorB = 0
    let pointBand = 0
    if (useBands && perTrajectory) {
      const fracTraj = trajLen / iterationDenominator
      let bi = 0
      while (bi < bandsLen && fracTraj >= bandCums[bi]) bi++
      const offset = Math.min(bi, bandsLen - 1) * 3
      colorR = (bandColors[offset] || 0) * 1.2
      colorG = (bandColors[offset + 1] || 0) * 1.2
      colorB = (bandColors[offset + 2] || 0) * 1.2
      if (gradient) {
        const band = Math.min(bi, bandsLen - 1)
        colorR = gradientColor(band, fracTraj, 0)
        colorG = gradientColor(band, fracTraj, 1)
        colorB = gradientColor(band, fracTraj, 2)
      }
    }

    const points = cachedPoints || (stepped ? trajBuf.slice(0, trajLen * 2) : trajBuf)
    // Prime the trajectory without drawing: every active orbit starts at step zero.
    if (stepped) yield true

    // Pixel overlap is not orbit convergence: zoom can reveal later motion,
    // and even a stationary orbit must retain its later palette contributions.
    // Replay every accepted point, independently of the display or seed lock.
    // Buddhabrot worker ではスーパーサンプリングを省略し、
    // 1 サンプルマッピングのみを使う
    for (let k = 0; k < trajLen; k++) {
      // 軌道点の描画ごとにジョブ停止を確認する
      if (jobCtx.shouldStop()) return

      const pr = points[k * 2]
      const pi = points[k * 2 + 1]
      let displayRe = pr
      let displayIm = pi
      if (projectPoints) {
        displayRe = xx * pr + xy * pi + tx
        displayIm = yx * pr + yy * pi + ty
      }
      const fx = (displayRe - left) * invWSpan
      const fy = (displayIm - top) * invHSpan
      const px = Math.floor(fx * width_local)
      const py = Math.floor(fy * height_local)

      if (px >= 0 && px < chunkW_local && py >= 0 && py < chunkH_local) {
        const idx = py * chunkW_local + px
        if (useBands) {
          if (!perTrajectory) {
            // k increases monotonically: an earlier band cannot match again.
            const frac = k / iterationDenominator
            while (pointBand < bandsLen && frac >= bandCums[pointBand]) pointBand++
            const offset = Math.min(pointBand, bandsLen - 1) * 3
            colorR = bandColors[offset] * 1.2
            colorG = bandColors[offset + 1] * 1.2
            colorB = bandColors[offset + 2] * 1.2
            if (gradient) {
              const band = Math.min(pointBand, bandsLen - 1)
              colorR = gradientColor(band, frac, 0)
              colorG = gradientColor(band, frac, 1)
              colorB = gradientColor(band, frac, 2)
            }
          }
        } else {
          colorR = k < band1 ? 1.2 : 0
          colorG = k >= band1 && k < band2 ? 1.2 : 0
          colorB = k >= band2 ? 1.2 : 0
        }
        localR[idx] += colorR
        localG[idx] += colorG
        localB[idx] += colorB
        if (!isDirty[idx]) {
          isDirty[idx] = 1
          dirtyList.push(idx)
          pendingNonzeroCount++
        }
      }

      if (stepped) yield k + 1 < trajLen
    }
  }

  const trajectories = []
  let nextSample = 0
  let completedSamples = 0
  let invisibleSteps = 0
  // Yield often enough for Stop/live controls, without paying a timer roundtrip
  // for every 100 cheap samples. This clock controls scheduling only.
  let sliceStarted = Date.now()
  const displayInterval = opts.interactive ? 0 : SAMPLING_CONFIG.FULL_SPEED_DISPLAY_INTERVAL_MS
  let lastDensityFlush = sliceStarted

  while (jobCtx.isActive() && (nextSample < samples || trajectories.length > 0)) {
    if (renderDelay === 0) {
      // Keep immediate rendering on the original full-trajectory mapping path.
      if (trajectories.length > 0) {
        const trajectory = trajectories.shift()
        while (!trajectory.next().done && jobCtx.isActive()) {}
      } else {
        nextSample++
        drawTrajectory().next()
      }
      completedSamples++
      // Preserve the first frame's Float32 chunk boundaries while replaying,
      // regardless of how much faster cached trajectories become.
      if (orbitCache?.complete && orbitCache.flushes.has(completedSamples)) flushSparse(jobCtx)
      if (
        completedSamples % SAMPLING_CONFIG.COOPERATIVE_SAMPLE_INTERVAL === 0 &&
        Date.now() - sliceStarted >= SAMPLING_CONFIG.COOPERATIVE_TIME_SLICE_MS
      ) {
        // Finite and continuous jobs share the same hot loop and display cadence.
        // Always flush the final remainder after the loop, even for short jobs.
        if (!orbitCache?.complete && Date.now() - lastDensityFlush >= displayInterval) {
          flushSparse(jobCtx)
          if (orbitCache) orbitCache.flushes.add(completedSamples)
          lastDensityFlush = Date.now()
        }
        await new Promise((resolve) => setTimeout(resolve, 0))
        if (jobCtx.shouldStop()) break
        sliceStarted = Date.now()
        jobCtx.sendProgress(completedSamples, samples)
      }
      continue
    }

    if (activeSlotCount() === 0) {
      await new Promise((resolve) => { wakeSlots = resolve })
      continue
    }

    // Batch size controls concurrent sampled coordinates, never steps along one orbit.
    // On a decrease, extra trajectories wait; on an increase, new slots start at step zero.
    while (trajectories.length < activeSlotCount() && nextSample < samples && jobCtx.isActive()) {
      nextSample++
      const trajectory = drawTrajectory(true)
      if (trajectory.next().done) completedSamples++
      else trajectories.push(trajectory)
      if (nextSample % SAMPLING_CONFIG.COOPERATIVE_SAMPLE_INTERVAL === 0) {
        await new Promise((resolve) => setTimeout(resolve, 0))
        if (jobCtx.shouldStop()) break
        jobCtx.sendProgress(completedSamples, samples)
      }
    }
    if (jobCtx.shouldStop()) break
    if (renderDelay === 0) continue

    const activeCount = Math.min(trajectories.length, activeSlotCount())
    const finished = []
    for (let i = 0; i < activeCount; i++) {
      const step = trajectories[i].next()
      if (step.done || step.value === false) finished.push(i)
    }
    for (let i = finished.length - 1; i >= 0; i--) trajectories.splice(finished[i], 1)
    completedSamples += finished.length

    if (flushSparse(jobCtx)) {
      if (presentationWait) await presentationWait
      if (jobCtx.shouldStop()) break
      if (!opts.waitForPresentation) await new Promise((resolve) => setTimeout(resolve, renderDelay))
      if (jobCtx.shouldStop()) break
      jobCtx.sendProgress(completedSamples, samples)
    } else if (++invisibleSteps % SAMPLING_CONFIG.COOPERATIVE_SAMPLE_INTERVAL === 0) {
      // Invisible or black-band trajectories still accept Stop and live settings.
      await new Promise((resolve) => setTimeout(resolve, 0))
      if (jobCtx.shouldStop()) break
      jobCtx.sendProgress(completedSamples, samples)
    }
  }

  if (orbitCache && jobCtx.isActive() && completedSamples === samples) orbitCache.complete = true

  // 最終フラッシュ
  if (flushSparse(jobCtx) && presentationWait) await presentationWait
  if (pendingNonzeroCount > 0)
    // 残っているフルバッファも送る（疎なフラッシュで空になっているはず）
    flushFull(jobCtx)
  jobCtx.sendProgress(samples, samples)
}

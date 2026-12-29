/**
 * Based on bertbaron/mandelbrot by Bert Baron
 * Fractal Laboratory プロジェクトの一部。
 * Licensed under GPL-3.0.
 */

import { DEFAULT_RENDER_POINT_BATCH_SIZE, normalizeRenderPointBatchSize } from './buddhabrotRenderConfig.mjs'
import { compileIterationFunction, isConvergenceIteration } from './customFunctionParser.mjs'
import { createDeepTrajectory } from './buddhabrotDeepZoom.mjs'
import { getBuddhabrotProjection } from './buddhabrotProjection.mjs'
import { insideMainBulbs } from './sharedCalculations.mjs'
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

let universalConnection,universalClient
function releaseUniversalConnection(){
  if(universalConnection){clearTimeout(universalConnection.timer);universalConnection.resolve(null);universalConnection=null}
  universalClient?.dispose();universalClient=null
}
function connectUniversalPort(jobCtx){
  return new Promise(resolve=>{
    const timer=setTimeout(()=>{universalConnection=null;resolve(null)},2000)
    universalConnection={jobId:jobCtx.jobId,timer,resolve}
    postMessage({type:'universalConnect',jobId:jobCtx.jobId})
  })
}
self.onmessage = (e) => {
  const data = e.data
  if(data.cmd==='universalConnect'){
    import('./buddhabrotUniversalGpu.mjs').then(m=>m.serveUniversalPort(data.port,data.jobId)).catch(()=>{data.port.postMessage({fatal:true});data.port.close()})
    return
  }
  if(data.cmd==='universalPort'){
    if(universalConnection?.jobId===data.jobId&&running&&currentJobId===data.jobId){
      const connection=universalConnection;universalConnection=null
      clearTimeout(connection.timer);connection.resolve(data.port??null)
    }else if(data.port){data.port.postMessage({cmd:'close'});data.port.close()}
    return
  }
  if (data.cmd === 'start') {
    releasePresentations()
    releaseSlotWait()
    releaseUniversalConnection()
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
      // 新しい開始指示の後で古い非同期ループが再開しても、新しいジョブの完了通知は送らない。
      if (running && currentJobId === jobId) {
        postMessage({ type: 'done', jobId })
      }
    })
  } else if (data.cmd === 'stop') {
    preparedOrbitCache = null
    releaseUniversalConnection()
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
  // 標準二次式はスカラーで計算し、各点での関数呼び出しと結果配列の読み書きを省く。
  const compiledIter = opts.iterationFunctionCompiled?.isQuadratic ? null : opts.iterationFunctionCompiled
  const detectCycle = !opts.closedCycle && (!compiledIter || compiledIter.autonomous)
  const convergence = compiledIter && isConvergenceIteration(opts.iterationFunction)
  const escapeRadiusSq = convergence ? Infinity : (opts.escapeRadius ?? 4) ** 2
  const fractalType = opts.fractalType || 'mandelbrot'
  const isJulia = fractalType === 'julia' || fractalType === 'julia-custom'
  const projection = getBuddhabrotProjection(opts.iterationFunction, fractalType)
  const deep = opts.fixedView || opts.fixedSampling
    ? createDeepTrajectory({ ...opts, maxIter, mode, center, zoom }, projection) : null
  const projectPoints = !deep && !projection.identity
  const { xx, xy, yx, yy, tx, ty } = projection
  // 成分ごとの上限確認は極端に大きい半径でだけ必要。通常は絶対値の二乗の比較で十分に大きい値も除ける。
  const checkComponentLimit = escapeRadiusSq >= 1e40
  const fixReal = isJulia && opts.juliaComponents !== 'imag'
  const fixImag = isJulia && opts.juliaComponents !== 'real'
  const fixedJuliaRe = typeof opts.juliaRe === 'number' ? opts.juliaRe : 0
  const fixedJuliaIm = typeof opts.juliaIm === 'number' ? opts.juliaIm : 0
  const sampleZr = isJulia || opts.z0Components === 'imag' || opts.z0Components === 'none'
  const sampleZi = isJulia || opts.z0Components === 'real' || opts.z0Components === 'none'
  const initialRe = typeof opts.z0Real === 'number' ? opts.z0Real : 0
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
  // 初期表示の範囲からサンプリングする場合も、軌道は現在の表示座標に投影する。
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

  // 取得範囲を固定するとアニメーションの各フレームで採用点を再利用し、不採用点を省ける。投影と配色は毎回行い、容量制限でキャッシュできない軌道は再計算する。
  const cacheBudget = deep ? 0 : Math.min(32 * 1024 ** 2, Math.max(0, Number(opts.orbitCacheBytes) || 0))
  const cacheKey = cacheBudget && renderDelay === 0 && Number.isSafeInteger(samples) &&
    samples > 0 && samples <= cacheBudget / 2 && opts.sampleSeed !== undefined
    ? JSON.stringify([cacheBudget, samples, maxIter, sampleLeft, sampleTop, sampleWidth, sampleHeight,
      opts.sampleSeed, opts.sampleOffset, opts.sampleStride, samplingRadius, mode, fractalType, opts.iterationFunction, opts.z0Real, opts.z0Imag, opts.z0Components,
      opts.escapeRadius, fixedJuliaRe, fixedJuliaIm, opts.juliaComponents]) : null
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
    ? ((Math.random() * 0xffffffff) | 0) >>> 0 : opts.sampleSeed >>> 0
  const sampleOffset = opts.sampleOffset ?? 0
  const sampleStride = opts.sampleStride ?? 1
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
  // 各色帯は設定色から始まり、次の色に向けて補間する。
  // 最終色は一定に保ち、幅がゼロの色帯は選択時に飛ばす。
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

  // 同じステップの色は全サンプルで共通。よく使う先頭部分だけを倍精度で保持する。
  const colorCount = useBands && samples >= 1024 ? Math.min(4096, Math.floor(maxIter) + 2) : 0
  const colorsByStep = new Float64Array(colorCount * 3)
  for (let k = 0, bi = 0; k < colorCount; k++) {
    const frac = k / iterationDenominator
    while (bi < bandsLen - 1 && frac >= bandCums[bi]) bi++
    for (let channel = 0; channel < 3; channel++) {
      colorsByStep[k * 3 + channel] = gradient
        ? gradientColor(bi, frac, channel) : bandColors[bi * 3 + channel] * 1.2
    }
  }
  const rejectMainBulbs = !compiledIter && !sampleZr && !sampleZi && initialRe === 0 && initialIm === 0 &&
    mode === 'buddha' && escapeRadiusSq >= 4

  // 軌道が閉じる式は、閉じる番号 [始まり, 終わり] まで進める。
  const { closedCycle } = opts
  const closedAnti = !!closedCycle && mode === 'antibuddha'
  // 閉じた軌道の各点が、残りの反復で通るたびに加える色の合計。どの標本でも同じ。
  let closedColors = null
  function sumClosedColors(length) {
    const end = length + maxIter - stepLimit, period = closedCycle[1] - closedCycle[0], sums = new Float64Array(length * 3)
    let bi = 0
    for (let k = 0; k < end; k++) {
      const step = perTrajectory && useBands ? end : k, frac = step / iterationDenominator
      while (bi < bandsLen - 1 && frac >= bandCums[bi]) bi++
      const at = k < length ? k : length - period + ((k - length) % period)
      for (let channel = 0; channel < 3; channel++) {
        sums[at * 3 + channel] += !useBands ? (channel === (k < band1 ? 0 : k < band2 ? 1 : 2) ? 1.2 : 0) :
          gradient ? gradientColor(bi, frac, channel) : bandColors[bi * 3 + channel] * 1.2
      }
    }
    return sums
  }
  const stepLimit = closedCycle ? closedCycle[1] : maxIter

  function traceOrbit(zx, zy, cr, ci) {
    if (
      !(zx * zx + zy * zy <= escapeRadiusSq) ||
      (checkComponentLimit && (Math.abs(zx) >= 1e20 || Math.abs(zy) >= 1e20))
    ) return 0
    if (rejectMainBulbs && insideMainBulbs(cr, ci)) return 0
    let escaped = false
    let trajLen = 0
    const history = compiledIter ? { z: [] } : null
    if (isJulia) {
      trajBuf[0] = zx
      trajBuf[1] = zy
      trajLen = 1
    }
    let checkpointRe = zx
    let checkpointIm = zy
    let checkpointLen = trajLen
    // trajBuf を再利用し、長さを trajLen で管理する
    for (let iter = 0; iter < stepLimit; iter++) {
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
      // <= の否定で半径外と NaN の両方を除き、通常の反復での個別の有限値・絶対値判定を省く。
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
      if (detectCycle && (iter & 15) === 15) {
        if (Object.is(zx, checkpointRe) && Object.is(zy, checkpointIm)) {
          if (mode === 'buddha') return 0
          // Anti は周期に入った後の軌道点もすべて描く。記録済みの周期を倍々に複製する。
          while (trajLen < trajBuf.length / 2) {
            const count = Math.min(trajLen - checkpointLen, trajBuf.length / 2 - trajLen)
            trajBuf.copyWithin(trajLen * 2, checkpointLen * 2, (checkpointLen + count) * 2)
            trajLen += count
          }
          break
        }
        if ((iter & (iter + 1)) === 0) {
          checkpointRe = zx
          checkpointIm = zy
          checkpointLen = trajLen
        }
      }
    }

    const keep = (mode === 'buddha' && escaped) || (mode === 'antibuddha' && !escaped)
    return keep ? trajLen : 0
  }

  // 閉じた軌道の最後の点には丸めが残るので、周期の始まりの点に戻す。
  function snapClosed(length, startRe, startIm) {
    const start = length - 1 - (closedCycle[1] - closedCycle[0])
    trajBuf[2 * length - 2] = start < 0 ? startRe : trajBuf[2 * start]
    trajBuf[2 * length - 1] = start < 0 ? startIm : trajBuf[2 * start + 1]
  }

  // 一点ずつ表示するときは、閉じた軌道の一周期を残りの反復でも繰り返す。
  function repeatClosed(length) {
    const end = length + maxIter - stepLimit, start = length - 1 - (closedCycle[1] - closedCycle[0])
    while (length < end) {
      const count = Math.min(length - start - 1, end - length)
      trajBuf.copyWithin(length * 2, (start + 1) * 2, (start + 1 + count) * 2)
      length += count
    }
    return length
  }

  let gpuDevice, gpu, readOrbit, batchStart = 0, batchEnd = 0, gpuSamples = 0, universalSamples = 0, reportedGpuSamples = 0, reportedUniversalSamples = 0
  let practical=false,practicalStarted=false,practicalCandidate,cpuFallbackMs=0,cpuFallbackCount=0,samplingFinished=false
  function reportGpuSamples(force=false){
    if(!jobCtx.isActive()||gpuSamples===reportedGpuSamples||(!force&&universalSamples===reportedUniversalSamples))return
    postMessage({type:'deepGpu',jobId:jobCtx.jobId,gpuSamples:gpuSamples-reportedGpuSamples,
      ...(opts.experimentalUniversalGpu===true||universalSamples?{universalSamples:universalSamples-reportedUniversalSamples}:{})})
    reportedGpuSamples=gpuSamples;reportedUniversalSamples=universalSamples
  }
  async function connectPracticalClient(module){
    const port=await connectUniversalPort(jobCtx)
    if(!port||!jobCtx.isActive()||samplingFinished){
      if(port){port.postMessage({cmd:'close'});port.close()}
      return null
    }
    universalClient=module.makeUniversalGpuClient(port,opts,{timeoutMs:opts.experimentalUniversalGpu===true?30000:8000})
    return universalClient
  }
  function warmPractical(sampleIndex){
    if(!practical||practicalStarted||cpuFallbackCount<64||cpuFallbackMs<80||renderDelay!==0)return
    const ratio=cpuFallbackCount/(sampleIndex+1),remaining=samples-sampleIndex-1
    if(ratio<0.25||remaining*ratio*cpuFallbackMs/cpuFallbackCount<1500)return
    practicalStarted=true
    const primary=gpu
    // 描画開始後に実際のCPU補正が重いことを確認してから準備。準備中は従来処理を止めない。
    void (async()=>{
      let candidate
      try{
        const module=await import('./buddhabrotUniversalGpu.mjs')
        if(!jobCtx.isActive()||samplingFinished)return
        candidate=module.prepareExperimentalUniversalGpu(gpuDevice,opts,primary,()=>!jobCtx.isActive()||samplingFinished||renderDelay!==0,
          ()=>connectPracticalClient(module),{automatic:true,cpuMsPerSample:cpuFallbackMs/cpuFallbackCount,cpuFallbackRatio:ratio,remainingCpuMs:remaining*ratio*cpuFallbackMs/cpuFallbackCount})
        if(candidate===primary)return
        if(await candidate?.warm()&&jobCtx.isActive()&&!samplingFinished&&gpu===primary&&renderDelay===0)practicalCandidate=candidate
        else candidate?.discard()
      }catch(error){if(candidate&&candidate!==primary)candidate.discard?.();if(jobCtx.isActive())ErrorHelpers.warn('Buddhabrot practical GPU',error)}
    })()
  }
  // 軌道が閉じる式は数反復で済むので、GPU を準備しない。
  if (deep && opts.deepGpu && !opts.closedCycle && renderDelay === 0 && self.navigator?.gpu) {
    try {
      const adapter = await self.navigator.gpu.requestAdapter()
      const device = await adapter?.requestDevice()
      if (device) {
        gpuDevice = device
        practical=opts.experimentalUniversalGpu!==true&&opts.practicalUniversalGpu!==false&&opts.waitForPresentation===true&&
          !opts.orbitCacheBytes&&!adapter.info?.isFallbackAdapter&&!/swiftshader|software/i.test(adapter.info?.architecture??'')
        try {
          gpu = await deep.prepareGpu(device, () => !jobCtx.isActive())
        } catch (error) {
          ErrorHelpers.warn('Buddhabrot GPU', error)
        }
        if (opts.experimentalUniversalGpu === true && jobCtx.isActive()) {
          // 通常の高速経路を置き換えない。内部の検証指定時だけ未確定標本への汎用VMを接続する。
          try {
            const { prepareExperimentalUniversalGpu, makeUniversalGpuClient } = await import('./buddhabrotUniversalGpu.mjs')
            if (jobCtx.isActive()) gpu = prepareExperimentalUniversalGpu(device, opts, gpu, () => !jobCtx.isActive(),
              opts.sharedUniversalGpu ? ()=>connectPracticalClient({makeUniversalGpuClient}):undefined)
          } catch (error) {
            ErrorHelpers.warn('Buddhabrot universal GPU', error)
          }
        }
      }
    } catch (error) {
      ErrorHelpers.warn('Buddhabrot GPU', error)
    }
  }
  let gpuVisible = gpu?.sparse && !orbitCache ? new Uint32Array(gpu.sparse + 1) : null
  // 先読みは通常の乱数列の状態を変更しない。ステップ描画へ切り替わっても標本番号を保つ。
  async function readBatch(start) {
    batchStart = start
    batchEnd = Math.min(samples, start + gpu.capacity)
    try {
      readOrbit = await gpu.compute(batchEnd-start, i => {
        const index = sampleOffset + (start + i) * sampleStride
        const key = mixBuddhabrotSampleWord(Math.floor(index / 0x100000000) ^ seed)
        const x = mixBuddhabrotSampleWord(index ^ key)
        return [x / 0x100000000, mixBuddhabrotSampleWord(key ^ x ^ 0x9e3779b9) / 0x100000000]
      },{start,nextCount:Math.min(gpu.capacity,samples-batchEnd)})
    } catch (error) {
      ErrorHelpers.warn('Buddhabrot GPU readback', error)
      gpu.dispose()
      gpu = readOrbit = null
    }
  }
  function drawTrajectory(stepped = false) {
    const sampleIndex = nextSample - 1
    // 上位語の混合は下位語が一周したときだけ更新する。
    const streamIndex = sampleOffset + sampleIndex * sampleStride
    if (streamIndex >= nextStreamStart) {
      const high = Math.floor(streamIndex / 0x100000000)
      streamKey = mixBuddhabrotSampleWord(high ^ seed)
      nextStreamStart = (high + 1) * 0x100000000
    }
    const x = mixBuddhabrotSampleWord(streamIndex ^ streamKey)
    const randomX = x / 0x100000000
    const randomY = mixBuddhabrotSampleWord(streamKey ^ x ^ 0x9e3779b9) / 0x100000000
    // sqrt(u) を使うと棄却なしで円盤内を面積に対して一様にサンプリングできる。
    const radius = samplingRadius ? samplingRadius * Math.sqrt(randomX) : 0
    const angle = samplingRadius ? 2 * Math.PI * randomY : 0
    const sampleRe = samplingRadius ? samplingCenter.x + radius * Math.cos(angle) : sampleLeft + randomX * sampleWidth
    // 上端から下端への標本順を維持しつつ、虚数軸で標本座標を生成する。
    const sampleIm = samplingRadius ? sampleCenterIm - radius * Math.sin(angle) : sampleTop + randomY * sampleHeight
    const cr = fixReal ? fixedJuliaRe : sampleRe
    const ci = fixImag ? fixedJuliaIm : sampleIm

    if (orbitCache?.flags[sampleIndex] === 1) return
    const cachedPoints = orbitCache?.points.get(sampleIndex)
    let trajLen = cachedPoints ? cachedPoints.length / 2 : 0
    let visible = null
    if (!cachedPoints) {
      if (deep) {
        if (!stepped && readOrbit) visible = gpuVisible
        trajLen = !stepped && readOrbit ? readOrbit(trajBuf, sampleIndex - batchStart, visible) : null
        if (trajLen === null) {
          visible = null
          const started=practical&&!practicalStarted&&!stepped?performance.now():0
          trajLen = deep(trajBuf, randomX, randomY, radius * Math.cos(angle), -radius * Math.sin(angle))
          if(started){cpuFallbackMs+=performance.now()-started;cpuFallbackCount++;warmPractical(sampleIndex)}
        } else {
          if (readOrbit.isUniversal?.(sampleIndex - batchStart)) universalSamples++
          if (++gpuSamples === 1) reportGpuSamples(true)
        }
      } else {
        trajLen = traceOrbit(sampleZr ? sampleRe : initialRe, sampleZi ? sampleIm : initialIm, cr, ci)
        if (closedAnti && trajLen) snapClosed(trajLen, sampleZr ? sampleRe : initialRe, sampleZi ? sampleIm : initialIm)
      }
      if (trajLen === 0) { rememberOrbit(sampleIndex, null); return }
      if (orbitCache && !orbitCache.flags[sampleIndex])
        rememberOrbit(sampleIndex, trajBuf.subarray(0, trajLen * 2))
    }
    // まとめて描くときは、周期の点に残りの反復の色も一度に加える。
    const folded = closedAnti && !stepped
    if (closedAnti && stepped) {
      if (cachedPoints) trajBuf.set(cachedPoints)
      trajLen = repeatClosed(trajLen)
    }
    const stepColors = folded ? (closedColors ??= sumClosedColors(trajLen)) : colorsByStep
    const stepColorCount = folded ? trajLen : colorCount
    const oneColor = perTrajectory && !folded
    const banded = useBands || folded

    // 色成分は元のパレットと同じ Float32 の丸めを保ち、倍精度で乗算して Float32 の密度に加算する。
    let colorR = 0
    let colorG = 0
    let colorB = 0
    let pointBand = 0
    if (perTrajectory && trajLen < colorCount) {
      colorR = colorsByStep[trajLen * 3]
      colorG = colorsByStep[trajLen * 3 + 1]
      colorB = colorsByStep[trajLen * 3 + 2]
    } else if (useBands && perTrajectory) {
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

    const points = (!closedAnti || folded) && cachedPoints || (stepped ? trajBuf.slice(0, trajLen * 2) : trajBuf)

    // 同じ画素を通っても軌道が収束したとは限らない。拡大で後続の動きが見える場合があり、静止していても後の色の寄与は残す。
    // 表示やシード固定の有無にかかわらず、採用した全点を投影する。
    function drawPoint(k) {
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
      const px = deep ? pr : Math.floor(fx * width_local)
      const py = deep ? pi : Math.floor(fy * height_local)

      if (px >= 0 && px < chunkW_local && py >= 0 && py < chunkH_local) {
        const idx = py * chunkW_local + px
        if (banded) {
          if (!oneColor && k < stepColorCount) {
            colorR = stepColors[k * 3]
            colorG = stepColors[k * 3 + 1]
            colorB = stepColors[k * 3 + 2]
          } else if (!oneColor) {
            // k は単調に増えるため、以前の色帯には戻らない。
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
    }

    function* drawTrajectorySteps() {
      // ステップ 0 で待機し、表示のたびに 1 点ずつ進める。
      yield true
      for (let k = 0; k < trajLen; k++) {
        drawPoint(k)
        yield k + 1 < trajLen
      }
    }
    if (stepped) return drawTrajectorySteps()
    if (visible) {
      for (let k = 1; k <= visible[0]; k++) drawPoint(visible[k])
    } else {
      for (let k = 0; k < trajLen; k++) drawPoint(k)
    }
  }

  const trajectories = []
  let nextSample = 0
  let completedSamples = 0
  let invisibleSteps = 0
  // 軽いサンプル100件ごとのタイマー待ちを避けつつ、停止や設定変更を受け取るため定期的に制御を返す。この時計はスケジューリングだけに使う。
  let sliceStarted = Date.now()
  const displayInterval = opts.interactive ? 0 : SAMPLING_CONFIG.FULL_SPEED_DISPLAY_INTERVAL_MS
  let lastDensityFlush = sliceStarted

  try {
    await drawSamples()
  } finally {
    samplingFinished=true
    practicalCandidate?.discard()
    gpu?.dispose()
    gpuDevice?.destroy()
  }
  reportGpuSamples(true)

  async function drawSamples() {
    while (jobCtx.isActive() && (nextSample < samples || trajectories.length > 0)) {
      if (renderDelay === 0) {
        // 即時描画には元の軌道全体の投影処理を使う。
        if (trajectories.length > 0) {
          const trajectory = trajectories.shift()
          while (!trajectory.next().done && jobCtx.isActive()) {}
        } else {
          if(practicalCandidate&&nextSample>=batchEnd){
            gpu=practicalCandidate;practicalCandidate=null
            gpuVisible=gpu?.sparse&&!orbitCache?new Uint32Array(gpu.sparse+1):null
          }
          if (gpu && nextSample >= batchEnd) {
            await readBatch(nextSample)
            if (!jobCtx.isActive()) break
          }
          nextSample++
          drawTrajectory()
        }
        completedSamples++
        // キャッシュで再計算が速くなっても、最初のフレームと同じ Float32 のチャンク境界を保つ。
        if (orbitCache?.complete && orbitCache.flushes.has(completedSamples)) flushSparse(jobCtx)
        if (
          completedSamples % SAMPLING_CONFIG.COOPERATIVE_SAMPLE_INTERVAL === 0 &&
          Date.now() - sliceStarted >= SAMPLING_CONFIG.COOPERATIVE_TIME_SLICE_MS
        ) {
          // 有限描画と連続描画で反復ループと表示間隔を共通にする。
          // 短いジョブでもループ後に残りを必ず反映する。
          if (!orbitCache?.complete && Date.now() - lastDensityFlush >= displayInterval) {
            flushSparse(jobCtx)
            if(universalSamples>reportedUniversalSamples)reportGpuSamples()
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

      // バッチサイズは同時に処理する座標数を指定する。一つの軌道内のステップ数は変えない。
      // 枠を減らすと余分な軌道は待機し、増やした枠ではステップ0から始める。
      while (trajectories.length < activeSlotCount() && nextSample < samples && jobCtx.isActive()) {
        nextSample++
        const trajectory = drawTrajectory(true)
        if (trajectory) {
          trajectory.next()
          trajectories.push(trajectory)
        } else completedSamples++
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
        // 非表示や黒い色帯の軌道でも停止と設定変更を受け付ける。
        await new Promise((resolve) => setTimeout(resolve, 0))
        if (jobCtx.shouldStop()) break
        jobCtx.sendProgress(completedSamples, samples)
      }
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

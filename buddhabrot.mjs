/**
 * Based on bertbaron/mandelbrot by Bert Baron
 * Fractal Laboratory プロジェクトの一部。
 * Licensed under GPL-3.0.
 */

import { BUDDHA_DEFAULT_BRIGHTNESS, BUDDHA_DEFAULT_GAMMA } from './buddhabrotExposure.mjs'
import { getRenderPointBatchLimit, MAX_SAMPLE_ITERATIONS, normalizeRenderPointBatchSize } from './buddhabrotRenderConfig.mjs'
import { closeSamples } from './exactCycle.mjs'
import { buddhabrotWorkerScript, createWorkerFrom } from './workerLoader.mjs'

// CPU 描画をやり直すときも待機中の Worker は再利用し、Render のたびにモジュールと依存先を取得するのを防ぐ。ページが所有し、停止・終了後に解放する。
const idleWorkers = []
let nextRunnerId = 0
let universalService
function acquireUniversalService(){
  if(!universalService){
    const requested=createWorkerFrom(buddhabrotWorkerScript,{type:'module'})
    universalService=requested
    requested.then(worker=>{
      worker.onerror=()=>{if(universalService===requested)universalService=undefined;worker.terminate()}
    },()=>{if(universalService===requested)universalService=undefined})
  }
  return universalService
}

async function acquireWorker() {
  return idleWorkers.pop() || createBuddhabrotWorker()
}

async function createBuddhabrotWorker() {
  const worker = await createWorkerFrom(buddhabrotWorkerScript, { type: 'module' })
  worker.onerror = () => {
    const index = idleWorkers.indexOf(worker)
    if (index >= 0) idleWorkers.splice(index, 1)
    worker.terminate()
  }
  return worker
}

export async function prepareBuddhabrotWorkers(workerCount) {
  const missing = Math.max(0, workerCount - idleWorkers.length)
  await Promise.allSettled(
    Array.from({ length: missing }, async () => {
      idleWorkers.push(await createBuddhabrotWorker())
    }),
  )
}

function releaseWorker(worker) {
  worker.onmessage = null
  try {
    // 同じ Worker への次の開始指示は、この停止指示の後に届く。
    // キューに残った古い応答をジョブ ID で除外する。
    worker.postMessage({ cmd: 'stop' })
    idleWorkers.push(worker)
  } catch (_e) {
    // 利用できなくなった Worker はプールに戻さない。
    try {
      worker.terminate()
    } catch (_ignored) {}
  }
}

// ============================================================================
// 定数
// ============================================================================

const DEFAULT_CONFIG = {
  WORKER_COUNT: navigator.hardwareConcurrency || 4,
  WIDTH: 800,
  HEIGHT: 600,
  MAX_ITER: 1000,
  SAMPLES: 100000,
  CENTER_X: -0.5,
  CENTER_Y: 0,
  ZOOM: 1,
  BRIGHTNESS: BUDDHA_DEFAULT_BRIGHTNESS,
  GAMMA: BUDDHA_DEFAULT_GAMMA,
  MODE: 'buddha',
  BAND_MODE: 'perPoint',
}

const DEFAULT_PALETTE = [
  { color: [255, 255, 255], weight: 0.9 },
  { color: [0, 0, 255], weight: 0.085 },
  { color: [128, 0, 128], weight: 0.015 },
]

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
   * 詳細付きの警告を出力する
   */
  warn(context, error) {
    console.warn(`[${context}]`, this.format(error))
  },
}

// ============================================================================
// 密度バッファ用ユーティリティ
// ============================================================================

const DensityHelpers = {
  /**
   * 指定サイズの密度バッファを作成する
   */
  createBuffers(width, height) {
    const total = Math.max(0, width * height)
    return {
      densityMap: new Float32Array(total),
      densityR: new Float32Array(total),
      densityG: new Float32Array(total),
      densityB: new Float32Array(total),
    }
  },

  /**
   * すべての密度バッファを 0 に戻す
   */
  resetBuffers(buffers) {
    if (buffers.densityMap) buffers.densityMap.fill(0)
    if (buffers.densityR) buffers.densityR.fill(0)
    if (buffers.densityG) buffers.densityG.fill(0)
    if (buffers.densityB) buffers.densityB.fill(0)
  },
}

/**
 * Web Worker でサンプル生成を並列化する Buddhabrot レンダラー
 *
 * Mandelbrot 集合から脱出した点の軌道をたどり、
 * 密度マップを生成するワーカープールを管理します。
 */
export class BuddhabrotRunner {
  /**
   * @param {Object} options - 設定
   * @param {number} [options.workerCount] - 使用するワーカー数
   * @param {number} [options.width] - キャンバスの幅
   * @param {number} [options.height] - キャンバスの高さ
   * @param {number} [options.maxIter] - 最大反復回数
   * @param {number} [options.samples] - 生成するサンプル数
   * @param {Function} [options.onProgress] - 進捗通知コールバック
   * @param {Function} [options.onChunk] - チャンク完了時のコールバック
   * @param {Function} [options.onComplete] - 完了時のコールバック
   */
  constructor(options = {}) {
    this.workers = []
    this.workerCount = options.workerCount || DEFAULT_CONFIG.WORKER_COUNT
    this.width = options.width || DEFAULT_CONFIG.WIDTH
    this.height = options.height || DEFAULT_CONFIG.HEIGHT
    this.maxIter = Math.min(MAX_SAMPLE_ITERATIONS, options.maxIter ?? DEFAULT_CONFIG.MAX_ITER)
    this.samples = options.samples ?? DEFAULT_CONFIG.SAMPLES
    this.onProgress = options.onProgress || (() => {})
    this.onChunk = options.onChunk || (() => {})
    this.onComplete = options.onComplete || (() => {})

    // 密度バッファを初期化
    const buffers = DensityHelpers.createBuffers(this.width, this.height)
    this.densityMap = buffers.densityMap
    this.densityR = buffers.densityR
    this.densityG = buffers.densityG
    this.densityB = buffers.densityB

    this.running = false
    // 各軌道を 1 ステップずつ進める間隔（ミリ秒）。
    this.renderDelay = options.renderDelay ?? 0
    this.renderPointBatchSize = normalizeRenderPointBatchSize(
      options.renderPointBatchSize,
      this.maxRenderPointBatchSize,
    )
    // 描画セッション管理用の ID。古い worker メッセージを除外する
    this._runnerId = ++nextRunnerId
    this._currentJobId = null
    this._startToken = 0
    this._initWorkers()
  }

  /**
   * ワーカープールを初期化する
   * @private
   */
  _initWorkers() {
    this.terminate()
    this._terminated = false
    // プール済みの Worker を再利用し、worker スクリプトの取得回数を抑える
    const creates = []
    for (let i = 0; i < this.workerCount; i++) {
      const p = acquireWorker()
        .then((w) => {
          // 非同期で生成した Worker の読み込み中に terminate() が呼ばれることがある。その Worker はプールに戻してリークや破棄済みの描画処理への接続を防ぐ。
          if (this._terminated) {
            releaseWorker(w)
            return null
          }
          w.onmessage = (e) => this._onWorkerMessage(e)
          this.workers.push(w)
          return w
        })
        .catch((e) => {
          ErrorHelpers.warn(`BuddhaRunner: Worker ${i} Creation`, e)
          return null
        })
      creates.push(p)
    }
    // すべてのワーカー生成が終わったら解決される Promise を保持する
    this._workersReady = Promise.all(creates).then(() => this.workers)
  }

  /**
   * すべてのワーカーを終了する
   */
  terminate() {
    this._startToken++
    this._clearPresentationQueue()
    for (const w of this.workers) {
      releaseWorker(w)
    }
    this.workers = []
    this._terminated = true
    this.running = false
    this._currentJobId = null
  }

  /**
   * すべての密度バッファを 0 に戻す
   */
  resetDensity() {
    DensityHelpers.resetBuffers({
      densityMap: this.densityMap,
      densityR: this.densityR,
      densityG: this.densityG,
      densityB: this.densityB,
    })
  }

  /**
   * 各軌道の描画速度を制御する待ち時間を設定する
   * @param {number} delay - 軌道ステップごとの待ち時間（ミリ秒）
   */
  setRenderSpeed(delay) {
    this.renderDelay = Math.max(0, delay)
    if (this.renderDelay === 0) {
      this._schedulePresentation()
    }
    // 速度設定をすべてのワーカーへ通知する
    for (const w of this.workers) {
      try {
        w.postMessage({ cmd: 'setSpeed', renderDelay: this.renderDelay })
      } catch (e) {
        ErrorHelpers.warn('Worker SetSpeed', e)
      }
    }
  }

  /** 全ワーカー合計のサンプル数から同時描画数の上限を求める。 */
  get maxRenderPointBatchSize() {
    return getRenderPointBatchLimit(this.samples)
  }

  /** CPU で同時に描画を進める座標（軌道）の数を更新する。 */
  setRenderPointBatchSize(size) {
    this.renderPointBatchSize = normalizeRenderPointBatchSize(size, this.maxRenderPointBatchSize)
    this._assignTrajectorySlots()
  }

  // 並列数の上限を分配し、終了した Worker は直ちに枠を解放する。
  _assignTrajectorySlots(notify = true) {
    const slots = this.workers.map(() => 0)
    let remaining = this.renderPointBatchSize
    while (remaining > 0) {
      let assigned = false
      for (let i = 0; i < slots.length && remaining > 0; i++) {
        if (this._finishedWorkers?.has(this.workers[i])) continue
        const capacity = this._assignedSamples?.[i] ?? this.samples
        if (slots[i] >= capacity) continue
        slots[i]++
        remaining--
        assigned = true
      }
      if (!assigned) break
    }
    this._trajectorySlots = slots
    if (notify) {
      this.workers.forEach((worker, i) => {
        worker.postMessage({
          cmd: 'setPointBatchSize',
          renderPointBatchSize: this.renderPointBatchSize,
          trajectorySlots: slots[i],
        })
      })
    }
  }

  /**
   * 指定パラメータで描画を開始する
   * @param {Object} params - 描画パラメータ
   */

  async start(params = {}) {
    if (this.running) return
    this._clearPresentationQueue()
    // 新しい要求の開始後に以前の非同期 start() がジョブを送るのを防ぐ。
    if (this._currentJobId !== null) this._startToken++
    const startToken = ++this._startToken
    this._terminated = false
    this.resetDensity()
    this.maxIter = Math.min(MAX_SAMPLE_ITERATIONS, params.maxIter ?? this.maxIter)
    this.continuous = !!params.continuous
    this.samples = this.continuous ? Infinity : (params.samples ?? this.samples)
    this.width = params.width || this.width
    this.height = params.height || this.height
    // どの標本の軌道も同じ番号で閉じる式は、丸めだけで脱出しないように、閉じた後は同じ点を繰り返す。
    params = closeSamples({ ...params, maxIter: this.maxIter, width: this.width, height: this.height })
    // Worker は元の式で軌道が閉じるまで進め、記録した点を繰り返す。
    const { closed } = params
    // 指定があれば待ち時間を更新する
    if (params.renderDelay !== undefined) {
      this.renderDelay = params.renderDelay
    }
    this.renderPointBatchSize = normalizeRenderPointBatchSize(
      params.renderPointBatchSize ?? this.renderPointBatchSize,
      this.maxRenderPointBatchSize,
    )
    // この描画用の新しい job ID を発行し、古いメッセージを除外する
    this._jobSequence = (this._jobSequence || 0) + 1
    this._currentJobId = `${this._runnerId}:${this._jobSequence}`
    this._pendingWorkers = 0
    this._showEmptyPreview = !!params.showEmptyPreview && !params.samplingCenter

    // 内部バッファを現在の描画サイズに合わせて作り直す
    // これにより前回と異なるサイズのデータが混ざって
    // ずれや欠けが出るのを防ぐ
    try {
      const buffers = DensityHelpers.createBuffers(this.width, this.height)
      this.densityMap = buffers.densityMap
      this.densityR = buffers.densityR
      this.densityG = buffers.densityG
      this.densityB = buffers.densityB
    } catch (e) {
      ErrorHelpers.warn('Buffer Allocation', e)
      // 再確保に失敗した場合は既存バッファをリセットして続行する
      this.resetDensity()
    }
    this.center = params.center || {
      x: DEFAULT_CONFIG.CENTER_X,
      y: DEFAULT_CONFIG.CENTER_Y,
    }
    this.zoom = params.zoom || DEFAULT_CONFIG.ZOOM
    this.palette = params.palette || DEFAULT_PALETTE

    // サンプル数をワーカーへ分配する
    // samples が workerCount より少ない場合でも、先頭から順に 1 件ずつ割り当てる
    const base = Math.floor(this.samples / this.workerCount)
    let rem = this.continuous ? 0 : this.samples % this.workerCount
    this._pendingWorkers = 0
    this._sent = 0
    // 進捗差分計算用に、各ワーカーの処理済みサンプル数を保持する
    this._workerSamplesDone = new Array(this.workers.length).fill(0)
    // メッセージ送信前にワーカー生成完了を待つ
    if (this._workersReady) await this._workersReady
    // stop()/terminate()/別の start() が Worker 初期化待ちの間に呼ばれたら、
    // 古い開始処理からジョブを送らない。
    if (startToken !== this._startToken || this._terminated || this._currentJobId == null) return
    this._pendingWorkers = this.workers.length
    if (this._pendingWorkers === 0) {
      this.running = false
      this.onComplete({
        densityMap: this.densityMap,
        width: this.width,
        height: this.height,
        error: new Error('No Buddhabrot workers are available'),
      })
      return
    }
    this._finishedWorkers = new Set()
    this.deepGpuSamples = 0
    this.universalGpuSamples = 0
    this._assignedSamples = this.workers.map((_, i) => base + (i < rem ? 1 : 0))
    this._assignTrajectorySlots(false)
    for (let i = 0; i < this.workers.length; i++) {
      const assign = base + (rem > 0 ? 1 : 0)
      if (rem > 0) rem--
      const msg = {
        cmd: 'start',
        id: i,
        jobId: this._currentJobId, // 古いメッセージを除外するための ID
        samples: assign,
        continuous: this.continuous,
        interactive: !!params.interactive,
        orbitCacheBytes: params.orbitCacheBytes || 0,
        maxIter: this.maxIter,
        width: this.width,
        height: this.height,
        center: this.center,
        zoom: this.zoom,
        samplingCenter: params.samplingCenter,
        samplingZoom: params.samplingZoom,
        deepGpu: !!params.gpu,
        // 小さい有限仕事は共有デバイスの冷起動を抑える。強制検証の長い仕事では並列Workerの温スループットを保つ。
        ...(params.experimentalUniversalGpu === true ? { experimentalUniversalGpu: true,
          sharedUniversalGpu:params.sharedUniversalGpu===true||(params.sharedUniversalGpu!==false&&!this.continuous&&assign*this.maxIter<=100000) } : {}),
        ...(params.practicalUniversalGpu===false?{practicalUniversalGpu:false}:{}),
        fixedView: params.fixedView,
        fixedSampling: params.fixedSampling,
        juliaFixed: params.juliaFixed,
        samplingRadius: params.samplingRadius,
        samplingAspect: params.samplingAspect,
        sampleSeed: params.sampleSeed,
        // 全 Worker で一つの標本列を分け合う。WebGPU と同じ標本になり、描画方式や Worker 数を変えても図形が変わらない。
        sampleOffset: i,
        sampleStride: this.workers.length,
        mode: params.mode || DEFAULT_CONFIG.MODE,
        paletteStops: this.palette,
        iterationFunction: closed?.formula ?? (params.iterationFunction || null),
        closedCycle: closed?.cycle,
        brightness: params.brightness ?? DEFAULT_CONFIG.BRIGHTNESS,
        gamma: params.gamma ?? DEFAULT_CONFIG.GAMMA,
        buddhaBandMode: params.buddhaBandMode || DEFAULT_CONFIG.BAND_MODE,
        renderDelay: this.renderDelay, // 速度設定をワーカーへ渡す
        renderPointBatchSize: this.renderPointBatchSize,
        trajectorySlots: this._trajectorySlots[i],
        waitForPresentation: true,
        fractalType: params.fractalType || null,
        juliaComponents: params.juliaComponents,
        juliaRe: params.juliaRe,
        juliaIm: params.juliaIm,
        // 必要なら初期 z0 を上書きする
        z0Components: params.z0Components,
        z0Real: params.z0Real,
        z0Imag: params.z0Imag,
        escapeRadius: params.escapeRadius !== undefined ? params.escapeRadius : 4.0,
      }
      // 描画側コールバックから参照できるよう保持する
      this.brightness = msg.brightness
      this.gamma = msg.gamma
      try {
        this.workers[i].postMessage(msg)
      } catch (e) {
        ErrorHelpers.warn(`Worker ${i} PostMessage`, e)
      }
      this._sent += msg.samples
    }

    // 送信完了後に running を有効化する
    await Promise.resolve()
    this.running = true
  }

  /**
   * すべてのワーカーを停止し、描画を終了する
   */
  stop() {
    this._startToken++
    this._clearPresentationQueue()
    this.running = false
    // 現在の job ID を無効化して、残っているメッセージを無視する
    this._jobSequence = (this._jobSequence || 0) + 1
    this._currentJobId = `${this._runnerId}:${this._jobSequence}`
    // 再開時に古い進捗が混ざらないように進捗情報をリセットする
    if (this._workerSamplesDone) {
      this._workerSamplesDone.fill(0)
    }
    for (const w of this.workers) w.postMessage({ cmd: 'stop' })
  }

  _clearPresentationQueue() {
    if (this._presentationFrame != null) cancelAnimationFrame(this._presentationFrame)
    if (this._presentationTimer != null) clearTimeout(this._presentationTimer)
    this._presentationFrame = null
    this._presentationTimer = null
    this._presentationQueue = []
    this._lastPresentationTimes = new Map()
  }

  // 表示時刻は Worker ごとに管理する。未応答や処理の遅い Worker が他の軌道の更新を妨げないようにする。
  _schedulePresentation() {
    if (this._presentationFrame != null || this._presentationTimer != null || this._presentationQueue.length === 0)
      return
    const present = () => {
      this._presentationFrame = null
      this._presentationTimer = null
      const now = Date.now()
      const ready = []
      this._presentationQueue = this._presentationQueue.filter((entry) => {
        const last = this._lastPresentationTimes.get(entry.worker)
        if (last !== undefined && now - last < this.renderDelay) return true
        ready.push(entry)
        return false
      })
      const presented = []
      for (const { data, worker } of ready) {
        if (!this.running || data.jobId !== this._currentJobId) continue
        this._mergeChunk(data.chunk)
        presented.push({ data, worker })
      }
      if (presented.length > 0) {
        try {
          // 準備済みの Worker の密度はすでに反映されている。キャンバス全体を一度配色し、まとめて解放する。
          // Worker ごとに onChunk を呼ぶと、Points per Batch が大きい場合に同じキャンバスの再配色に時間を費やしてしまう。
          this.onChunk(
            presented[0].data.chunk,
            presented.map(({ data }) => data.chunk),
          )
        } finally {
          // 同期描画の後から待機時間を測る。密度の統合時から測ると、重い再配色で待機時間を使い切ってしまう。
          const completedAt = Date.now()
          for (const { data, worker } of presented) {
            this._lastPresentationTimes.set(worker, completedAt)
            worker.postMessage({ cmd: 'presented', jobId: data.jobId, presentationId: data.chunk.presentationId })
          }
        }
      }
      this._schedulePresentation()
    }
    // requestAnimationFrame の最短間隔は画面の1フレーム分。短い待機にはタイマーを使い、スライダーを下げると毎秒約60ステップを超えて軌道を加速できるようにする。
    if (this.renderDelay > 0 && this.renderDelay < 16) {
      let wait = this.renderDelay
      for (const entry of this._presentationQueue) {
        const last = this._lastPresentationTimes.get(entry.worker)
        if (last === undefined) {
          wait = 0
          break
        }
        wait = Math.min(wait, Math.max(0, last + this.renderDelay - Date.now()))
      }
      this._presentationTimer = setTimeout(present, wait)
      return
    }
    this._presentationFrame = requestAnimationFrame(present)
  }

  _onWorkerMessage(e) {
    const data = e.data
    // デバッグログは削除済み
    // まず job ID を確認し、現在の描画に対応するメッセージだけ処理する
    if (data.jobId !== this._currentJobId) {
      return // 古い、または無効なメッセージは無視する
    }
    // stop() 後に届いた残りのチャンクを処理しないようにする
    if (!this.running) return
    if(data.type==='universalConnect'){
      const owner=e.target,jobId=data.jobId
      acquireUniversalService().then(service=>{
        if(!this.running||this._currentJobId!==jobId||!this.workers.includes(owner))return
        const {port1,port2}=new MessageChannel()
        service.postMessage({cmd:'universalConnect',jobId,port:port1},[port1])
        owner.postMessage({cmd:'universalPort',jobId,port:port2},[port2])
      }).catch(()=>{if(this.running&&this._currentJobId===jobId)try{owner.postMessage({cmd:'universalPort',jobId})}catch{}})
      return
    }
    // worker 側のデバッグログは抑制している
    if (data.type === 'deepGpu') {
      const first = this.deepGpuSamples === 0
      this.deepGpuSamples += data.gpuSamples
      this.universalGpuSamples += data.universalSamples ?? 0
      if (first) this.onProgress({ delta: 0, total: this.samples, deepGpu: true })
      return
    }
    if (data.type === 'progress') {
      // worker 側のデバッグログは抑制している
      // worker 側のデバッグログは抑制している
      // 各ワーカーの進捗から差分を計算し、全体進捗として UI に渡す
      try {
        const widx = this.workers.indexOf(e.target)
        if (widx >= 0) {
          const prev = this._workerSamplesDone[widx] || 0
          const now = Number(data.done) || 0
          const delta = Math.max(0, now - prev)
          this._workerSamplesDone[widx] = now
          if (delta > 0) this.onProgress({ delta: delta, total: Number(data.total) || 0 })
        } else {
          // ワーカーを特定できない場合は元のデータをそのまま渡す
          this.onProgress(data)
        }
      } catch (_e) {
        // 例外時は元の挙動に戻す
        this.onProgress(data)
      }
      if (this._showEmptyPreview && data.done > 0 && this.running && data.jobId === this._currentJobId) {
        // 軌道点がない間も、操作前のプレビューを現在の密度で一度だけ置き換える。
        this._showEmptyPreview = false
        const empty = new Float32Array(0)
        this.onChunk({ x: 0, y: 0, w: 0, h: 0, r: empty, g: empty, b: empty })
      }
    } else if (data.type === 'chunk') {
      this._showEmptyPreview = false
      if (data.chunk.presentationId !== undefined) {
        this._presentationQueue.push({ data, worker: e.target })
        this._schedulePresentation()
        return
      }
      // data.chunk は { x, y, w, h, r, g, b } 形式
      this._mergeChunk(data.chunk)
      this.onChunk(data.chunk)
    } else if (data.type === 'compile') {
    } else if (data.type === 'done') {
      if (this._finishedWorkers.has(e.target)) return
      this._finishedWorkers.add(e.target)
      this._assignTrajectorySlots()
      this._pendingWorkers--
      if (this._pendingWorkers <= 0) {
        this.running = false
        this.onComplete({
          densityMap: this.densityMap,
          width: this.width,
          height: this.height,
        })
      }
    }
  }

  /**
   * worker から届いた密度チャンクをメインバッファへ加算する
   * @param {Object} chunk - 位置情報と RGB 値を持つチャンク
   * @private
   */
  _mergeChunk(chunk) {
    const { x, y, w, h } = chunk
    // 疎なチャンク（indices + r/g/b）と通常の全面チャンクの両方に対応する
    if (chunk.indices && chunk.indices.length > 0) {
      const inds = chunk.indices
      const r = chunk.r
      const g = chunk.g
      const b = chunk.b
      for (let i = 0; i < inds.length; i++) {
        const srcIdx = inds[i]
        // srcIdx はチャンク内の一次元インデックスなので、描画先へ変換する
        const dstIdx = y * this.width + x + srcIdx
        if (r) this.densityR[dstIdx] += r[i]
        if (g) this.densityG[dstIdx] += g[i]
        if (b) this.densityB[dstIdx] += b[i]
      }
      return
    }

    const r = chunk.r
    const g = chunk.g
    const b = chunk.b
    const dstR = this.densityR
    const dstG = this.densityG
    const dstB = this.densityB
    const dstW = this.width
    for (let row = 0; row < h; row++) {
      const dstRowBase = (y + row) * dstW + x
      const srcRowBase = row * w
      for (let col = 0; col < w; col++) {
        const dstIdx = dstRowBase + col
        const srcIdx = srcRowBase + col
        if (r) dstR[dstIdx] += r[srcIdx]
        if (g) dstG[dstIdx] += g[srcIdx]
        if (b) dstB[dstIdx] += b[srcIdx]
      }
    }
  }
}

/**
 * Buddhabrot ランナーを生成するファクトリ関数
 * @param {Object} options - 設定
 * @param {boolean} [options.useGpu] - GPU を使うかどうか
 * @returns {Promise<BuddhabrotRunner|BuddhabrotWebGPU>}
 */
export async function createBuddhaRunner(options = {}) {
  if (options.useGpu) {
    try {
      // GPU 実装を必要時のみ読み込む
      const mod = await import('./buddhabrotWebGPU.mjs')
      if (mod?.BuddhabrotWebGPU) {
        return new mod.BuddhabrotWebGPU(options)
      }
    } catch (e) {
      ErrorHelpers.warn('Buddhabrot WebGPU Load', e)
      // 読み込み失敗時は CPU 実装へフォールバックする
    }
  }
  return new BuddhabrotRunner(options)
}

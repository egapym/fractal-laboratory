import { IMAGE_BUDGET } from './animation.mjs'
import { animationFrameWorkerScript, createWorkerFrom } from './workerLoader.mjs'

// 並行して計算する 2 枚のほかに一つ先まで渡し、結果の受け渡しを待つ間も Worker を止めない。
const FRAMES_PER_WORKER = 3
// 参照軌道の計算、配色、圧縮を分担する。GPU は共有なので、これより増やしても速くならない。
const MAX_WORKERS = 6
// 手の空いた Worker が、ほかの Worker の群を引き継ぐ枚数。これより少なければ、参照の表を作り直すより待つ方が速い。
const SPLIT_FRAMES = 4
// 準備を終えた Worker を、次の準備のために残す時間。
const KEEP_MS = 60_000

/** 画面が大きいほど、一つの Worker が持つ計算結果・配色・符号化のバッファが増えるので台数を減らす。 */
export function animationWorkerCount({ width, height }, cores = globalThis.navigator?.hardwareConcurrency || 4) {
  return Math.max(1, Math.min(MAX_WORKERS, Math.ceil(cores * 0.6), Math.floor(IMAGE_BUDGET / (width * height * 16))))
}

// 起動とカーネルの作成、JavaScript の最適化をやり直さずに済むよう、前の準備で使った Worker を残しておく。
let kept = null
export function borrowAnimationWorkers(size, trapSpec, createWorker) {
  const pool = kept
  clearTimeout(pool?.timeout)
  kept = null
  if (pool?.intact && pool.size === size) return pool.reuse(trapSpec)
  pool?.dispose()
  return new AnimationFramePool(size, trapSpec, createWorker)
}

export function returnAnimationWorkers(pool) {
  if (!pool.intact) return pool.dispose()
  kept?.dispose()
  kept = pool
  pool.timeout = setTimeout(() => {
    if (kept === pool) kept = null
    pool.dispose()
  }, KEEP_MS)
}

/** GPU を持つ Worker 群へフレームを配る。どの Worker も使えないときは run が null を返す。 */
export class AnimationFramePool {
  constructor(size, trapSpec = null, createWorker = () => createWorkerFrom(animationFrameWorkerScript)) {
    this.size = size
    this.waiting = []
    this.serial = 0
    this.failed = false
    this.closed = false
    // 準備するフレームが、最後の一枚まで渡されたか。
    this.ending = false
    // 中心が動かない区間の番号と最も深い画角。計算する Worker が決まったら、参照を受け取る Worker を members に入れる。
    this.path = null
    // 中心にある核の短い軌道。どの Worker も同じものを参照に使う。
    this.coil = null
    this.members = Array.from({ length: size }, () => ({ jobs: new Map(), ready: false }))
    this.opening = Promise.all(this.members.map((member) => this.open(member, trapSpec, createWorker)))
  }

  async open(member, trapSpec, createWorker) {
    try {
      const worker = await createWorker()
      if (this.closed) return worker.terminate()
      member.worker = worker
      worker.onmessage = ({ data }) => this.receive(member, data)
      worker.onerror = (event) => {
        event.preventDefault?.()
        this.remove(member, new Error(event.message || 'Animation worker failed'))
      }
      if (trapSpec) worker.postMessage({ type: 'trap', trapSpec })
      if (this.coil) worker.postMessage({ type: 'coil', coil: this.coil })
    } catch (error) {
      this.remove(member, error)
    }
  }

  receive(member, { type, id, result, name, message }) {
    if (type === 'ready') member.ready = true
    else if (type === 'unavailable') return this.remove(member, new Error(message))
    else if (type === 'path') return this.assignPath(member, id)
    else {
      const job = member.jobs.get(id)
      member.jobs.delete(id)
      if (type === 'result') job?.resolve(result)
      else {
        if (name !== 'AbortError') this.failed = true
        job?.reject(name === 'AbortError' ? new DOMException(message, name) : new Error(message))
      }
    }
    this.dispatch()
  }

  // 中心が動かない区間の参照は、最初に必要になった Worker が計算し、ほかの Worker へ直接渡す。
  assignPath(maker, id) {
    const { path } = this
    if (path?.id !== id) return
    if (path.members) {
      // 計算が始まった後に起動した Worker は、共有の参照なしで描く。
      if (!path.members.has(maker)) maker.worker.postMessage({ type: 'path', id })
      return
    }
    const { view, kept } = path
    path.members = new Set(this.members.filter((member) => member.worker))
    path.view = path.kept = null
    const ports = [...path.members].filter((member) => member !== maker).map(({ worker }) => {
      const { port1, port2 } = new MessageChannel()
      worker.postMessage({ type: 'path', id, port: port2 }, [port2])
      return port1
    })
    maker.worker.postMessage({ type: 'path', id, view, kept, ports }, ports)
  }

  /** 中心にある核の短い軌道を、フレームより先に渡す。 */
  share(coil) {
    this.coil = coil
    for (const { worker } of this.members) worker?.postMessage({ type: 'coil', coil })
  }

  // どの Worker も失敗せず、計算中のフレームもない。
  get intact() {
    return !this.closed && !this.failed && !this.waiting.length && this.members.length === this.size &&
      this.members.every(({ ready, jobs }) => ready && !jobs.size)
  }

  reuse(trapSpec) {
    this.ending = false
    this.path = null
    this.coil = null
    for (const member of this.members) {
      member.group = undefined
      member.worker.postMessage({ type: 'trap', trapSpec })
    }
    return this
  }

  remove(member, error) {
    const index = this.members.indexOf(member)
    if (index < 0) return
    this.members.splice(index, 1)
    member.worker?.terminate()
    for (const { reject } of member.jobs.values()) reject(error)
    member.jobs.clear()
    this.dispatch()
  }

  dispatch() {
    // 起動できた Worker がなければ、待っているフレームを呼び出し側の計算へ返す。
    if (!this.members.length) for (const { resolve } of this.waiting.splice(0)) resolve(null)
    while (this.waiting.length) {
      const free = this.members.filter(({ ready, jobs }) => ready && jobs.size < FRAMES_PER_WORKER)
        .sort((a, b) => a.jobs.size - b.jobs.size)
      let sent = false
      for (const member of free) {
        // 参照を共有するフレームは、その参照を作った Worker へ続けて渡す。
        const index = this.nextFor(member)
        if (index < 0) continue
        const [job] = this.waiting.splice(index, 1), id = ++this.serial
        member.jobs.set(id, job)
        member.group = job.task.group?.id
        member.worker.postMessage({ type: 'frame', id, kind: job.kind, task: job.task, color: job.color })
        sent = true
      }
      if (!sent) return
    }
  }

  nextFor(member) {
    if (member.group !== undefined) {
      const index = this.waiting.findIndex(({ task }) => task.group?.id === member.group)
      if (index >= 0) return index
    }
    const index = this.waiting.findIndex(({ task }) =>
      !task.group || !this.members.some((other) => other !== member && other.group === task.group.id))
    if (index >= 0) return index
    // 続きのフレームが来る間は、次の群を待つ。分担すると、参照の表を Worker の数だけ作り直すことになる。
    if (!this.ending) return -1
    // 残りがほかの Worker の群だけなら、最後の一台を待たずに済むように分担する。
    return this.waiting.findIndex(({ task: { group } }) => this.waiting.filter(({ task }) => task.group.id === group.id).length >= SPLIT_FRAMES)
  }

  /** color を渡すと、配色と圧縮まで Worker で済ませて { blob } を返す。 */
  run(kind, task, signal, color = null) {
    if (this.signal !== signal) {
      this.signal = signal
      // 準備を終えた後に届く停止は、次の準備に影響させない。
      signal.addEventListener('abort', () => { if (this.signal === signal) this.cancel(signal.reason) }, { once: true })
    }
    return new Promise((resolve, reject) => {
      // trapSpec は先に渡してあるので、使うかどうかだけを伝える。
      this.waiting.push({ kind, task: { ...task, trapSpec: !!task.trapSpec }, color, resolve, reject })
      this.dispatch()
    })
  }

  // 計算中のフレームは、Worker が GPU の処理を終えてから中断として返す。
  cancel(reason) {
    for (const { reject } of this.waiting.splice(0)) reject(reason)
    for (const { worker } of this.members) worker?.postMessage({ type: 'cancel' })
  }

  dispose() {
    this.closed = true
    for (const { worker } of this.members) worker?.terminate()
    this.members = []
    this.dispatch()
  }
}

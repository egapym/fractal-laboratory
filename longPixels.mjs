import { makeOutlook } from './orbitCapture.mjs'
import { finishPixels, isShallow } from './rebasedCpu.mjs'
import { createWorkerFrom, mandelbrotWorkerScript } from './workerLoader.mjs'

// 一回に送る画素の数。一画素の時間は何桁も違うので、残りが減るほど小さく分け、空いた Worker が次を受け取る。
const LARGEST_BATCH = 128, LONG_BATCH = 32
// この反復数で決まらない画素は途中の状態で返してもらい、長いもの同士をまとめ直す。まとめ直すたびに、待つ長さを伸ばす。
const PATIENCE = 2 ** 20, LONGER = 4
// 一本ずつ進める軌道を、最後まで進める前に試す段（約 1 秒）と、最後まで進める段。
const TRIAL = 2 ** 26, ENDLESS = 2 ** 40
// 続けても決まる見込みがあるかを、段ごとに何本の結果から判断するか。始めの段は画面の一部だけを見て決めないように多く、
// 一本に秒単位でかかる段は少なくする。
const HEAVY_TRIES = 12
const enough = (stage) => (stage >= TRIAL ? HEAVY_TRIES : stage > PATIENCE ? 32 : 1024)
// 深い画角では途中の状態を返せず、決まらない画素に一つ 0.2 秒ほどかかるので、少しずつ配る。
const DEEP_BATCH = 2
// 渡された画素がこれより少なければ、深い画角でも Worker が自分の参照を加える。
const FEW_PIXELS = 256
// 深い画角では Worker がそれぞれ参照を作る。すべての Worker の参照を合わせた点の数と、自分の参照を加える Worker の数を抑える。
// 100 万点の参照は、Worker 一つにつき 200 MB を超えることがある。
const MAX_POINTS = 2 ** 22, FEW_WORKERS = 3

// 画面の全体から均等に取り出した順に並べ替える。始めの少数の結果から、残りの画素の見通しを立てられる。
// 隣り合う画素は長さが近く、並べて進めると無駄が少ないので、size 個ずつのまとまりは崩さない。
function scatter(pixels, size) {
  const n = Math.ceil(pixels.length / size), common = (a, b) => (b ? common(b, a % b) : a), mixed = new Uint32Array(pixels.length)
  let step = Math.max(1, Math.round(n * 0.6180339887)), at = 0
  while (common(step, n) > 1) step++
  for (let i = 0; i < n; i++) {
    const block = pixels.subarray((i * step % n) * size, (i * step % n + 1) * size)
    mixed.set(block, at)
    at += block.length
  }
  return mixed
}
// この数の画素ごとに Worker を一つ使う。
const PIXELS_PER_WORKER = 4

// 描画器を持つ画面の Worker のうち、通常描画に使っていないものを借りる。
export function borrowIdleWorker(owner) {
  for (const candidate of owner?.workers ?? []) {
    const lease = candidate.borrowForPeriodRefinement?.()
    if (lease) return lease
  }
  return null
}

// GPU が決められなかった画素を Worker に配り、結果を描画用の配列に書き込む。中断したら null を返す。
// borrowWorker は通常描画に使っていない Worker を借りる関数で、借りられなければ新しく作る。
// help は、Worker と並行して列の後ろから画素を引き受ける関数。remaining で残りの数を調べ、take で受け取り、
// 終えた数と決められなかった画素を give で返す。points は、画面の参照の点の数。
export async function finishOnWorkers(task, pixels, target, stopped, borrowWorker, help, onProgress, points = 1) {
  const { group, sharedReference, trapSpec, ...plain } = task
  // 計算中の Worker は、この URL が取り消されたことで中断に気付く。
  const jobToken = typeof Worker === 'undefined' ? null : URL.createObjectURL(new Blob(['']))
  const message = { ...plain, jobToken, frameTopLeft: task.frameTopLeft.map((v) => v.toJSON()), frameBottomRight: task.frameBottomRight.map((v) => v.toJSON()) }
  const shallow = isShallow(task), room = shallow ? Infinity : Math.min(pixels.length <= FEW_PIXELS ? FEW_WORKERS : Infinity, Math.max(1, Math.floor(MAX_POINTS / points)))
  const count = Math.min(globalThis.navigator?.hardwareConcurrency || 4, Math.ceil(pixels.length / PIXELS_PER_WORKER), room)
  const created = []
  const slow = [], lone = [], endless = []
  let trials = 0
  // help が決められずに戻した画素。すでに長く進めているので、始めから少数ずつ長めに進める。
  const returned = []
  const outlook = makeOutlook(enough)
  // 最後まで進めている仕事。見込みがないと分かれば、専用の URL を取り消して止める。
  const endlessJobs = new Set()
  const first = shallow ? PATIENCE : ENDLESS / 2, largest = shallow ? LARGEST_BATCH : DEEP_BATCH
  // 浅い画角では、help が続きの画素をまとめて GPU で進める。長さが近い画素の並びを崩さない方が速い。
  if (!shallow) pixels = scatter(pixels, largest)
  // 結果が届くたびに、手の空いた Worker を起こす。
  const idle = new Set()
  const notify = () => {
    for (const wake of idle) wake()
    idle.clear()
  }
  let next = 0, last = pixels.length, done = 0, undecided = 0, ended = false, cancel
  const cancelled = new Promise((resolve) => {
    cancel = resolve
  })
  const watch = setInterval(() => stopped() && cancel(null), 16)
  const take = () => {
    // 長い画素を後に残すと、最後に一つの Worker だけが動く時間ができる。まとまり次第、先に配る。
    // ほかに配る画素がある間は、並べて進める幅を満たせるようにまとめて渡し、なくなれば手の空いた Worker に分ける。
    // 一本ずつしか進められない長さの軌道は全体の時間を決めるので、見つけ次第、一つの Worker で最後まで進める。
    // ただし、続ける価値があるかを早く知るため、始めの何本かは途中で一度戻してもらう。
    if (lone.length || endless.length) {
      const trial = lone.length > 0 && trials < HEAVY_TRIES, patience = trial ? TRIAL : ENDLESS
      if (trial) trials++
      const { pixel, orbits } = (trial || !endless.length ? lone : endless).pop()
      return { batch: Uint32Array.of(pixel), orbits: orbits.map((orbit) => ({ ...orbit, pixel: 0 })), patience }
    }
    if (returned.length && slow.length < LONG_BATCH) {
      return { batch: Uint32Array.from(returned.splice(0, LONG_BATCH)), patience: LONGER * PATIENCE }
    }
    if (slow.length >= LONG_BATCH || next >= last) {
      const jobs = slow.splice(0, Math.min(LONG_BATCH, next < last ? LONG_BATCH : Math.ceil(slow.length / count)))
      const orbits = jobs.flatMap((job, pixel) => job.orbits.map((orbit) => ({ ...orbit, pixel })))
      return { batch: Uint32Array.from(jobs, ({ pixel }) => pixel), orbits, patience: later(orbits) }
    }
    const size = Math.max(1, Math.min(largest, Math.ceil((last - next) / (4 * count))))
    return { batch: pixels.slice(next, next += size), patience: first }
  }
  // これ以上進めても決まる見込みのない画素は、内側の色で描き、未確定として数える。
  const giveUp = (list) => {
    for (const pixel of list) {
      target.values[pixel] = 2
      target.signs[pixel] = 0
      if (target.smooth) target.smooth[pixel] = 0
    }
    undecided += list.length
    done += list.length
  }
  const later = (orbits) => LONGER * 2 ** Math.floor(Math.log2(Math.max(...orbits.map(({ n }) => n))))
  const drop = (job) => {
    job.dropped = true
    URL.revokeObjectURL(job.jobToken)
  }
  const review = () => {
    if (!outlook.worth(first)) {
      giveUp(pixels.subarray(next, last))
      next = last
    }
    if (!outlook.worth(LONGER * PATIENCE)) giveUp(returned.splice(0))
    if (!outlook.worth(TRIAL)) giveUp(lone.splice(0).map(({ pixel }) => pixel))
    if (!outlook.worth(ENDLESS)) {
      giveUp(endless.splice(0).map(({ pixel }) => pixel))
      for (const job of endlessJobs) drop(job)
    }
    const kept = slow.splice(0)
    slow.push(...kept.filter(({ orbits }) => outlook.worth(later(orbits))))
    giveUp(kept.filter(({ orbits }) => !outlook.worth(later(orbits))).map(({ pixel }) => pixel))
  }
  const store = ({ batch, patience }, answer) => {
    for (let i = 0; i < batch.length; i++) {
      target.values[batch[i]] = answer.values[i]
      target.signs[batch[i]] = answer.signs[i]
      if (target.smooth) target.smooth[batch[i]] = answer.smooth[i]
    }
    undecided += answer.undecided
    outlook.note(patience, batch.length, answer.left.length + answer.spent)
    for (const job of answer.left) (!job.orbits.some((orbit) => orbit.lone) ? slow : patience < TRIAL ? lone : endless).push(job)
    done += batch.length - answer.left.length
    review()
    onProgress?.(done)
  }
  const ask = (worker, { batch, patience, orbits, jobToken: own = jobToken }) => new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (data.type !== 'pixels-answer') return
      if (data.error) reject(new Error(data.error))
      else resolve(data)
    }
    worker.onerror = (error) => reject(new Error(error.message))
    worker.onmessageerror = () => reject(new Error('Could not read Worker response'))
    worker.postMessage({ type: 'pixels', task: { ...message, jobToken: own }, pixels: batch, patience: patience < ENDLESS / 2 ? patience : Infinity, orbits, few: pixels.length <= FEW_PIXELS })
  })
  async function run() {
    const lease = borrowWorker?.()
    let worker = lease?.worker
    if (!worker) {
      worker = await createWorkerFrom(mandelbrotWorkerScript)
      created.push(worker)
      if (ended) worker.terminate()
    }
    try {
      while (!ended && done < pixels.length) {
        if (next >= last && !slow.length && !lone.length && !endless.length && !returned.length) {
          // ほかの Worker が計算中の組から、長い画素が戻るかもしれない。
          await new Promise((resolve) => idle.add(resolve))
          continue
        }
        const job = take()
        if (job.patience === ENDLESS) {
          job.jobToken = URL.createObjectURL(new Blob(['']))
          endlessJobs.add(job)
        }
        const answer = await ask(worker, job)
        if (endlessJobs.delete(job)) URL.revokeObjectURL(job.jobToken)
        if (job.dropped) {
          giveUp(job.batch)
          onProgress?.(done)
        } else if (!ended) store(job, answer)
        notify()
      }
    } finally {
      // 中断した後も、計算中の画素の応答が届くまでは通常描画へ返さない。
      lease?.release()
    }
  }
  const queue = {
    remaining: () => last - next,
    take: (size) => pixels.slice(last -= size, last + size),
    give(size, left) {
      if (ended) return
      for (const pixel of left) returned.push(pixel)
      done += size - left.length
      review()
      onProgress?.(done)
      notify()
    },
  }
  // Worker を使えない環境では、呼び出し側のスレッドで少しずつ進める。
  async function runHere() {
    while (!ended && next < pixels.length) {
      const batch = pixels.slice(next, ++next)
      store({ batch, patience: ENDLESS }, finishPixels(task, batch, stopped, { shouldStop: stopped }))
      await new Promise((resolve) => setTimeout(resolve))
    }
  }
  try {
    const jobs = typeof Worker === 'undefined' ? [runHere()] : [help?.(queue, target), ...Array.from({ length: count }, run)]
    const finished = Promise.all(jobs).then(() => (stopped() ? null : { undecided }))
    // 中断した後に届く失敗は、描画の失敗として扱わない。
    finished.catch(() => {})
    return await Promise.race([cancelled, finished])
  } finally {
    ended = true
    if (jobToken) URL.revokeObjectURL(jobToken)
    for (const job of endlessJobs) drop(job)
    notify()
    clearInterval(watch)
    for (const worker of created) worker.terminate()
  }
}

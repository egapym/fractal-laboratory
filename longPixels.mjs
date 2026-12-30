import { makeOutlook, UNFINISHED } from './orbitCapture.mjs'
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
// 長い軌道がこの数まで集まれば並べて進める。配る画素が Worker 一つあたり HOLD より多く残っている間は、長い画素を途中で返して集める。
const GROUP = 8, HOLD = 256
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
// 画面全体では見込みがないと分かった後に、残りの画素をまとめる区画の一辺と、区画ごとに試す画素の数。
const TILE = 32, SAMPLES = 16
// 画素を区画に分け、区画ごとに、全体から均等に取り出した少数と残りに分ける。
function tiles(pixels, width) {
  const found = new Map()
  for (const pixel of pixels) {
    const key = Math.floor(pixel / width / TILE) * width + Math.floor(pixel % width / TILE)
    if (!found.has(key)) found.set(key, [])
    found.get(key).push(pixel)
  }
  return [...found.values()].map((all) => {
    const step = Math.max(1, all.length / SAMPLES), sample = new Set(Array.from({ length: Math.min(SAMPLES, all.length) }, (_, i) => all[Math.floor((i + 0.5) * step)]))
    return { sample: [...sample], rest: all.filter((pixel) => !sample.has(pixel)) }
  })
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
// points は、画面の参照の点の数。pixels が数なら、画素は後から届く。その場合は open に渡す列へ push で足し、
// すべて足し終えたら close を呼ぶ。数は、足せる画素の上限。
export async function finishOnWorkers(task, pixels, target, stopped, borrowWorker, onProgress, points = 1, open = null) {
  const { group, sharedReference, trapSpec, onUpdate, encodeFrame, ...plain } = task
  // 計算中の Worker は、この URL が取り消されたことで中断に気付く。
  const jobToken = typeof Worker === 'undefined' ? null : URL.createObjectURL(new Blob(['']))
  const message = { ...plain, jobToken, frameTopLeft: task.frameTopLeft.map((v) => v.toJSON()), frameBottomRight: task.frameBottomRight.map((v) => v.toJSON()) }
  const shallow = isShallow(task), room = shallow ? Infinity : Math.min(pixels.length <= FEW_PIXELS ? FEW_WORKERS : Infinity, Math.max(1, Math.floor(MAX_POINTS / points)))
  let arriving = typeof pixels === 'number'
  const count = Math.min(globalThis.navigator?.hardwareConcurrency || 4, arriving ? Infinity : Math.ceil(pixels.length / PIXELS_PER_WORKER), room)
  let total = arriving ? 0 : pixels.length
  if (arriving) pixels = new Uint32Array(pixels)
  const created = []
  const slow = [], lone = [], endless = []
  let trials = 0
  const outlook = makeOutlook(enough)
  // 長い軌道を進めている仕事。見込みがないと分かれば、専用の URL を取り消して止める。
  const longJobs = new Set()
  const first = shallow ? PATIENCE : ENDLESS / 2, largest = shallow ? LARGEST_BATCH : DEEP_BATCH
  // 浅い画角では、長さが近い画素を並べて進める方が速いので、並びを崩さない。
  if (!shallow) pixels = scatter(pixels, largest)
  // 結果が届くたびに、手の空いた Worker を起こす。
  const idle = new Set()
  const notify = () => {
    for (const wake of idle) wake()
    idle.clear()
  }
  let next = 0, last = total, done = 0, undecided = 0, ended = false, cancel
  const cancelled = new Promise((resolve) => {
    cancel = resolve
  })
  const watch = setInterval(() => stopped() && cancel(null), 16)
  // 早い段の結果だけでは、もう少し進めれば決まるのかが分からない。少数を TRIAL まで進めて、それも決まらなければ見込みがないとする。
  const doomed = (stage) => !outlook.worth(stage) && (!shallow || outlook.hopeless(TRIAL) || !outlook.worth(stage, TRIAL))
  // 見込みがないと分かった後は、区画ごとに少数を試し、一つでも決まった区画だけを続ける。
  const untested = [], again = [], cost = { time: 0, pixels: 0 }
  // 配っていない画素が終わるまでの見込み（ms）と、並べた軌道の一反復にかかった時間。どちらも式と画角で何桁も違うので、
  // 実際にかかった時間から求める。
  const ahead = () => (next >= last ? 0 : arriving || !cost.pixels ? Infinity : (last - next) * cost.time / (cost.pixels * count))
  let pace = 0
  const fits = (orbits) => pace * orbits.reduce((sum, { n }) => sum + later(orbits) - n, 0) < ahead()
  let selective = false
  const select = (list) => {
    selective = true
    untested.push(...tiles(list, task.w))
  }
  const take = () => {
    if (untested.length) {
      const probes = untested.splice(0, Math.floor(largest / SAMPLES))
      return { batch: Uint32Array.from(probes.flatMap(({ sample }) => sample)), probes, patience: first }
    }
    if (again.length) return { batch: Uint32Array.from(again.splice(0, largest)), patience: first }
    const together = (jobs, patience) => {
      const orbits = jobs.flatMap((job, pixel) => job.orbits.map((orbit) => ({ ...orbit, pixel })))
      return { batch: Uint32Array.from(jobs, ({ pixel }) => pixel), orbits, patience: patience ?? later(orbits), together: true }
    }
    // 始めの段がほとんど決まらなければ、先まで進める少数をすぐに選ぶ。
    if (shallow && !outlook.worth(first) && !outlook.known(TRIAL) && !underway(TRIAL) && lone.length + slow.length >= HEAVY_TRIES) {
      const jobs = lone.splice(0, 2 * GROUP)
      return together([...jobs, ...slow.splice(0, 2 * GROUP - jobs.length)], TRIAL)
    }
    // 一本ずつ進めるより、並べて進める方が何倍も多く進む。長い軌道がまとまっていれば、並べたまま次の段まで進める。
    // その段の見込みがまだ分からない間は、一束だけで試す。
    // ほかの画素より後まで残りそうな束は、Worker の数で割って分ける。一束にすると、その束だけが描画の終わりを遅らせる。
    const queue = [lone, endless].find((list) => list.length >= GROUP && ready(list)), jobs = queue?.slice(0, 2 * GROUP) ?? []
    const share = fits(jobs.flatMap(({ orbits }) => orbits)) ? jobs.length : Math.min(jobs.length, Math.ceil((queue?.length ?? 0) / count))
    if (share > 1) return together(queue.splice(0, share))
    // 長い画素を後に残すと、最後に一つの Worker だけが動く時間ができる。まとまり次第、先に配る。
    // ほかに配る画素がある間は、並べて進める幅を満たせるようにまとめて渡し、なくなれば手の空いた Worker に分ける。
    // 一本ずつしか進められない長さの軌道は全体の時間を決めるので、見つけ次第、一つの Worker で最後まで進める。
    // ただし、続ける価値があるかを早く知るため、始めの何本かは途中で一度戻してもらう。
    if ((lone.length || endless.length) && (share || ahead() <= pace * GROUP * TRIAL || !outlook.known(first))) {
      const trial = lone.length > 0 && trials < HEAVY_TRIES, patience = trial ? TRIAL : ENDLESS
      if (trial) trials++
      const { pixel, orbits } = (trial || !endless.length ? lone : endless).pop()
      return { batch: Uint32Array.of(pixel), orbits: orbits.map((orbit) => ({ ...orbit, pixel: 0 })), patience }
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
  const ready = (list) => {
    const stage = later(list.slice(0, 2 * GROUP).flatMap(({ orbits }) => orbits))
    return outlook.known(stage) || !underway(stage)
  }
  const underway = (stage) => [...longJobs].some(({ patience }) => patience === stage)
  const review = () => {
    if (doomed(first) && next < last) {
      if (shallow) select(pixels.subarray(next, last))
      else giveUp(pixels.subarray(next, last))
      next = last
    }
    if (doomed(TRIAL)) giveUp(lone.splice(0).map(({ pixel }) => pixel))
    if (doomed(ENDLESS)) {
      giveUp(endless.splice(0).map(({ pixel }) => pixel))
    }
    for (const job of longJobs) if (doomed(job.patience)) drop(job)
    const kept = slow.splice(0)
    slow.push(...kept.filter(({ orbits }) => !doomed(later(orbits))))
    giveUp(kept.filter(({ orbits }) => doomed(later(orbits))).map(({ pixel }) => pixel))
  }
  const store = ({ batch, patience, probes }, answer) => {
    if (probes) {
      const open = new Set(answer.left.map(({ pixel }) => pixel))
      for (const { sample, rest } of probes) {
        if (sample.every((pixel) => open.has(pixel))) giveUp(rest)
        else for (const pixel of rest) again.push(pixel)
      }
    }
    for (let i = 0; i < batch.length; i++) {
      target.values[batch[i]] = answer.values[i]
      target.signs[batch[i]] = answer.signs[i]
      if (target.smooth) target.smooth[batch[i]] = answer.smooth[i]
    }
    undecided += answer.undecided
    // まとめ直すために早く返ったものは、見通しに数えない。
    const early = answer.left.filter((job) => job.orbits.every((orbit) => orbit.early || orbit.state !== UNFINISHED)).length
    if (batch.length > early) outlook.note(patience, batch.length - early, answer.left.length - early + answer.spent)
    for (const job of answer.left) (!job.orbits.some((orbit) => orbit.lone) ? slow : patience < TRIAL ? lone : endless).push(job)
    done += batch.length - answer.left.length
    review()
    onProgress?.(done)
  }
  const ask = (worker, { batch, patience, orbits, probes, together = false, jobToken: own = jobToken }) => new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (data.type !== 'pixels-answer') return
      if (data.error) reject(new Error(data.error))
      else resolve(data)
    }
    worker.onerror = (error) => reject(new Error(error.message))
    worker.onmessageerror = () => reject(new Error('Could not read Worker response'))
    worker.postMessage({ type: 'pixels', task: { ...message, jobToken: own }, pixels: batch, patience: patience < ENDLESS / 2 ? patience : Infinity, orbits, options: { few: !arriving && total <= FEW_PIXELS, together, gather: !together && !probes && patience < TRIAL && (last - next > HOLD * count || slow.length >= LONG_BATCH) } })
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
      while (!ended && (arriving || done < total)) {
        if (next >= last && !slow.length && !lone.length && !endless.length && !untested.length && !again.length) {
          // ほかの Worker が計算中の組から長い画素が戻るか、後から画素が届くかもしれない。
          await new Promise((resolve) => idle.add(resolve))
          continue
        }
        const job = take()
        if (job.patience >= TRIAL) {
          job.jobToken = URL.createObjectURL(new Blob(['']))
          longJobs.add(job)
        }
        const began = performance.now(), answer = await ask(worker, job)
        const spent = performance.now() - began
        if (!job.orbits) {
          cost.time += spent
          cost.pixels += job.batch.length
        } else if (job.orbits.length >= GROUP) pace = spent / job.orbits.reduce((sum, { n }) => sum + job.patience - n, 0)
        if (longJobs.delete(job)) URL.revokeObjectURL(job.jobToken)
        // 中断した後に届いた結果は、進み具合にも反映しない。
        if (ended) break
        if (job.dropped) {
          giveUp(job.batch)
          onProgress?.(done)
        } else store(job, answer)
        notify()
      }
    } finally {
      // 中断した後も、計算中の画素の応答が届くまでは通常描画へ返さない。
      lease?.release()
    }
  }
  const queue = {
    // 後から届いた画素を足す。一つも届かなければ、Worker は使わない。
    push(list) {
      if (ended || !list.length) return
      total += list.length
      if (selective) select(list)
      else {
        pixels.set(list, last)
        last += list.length
      }
      launch()
      notify()
    },
    close() {
      arriving = false
      closed()
      notify()
    },
  }
  // 届いた画素の数に見合うだけの Worker を動かす。
  const running = []
  let closed, fail
  const all = new Promise((resolve) => {
    closed = resolve
  }), broken = new Promise((_, reject) => {
    fail = reject
  })
  const launch = () => {
    const wanted = typeof Worker === 'undefined' ? 1 : Math.min(count, Math.ceil(total / PIXELS_PER_WORKER))
    while (running.length < wanted) {
      const job = typeof Worker === 'undefined' ? runHere() : run()
      job.catch(fail)
      running.push(job)
    }
  }
  // Worker を使えない環境では、呼び出し側のスレッドで少しずつ進める。
  async function runHere() {
    while (!ended && (arriving || next < last)) {
      if (next >= last) {
        await new Promise((resolve) => idle.add(resolve))
        continue
      }
      const batch = pixels.slice(next, ++next)
      store({ batch, patience: ENDLESS }, finishPixels(task, batch, stopped, { shouldStop: stopped }))
      await new Promise((resolve) => setTimeout(resolve))
    }
  }
  try {
    if (total) launch()
    if (arriving) open(queue)
    else closed()
    const finished = Promise.race([broken, all.then(() => Promise.all(running))]).then(() => (stopped() ? null : { undecided, total }))
    // 中断した後に届く失敗は、描画の失敗として扱わない。
    finished.catch(() => {})
    return await Promise.race([cancelled, finished])
  } finally {
    ended = true
    if (jobToken) URL.revokeObjectURL(jobToken)
    for (const job of longJobs) drop(job)
    notify()
    clearInterval(watch)
    for (const worker of created) worker.terminate()
  }
}

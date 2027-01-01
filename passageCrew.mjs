// 深い核を求める長い計算（cyclePassage.mjs の runSegment）を、いくつもの Worker に分けて進める。
import { dismiss, RoundingError } from './longComplex.mjs'
import { runSegment } from './cyclePassage.mjs'
import { createWorkerFrom, mandelbrotWorkerScript } from './workerLoader.mjs'

// Worker の数の上限。一つごとに、桁数に比例する作業領域が要る。
const MAX_WORKERS = 8
// 速さの違うコアの間で待ち時間が残らないように、Worker の数より細かく分ける。
const PARTS_PER_WORKER = 3

const crewSize = () => Math.max(1, Math.min(MAX_WORKERS, (globalThis.navigator?.hardwareConcurrency || 4) - 1))

// jobs を Worker に配り、同じ順に結果を返す。Worker は、初めて要るときに作る。
class PassageCrew {
  #workers = null

  async run(jobs) {
    this.#workers ??= Promise.all(Array.from({ length: crewSize() }, () => createWorkerFrom(mandelbrotWorkerScript)))
    const workers = await this.#workers,
      results = []
    let next = 0
    await Promise.all(
      workers.slice(0, jobs.length).map(async (worker) => {
        while (next < jobs.length) {
          const i = next++
          results[i] = await ask(worker, jobs[i])
          // 送り終えた区間の桁を、残りの計算の間に残さない。
          jobs[i] = null
        }
      }),
    )
    return results
  }

  async close() {
    for (const worker of (await this.#workers) ?? []) worker.terminate()
  }
}

function ask(worker, job) {
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) =>
      data.error ? reject(data.rounding ? new RoundingError(data.error) : new Error(data.error)) : resolve(data.result)
    worker.onerror = worker.onmessageerror = (event) =>
      reject(new Error(event.message ?? 'Worker response could not be read'))
    worker.postMessage({ type: 'passage', job })
  })
}

/** PassageCrew から頼まれた区間を計算する。 */
export function answerPassage({ job }) {
  try {
    const result = runSegment(job),
      { sum, norm, weight } = result.sums ?? {}
    postMessage(
      { type: 'passage-answer', result },
      [sum, norm, weight].filter(Boolean).map(({ buffer }) => buffer),
    )
  } catch (error) {
    postMessage({
      type: 'passage-answer',
      error: String(error?.message ?? error),
      rounding: error instanceof RoundingError,
    })
  }
}

/** work(width) が頼む計算を、Worker に分けて進める。Worker を作れない環境では、このスレッドで進める。 */
export async function runTogether(work) {
  const split = typeof Worker === 'function' && crewSize() > 1,
    crew = split && new PassageCrew()
  try {
    const running = work(split ? PARTS_PER_WORKER * crewSize() : 1)
    let step = running.next()
    while (!step.done) {
      const jobs = step.value
      let results
      try {
        results = jobs.length > 1 ? await crew.run(jobs) : jobs.map(runSegment)
      } catch (error) {
        step = running.throw(error)
        continue
      }
      step = running.next(results)
    }
    return step.value
  } finally {
    dismiss()
    if (crew) await crew.close()
  }
}

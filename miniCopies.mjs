// 小さな相似形の探索を Worker に任せる。画面には「小さな相似形」と表示し、計算の側では中心の点を核（nucleus）と呼ぶ。
import { createWorkerFrom, mandelbrotWorkerScript } from './workerLoader.mjs'

// 相似形の中まで見分けるには、一周期を何十回か繰り返す。共有リンクで保てる反復回数を上限に、初期値を下限にする。
const TURNS = 50, MIN_ITERATIONS = 1000, MAX_ITERATIONS = 100_000
// これより低い倍率（log2）で全体が見える相似形はほとんどないので、「おまかせ」では目指さない。
const SHALLOWEST = 10

/** 「おまかせ」で目指す倍率（log2）。最低の倍率 least から最大の倍率 most（どちらも log2）までの間で、桁数の比が偏らないように選ぶ。 */
export function randomDepth(least, most, random = Math.random) {
  const low = Math.min(most, Math.max(SHALLOWEST, least))
  return low > 0 ? low * (most / low) ** random() : most
}

/** 相似形の輪郭まで描ける反復回数。 */
export const iterationsFor = (period) => Math.max(MIN_ITERATIONS, Math.min(MAX_ITERATIONS, TURNS * period))

/** 一度に一つだけ探す。cancel を呼ぶと、探索中の find は null を返す。 */
export class MiniCopyFinder {
  #worker = null
  #cancel = null

  get busy() {
    return this.#cancel !== null
  }

  /**
   * nearby なら、いまの画角 view の中心に最も近いものを探す。そうでなければ、全体からランダムに選ぶ。
   * その大きさは、keepsZoom ならいまの倍率に合わせ、そうでなければ倍率 least から most（log2）までの間で任せる。
   * 結果は { answer: { center, zoom, nucleus } | null } か { unsupported: true } か { error }。
   */
  async find({ keepsZoom, least, most, ...request }) {
    this.cancel()
    const cancelled = new Promise((resolve) => {
      this.#cancel = () => resolve(null)
    })
    const own = this.#cancel
    const choice = request.nearby ? {} : { seed: Math.floor(Math.random() * 2 ** 32), ...(keepsZoom ? {} : { least, most, reach: randomDepth(least, most) }) }
    const result = await Promise.race([this.#ask({ ...request, ...choice }, own), cancelled])
    if (this.#cancel === own) this.#cancel = null
    return result
  }

  cancel() {
    if (!this.#cancel) return
    // 計算は途中で止められないので、Worker ごと終える。
    this.#worker?.terminate()
    this.#worker = null
    this.#cancel()
    this.#cancel = null
  }

  async #ask(request, own) {
    try {
      const worker = this.#worker ?? (await createWorkerFrom(mandelbrotWorkerScript))
      if (this.#cancel !== own) {
        if (worker !== this.#worker) worker.terminate()
        return null
      }
      this.#worker = worker
      return await new Promise((resolve, reject) => {
        worker.onmessage = ({ data }) => resolve(data)
        worker.onerror = worker.onmessageerror = (event) => reject(new Error(event.message ?? 'Worker response could not be read'))
        worker.postMessage({ type: 'nucleus', request })
      })
    } catch (error) {
      this.#worker?.terminate()
      this.#worker = null
      return { error: String(error?.message ?? error) }
    }
  }
}

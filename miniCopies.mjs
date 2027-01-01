// 小さな相似形の探索を Worker に任せる。画面には「小さな相似形」と表示し、計算の側では中心の点を核（nucleus）と呼ぶ。
import { createWorkerFrom, mandelbrotWorkerScript } from './workerLoader.mjs'

// 相似形の中まで見分けるには、一周期を何十回か繰り返す。初期値より少なくはしない。
const TURNS = 50, MIN_ITERATIONS = 1000
// 反復回数の上限に収まらないときに、少なくとも繰り返す回数。
const FEWEST_TURNS = 10
// これより低い倍率（log2）で全体が見える相似形はほとんどないので、「おまかせ」では目指さない。
const SHALLOWEST = 10
// それより浅い範囲だけを指定されたときに、あきらめるまでの回数。相似形が数個あれば、この間にほぼ必ず見つかる。
const SHALLOW_TRIES = 60
// 範囲の浅い端にも届かないと判断するまでに、場所を変えて周期を見積もる回数。一回で数十か所を調べる。
const REACH_TRIES = 5

const randomSeed = () => Math.floor(Math.random() * 2 ** 32)

/** 「おまかせ」で目指す倍率（log2）。最低の倍率 least から最大の倍率 most（どちらも log2）までの間で、桁数の比が偏らないように選ぶ。 */
export function randomDepth(least, most, random = Math.random) {
  const low = Math.min(most, Math.max(SHALLOWEST, least))
  return low > 0 ? low * (most / low) ** random() : most
}

/** 相似形の輪郭まで描ける反復回数。limit は、いまの式と配色で描ける上限。 */
export const iterationsFor = (period, limit) => Math.max(MIN_ITERATIONS, Math.min(limit, TURNS * period))

/** 反復回数の上限 limit で描ける、最も長い周期。 */
export const longestPeriod = (limit) => Math.floor(limit / FEWEST_TURNS)

/**
 * ランダムな相似形を、見つかるまで場所を変えて探す。ask は Worker に一つずつ頼む関数。結果は MiniCopyFinder の find と同じ。
 */
export async function findUntilFound(request, ask) {
  const { least, most } = request
  let reaches = false,
    short = 0
  for (let tries = 1; ; tries++) {
    const result = await ask({ ...request, seed: randomSeed(), reach: randomDepth(least, most) })
    if (!result || result.answer !== null) return result
    if (most < SHALLOWEST && tries >= SHALLOW_TRIES) return { answer: null, shallow: true }
    if (reaches) continue
    // 反復回数の上限では届かない深さを、いつまでも探し続けないようにする。
    const { view, ...rest } = request,
      prediction = await ask({ ...rest, predicts: true, seed: randomSeed() })
    if (!prediction || prediction.error) return prediction
    reaches = prediction.answer !== null
    if (!reaches && ++short >= REACH_TRIES) return { answer: null }
  }
}

/** 一度に一つだけ探す。cancel を呼ぶと、探索中の find は null を返す。 */
export class MiniCopyFinder {
  #worker = null
  #cancel = null

  get busy() {
    return this.#cancel !== null
  }

  /**
   * nearby なら、いまの画角 view の中心に最も近いものを探す。そうでなければ、全体からランダムに選ぶ。
   * その倍率は、least から most（log2）までの間で任せ、見つかるまで場所を変えて探し続ける。
   * 結果は { answer: { center, zoom, nucleus } | null } か { unsupported: true } か { error }。
   * ランダムに選べる相似形がない範囲では、answer が null になり、浅すぎるときは shallow が true になる。
   */
  find(request) {
    return this.#run(request.nearby ? (ask) => ask(request) : (ask) => findUntilFound(request, ask))
  }

  /** ランダムに選ぶ相似形の周期の目安。結果は { answer: { low, high } | null } か { unsupported: true } か { error }。 */
  predict(request) {
    return this.#run((ask) => ask({ ...request, predicts: true }))
  }

  // task は、Worker に一つずつ頼む関数を受け取って、結果を返す。
  async #run(task) {
    this.cancel()
    const cancelled = new Promise((resolve) => {
      this.#cancel = () => resolve(null)
    })
    const own = this.#cancel
    const result = await Promise.race([task((request) => this.#ask(request, own)), cancelled])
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

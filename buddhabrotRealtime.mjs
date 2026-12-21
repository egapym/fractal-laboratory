/**
 * Fractal Laboratory プロジェクトの一部。
 * Licensed under GPL-3.0.
 */

import { fromJSON } from './fxp.mjs'

// 最新の表示要求だけを保持し、指定品質で一度に1件描画する。
// CPU の start() は処理の配布後、GPU の start() は描画の完了後に解決する。
// どちらも onComplete で次の要求へ進む。
export class BuddhabrotRealtimeRenderer {
  constructor({ createRunner, draw, onError }) {
    this.createRunner = createRunner
    this.draw = draw
    this.onError = onError
    this.closed = false
    this.busy = false
    this.pending = null
    this.generation = 0
  }

  request(params) {
    if (this.closed) return
    this.pending = params
    if (this.runner?.continuous && this.busy) {
      // Continuous は自動で完了しない。新しい座標への移動では描画処理を作り直し、以前の GPU の読み戻しとの競合を避ける。
      this.generation++
      this.runner.terminate()
      this.runner = null
      this.busy = false
    }
    if (!this.busy) void this._pump()
  }

  async _pump() {
    if (this.closed || this.busy || !this.pending) return
    this.busy = true
    const generation = ++this.generation
    try {
      if (!this.runner) {
        const runner = await this.createRunner()
        if (this.closed || generation !== this.generation) {
          runner.stop?.()
          runner.terminate?.()
          return
        }
        this.runner = runner
      }
      const params = this.pending
      this.pending = null
      const runner = this.runner
      runner.onChunk = () => {
        if (!this.closed && generation === this.generation) this.draw(runner, params)
      }
      runner.onComplete = (result) => {
        if (this.closed || generation !== this.generation) return
        if (result?.error) {
          this.cancel()
          this.onError(result.error)
          return
        }
        this.draw(runner, params)
        this.busy = false
        // 完了ハンドラーの実行中に start() を再度呼ぶのを避ける。
        queueMicrotask(() => void this._pump())
      }
      await runner.start(params)
    } catch (error) {
      if (this.closed || generation !== this.generation) return
      this.cancel()
      this.onError(error)
    }
  }

  cancel() {
    this.closed = true
    this.generation++
    this.pending = null
    this.runner?.stop?.()
    this.runner?.terminate?.()
    this.runner = null
  }
}

// 完成した密度画像の座標軸を保ち、現在のパンとズームに合わせる。
export function getBuddhabrotFrameTransform(width, height, from, to) {
  if (from.fixedView && to.fixedView) {
    // 絶対座標を丸める前に引き算し、倍率変更で異なる小数部のビット数を揃える。
    const precision = Math.max(from.fixedView.zoom.scale, to.fixedView.zoom.scale)
    const fixed = value => fromJSON(value).withScale(precision)
    const zoom = fixed(to.fixedView.zoom)
    const scale = zoom.divide(fixed(from.fixedView.zoom)).toNumber()
    const offset = i => fixed(from.fixedView.center[i]).subtract(fixed(to.fixedView.center[i])).multiply(zoom).toNumber() * width / 4
    return { scale, x: width / 2 * (1 - scale) + offset(0), y: height / 2 * (1 - scale) + offset(1) }
  }
  const scale = to.zoom / from.zoom
  const pixelsPerUnit = (to.zoom * width) / 4
  return {
    scale,
    x: (width / 2) * (1 - scale) + (from.center.x - to.center.x) * pixelsPerUnit,
    y: (height / 2) * (1 - scale) + (from.center.y - to.center.y) * pixelsPerUnit,
  }
}

/**
 * Fractal Laboratory プロジェクトの一部。
 * Licensed under GPL-3.0.
 */

import { fromJSON } from './fxp.mjs'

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

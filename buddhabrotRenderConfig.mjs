export const DEFAULT_RENDER_POINT_BATCH_SIZE = 64
export const MAX_RENDER_POINT_BATCH_SIZE = 1024
export const BUDDHABROT_GPU_PREVIEW_INTERVAL_MS = 1000
// シェーダーと Worker は反復数を 32 bit の整数で数える。
export const MAX_SAMPLE_ITERATIONS = 2 ** 31 - 1

export function getRenderPointBatchLimit(samples) {
  const count = Number(samples)
  if (!Number.isFinite(count)) return MAX_RENDER_POINT_BATCH_SIZE
  // 描画処理が全体の軌道数の上限を Worker に分配する。
  return Math.max(1, Math.min(MAX_RENDER_POINT_BATCH_SIZE, Math.floor(Math.max(0, count))))
}

export function normalizeRenderPointBatchSize(value, maximum = MAX_RENDER_POINT_BATCH_SIZE) {
  const size = Number(value)
  const limit = getRenderPointBatchLimit(maximum)
  return Number.isFinite(size)
    ? Math.min(limit, Math.max(1, Math.floor(size)))
    : Math.min(limit, DEFAULT_RENDER_POINT_BATCH_SIZE)
}

// 遅延付き描画は軌道を1ステップずつ表示する。配色に数ミリ秒以上かかっても遅い側の設定で動きを追えるよう、単位のない速度調整値の二乗に比例して待つ。
export function getBuddhabrotRenderDelay(value) {
  const delay = Number(value)
  return Number.isFinite(delay) && delay > 0 ? (delay * delay) / 10 : 0
}

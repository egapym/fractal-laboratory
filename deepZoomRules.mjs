// 深いズームの計算を読み込む前に、使うかどうかを決めるための判定。Worker の起動を軽く保つため、重いモジュールを読み込まない。

// 参照の計算が重い式の最大反復回数。
export const MAX_ITERATIONS = 100000

// CPU の描画で、画素ごとの倍精度の座標では桁が足りない画角。
export function needsDeepZoom(task, digits = 54) {
  return (
    (task.fractalType === 'custom' ||
      task.fractalType === 'julia-custom' ||
      task.fractalType === 'julia' ||
      (task.fractalType === 'mandelbrot' && !!task.trapSpec)) &&
    task.requiredPrecision > digits &&
    (!task.frameTopLeft ||
      Math.abs(task.frameBottomRight[0].subtract(task.frameTopLeft[0]).toNumber()) / task.frameWidth <= 2 ** -20)
  )
}

// 軌道が閉じる番号から先は、写像を計算せずに前の周期の点を返す。点は、軌道ごとに渡される履歴に残す。
export const repeatOrbit = (next, [start, end]) => (zr, zi, cr, ci, n, history) => {
  const points = (history.closed ??= [])
  if (n < end) points[n] = [zr, zi]
  return n >= end - 1 ? points[start + ((n + 1 - start) % (end - start))] : next(zr, zi, cr, ci, n, history)
}

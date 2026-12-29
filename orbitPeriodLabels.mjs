const REFERENCE_FONT_SIZE = 100

// 横に連続する同じ周期の画素を一つの区間とし、上下に接する区間をつなげて 4 近傍の領域を求める。
function collectRegions(periods, width, measure, { minSize, padding }) {
  const regionIds = new Uint32Array(periods.length)
  const regions = [null]
  // 区間ごとの、左端の画素、右端の次の画素、つながる区間のうち最初のもの。
  let starts = new Uint32Array(4096), ends = new Uint32Array(4096), parents = new Uint32Array(4096)
  let count = 0
  const grow = (values) => {
    const next = new Uint32Array(2 * values.length)
    next.set(values)
    return next
  }
  const rootOf = (run) => {
    while (parents[run] !== run) run = parents[run] = parents[parents[run]]
    return run
  }

  for (let row = 0, above = 0; row < periods.length; row += width) {
    const first = count, end = row + width
    for (let i = row; i < end;) {
      const period = periods[i], start = i++
      while (i < end && periods[i] === period) i++
      if (!period) continue
      if (count === starts.length) [starts, ends, parents] = [starts, ends, parents].map(grow)
      starts[count] = start
      ends[count] = i
      parents[count] = count
      // 上の行の区間は左から順に並ぶので、続きから調べる。
      while (above < first && ends[above] + width <= start) above++
      for (let k = above; k < first && starts[k] + width < i; k++) {
        if (periods[starts[k]] !== period) continue
        const a = rootOf(k), b = rootOf(count)
        parents[Math.max(a, b)] = Math.min(a, b)
      }
      count++
    }
    above = first
  }

  const lengths = new Float64Array(count), sumX = new Float64Array(count), sumY = new Float64Array(count)
  for (let run = 0; run < count; run++) {
    const root = rootOf(run), start = starts[run], length = ends[run] - start
    lengths[root] += length
    sumX[root] += length * (start % width) + (length * (length - 1)) / 2
    sumY[root] += length * Math.floor(start / width)
  }

  const ids = new Uint32Array(count)
  for (let run = 0; run < count; run++) {
    const root = parents[run]
    if (root === run) {
      const period = periods[starts[run]], length = lengths[run]
      const ink = measure(period)
      const minWidth = ink.width * minSize + 2 * padding
      const minHeight = ink.height * minSize + 2 * padding
      if (length < Math.ceil(minWidth) * Math.ceil(minHeight)) continue
      ids[run] = regions.length
      regions.push({
        period,
        ink,
        centerX: sumX[run] / length + 0.5,
        centerY: sumY[run] / length + 0.5,
        label: null,
        distance: Infinity,
      })
    }
    if (ids[root]) regionIds.fill(ids[root], starts[run], ends[run])
  }
  return { regions, regionIds }
}

function fitLabel(region, left, top, right, bottom, { minSize, maxSize, padding }) {
  const { ink, centerX, centerY, label: current } = region
  const size = Math.floor(Math.min(
    maxSize,
    (right - left - 2 * padding) / ink.width,
    (bottom - top - 2 * padding) / ink.height,
  ))
  if (size < minSize || (current && size < current.size)) return

  // はじめに文字サイズを優先し、同じサイズなら領域の重心に近い位置を選ぶ。
  const halfWidth = (ink.width * size) / 2 + padding
  const halfHeight = (ink.height * size) / 2 + padding
  const x = Math.max(left + halfWidth, Math.min(right - halfWidth, centerX))
  const y = Math.max(top + halfHeight, Math.min(bottom - halfHeight, centerY))
  const distance = (x - centerX) ** 2 + (y - centerY) ** 2
  if (current?.size === size && distance >= region.distance) return

  region.distance = distance
  region.label = { period: region.period, size, x, y, left, top, right, bottom }
}

export function findOrbitPeriodLabels(periods, width, height, measure, options) {
  const { regions, regionIds } = collectRegions(periods, width, measure, options)
  if (regions.length === 1) return []

  // 列ごとに同じ領域が何画素連続したかを保持し、各行を底辺とする矩形を調べる。
  const heights = new Uint32Array(width)
  const columns = new Uint32Array(width)
  const starts = new Uint32Array(width)
  for (let y = 0; y < height; y++) {
    let depth = 0
    let previous = 0
    const row = y * width
    for (let x = 0; x <= width; x++) {
      const id = x < width ? regionIds[row + x] : 0
      const region = regions[id]
      const h = region ? (regionIds[row + x - width] === id ? heights[x] + 1 : 1) : 0
      if (x < width) heights[x] = h
      const limit = id === previous ? h : 0
      let left = x
      // 高さが減る位置で矩形を確定する。各列の追加・取り出しは行ごとに高々1回。
      while (depth && heights[columns[depth - 1]] > limit) {
        depth--
        left = starts[depth]
        fitLabel(regions[previous], left, y + 1 - heights[columns[depth]], x, y + 1, options)
      }
      if (h && (!depth || heights[columns[depth - 1]] < h)) {
        starts[depth] = id === previous ? left : x
        columns[depth++] = x
      }
      previous = id
    }
  }
  return regions.flatMap((region) => region?.label ? [region.label] : [])
}

export function drawOrbitPeriodLabels(ctx, periods, pixelRatio) {
  const minSize = Math.ceil(7 * pixelRatio)
  const maxSize = Math.floor(36 * pixelRatio)
  const strokeWidth = 1.5 * pixelRatio
  const padding = strokeWidth / 2 + 1
  const measurements = new Map()

  ctx.save()
  ctx.font = `700 ${REFERENCE_FONT_SIZE}px system-ui, sans-serif`
  ctx.textAlign = 'left'
  ctx.textBaseline = 'alphabetic'
  ctx.lineJoin = 'round'
  ctx.strokeStyle = '#18222d'
  ctx.fillStyle = '#fff'

  function measure(period) {
    if (!measurements.has(period)) {
      const text = ctx.measureText(String(period))
      const left = text.actualBoundingBoxLeft ?? 0
      const right = text.actualBoundingBoxRight ?? text.width
      const ascent = text.actualBoundingBoxAscent ?? REFERENCE_FONT_SIZE
      const descent = text.actualBoundingBoxDescent ?? 0
      measurements.set(period, {
        width: (left + right) / REFERENCE_FONT_SIZE,
        height: (ascent + descent) / REFERENCE_FONT_SIZE,
        offsetX: (left - right) / 2,
        offsetY: (ascent - descent) / 2,
      })
    }
    return measurements.get(period)
  }

  const labels = findOrbitPeriodLabels(periods, ctx.canvas.width, ctx.canvas.height, measure, {
    minSize, maxSize, padding,
  })
  for (const { period, size, x, y, left, top, right, bottom } of labels) {
    const text = String(period)
    const { offsetX, offsetY } = measure(period)
    const scale = size / REFERENCE_FONT_SIZE
    const bounds = new Path2D()
    bounds.rect(left, top, right - left, bottom - top)
    ctx.save()
    ctx.clip(bounds)
    ctx.translate(x, y)
    ctx.scale(scale, scale)
    ctx.lineWidth = strokeWidth / scale
    ctx.strokeText(text, offsetX, offsetY)
    ctx.fillText(text, offsetX, offsetY)
    ctx.restore()
  }
  ctx.restore()
}

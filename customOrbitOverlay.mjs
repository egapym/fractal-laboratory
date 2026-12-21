import { CustomDeepZoom } from './customDeepZoom.mjs'

// クライアント座標の 1/1024 px 単位で投影する。画面外の巨大な座標を Canvas に渡さない。
const unit = 1024n
export function orbitProjection(view, canvas, width, height) {
  const precision = view.zoom.scale + 64
  const zoom = view.zoom.withScale(precision).bigInt
  const [cx, cy] = view.center.map((v) => v.withScale(precision).bigInt)
  const denominator = 4n << BigInt(2 * precision)
  const xScale = zoom * unit * BigInt(width)
  const yScale = zoom * unit * BigInt(height * canvas.width)
  const yDivisor = denominator * BigInt(canvas.height)
  const right = BigInt(width) * unit,
    bottom = BigInt(height) * unit
  const margin = 8n * unit
  const pixel = (v) => Number(v) / 1024
  const project = (x, y) => [
    right / 2n + ((x - cx) * xScale) / denominator,
    bottom / 2n + ((y - cy) * yScale) / yDivisor,
  ]
  const screen = (x, y) =>
    x < -margin || x > right + margin || y < -margin || y > bottom + margin ? [-32, -32] : [pixel(x), pixel(y)]
  const marker = (point) => screen(...project(...point.map((v) => v.withScale(precision).bigInt)))
  // 線分の両端を固定小数点のまま矩形へ切り詰める。両端が画面外でも横切る線を残す。
  const segment = (a, b) => {
    const p = [...a],
      q = [...b]
    for (let axis = 0; axis < 2; axis++) {
      const low = -margin,
        high = (axis ? bottom : right) + margin
      if ((p[axis] < low && q[axis] < low) || (p[axis] > high && q[axis] > high)) return null
      for (const end of [p, q]) {
        if (end[axis] >= low && end[axis] <= high) continue
        const edge = end[axis] < low ? low : high
        const other = 1 - axis
        end[other] = p[other] + ((q[other] - p[other]) * (edge - p[axis])) / (q[axis] - p[axis])
        end[axis] = edge
      }
    }
    return [pixel(p[0]), pixel(p[1]), pixel(q[0]), pixel(q[1])]
  }
  return { precision, project, screen, marker, segment }
}

export function fixedOverlayOrbit(renderer, point, projection, z0, bailout) {
  const deep = new CustomDeepZoom(
    {
      ...pointTask(renderer, point),
      z0,
      maxIter: renderer.max_iter,
      directOnly: true,
      escapeRadius: Math.sqrt(bailout),
      precision: projection.precision - 64,
    },
    () => false,
  )
  const shift = BigInt(deep.precision - projection.precision)
  const orbit = []
  const result = deep.direct(0, 0, null, (_n, _r, _i, [x, y]) => {
    orbit.push(projection.project(x >> shift, -y >> shift))
  })
  return { orbit, escaped: result[0] !== 2 && !result[4] }
}

function pointTask(renderer, point) {
  const { fractalType, iterationFunction, z0Components, juliaFixed, juliaComponents } = renderer
  return {
    fractalType,
    iterationFunction,
    z0Components,
    juliaFixed,
    juliaComponents,
    juliaRe: renderer.juliaCRe,
    juliaIm: renderer.juliaCIm,
    w: 1,
    h: 1,
    frameTopLeft: point,
    frameBottomRight: point,
    frameWidth: 1,
    frameHeight: 1,
    xOffset: 0,
    yOffset: 0,
  }
}

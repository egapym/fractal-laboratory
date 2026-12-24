/**
 * Orbit trap計算モジュール
 *
 * トラップ形状 (TRAP_SHAPE) とデータ収集モード (TRAP_MODE) を定義し、
 * 1ピクセル分の値を計算する汎用関数 calculatePixelOrbitTrap を提供する。
 *
 * パレット側が trapSpec (形状・モード・パラメータ) を持つだけで
 * 任意の組み合わせのOrbit trapを計算できる。
 */

// ============================================================
// 定数
// ============================================================

/**
 * トラップ形状定数
 *   CROSS    : クロス形状  min(|zr - tx|, |zi - ty|)
 *   RING     : リング形状  | |z - center| - radius |
 *   POINT    : 点 (原点またはtx,ty) への距離
 *   LINE     : 直線 (tx,ty を通り angle 方向) への距離
 *   PARABOLA : 放物線 (頂点 tx,ty, angle 方向) への近似距離
 *   CIRCLE   : 円 (中心 tx,ty, 半径 size) への距離 (RING の別名)
 *   TRIANGLE : 正三角形 SDF (中心 tx,ty, サイズ size, 回転 angle)
 *   SQUARE   : 正方形 SDF (中心 tx,ty, 半幅 size, 回転 angle)
 *   BITMAP   : ビットマップ画像 (trapSpec に bitmapData を格納)
 */
export const TRAP_SHAPE = {
  CROSS: 'cross',
  RING: 'ring',
  POINT: 'point',
  LINE: 'line',
  PARABOLA: 'parabola',
  CIRCLE: 'circle',
  TRIANGLE: 'triangle',
  SQUARE: 'square',
  BITMAP: 'bitmap',
}

/**
 * データ収集モード定数
 *   DISTANCE_CLOSEST  : 全反復を通じた最近接距離 → float
 *   DISTANCE_FARTHEST  : threshold 未満の中での最遠距離 → float
 *   DISTANCE_AVERAGE   : threshold 未満の距離の平均 → float
 *   CAPTURE_FIRST : threshold に初めて入った反復と強さをエンコード
 *                   → (capturedIter + strength) ただし未捕捉=0
 *   TIA           : 三角不等式平均 (形状不要, スムース補正付き) → float
 *   CAPTURE_STEP  : captureStep 番目の反復での距離を取得 → float
 */
export const TRAP_MODE = {
  DISTANCE_CLOSEST: 'distance_closest',
  DISTANCE_FARTHEST: 'distance_farthest',
  DISTANCE_AVERAGE: 'distance_average',
  CAPTURE_FIRST: 'capture_first',
  TIA: 'tia',
  CAPTURE_STEP: 'capture_step',
}

// ============================================================
// 公開 API
// ============================================================

/**
 * @typedef {Object} TrapSpec
 * トラップ計算の仕様を表すオブジェクト。palette.js 側で定義し
 * index.js 経由でタスクに付加、worker 側で使用する。
 *
 * @property {string}  mode           - TRAP_MODE の値 (必須)
 * @property {string}  [shape]        - TRAP_SHAPE の値 (TIA 以外で必須)
 * @property {number}  [tx=0]              - トラップ中心 x
 * @property {number}  [ty=0]              - トラップ中心 y
 * @property {number}  [size=1]            - 形状サイズ (半径／辺長など)。
 *                                     - **LINE の場合は線分の半長さ**。
 *                                     - **POINT の場合は無視される**。
 *                                     - **BITMAP の場合は画像の長辺サイズ**。
 * @property {number}  [angle=0]           - 形状の回転角 (ラジアン, line/parabola/triangle/square)
 * @property {number}  [threshold=Infinity] - 捕捉閾値
 * @property {number}  [startIter=0]       - 捕捉開始反復 (capture_first)
 * @property {number}  [captureStep=1]     - 何番目の反復を使うか (capture_step)
 * @property {Uint8ClampedArray} [bitmapData]   - ビットマップ画素データ (bitmap)
 * @property {number}  [bitmapWidth=0]     - ビットマップ幅
 * @property {number}  [bitmapHeight=0]    - ビットマップ高さ
 * @property {string}  [bitmapBackgroundColor="#002580"] - bitmap の背景色
 */

const preparedTraps = new WeakMap()

export function prepareTrap(spec) {
  const angle = spec.angle ?? 0
  const size = Math.abs(spec.size ?? 1)
  const width = spec.bitmapWidth ?? 0
  const height = spec.bitmapHeight ?? 0
  const cached = preparedTraps.get(spec)
  if (cached && cached.angle === angle && cached.size === size && cached.width === width && cached.height === height)
    return cached
  let bitmapTrapWidth = size
  let bitmapTrapHeight = size
  if (width > 0 && height > 0 && size > 0) {
    const aspect = width / height
    if (aspect >= 1) bitmapTrapHeight = size / aspect
    else bitmapTrapWidth = size * aspect
  }
  const prepared = {
    angle,
    size,
    width,
    height,
    cosA: Math.cos(angle),
    sinA: Math.sin(angle),
    bitmapTrapWidth,
    bitmapTrapHeight,
  }
  preparedTraps.set(spec, prepared)
  return prepared
}

// GPU から選ばれた一点を読み戻す場合も、従来と同じ倍精度の UV 量子化を使う。
export function encodeTrapUV(u, v) {
  const uInt = Math.min(4095, Math.max(0, Math.round(u * 4095)))
  const vInt = Math.min(4095, Math.max(0, Math.round(v * 4095)))
  return -(uInt * 4096 + vInt + 1)
}

// すべての関連する訪問が画像外または同じテクセルに留まる半径を求める。
// アルファ値が不変なら訪問の優先順も不変。最終 UV の量子化をまたぐ場合も一点で再現できる。
export function bitmapTrapVisit(orbit, spec, bailout, minRadius) {
  if (spec?.shape !== TRAP_SHAPE.BITMAP || !(bailout > 0 && bailout <= 64 ** 2) ||
      !(minRadius >= 0 && minRadius < 1e-8)) return null
  const { mode, bitmapWidth: bw, bitmapHeight: bh, bitmapData } = spec
  const closest = mode === TRAP_MODE.DISTANCE_CLOSEST
  const farthest = mode === TRAP_MODE.DISTANCE_FARTHEST
  const first = mode === TRAP_MODE.CAPTURE_FIRST
  if (!closest && !farthest && !first) return null
  const { cosA, sinA, bitmapTrapWidth: width, bitmapTrapHeight: height } = prepareTrap(spec)
  const tx = spec.tx ?? 0, ty = -(spec.ty ?? 0)
  const threshold = spec.threshold ?? Infinity, start = spec.startIter ?? 0
  const [endX, endY] = orbit.at(-1)
  const scale = Math.max(1, Math.sqrt(bailout), Math.abs(tx), Math.abs(ty), width, height, Math.abs(endX), Math.abs(endY))
  if (!(bitmapData instanceof Uint8Array || bitmapData instanceof Uint8ClampedArray) ||
      !Number.isInteger(bw) || !Number.isInteger(bh) ||
      !(bw > 0 && bh > 0 && width > 0 && height > 0) || bitmapData.length < 4 * bw * bh ||
      !Number.isFinite(scale) || Number.isNaN(threshold) ||
      (first && (!(threshold > 0) || !Number.isInteger(start) || start < 0))) return null
  const uFactor = 2 / width, vFactor = 2 / height
  const round = 64 * Number.EPSILON
  const uRound = round * (1 + scale * uFactor), vRound = round * (1 + scale * vFactor)
  const uAt = (x, y) => ((x - tx) * cosA - (y - ty) * sinA) / width + 0.5
  const vAt = (x, y) => -((-(x - tx) * sinA - (y - ty) * cosA) / height) + 0.5
  const readPoint = (x, y) => encodeTrapUV(uAt(x, y), vAt(x, y))
  let radius = 1e-8, selected = 0, value = 0, visibleDistance = -Infinity, nearest = Infinity
  for (let n = first ? start + 1 : 1; n < orbit.length; n++) {
    const [x, y] = orbit[n]
    const u = uAt(x, y), v = vAt(x, y)
    if (!Number.isFinite(u) || !Number.isFinite(v)) return null
    const inside = u >= 0 && u <= 1 && v >= 0 && v <= 1
    let alpha = 0
    if (inside) {
      const bx = Math.min(Math.floor(u * bw), bw - 1), by = Math.min(Math.floor(v * bh), bh - 1)
      const cellRadius = Math.min((Math.min(u - bx / bw, (bx + 1) / bw - u) - uRound) / uFactor,
        (Math.min(v - by / bh, (by + 1) / bh - v) - vRound) / vFactor)
      alpha = bitmapData[(by * bw + bx) * 4 + 3]
      if (cellRadius < radius) {
        // 色が異なっても、隣接する最大4テクセルが同じアルファなら訪問順は変わらない。
        // 画像外は透明テクセルと同一視しない（UV を持つかどうかが異なる）。
        const insideRadius = Math.min(radius, (Math.min(u, 1 - u) - uRound) / uFactor,
          (Math.min(v, 1 - v) - vRound) / vFactor)
        const du = uRound + uFactor * insideRadius, dv = vRound + vFactor * insideRadius
        const x0 = Math.max(0, Math.floor((u - du) * bw)), x1 = Math.min(bw - 1, Math.floor((u + du) * bw))
        const y0 = Math.max(0, Math.floor((v - dv) * bh)), y1 = Math.min(bh - 1, Math.floor((v + dv) * bh))
        let uniform = insideRadius > 0 && x0 <= bx && bx <= x1 && y0 <= by && by <= y1 &&
          x1 - x0 <= 1 && y1 - y0 <= 1
        for (let y = y0; uniform && y <= y1; y++)
          for (let x = x0; uniform && x <= x1; x++) uniform = bitmapData[(y * bw + x) * 4 + 3] === alpha
        radius = uniform ? insideRadius : cellRadius
      }
    } else {
      radius = Math.min(radius, Math.max((Math.max(-u, u - 1) - uRound) / uFactor,
        (Math.max(-v, v - 1) - vRound) / vFactor))
    }
    if (!(radius > minRadius * 2)) return null
    const d = 1 - alpha / 255
    if (closest && d < nearest) {
      nearest = value = d
      selected = inside ? n : 0
      if (d === 0) break // 同距離は最初の訪問。
    } else if (farthest && d < threshold) {
      value = Math.max(value, d)
      if (alpha >= 10 && d >= visibleDistance) {
        visibleDistance = d
        selected = n // 可視の同距離は最後の訪問。
      }
    } else if (first && d <= threshold) {
      selected = inside ? n : 0
      value = n + Math.min(1 - d / threshold, 0.9999)
      break
    }
  }
  radius *= 0.5
  if (!selected) return { radius, index: 0, value }
  const [x, y] = orbit[selected]
  const u = uAt(x, y), v = vAt(x, y)
  const du = uFactor * radius + uRound, dv = vFactor * radius + vRound
  const low = encodeTrapUV(u - du, v - dv), high = encodeTrapUV(u + du, v + dv)
  return { radius, index: selected, readPoint, value: low === high ? low : undefined }
}

// 画素ごとの参照差がこの範囲に収まる場合、従来の軌道集計と同じ Float32 / UV 値になる。
export function trapSharingRange(orbit, c, spec, bailout, minRadius, samples = 1) {
  if (!spec) return 0
  const mode = spec.mode
  const capture = mode === TRAP_MODE.CAPTURE_STEP
  const step = spec.captureStep ?? 1
  if (capture && (!Number.isInteger(step) || step <= 0 || step >= orbit.length)) return 0
  const tia = mode === TRAP_MODE.TIA
  const average = mode === TRAP_MODE.DISTANCE_AVERAGE
  const farthest = mode === TRAP_MODE.DISTANCE_FARTHEST
  const closest = mode === TRAP_MODE.DISTANCE_CLOSEST
  const first = mode === TRAP_MODE.CAPTURE_FIRST
  const { shape, bitmapData, bitmapWidth: bw, bitmapHeight: bh } = spec
  const bitmap = shape === TRAP_SHAPE.BITMAP
  const point = shape === TRAP_SHAPE.POINT
  const cross = shape === TRAP_SHAPE.CROSS
  const ring = shape === TRAP_SHAPE.RING || shape === TRAP_SHAPE.CIRCLE
  const line = shape === TRAP_SHAPE.LINE
  const square = shape === TRAP_SHAPE.SQUARE
  const parabola = shape === TRAP_SHAPE.PARABOLA
  const triangle = shape === TRAP_SHAPE.TRIANGLE
  const numericShape = point || cross || ring || line || square || parabola || triangle
  if (!(bailout > 0 && bailout <= 64 ** 2) || !(minRadius >= 0 && minRadius < 1e-8) || samples > 32 ||
      (!tia && !((numericShape && (average || farthest || closest || first || capture)) || ((average || capture) && bitmap)))) return 0

  const { cosA, sinA, bitmapTrapWidth: bwWorld, bitmapTrapHeight: bhWorld } = prepareTrap(spec)
  const tx = spec.tx ?? 0, ty = -(spec.ty ?? 0), size = spec.size ?? 1
  const threshold = spec.threshold ?? Infinity, start = spec.startIter ?? 0
  if (first && (!(threshold > 0) || !Number.isInteger(start) || start < 0)) return 0
  const scale = Math.max(1, Math.sqrt(bailout), Math.abs(tx), Math.abs(ty), Math.abs(size), ...c.map(Math.abs), ...orbit.at(-1).map(Math.abs))
  if (!Number.isFinite(scale) || Number.isNaN(threshold) || ((cross || line || square || triangle) && size < 0)) return 0
  const ulps = 64 * Number.EPSILON * scale
  // 回転後の各成分は 2r 以内で変化する。放物線は平方差の上限、
  // 三角形は折り返しと符号の分岐を固定した上で線形変換の上限を使う。
  const distanceFactor = cross ? 2 / (size || 1) : parabola ? 2 + 16 * scale / Math.abs(size || 1) : triangle ? 4 : 2
  let radius = 1e-8, count = 0, summed = 0, extreme = closest ? Infinity : 0, high = 0
  let slope = 0, noise = 0, bitmapCount = 0, uSum = 0, vSum = 0
  const cDist = Math.sqrt(c[0] * c[0] + c[1] * c[1])
  if (!tia && bitmap && (!bitmapData || !Number.isInteger(bw) || !Number.isInteger(bh) ||
      !(bw > 0 && bh > 0 && bwWorld > 0 && bhWorld > 0) || bitmapData.length < 4 * bw * bh)) return 0
  const uFactor = 2 / bwWorld, vFactor = 2 / bhWorld
  const uRound = 64 * Number.EPSILON + ulps * uFactor, vRound = 64 * Number.EPSILON + ulps * vFactor

  for (let n = capture ? step : tia ? 2 : 1; n < orbit.length; n++) {
    const [x, y] = orbit[n]
    if (tia) {
      // TIA の分母は 2 min(|z-c|, |c|)。軌道と c の両方の変化を含め、
      // しきい値をまたがず、分母が半分を下回らないときだけ各項の誤差を上から押さえる。
      const dx = x - c[0], dy = y - c[1]
      const zc = Math.sqrt(dx * dx + dy * dy)
      const low = Math.abs(zc - cDist)
      const den = zc + cDist - low
      radius = Math.min(radius, (Math.abs(den - 1e-10) - ulps) / 8)
      count++
      if (den > 1e-10) {
        radius = Math.min(radius, (den / 2 - ulps) / 8)
        const value = (Math.sqrt(x * x + y * y) - low) / den
        const gain = 2 * (1 + Math.abs(value)) / den
        summed += value
        high = Math.max(high, Math.abs(value))
        slope += 8 * gain
        noise += ulps * gain
      }
      if (!(radius > minRadius * 2)) return 0
      continue
    }
    if (first && n - 1 < start) continue
    const dx = x - tx, dy = y - ty
    let d
    if (bitmap) {
      const u = (dx * cosA - dy * sinA) / bwWorld + 0.5
      const v = -((-dx * sinA - dy * cosA) / bhWorld) + 0.5
      if (!Number.isFinite(u) || !Number.isFinite(v)) return 0
      if (!(u >= 0 && u <= 1 && v >= 0 && v <= 1)) {
        // 片方の軸だけでも画像外と確定すれば、その点は従来と同じ完全透明。
        const outside = Math.max((Math.max(-u, u - 1) - uRound) / uFactor,
          (Math.max(-v, v - 1) - vRound) / vFactor)
        radius = Math.min(radius, outside)
        d = 1
      } else {
        const bx = Math.min(Math.floor(u * bw), bw - 1), by = Math.min(Math.floor(v * bh), bh - 1)
        radius = Math.min(radius,
          (Math.min(u - bx / bw, (bx + 1) / bw - u) - uRound) / uFactor,
          (Math.min(v - by / bh, (by + 1) / bh - v) - vRound) / vFactor)
        d = 1 - bitmapData[(by * bw + bx) * 4 + 3] / 255
        if (capture || d < threshold) {
          uSum += u
          vSum += v
          bitmapCount++
        }
      }
    } else {
      if (line || square || parabola || (triangle && size)) {
        // 回転した線分・正方形までの距離も、軌道の移動距離を超えて変化しない。
        const re = dx * cosA - dy * sinA, im = -dx * sinA - dy * cosA
        if (line) {
          const lx = re - Math.max(-size, Math.min(size, re))
          d = Math.sqrt(lx * lx + im * im)
        } else if (parabola) {
          d = Math.abs(im - (re * re) / (size || 1))
        } else if (triangle) {
          const k = Math.sqrt(3)
          let px = Math.abs(re / size) - 1, py = im / size + 1 / k
          const fold = px + k * py
          radius = Math.min(radius, Math.abs(fold) * size / 8 - ulps)
          if (fold > 0) {
            const tmpX = 0.5 * (px - k * py)
            py = 0.5 * (k * px - py)
            px = tmpX
          }
          // Math.sign(0) だけ距離が 0 になる箇所は個別に判定する。
          radius = Math.min(radius, Math.abs(py) * size / 4 - ulps)
          px -= Math.max(-2, Math.min(0, px))
          d = Math.sqrt(px * px + py * py) * size
        } else {
          const qx = Math.abs(re) - size, qy = Math.abs(im) - size
          d = Math.abs(Math.sqrt(Math.max(qx, 0) ** 2 + Math.max(qy, 0) ** 2) + Math.min(Math.max(qx, qy), 0))
        }
      } else {
        d = cross ? Math.min(Math.abs(dx), Math.abs(dy)) / (size || 1) : Math.sqrt(dx * dx + dy * dy)
        if (ring) d = Math.abs(d - size)
      }
      if (!Number.isFinite(d)) return 0
      if (!closest && !capture) radius = Math.min(radius, (Math.abs(threshold - d) - ulps * distanceFactor) / distanceFactor)
    }
    if (!(radius > minRadius * 2)) return 0
    if (capture) {
      count = 1
      high = summed = d
      break
    }
    if (first && d <= threshold) {
      count = 1
      extreme = n + Math.min(1 - d / threshold, 0.9999)
      high = Math.abs(extreme)
      break
    }
    if (closest || d < threshold) {
      summed += d
      extreme = closest ? Math.min(extreme, d) : Math.max(extreme, d)
      high = Math.max(high, d)
      count++
    }
  }
  // 区間の端に余裕を持たせ、CPU の和とスーパーサンプリングの丸めも含める。
  radius *= 0.5
  const sumRound = Number.EPSILON * (8 * orbit.length + 8 * samples * samples + 64) * Math.max(1, high)
  const value = farthest || closest || first ? extreme : count ? summed / count : 0
  function matches(r) {
    if (bitmap && !tia) {
      if (!bitmapCount) return true
      const u = uSum / bitmapCount, v = vSum / bitmapCount
      const equalBin = (x, err) => Math.round((x - err) * 4095) === Math.round((x + err) * 4095)
      return equalBin(u, uFactor * r + uRound + sumRound) && equalBin(v, vFactor * r + vRound + sumRound)
    }
    if (!count || (tia && slope === 0)) return true
    const err = tia ? (slope * r + noise) / count + sumRound :
      distanceFactor * (r + ulps) / (first ? threshold : 1) + sumRound
    return Number.isFinite(err) && Number.isFinite(value) && Object.is(Math.fround(value - err), Math.fround(value + err))
  }
  for (let trial = 0; radius > minRadius && trial < 64; trial++, radius *= 0.5) {
    if (matches(radius)) return radius
  }
  return 0
}

/**
 * 1ピクセル分のOrbit trap値を計算して返す。
 *
 * 返値の意味はモードによって異なる:
 *   DISTANCE_CLOSEST  → 最近接距離 (正の実数)
 *   DISTANCE_FARTHEST  → 閾値内での最大距離 (0 = 一度も入らなかった)
 *   DISTANCE_AVERAGE   → 閾値内距離の平均 (0 = 一度も入らなかった)
 *   CAPTURE_FIRST → capturedIter + strength (0 = 未捕捉)
 *   TIA           → スムース補正済み TIA 平均
 *
 * @param {number}   cr
 * @param {number}   ci
 * @param {number}   z0r
 * @param {number}   z0i
 * @param {Function} iterFn   - (zr, zi, cr, ci) => [zrNew, ziNew]
 * @param {number}   maxIter
 * @param {TrapSpec} trapSpec
 * @param {number} imaginaryAxis - 軌道が画面座標なら 1、上向きの虚数軸なら -1
 * @returns {number}
 */
export function calculatePixelOrbitTrap(cr, ci, z0r, z0i, iterFn, maxIter, trapSpec, escapeRadius = 4.0, imaginaryAxis = 1) {
  const mode = trapSpec.mode
  const convergence = escapeRadius === Infinity

  // TIA は形状不要のため個別処理
  if (mode === TRAP_MODE.TIA) {
    return _computeTIA(cr, ci, z0r, z0i, iterFn, maxIter, convergence)
  }

  // 形状・パラメータの読み出し
  const shape = trapSpec.shape
  const tx = trapSpec.tx ?? 0
  const ty = (trapSpec.ty ?? 0) * imaginaryAxis
  const sz = trapSpec.size ?? 1 // 一般的に半径や半幅。LINE では半長さ。
  const threshold = trapSpec.threshold ?? Infinity
  const startIter = trapSpec.startIter ?? 0
  const bitmapW = trapSpec.bitmapWidth ?? 0
  const bitmapH = trapSpec.bitmapHeight ?? 0
  const { cosA, sinA, bitmapTrapWidth, bitmapTrapHeight } = prepareTrap(trapSpec)
  // 設定された形状の軸を先にそろえ、軌道上の点はそのまま評価する。
  const sinY = sinA * imaginaryAxis
  const cosY = cosA * imaginaryAxis

  let zr = z0r
  let zi = z0i
  const history = { z: [] }

  // 各モードの集計変数
  let dClosest = Infinity
  let dFarthest = 0
  let dFarthestBitmap = -Infinity
  let dSum = 0
  let dCount = 0
  let capturedResult = 0
  // BITMAP 用 UVサンプリング情報
  let closestBitmapU = null
  let closestBitmapV = null
  let farthestBitmapU = null
  let farthestBitmapV = null
  let avgBitmapUSum = 0
  let avgBitmapVSum = 0
  let avgBitmapCount = 0
  let firstBitmapU = null
  let firstBitmapV = null
  let stepBitmapU = null
  let stepBitmapV = null

  for (let i = 0; i < maxIter; i++) {
    const res = iterFn(zr, zi, cr, ci, i, history)
    if (res[2]) break
    let nr = res[0]
    let ni = res[1]
    if (convergence && !(Math.abs(nr) < 1e20 && Math.abs(ni) < 1e20)) break
    // 数値が無限 / NaN になった場合はセンチネル値で置換
    if (!Number.isFinite(nr) || !Number.isFinite(ni)) {
      nr = 1e20
      ni = 0.0
    }
    zr = nr
    zi = ni

    // 形状への距離計算
    const dx = zr - tx
    const dy = zi - ty
    let d
    // bitmap は後続のモードロジックでも u/v を使うため事前計算
    let u = 0,
      v = 0
    let bitmapSampleInBounds = false
    let bitmapSampleVisible = false
    if (shape === TRAP_SHAPE.BITMAP && bitmapTrapWidth > 0 && bitmapTrapHeight > 0) {
      const bitmapX = dx * cosA + dy * sinY
      const bitmapY = -dx * sinA + dy * cosY
      u = bitmapX / bitmapTrapWidth + 0.5
      v = -(bitmapY / bitmapTrapHeight) + 0.5
    }
    switch (shape) {
      case TRAP_SHAPE.CROSS:
        // クロス形状: x 軸と y 軸への最短距離を sz でスケーリング。
        // sz を大きくするとクロスの腕幅（引き込み範囲）が広がる。
        // sz=0 はゼロ除算を避けるため 1.0 にフォールバック。
        d = Math.min(Math.abs(dx), Math.abs(dy)) / (sz !== 0 ? sz : 1.0)
        break
      case TRAP_SHAPE.RING:
      case TRAP_SHAPE.CIRCLE:
        // リング/円形状: リングへの距離
        d = Math.abs(Math.sqrt(dx * dx + dy * dy) - sz)
        break
      case TRAP_SHAPE.POINT:
        // 点への距離
        d = Math.sqrt(dx * dx + dy * dy)
        break
      case TRAP_SHAPE.LINE: {
        // 直線または線分への距離
        // もともとは無限直線への距離のみを返していたため
        // size が無視されていた。size を半長さとして扱い、
        // 長さ 2*size の線分に変更する。
        //
        // 回転座標系 (angle) で (px,py) を計算し、px は線方向、py は
        // 法線方向の座標。px を [-size,size] にクランプした点との距離を返す。
        // size=0 では点トラップと同等になる。
        const px = dx * cosA + dy * sinY
        const py = -dx * sinA + dy * cosY
        let clamped = px
        if (sz !== 0) {
          clamped = Math.max(-sz, Math.min(sz, px))
        } else {
          // サイズ0なら拘束せず点距離にフォールバック
          clamped = 0
        }
        const dx2 = px - clamped
        d = Math.sqrt(dx2 * dx2 + py * py)
        break
      }
      case TRAP_SHAPE.PARABOLA: {
        // 放物線近似: angle 回転座標系での ly = lx^2 / sz
        const lx = dx * cosA + dy * sinY
        const ly = -dx * sinA + dy * cosY
        d = Math.abs(ly - (lx * lx) / (sz !== 0 ? sz : 1.0))
        break
      }
      case TRAP_SHAPE.TRIANGLE: {
        // 正三角形のSDF (中心 tx,ty, 外接円半径 sz, 回転 angle)
        // sz=0 のときは点距離にフォールバック（ゼロ除算回避）
        if (sz === 0) {
          d = Math.sqrt(dx * dx + dy * dy)
          break
        }
        let px = (dx * cosA + dy * sinY) / sz
        let py = (-dx * sinA + dy * cosY) / sz
        const k = Math.sqrt(3)
        px = Math.abs(px) - 1.0
        py = py + 1.0 / k
        if (px + k * py > 0.0) {
          const tmpX = 0.5 * (px - k * py)
          py = 0.5 * (k * px - py)
          px = tmpX
        }
        px -= Math.max(-2.0, Math.min(0.0, px))
        d = Math.sqrt(px * px + py * py) * Math.sign(py) * sz
        d = Math.abs(d)
        break
      }
      case TRAP_SHAPE.SQUARE: {
        // 正方形のSDF: 半幅 sz, 回転 angle
        const qx = Math.abs(dx * cosA + dy * sinY) - sz
        const qy = Math.abs(-dx * sinA + dy * cosY) - sz
        d = Math.sqrt(Math.max(qx, 0) ** 2 + Math.max(qy, 0) ** 2) + Math.min(Math.max(qx, qy), 0)
        d = Math.abs(d)
        break
      }
      case TRAP_SHAPE.BITMAP: {
        // ビットマップトラップ: 画像のアスペクト比を保つ矩形にマッピングしてアルファ値から距離を算出
        const bitmapData = trapSpec.bitmapData
        // sz=0 またはデータ未設定のときは点距離にフォールバック（ゼロ除算回避）
        if (!bitmapData || bitmapW <= 0 || bitmapH <= 0 || bitmapTrapWidth <= 0 || bitmapTrapHeight <= 0) {
          d = Math.sqrt(dx * dx + dy * dy)
          break
        }
        // u,v はすでに計算済み
        if (u < 0 || u > 1 || v < 0 || v > 1) {
          // 画像外は矩形の輪郭をトラップ化せず、完全透明ピクセルと同じ扱いにする。
          d = 1.0
        } else {
          bitmapSampleInBounds = true
          // 最近傍ピクセルをサンプリングしアルファ値から距離を得る
          const px = Math.min(Math.floor(u * bitmapW), bitmapW - 1)
          const py = Math.min(Math.floor(v * bitmapH), bitmapH - 1)
          const idx = (py * bitmapW + px) * 4
          const alpha = bitmapData[idx + 3] / 255
          bitmapSampleVisible = bitmapData[idx + 3] >= 10
          // alpha=1 (不透明) → d=0, alpha=0 (透明) → d=1
          d = 1.0 - alpha
        }
        break
      }
      default:
        // フォールバック: 点距離
        d = Math.sqrt(dx * dx + dy * dy)
    }

    switch (mode) {
      case TRAP_MODE.DISTANCE_CLOSEST:
        if (d < dClosest) {
          dClosest = d
          if (shape === TRAP_SHAPE.BITMAP) {
            closestBitmapU = bitmapSampleInBounds ? u : null
            closestBitmapV = bitmapSampleInBounds ? v : null
          }
        }
        break

      case TRAP_MODE.DISTANCE_FARTHEST:
        // threshold 内に入った距離の中での最大値
        // 初期 dFarthest=0 のため等号付きで更新すると
        // 値0でもUVが記録される（真に最大値が0の場合に必要）。
        if (d < threshold && d >= dFarthest) {
          dFarthest = d
        }
        if (shape === TRAP_SHAPE.BITMAP && bitmapSampleVisible && d < threshold && d >= dFarthestBitmap) {
          dFarthestBitmap = d
          farthestBitmapU = u
          farthestBitmapV = v
        }
        break

      case TRAP_MODE.DISTANCE_AVERAGE:
        // threshold 内に入った距離の累計
        if (d < threshold) {
          dSum += d
          dCount++
          if (shape === TRAP_SHAPE.BITMAP && bitmapSampleInBounds) {
            avgBitmapUSum += u
            avgBitmapVSum += v
            avgBitmapCount++
          }
        }
        break

      case TRAP_MODE.CAPTURE_FIRST:
        // startIter 以降、最初に threshold に入った瞬間を記録して終了
        if (capturedResult === 0 && i >= startIter && d <= threshold) {
          const strength = 1.0 - d / threshold
          // 整数部 = 反復番号, 小数部 = 強さ (0.9999 に上限クランプ)
          capturedResult = i + 1 + Math.min(strength, 0.9999)
          if (shape === TRAP_SHAPE.BITMAP && bitmapSampleInBounds) {
            firstBitmapU = u
            firstBitmapV = v
          }
        }
        break

      case TRAP_MODE.CAPTURE_STEP: {
        // captureStep 番目の反復時の距離を記録 (1-indexed)
        const captureStep = trapSpec.captureStep ?? 1
        if (i + 1 === captureStep) {
          capturedResult = d
          if (shape === TRAP_SHAPE.BITMAP && bitmapSampleInBounds) {
            stepBitmapU = u
            stepBitmapV = v
          }
        }
        break
      }
    }

    // Escape R UIの設定値に従ってループを打ち切る。
    // z が escapeRadius を超えたら軌跡が発散したとみなし終了。
    if (zr * zr + zi * zi > escapeRadius * escapeRadius) break
  }

  // モード別に戻り値を決定
  switch (mode) {
    case TRAP_MODE.DISTANCE_CLOSEST:
      if (shape === TRAP_SHAPE.BITMAP && closestBitmapU !== null) {
        return encodeTrapUV(closestBitmapU, closestBitmapV)
      }
      return Number.isFinite(dClosest) ? dClosest : 0.0
    case TRAP_MODE.DISTANCE_FARTHEST:
      if (shape === TRAP_SHAPE.BITMAP && farthestBitmapU !== null) {
        return encodeTrapUV(farthestBitmapU, farthestBitmapV)
      }
      return dFarthest
    case TRAP_MODE.DISTANCE_AVERAGE:
      if (shape === TRAP_SHAPE.BITMAP) {
        if (avgBitmapCount > 0) {
          return encodeTrapUV(avgBitmapUSum / avgBitmapCount, avgBitmapVSum / avgBitmapCount)
        }
        // サンプルがない場合にゼロを返すよう、数値の場合の処理へ進む。
      }
      // ビットマップ以外の図形では dCount を参照する。
      return dCount > 0 ? dSum / dCount : 0.0
    case TRAP_MODE.CAPTURE_FIRST:
      if (shape === TRAP_SHAPE.BITMAP && firstBitmapU !== null) {
        return encodeTrapUV(firstBitmapU, firstBitmapV)
      }
      return capturedResult
    case TRAP_MODE.CAPTURE_STEP:
      if (shape === TRAP_SHAPE.BITMAP && stepBitmapU !== null) {
        return encodeTrapUV(stepBitmapU, stepBitmapV)
      }
      return capturedResult
    default:
      return 0.0
  }
}

// ============================================================
// 内部実装
// ============================================================

/**
 * TIA (Triangle Inequality Average) を計算する。
 * orbit trap 3.py の draw_image3 と同等のロジック。
 * スムース補正 (average + (average - average2) * f) 付き。
 */
function _computeTIA(cr, ci, z0r, z0i, iterFn, maxIter, convergence) {
  const OT3_BAILOUT = 1e20
  const LOG2 = Math.log(2)
  const lp2 = Math.log(Math.log(OT3_BAILOUT))
  const cDist = Math.sqrt(cr * cr + ci * ci)

  let zr = z0r
  let zi = z0i
  let dSum = 0.0
  let dSumPrev = 0.0
  let iterCount = 0
  let finalZq = 0.0
  let escaped = false
  const history = { z: [] }

  for (let i = 0; i < maxIter; i++) {
    const res = iterFn(zr, zi, cr, ci, i, history)
    if (res[2]) break
    let nr = res[0]
    let ni = res[1]
    if (convergence && !(Math.abs(nr) < 1e20 && Math.abs(ni) < 1e20)) break
    if (!Number.isFinite(nr) || !Number.isFinite(ni)) {
      nr = 1e20
      ni = 0.0
    }
    zr = nr
    zi = ni
    const zq = zr * zr + zi * zi

    if (!convergence && zq > OT3_BAILOUT) {
      finalZq = zq
      escaped = true
      break
    }

    // 最初の反復 (i=0) はスキップ (Python: if iteration != 0)
    if (i > 0) {
      const txc = zr - cr
      const tyc = zi - ci
      const zDist = Math.sqrt(txc * txc + tyc * tyc)
      const radius = Math.sqrt(zq)
      const lowbound = Math.abs(zDist - cDist)
      const denom = zDist + cDist - lowbound
      dSumPrev = dSum
      if (denom > 1e-10) {
        dSum += (radius - lowbound) / denom
      }
      iterCount++
    }
  }

  // スムース補正付き平均を返す
  if (escaped && iterCount > 1 && finalZq > 1.0 && Number.isFinite(Math.log(finalZq))) {
    const average = dSum / iterCount
    const average2 = dSumPrev / (iterCount - 1)
    const f = (lp2 - Math.log(Math.log(finalZq))) / LOG2
    const corrected = average + (average - average2) * f
    return Number.isFinite(corrected) ? corrected : average
  }

  return iterCount > 0 ? dSum / iterCount : 0.0
}

import { decodeFrame } from './indexedFrame.mjs'
import { bitLength } from './decimalText.mjs'
import * as fxp from './fxp.mjs'

export const IMAGE_BUDGET = 128 * 1024 ** 2
// 再生中に同時に持つ復号画像の上限。大きい画面では 1 枚の復号が表示の間隔より長いので、並行して先に進める。
const DECODED_IMAGES = 4

/** 再生中に先読みを含めて持つ復号画像の枚数。画面が大きいほど予算に合わせて減らす。 */
export function decodedImageCount(width, height) {
  return Math.max(2, Math.min(DECODED_IMAGES, Math.floor(IMAGE_BUDGET / (4 * width * height)) || 0))
}

/** 可逆 WebP は PNG より容量が小さいが復号が遅い。先読みを上限まで使えない大きさでは、復号の速い PNG で保存する。 */
export function usesWebpFrames(width, height) {
  return decodedImageCount(width, height) === DECODED_IMAGES
}
// 最長の 20 分を 30 fps で準備すると約 36,000 フレームになり、1 枚平均 900 KB まで収まる量にする。空き容量の割合でも別に制限する。
export const STORAGE_BUDGET = 32 * 1024 ** 3
// 空き容量のうち使ってよい割合と、空き容量を確かめる刻み。
const STORAGE_SHARE = 0.8, STORAGE_STEP = 5 * 1024 ** 3
// 速さは、1 ミリ秒に変わる倍率の自然対数で表す。
// ACCELERATION と DECELERATION は動き始めと終点付近の加減速の強さで、深さと再生時間によらず同じ値を使う。
// この強さだけでは時間内に着かないときも、ズームの時間のうち START と END の割合は強さを守り、残りの区間だけを速める。
// MIN_RAMP_MS は加速にかける最短の時間（減速はこの 2 倍）。ゆっくりした拡大が急に動き出すのを防ぐ。
// PAN は、最初の移動に使う時間の上限を全体に対する割合で表す。
// CRUISE は、再生時間を自動で決めるときの最高速度（毎秒 1,000 倍）。
export const ZOOM_PROFILE = {
  ACCELERATION: 1.3e-6, DECELERATION: 0.65e-6, START: 0.25, END: 0.35, MIN_RAMP_MS: 300, PAN: 0.25, CRUISE: (3 * Math.LN10) / 1000,
}
// 自動で決める再生時間の下限と上限（秒）。上限は設定欄の最大値と同じ。
export const AUTO_SECONDS = { MIN: 15, MAX: 1200 }
// 一時保存の上限から再生時間を決めるときに見込む、1 画素あたりの保存容量（バイト）。細かい模様では 2 を超えるので、準備を始めてから実測で直す。
const STORED_BYTES_PER_PIXEL = 0.8
// 容量を実測するフレームの枚数と、一時保存の上限のうち使ってよい割合。残りは、実測しないフレームとのずれに備える。
const STORAGE_SAMPLES = 64, STORAGE_FILL = 0.94
const aborted = () => new DOMException('Animation stopped', 'AbortError')
export function checkSignal(signal) {
  if (signal?.aborted) throw signal.reason || aborted()
}

export const ANALYSIS_SAMPLES = 17
export const ANALYSIS_LONG_EDGE = 192
const clamp = (value, min, max) => Math.max(min, Math.min(max, value))
const smoothstep = (t) => t * t * (3 - 2 * t)

/** 倍率の自然対数。約 1e308 倍を超えて number で表せない倍率でも、有限の値を返す。 */
export function logZoom(zoom) {
  const value = zoom.toNumber()
  if ((value > 0 && value < Infinity) || zoom.bigInt <= 0n) return Math.log(value)
  const shift = Math.max(0, bitLength(zoom.bigInt) - 64)
  return Math.log(Number(zoom.bigInt >> BigInt(shift))) + (shift - zoom.scale) * Math.LN2
}

/** 自然対数から倍率に戻す。 */
export function zoomFromLog(log, scale) {
  const value = Math.exp(log)
  if (value < Infinity) return fxp.fromNumber(value, scale)
  const exponent = Math.floor(log / Math.LN2)
  const mantissa = fxp.fromNumber(Math.exp(log - exponent * Math.LN2), scale)
  return new fxp.FxP(mantissa.bigInt << BigInt(exponent), scale)
}

export function resolveAnimationMinimum(value, targetMaxIter) {
  const minimum = String(value ?? '').trim() === '' ? 1000 : Number(value)
  if (![minimum, targetMaxIter].every((v) => Number.isSafeInteger(v) && v > 0))
    throw new Error('Minimum iterations must be a positive safe integer')
  return Math.min(minimum, targetMaxIter)
}

// 試し描きでは平滑化とスーパーサンプリングを無効にする。0～3 はスキップまたは集合内の印で、脱出時は 0 始まりの反復番号に 4 を足す。
export function analyzeAnimationIterations(values) {
  const escaped = Array.from(values)
    .filter((v) => Number.isFinite(v) && v >= 4)
    .map((v) => v - 3)
  if (escaped.length < 32) return null
  escaped.sort((a, b) => a - b)
  const quantile = (p) => {
    const position = p * (escaped.length - 1)
    const lower = Math.floor(position)
    return escaped[lower] + (escaped[Math.ceil(position)] - escaped[lower]) * (position - lower)
  }
  // 境界のごく近くに残る画素は、反復数が何桁も大きくなり得るので、必要な反復数の見積もりから外す。外した画素は黒くなるため、
  // 集合の形がつぶれないよう、集合の面積の 2% までにする。集合が広く映るときも、脱出した画素の 1% を超えない。
  const dropped = Math.min(0.01, (0.02 * (values.length - escaped.length)) / escaped.length)
  return { count: escaped.length, inside: 1 - escaped.length / values.length, high: quantile(1 - dropped), spread: quantile(0.95) - quantile(0.05) }
}

// 等重みの単調回帰。順序に反する隣接区間をまとめて候補範囲を保ち、上下限に達した端点は固定する。
function monotoneCurve(candidates) {
  const blocks = []
  for (const value of candidates) {
    blocks.push({ sum: value, count: 1 })
    while (blocks.length > 1) {
      const b = blocks[blocks.length - 1]
      const a = blocks[blocks.length - 2]
      if (a.sum / a.count <= b.sum / b.count) break
      blocks.splice(-2, 2, { sum: a.sum + b.sum, count: a.count + b.count })
    }
  }
  const values = blocks.flatMap(({ sum, count }) => Array(count).fill(sum / count))
  const differences = values.slice(1).map((value, i) => value - values[i])
  // 等間隔の PCHIP では内部の接線勾配に調和平均を使う。両端の勾配をゼロにしてズームの開始と終了を滑らかにする。
  const slopes = values.map((_, i) => {
    if (!i || i === values.length - 1) return 0
    const a = differences[i - 1]
    const b = differences[i]
    return a > 0 && b > 0 ? (2 * a * b) / (a + b) : 0
  })
  return (progress) => {
    if (progress <= 0) return values[0]
    if (progress >= 1) return values[values.length - 1]
    const position = progress * (values.length - 1)
    const i = Math.floor(position)
    const t = position - i
    const t2 = t * t
    const t3 = t2 * t
    const value =
      (2 * t3 - 3 * t2 + 1) * values[i] +
      (t3 - 2 * t2 + t) * slopes[i] +
      (-2 * t3 + 3 * t2) * values[i + 1] +
      (t3 - t2) * slopes[i + 1]
    return clamp(value, values[i], values[i + 1])
  }
}

export function createAnimationAdjustmentProfile({
  minimum = '', targetMaxIter, targetDensity, startZoom, targetZoom, samples,
}) {
  const minIter = resolveAnimationMinimum(minimum, targetMaxIter)
  if (!Number.isFinite(targetDensity)) throw new Error('Animation requires finite palette density')
  const startLog = logZoom(startZoom)
  const targetLog = logZoom(targetZoom)
  const delta = targetLog - startLog
  if (![startLog, targetLog].every(Number.isFinite)) throw new Error('Animation requires finite positive zoom')
  const targetSettings = { maxIter: targetMaxIter, paletteDensity: targetDensity }
  if (delta === 0) return { atZoom: () => ({ ...targetSettings }) }
  if (!samples || samples.length < 2) throw new Error('Animation requires analysis samples')
  const targetSpread = samples[samples.length - 1]?.spread
  const direction = targetDensity < 0 ? -1 : 1
  // 必要な反復数は、小さい相似形のそばを通るたびに階段状に変わる。隣の試し描きと平均したり補間したりすると足りなくなり、
  // 脱出する画素まで黒くなるので、区間の両端で測った値の大きい方を区間全体で使う。測れない深度では、手前の値を使う。
  // 全画素が脱出する深度では、上限を上げても計算はほとんど増えない。間の深度に映る相似形の縁まで描けるよう、終点の反復数を使う。
  let need = minIter
  const needs = samples.map((sample) => {
    if (sample) need = sample.inside < 0.001 ? targetMaxIter : clamp(Math.ceil(sample.high + sample.high / 10), minIter, targetMaxIter)
    return need
  })
  // 終点に映る相似形は手前から見えているので、最後の区間は終点と同じ反復数で描く。
  needs[needs.length - 1] = targetMaxIter
  const iterations = needs.map((value, i) => Math.max(value, needs[i - 1] ?? 0))
  const densities = []
  samples.forEach((sample, i) => {
    const fraction = smoothstep(i / (samples.length - 1))
    const density =
      sample?.spread > 0 && targetSpread > 0
        ? targetDensity + 10 * Math.log2(targetSpread / sample.spread)
        : targetDensity * fraction
    densities.push(clamp(density * direction, 0, Math.abs(targetDensity)))
  })
  // パン中は開始時に測った密度を保つ。ここでゼロにすると最初の深度での見え方の推定が失われる。
  densities[densities.length - 1] = Math.abs(targetDensity)
  const densityAt = monotoneCurve(densities)
  return {
    atZoom(zoom) {
      const progress = clamp((logZoom(zoom) - startLog) / delta, 0, 1)
      if (progress >= 1) return { ...targetSettings }
      const density = densityAt(progress)
      return { maxIter: iterations[Math.ceil(progress * (samples.length - 1))], paletteDensity: density === 0 ? 0 : direction * density }
    },
  }
}

export function withAnimationAdjustment(path, profile) {
  return {
    ...path,
    at(index) {
      const frame = path.at(index)
      return { ...frame, ...profile.atZoom(frame.zoom) }
    },
    withSeconds: (seconds) => withAnimationAdjustment(path.withSeconds(seconds), profile),
  }
}

export async function analyzeAnimationPath(
  { path, startZoom, targetZoom, targetCenter, minimum, targetMaxIter, targetDensity },
  probe, signal, report,
) {
  let samples = []
  const startLog = logZoom(startZoom)
  const delta = logZoom(targetZoom) - startLog
  if (delta !== 0) {
    checkSignal(signal)
    let finished = 0
    // 同時に計算できる環境では並べて進める。一つが失敗しても、残りが終わってから知らせる。
    // 深い画角ほど参照の計算が重いので先に渡し、浅い画角では、同じ Worker に残った深い参照を使えるようにする。
    const order = Array.from({ length: ANALYSIS_SAMPLES }, (_, i) => (delta > 0 ? ANALYSIS_SAMPLES - 1 - i : i))
    const results = await Promise.allSettled(order.map(async (i) => {
      const zoom = i === 0 ? startZoom : i === ANALYSIS_SAMPLES - 1 ? targetZoom : zoomFromLog(
        startLog + delta * i / (ANALYSIS_SAMPLES - 1),
        Math.max(startZoom.scale, targetZoom.scale),
      )
      const result = await probe({ center: [...targetCenter], zoom }, signal)
      checkSignal(signal)
      report(++finished / ANALYSIS_SAMPLES)
      return analyzeAnimationIterations(result.values)
    }))
    const failed = results.find(({ status }) => status === 'rejected')
    if (failed) throw failed.reason
    results.forEach(({ value }, k) => { samples[order[k]] = value })
  }
  const profile = createAnimationAdjustmentProfile({ minimum, targetMaxIter, targetDensity, startZoom, targetZoom, samples })
  return withAnimationAdjustment(path, profile)
}

export function animationErrorMessage(error, phase = 'prepare') {
  const detail = `${error?.name || ''} ${error?.message || error || ''}`
  if (phase === 'save')
    return /H\.264 encoding is unavailable/.test(detail)
      ? 'This browser cannot save MP4 videos. Try the latest version of Chrome, Edge or Safari.'
      : 'The video could not be saved. Please try again.'
  if (/quota|storage.*(limit|space)|disk full/i.test(detail))
    return 'There is not enough storage space for this animation. Free up browser storage, or reduce the duration or frame rate, then prepare again.'
  if (/device.*lost|gpu lost/i.test(detail))
    return 'The connection to the graphics device was interrupted. Reload the page and prepare the animation again.'
  if (/memory|buffer.*limit|resolution.*budget|reference.*capacity|dispatch.*limit/i.test(detail))
    return 'These settings exceed the available graphics resources. Lower the resolution or iteration count, then prepare again.'
  if (/OPFS|Web Locks|WebGPU.*unavailable|cannot be rendered with WebGPU/i.test(detail))
    return 'Animation is unavailable with the current browser or rendering settings. Check GPU support and try again.'
  if (phase === 'play') return 'The animation could not be played. Please prepare it again.'
  if (phase === 'cleanup') return 'Temporary animation files could not be removed. Reload the page and try again.'
  return 'The animation could not be prepared. Please try again. If the problem continues, reload the page.'
}

const panDistance = ({ startCenter, startZoom, targetCenter }) =>
  Math.hypot(...targetCenter.map((v, i) => (v.toNumber() - startCenter[i].toNumber()) * startZoom.toNumber()))
const preferredPanMs = (distance) => Math.max(700, (distance / 800) * 1000)

/** 拡大が CRUISE を超えずに終点へ着く再生時間（秒）。一時保存の上限に収まらない画像の大きさでは、その分だけ短くする。 */
export function automaticAnimationSeconds({ width, height, fps, ...route }) {
  const { ACCELERATION, DECELERATION, CRUISE } = ZOOM_PROFILE
  const amount = Math.abs(logZoom(route.targetZoom) - logZoom(route.startZoom))
  const needed = (preferredPanMs(panDistance(route)) + amount / CRUISE + (CRUISE / ACCELERATION + CRUISE / DECELERATION) / 2) / 1000
  const storable = STORAGE_BUDGET / (width * height * STORED_BYTES_PER_PIXEL * fps)
  return Math.max(AUTO_SECONDS.MIN, Math.floor(Math.min(AUTO_SECONDS.MAX, Math.ceil(needed), storable)))
}

// amount だけ動いて zoomMs で止まる速度曲線を作る。加減速の強さは一定で、足りない分だけ中間の区間に速度を足す。
function createZoomMotion(amount, zoomMs) {
  const { ACCELERATION, DECELERATION, START, END, MIN_RAMP_MS } = ZOOM_PROFILE
  const start = zoomMs * START, end = zoomMs * END
  const slowness = (1 / ACCELERATION + 1 / DECELERATION) / 2
  // 加速を終えてすぐ減速に移ると、最も遠くまで動ける。
  const reach = (zoomMs * zoomMs) / (4 * slowness)
  const extra = Math.max(0, amount - reach)
  let cruise = (zoomMs - Math.sqrt(Math.max(0, zoomMs * zoomMs - 4 * slowness * amount))) / (2 * slowness)
  let accelerationMs = cruise / ACCELERATION, decelerationMs = cruise / DECELERATION
  const shortest = Math.min(MIN_RAMP_MS, start)
  if (accelerationMs < shortest) {
    accelerationMs = shortest
    decelerationMs = (shortest * ACCELERATION) / DECELERATION
    cruise = amount / (zoomMs - (accelerationMs + decelerationMs) / 2)
  }
  const baseAt = (time) => {
    if (time < accelerationMs) return (cruise * time * time) / (2 * accelerationMs)
    if (time < zoomMs - decelerationMs) return cruise * (time - accelerationMs / 2)
    const left = Math.max(0, zoomMs - time)
    return Math.min(amount, reach) - (cruise * left * left) / (2 * decelerationMs)
  }
  // 足す速度は、中間の区間の 1/5 で滑らかに立ち上がり、1/2 で滑らかに消える。最も速い時刻は加速から減速へ移る時刻と重なる。
  const middleMs = zoomMs - start - end, riseMs = middleMs / 5, fallMs = middleMs / 2
  const extraRate = extra / (middleMs - (riseMs + fallMs) / 2)
  const rampArea = (t) => t * t * t * (1 - t / 2)
  const extraAt = (time) => {
    const t = clamp(time - start, 0, middleMs)
    if (t < riseMs) return extraRate * riseMs * rampArea(t / riseMs)
    if (t < middleMs - fallMs) return extraRate * (t - riseMs / 2)
    return extra - extraRate * fallMs * rampArea((middleMs - t) / fallMs)
  }
  return { peakRate: cruise + extraRate, areaAt: (time) => baseAt(time) + extraAt(time) }
}

// 深さによらず seconds の長さに収まるよう、最初の移動と、加速・巡航・減速する対数ズームの速さを決める。移動距離がゼロでも両端を含める。
export function createAnimationPath(route) {
  const { startCenter, startZoom, targetCenter, targetZoom, seconds = 15, fps = 30 } = route
  const startLog = logZoom(startZoom)
  const targetLog = logZoom(targetZoom)
  if (![startLog, targetLog, seconds, fps].every(Number.isFinite) || seconds <= 0 || fps <= 0) {
    throw new Error('Animation requires finite positive zoom, duration and frame rate')
  }
  const distance = panDistance({ startCenter, startZoom, targetCenter })
  if (!Number.isFinite(distance)) throw new Error('Animation coordinates are outside the supported range')
  const duration = seconds * 1000
  const delta = targetLog - startLog
  const amount = Math.abs(delta)
  // 倍率が変わらないときは、移動に全体の時間を使う。
  const panMs = amount === 0 ? duration : Math.min(preferredPanMs(distance), duration * ZOOM_PROFILE.PAN)
  const { peakRate, areaAt } = amount === 0 ? { peakRate: 0 } : createZoomMotion(amount, duration - panMs)
  const count = Math.ceil((duration * fps) / 1000) + 1
  if (!Number.isSafeInteger(count) || count > 100000) throw new Error('Animation has too many frames')
  const scale = Math.max(
    startZoom.scale,
    targetZoom.scale,
    ...targetCenter.map((v) => v.scale),
    ...startCenter.map((v) => v.scale),
  )
  const interpolate = (from, to, t) =>
    from.withScale(scale).add(to.withScale(scale).subtract(from.withScale(scale)).multiply(fxp.fromNumber(t, scale)))
  return {
    duration,
    count,
    fps,
    panMs,
    // 最高速度で 1 秒間に変わる倍率の常用対数。深い画角では倍率そのものが number の範囲を超える。
    peakDigits: (peakRate * 1000) / Math.LN10,
    at(index) {
      if (index >= count - 1) return { center: [...targetCenter], zoom: targetZoom }
      const time = Math.min(duration, (index * 1000) / fps)
      if (time <= panMs)
        return { center: startCenter.map((v, i) => interpolate(v, targetCenter[i], time / panMs)), zoom: startZoom }
      const fraction = amount ? Math.min(1, areaAt(time - panMs) / amount) : 1
      return { center: [...targetCenter], zoom: zoomFromLog(startLog + delta * fraction, scale) }
    },
    withSeconds: (seconds) => createAnimationPath({ ...route, seconds }),
  }
}

// 0 から count - 1 までを、両端を含めて等間隔に選ぶ。
function spread(count, samples) {
  const length = Math.min(count, samples)
  return Array.from({ length }, (_, i) => Math.round((i * (count - 1)) / Math.max(1, length - 1)))
}

/**
 * 画像の細かさは深さで大きく変わるので、経路から選んだフレームの容量を measure で実測し、budget に収まる長さの経路を返す。
 * frameBytes は 1 枚の容量の上限。すべてのフレームがこの大きさでも収まるときは、実測しない。
 */
export async function fitAnimationPath(path, { budget, frameBytes }, measure) {
  if (path.count * frameBytes <= budget) return path
  const frames = spread(path.count, STORAGE_SAMPLES).map((index) => path.at(index))
  const sizes = await measure(frames)
  // 長さを変えると各深さに使う枚数の割合も変わるので、容量は深さごとに見積もる。同じ深さ（最初の移動）の容量は平均する。
  const depths = new Map()
  frames.forEach(({ zoom }, i) => {
    const depth = logZoom(zoom)
    depths.set(depth, [...(depths.get(depth) ?? []), sizes[i]])
  })
  const known = [...depths].map(([depth, values]) => [depth, values.reduce((a, b) => a + b) / values.length]).sort(([a], [b]) => a - b)
  const sizeAt = (depth) => {
    const next = known.findIndex(([value]) => value >= depth)
    if (next <= 0) return known.at(next)[1]
    const [[a, from], [b, to]] = [known[next - 1], known[next]]
    return from + ((to - from) * (depth - a)) / (b - a)
  }
  for (;;) {
    const indices = spread(path.count, 4 * STORAGE_SAMPLES)
    const bytes = (path.count * indices.reduce((sum, index) => sum + sizeAt(logZoom(path.at(index).zoom)), 0)) / indices.length
    const seconds = path.duration / 1000
    if (bytes <= budget * STORAGE_FILL || seconds <= AUTO_SECONDS.MIN) return path
    path = path.withSeconds(Math.max(AUTO_SECONDS.MIN, Math.min(seconds - 1, Math.floor((seconds * budget * STORAGE_FILL) / bytes))))
  }
}

export function validateAnimationSize({ width, height, maxIter, bitmapBytes = 4, perturbation = false }, limits) {
  const bytes = width * height * 4
  if (![width, height, maxIter].every((v) => Number.isSafeInteger(v) && v > 0) || !Number.isSafeInteger(bytes)) {
    throw new Error('Invalid animation dimensions or iteration count')
  }
  // 再生中は、少なくとも表示するフレームと次のフレームの復号画像が同時に存在し得る。
  if (bytes * 2 > IMAGE_BUDGET) throw new Error('Animation resolution exceeds the 128 MiB image budget')
  const sizes = [bytes, bitmapBytes, ...(perturbation ? [(maxIter + 2) * 8] : [])]
  if (
    sizes.some(
      (size) => !Number.isSafeInteger(size) || size > limits.maxBufferSize || size > limits.maxStorageBufferBindingSize,
    )
  ) {
    throw new Error('Animation exceeds this GPU’s buffer limits')
  }
  if (
    Math.ceil(width / 16) > limits.maxComputeWorkgroupsPerDimension ||
    Math.ceil(height / 8) > limits.maxComputeWorkgroupsPerDimension ||
    (perturbation && Math.ceil(Math.min(width * height, 2 ** 18) / 64) > limits.maxComputeWorkgroupsPerDimension)
  ) {
    throw new Error('Animation exceeds this GPU’s dispatch limits')
  }
  if (perturbation && (maxIter + 2) * 64 > IMAGE_BUDGET)
    throw new Error('Animation reference calculation exceeds the memory budget')
  return bytes
}

// この保存先に割り当てられる容量。ブラウザーが報告する空き容量は、利用者の識別を防ぐために実際より小さいことがある（Chrome では常に約 10 GB）。
// 報告より大きい容量は、空のファイルを広げられるかどうかで確かめる。中身は書かないので、すぐに終わる。
async function availableStorage(directory) {
  const { quota = 0, usage = 0 } = await navigator.storage.estimate()
  const reported = Math.max(0, quota - usage)
  for (let size = STORAGE_BUDGET / STORAGE_SHARE; size > reported; size -= STORAGE_STEP) {
    let writer
    try {
      writer = await (await directory.getFileHandle('capacity', { create: true })).createWritable()
      await writer.truncate(size)
      return size
    } catch {
      // 割り当てられなければ、小さくして確かめ直す。
    } finally {
      await writer?.abort().catch(() => {})
      await directory.removeEntry('capacity').catch(() => {})
    }
  }
  return reported
}

// ディスクが埋まったときのエラーの種類は、埋まり方によって変わる。書き込みの失敗は、どれも保存領域の不足として扱う。
const outOfSpace = (cause) => { throw new Error('Animation temporary storage space ran out', { cause }) }

// 各ディレクトリの使用中は Web Lock を保持する。異常終了したタブの残りも含め、ロックを取得できたディレクトリだけを削除する。
export class AnimationStore {
  static supported() {
    return !!(globalThis.navigator?.storage?.getDirectory && globalThis.navigator?.locks)
  }

  static async root() {
    if (!AnimationStore.supported())
      throw new Error('Animation requires browser temporary storage (OPFS and Web Locks)')
    return (await navigator.storage.getDirectory()).getDirectoryHandle('fractal-animation-v1', { create: true })
  }

  static async cleanup() {
    const root = await AnimationStore.root()
    for await (const [name] of root.entries()) {
      if (!name.startsWith('session-')) continue
      await navigator.locks.request(`fractal-animation:${name}`, { ifAvailable: true }, async (lock) => {
        if (lock) await root.removeEntry(name, { recursive: true })
      })
    }
  }

  static async create() {
    const root = await AnimationStore.root()
    const name = `session-${crypto.randomUUID()}`
    let unlock
    let acquired
    const ready = new Promise((resolve) => {
      acquired = resolve
    })
    const hold = new Promise((resolve) => {
      unlock = resolve
    })
    const lockTask = navigator.locks.request(`fractal-animation:${name}`, async () => {
      acquired()
      await hold
    })
    await Promise.race([ready, lockTask])
    try {
      const directory = await root.getDirectoryHandle(name, { create: true })
      const budget = Math.min(STORAGE_BUDGET, Math.floor((await availableStorage(directory)) * STORAGE_SHARE))
      if (!budget) throw new Error('No temporary storage space is available')
      const packedFile = await directory.getFileHandle('frames.pack', { create: true })
      const writer = await packedFile.createWritable()
      return new AnimationStore({ root, name, directory, budget, unlock, lockTask,
        packedFile, writer, frames: new Map() })
    } catch (error) {
      await root.removeEntry(name, { recursive: true }).catch(() => {})
      unlock()
      await lockTask
      throw error
    }
  }

  constructor(options) {
    Object.assign(this, options)
    this.bytes = 0
    this.batch = null
    this.written = Promise.resolve()
  }
  async put(index, blob) {
    if (this.bytes + blob.size > this.budget) throw new Error('Animation temporary storage limit reached')
    if (this.packedFile) {
      if (!this.writer) throw new Error('Animation storage is already finalized')
      this.frames.set(index, { offset: this.bytes, size: blob.size, type: blob.type })
      this.bytes += blob.size
      // 前の書き込みを待つ間に届いた画像は、次の一回にまとめる。
      if (!this.batch) {
        const blobs = [], { writer } = this
        this.written = this.written.then(() => {
          this.batch = null
          return writer.write(new Blob(blobs)).catch(outOfSpace)
        })
        this.batch = blobs
      }
      this.batch.push(blob)
      return this.written
    }
    const file = await this.directory.getFileHandle(`${index}.png`, { create: true })
    const writer = await file.createWritable()
    try {
      await writer.write(blob)
      await writer.close()
    } catch (error) {
      await writer.abort().catch(() => {})
      throw error
    }
    this.bytes += blob.size
  }
  async finalize() {
    if (!this.packedFile || this.file) return
    const writer = this.writer
    await writer.close().catch(outOfSpace)
    this.writer = null
    // OPFS を開き直さず、全フレームを同じ不変のスナップショットから再生する。
    this.file = await this.packedFile.getFile()
  }
  async get(index) {
    if (this.packedFile) {
      await this.finalize()
      const frame = this.frames.get(index)
      if (!frame) throw new Error('Missing animation frame')
      return this.file.slice(frame.offset, frame.offset + frame.size, frame.type)
    }
    return (await this.directory.getFileHandle(`${index}.png`)).getFile()
  }
  async dispose() {
    if (this.writer) {
      await this.writer.abort().catch(() => {})
      this.writer = null
    }
    this.file = null
    this.frames?.clear()
    try {
      await this.root.removeEntry(this.name, { recursive: true })
    } catch (error) {
      // ディスクが埋まると、ブラウザーが保存領域ごと先に消すことがある。
      if (error?.name !== 'NotFoundError') throw error
    } finally {
      this.unlock()
      await this.lockTask
    }
  }
}

export class PreparedAnimation {
  constructor({
    changed = () => {},
    createStore = () => AnimationStore.create(),
    decode = decodeFrame,
    wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
  } = {}) {
    Object.assign(this, { changed, createStore, decode, wait })
    this.state = 'idle'
    this.progress = 0
    this.phase = ''
    // 最後に表示したフレームの番号。次の再生はここから続ける。
    this.position = 0
    this.playback = null
    this.generation = 0
    this.operation = Promise.resolve()
  }
  notify() {
    this.changed(this)
  }
  reportError(error, phase = 'prepare') {
    if (error?.name === 'AbortError') return
    console.error(`[Animation: ${phase}]`, error)
    this.error = animationErrorMessage(error, phase)
  }
  get busy() {
    return ['preparing', 'playing', 'saving'].includes(this.state) || this.stopping
  }
  async discard() {
    await this.stop()
    const store = this.store
    this.store = null
    this.path = null
    this.state = 'idle'
    this.progress = 0
    this.position = 0
    this.phase = ''
    if (store) await store.dispose()
    this.notify()
  }
  async stop() {
    this.generation++
    this.controller?.abort(aborted())
    this.playback?.wake()
    if (!this.busy) return
    this.stopping = true
    this.notify()
    await this.operation
    this.stopping = false
    this.notify()
  }
  /** frameBytes に 1 枚の容量の上限を渡すと、一時保存の上限に収まるように再生時間を短くする。 */
  async prepare(path, render, { analyze, frameBytes = 0, concurrency = () => 1 } = {}) {
    await this.discard()
    const generation = ++this.generation
    const controller = new AbortController()
    this.controller = controller
    this.state = 'preparing'
    this.progress = 0
    this.phase = analyze ? 'analysis' : 'frames'
    this.error = ''
    this.notify()
    this.operation = (async () => {
      let store
      const pending = []
      const rendering = new Set()
      const encoders = new Set()
      let turn = Promise.resolve()
      // フレームの計算を始め、圧縮した画像を返す。position は経路の中の位置で、容量の実測では渡さない。
      const begin = (frame, position) => {
        const rendered = Promise.resolve(render(frame, controller.signal, position))
        rendering.add(rendered)
        rendered.then(() => rendering.delete(rendered), () => {})
        const encoded = rendered.then((result) => result?.blob ?? result)
        encoders.add(encoded)
        encoded.then(() => encoders.delete(encoded), () => encoders.delete(encoded))
        return encoded
      }
      const measure = async (frames) => {
        const sizes = []
        for (const frame of frames) {
          checkSignal(controller.signal)
          const size = begin(frame).then((blob) => blob.size)
          // 失敗は、最後にまとめて受け取る。
          size.catch(() => {})
          sizes.push(size)
          while (rendering.size >= concurrency()) await Promise.race(rendering)
        }
        return Promise.all(sizes)
      }
      try {
        store = await this.createStore()
        checkSignal(controller.signal)
        if (analyze) {
          path = await analyze(controller.signal, (progress) => {
            checkSignal(controller.signal)
            this.progress = clamp(progress, 0, 1) * 10
            this.notify()
          })
          checkSignal(controller.signal)
          this.phase = 'frames'
          this.progress = 10
          this.notify()
        }
        if (frameBytes) {
          path = await fitAnimationPath(path, { budget: store.budget, frameBytes }, measure)
          checkSignal(controller.signal)
        }
        for (let i = 0; i < path.count; i++) {
          checkSignal(controller.signal)
          // 計算の途中や符号化を待つ間に、同時に計算できる枚数まで次のフレームを始める。
          // 計算済みの画像は上限の枚数までにとどめ、書き込み順を保つ。
          const encoded = begin(path.at(i), { path, index: i })
          // 書き込みは順番どおりに始め、完了は待たずに次を渡す。
          const saving = turn.then(async () => {
            const blob = await encoded
            checkSignal(controller.signal)
            return { saved: store.put(i, blob) }
          })
          turn = saving
          const written = saving.then(async ({ saved }) => {
            await saved
            checkSignal(controller.signal)
            this.progress = (analyze ? 10 : 0) + ((i + 1) / path.count) * (analyze ? 90 : 100)
            // finalize() が書き込み先を閉じて初めて、まとめたファイルが確定する。
            if (store.finalize && i === path.count - 1) this.progress = 99.9
            this.notify()
          })
          // GPU の実行中でも直ちにハンドラーを登録する。
          written.catch(() => {})
          pending.push(written)
          while (rendering.size >= concurrency()) await Promise.race(rendering)
          while (pending.length > concurrency()) await pending.shift()
        }
        await Promise.all(pending)
        checkSignal(controller.signal)
        await store.finalize?.()
        checkSignal(controller.signal)
        this.progress = 100
        if (generation !== this.generation) throw aborted()
        this.store = store
        this.path = path
        store = null
        this.state = 'ready'
      } catch (error) {
        controller.abort(aborted())
        this.state = 'idle'
        this.progress = 0
        this.reportError(error)
      } finally {
        // 停止時や失敗時も画像の符号化と書き込みが終了してから、データや描画バッファを解放する。
        await Promise.allSettled(rendering)
        await Promise.allSettled(pending)
        await Promise.allSettled(encoders)
        this.phase = ''
        if (store)
          await store.dispose().catch((error) => {
            this.reportError(error, 'cleanup')
          })
        this.notify()
      }
    })()
    await this.operation
  }
  /** 位置の操作中は時間を進めない。index を渡すと、そのフレームを表示する。再生中でなければ false を返す。 */
  hold(index = null) {
    if (!this.playback || this.controller.signal.aborted) return false
    this.playback.held = true
    if (index !== null) this.playback.target = index
    this.playback.wake()
    return true
  }
  /** 位置の操作を終える。再生中に始めた操作なら、その位置から再生を続ける。 */
  release() {
    if (!this.playback) return
    this.playback.held = false
    this.playback.wake()
  }
  /** 止めた状態で位置だけを操作しているか。 */
  get scrubbing() {
    return !!this.playback?.scrub
  }
  // 止めた位置から続け、終点まで表示した後は最初から始める。scrub では時間を進めず、release までに指定された位置だけを表示する。
  async play(display, { start = this.position < this.path?.count - 1 ? this.position : 0, scrub = false } = {}) {
    if (this.busy || !this.store || !this.path) return
    const generation = ++this.generation
    const controller = new AbortController()
    this.controller = controller
    const playback = { target: start, held: scrub, scrub, wake() {} }
    this.playback = playback
    this.state = 'playing'
    this.error = ''
    this.notify()
    this.operation = (async () => {
      const { store, path } = this, interval = 1000 / path.fps
      const decoding = []
      let current
      let failed = false
      let room = 2
      let i = start
      // 次に表示する時刻。位置を変えた後は null にし、表示してから数え直す。
      let due = null
      const running = () => !playback.held && !scrub
      const decodeFrom = (first, count) => {
        while (decoding.length < count && first + decoding.length < path.count) {
          const image = store.get(first + decoding.length).then((blob) => this.decode(blob))
          // 失敗は、そのフレームを表示する順番が来たときに扱う。
          image.catch(() => {})
          decoding.push(image)
        }
      }
      const closeDecoded = async () => {
        for (const { value } of await Promise.allSettled(decoding.splice(0))) value?.close()
      }
      try {
        while (i < path.count) {
          if (playback.target !== null) {
            i = playback.target
            playback.target = null
            due = null
            await closeDecoded()
          }
          decodeFrom(i, running() ? room : 1)
          current = await decoding.shift()
          if (controller.signal.aborted || generation !== this.generation) break
          if (due !== null) {
            // 予定の時刻から数え、タイマーや描画の遅れを積み重ねない。大きく遅れたときは、取り戻すのを 1 枚分までにする。
            due = Math.max(due + interval, performance.now() - interval)
            await this.wait(Math.max(0, due - performance.now()))
            if (controller.signal.aborted) break
          } else if (running()) {
            // 先の画像をそろえてから時刻を数え始め、最初の数枚で遅れないようにする。
            room = decodedImageCount(current.width, current.height)
            decodeFrom(i + 1, room - 1)
            await Promise.allSettled(decoding)
            if (controller.signal.aborted) break
          }
          this.position = i
          display(current, path.at(i))
          current.close()
          current = null
          due ??= performance.now()
          i++
          while (playback.held && playback.target === null && !controller.signal.aborted) {
            due = null
            await new Promise((resolve) => { playback.wake = resolve })
          }
          if (controller.signal.aborted) break
          // 終点でも、操作で指定された位置があれば続ける。
          if (playback.target !== null) i = playback.target
          else if (scrub) break
        }
      } catch (error) {
        if (error.name !== 'AbortError') {
          this.reportError(error, 'play')
          failed = true
        }
      } finally {
        this.playback = null
        current?.close()
        await closeDecoded()
        if (failed) {
          const store = this.store
          this.store = null
          this.path = null
          this.progress = 0
          this.position = 0
          await store?.dispose().catch((error) => {
            this.reportError(error, 'cleanup')
          })
        }
        this.state = this.store ? 'ready' : 'idle'
        this.notify()
      }
    })()
    await this.operation
  }
  /** 準備済みのフレームを encode に渡し、作られたファイルを返す。中止や失敗では null を返し、フレームは残す。 */
  async save(encode) {
    if (this.busy || !this.store || !this.path) return null
    this.generation++
    const controller = new AbortController()
    this.controller = controller
    this.state = 'saving'
    this.progress = 0
    this.error = ''
    this.notify()
    const { store, path } = this
    let file = null
    this.operation = (async () => {
      try {
        file = await encode(
          { count: path.count, fps: path.fps, image: (index) => store.get(index).then((blob) => this.decode(blob)) },
          controller.signal,
          (progress) => {
            this.progress = clamp(progress, 0, 1) * 100
            this.notify()
          },
        )
      } catch (error) {
        this.reportError(error, 'save')
      } finally {
        this.state = 'ready'
        this.progress = 100
        this.notify()
      }
    })()
    await this.operation
    return file
  }
}

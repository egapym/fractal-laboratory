/**
 * @author Bert Baron
 * @modified
 */

import {
  AnimationStore, PreparedAnimation, analyzeAnimationPath, automaticAnimationSeconds, createAnimationPath,
  resolveAnimationMinimum,
} from './animation.mjs'
import { animationWorkerCount } from './animationFramePool.mjs'
import { AnimationGpuSession } from './animationGpuSession.mjs'
import { AnimationBuddhabrotSession } from './animationBuddhabrotSession.mjs'
import { encodeAnimationVideo } from './animationVideo.mjs'
import { BuddhabrotRunner, createBuddhaRunner, prepareBuddhabrotWorkers } from './buddhabrot.mjs'
import { getBuddhabrotFrameTransform } from './buddhabrotRealtime.mjs'
import { BuddhabrotContinuousRunner, CONTINUOUS_SAMPLES } from './buddhabrotContinuous.mjs'
import { canExtendBuddhabrot } from './buddhabrotDeltaGpu.mjs'
import { FixedBuddhabrotSamples, fixedBuddhabrotView, getInitialBuddhabrotSamplingRange } from './buddhabrotSampling.mjs'
import { BUDDHA_DEFAULT_BRIGHTNESS, BUDDHA_DEFAULT_GAMMA } from './buddhabrotExposure.mjs'
import { CpuDensityColorMap, mapBuddhabrotFrame } from './buddhabrotCpuColorMap.mjs'
import { BUDDHABROT_GPU_PREVIEW_INTERVAL_MS, DEFAULT_RENDER_POINT_BATCH_SIZE, getBuddhabrotRenderDelay, getRenderPointBatchLimit, MAX_SAMPLE_ITERATIONS, normalizeRenderPointBatchSize } from './buddhabrotRenderConfig.mjs'
import {
  BUDDHA_PALETTES, CUSTOM_BUDDHA_PALETTE, DEFAULT_BUDDHA_COLORS,
  buildBuddhaStops, getBuddhaPalette, setCustomBuddhaColors,
} from './buddhaPalettes.mjs'
import { compileIterationFunction, getIterationHistoryRequirements, MAX_DYNAMIC_HISTORY, getQuadraticOrbitVariant, isConvergenceIteration, stepIterationNumber, usesIterationHistory } from './customFunctionParser.mjs'
import { bitLength, decimalExponent, fxpToDecimalString, longScientific, parseDecimalString, parseLongDecimal } from './decimalText.mjs'
import { fixedOverlayOrbit, orbitProjection } from './customOrbitOverlay.mjs'
import { canRenderTiaGpu } from './orbitTiaWebGPU.mjs'
import { deltaProgram } from './customPerturbation.mjs'
import { coilShown, LEAST_BITS, rememberCoil } from './coiledOrbit.mjs'
import { canPerturbOnGpu, canUseDeepOrbits, iterationLimit, MAX_REFERENCE_LENGTH, needsCustomDeepZoom } from './customDeepZoom.mjs'
import { checkInputLimit, clearLimitError, initInputLimits, log2Of } from './inputLimits.mjs'
import { readSettingsControls, writeSettingsControls, encodeSettings, decodePermalinkSettings, readLinkParams, writeLinkParams, MAX_LINK_SCALE } from './settingsState.mjs'
import { trackSiteEvent } from './site-analytics.mjs'
import { translate as t } from './site-i18n.mjs'
import { initPaletteEditor, paletteEdits, waveSettings } from './paletteEditor.mjs'
import { functionPresets } from './functionPresets.mjs'
import * as fxp from './fxp.mjs'
import * as mcgpu from './mandelbrotCustomWebGPU.mjs'
import * as mgpu from './mandelbrotWebGPU.mjs'
import { drawOrbitPeriodLabels } from './orbitPeriodLabels.mjs'
import { canRenderOrbitPeriodWebGPU } from './orbitPeriodWebGPU.mjs'
import { TRAP_MODE, TRAP_SHAPE } from './orbitTrap.mjs'
import { OrbitTrapWebGPU } from './orbitTrapBitmapWebGPU.mjs'
import * as palette from './palette.js'
import { BAILOUT_SMOOTH, coordinateMask, juliaMask, mandelbrot_high_precision } from './sharedCalculations.mjs'
import { compileIterationToWGSL } from './wgslCompiler.mjs'
import { WorkerContext } from './workerContext.mjs'
import { createWorkerFrom, mandelbrotWorkerScript } from './workerLoader.mjs'
import { iterationsFor, longestPeriod, MiniCopyFinder } from './miniCopies.mjs'

let preparedAnimation = null
let preparedBuddhabrotParams = null
let animationInvalidation = null
let animationUiPending = false
// 生成した終点と、最後に再生したアニメーションの終点。後者は再生前の表示位置として、フレームを破棄した後も残す。
let preparedAnimationView = null
let animationReturnView = null
let animationSetupGeneration = 0
let animationRedrawAfterStop = false
// 再生位置のスライダーを操作している間は true。
let animationSeeking = false
let animationSeekIndex = 0

// ============================================================================
// ユーティリティ: trapSpecのキャッシュキー生成
// bitmapData (Uint8ClampedArray) は JSON 化が重いため除外し、
// bitmapVersion カウンタで変更を検知する。
// ============================================================================

/**
 * TrapSpec から比較用キャッシュキーを生成する。
 * bitmapData は大きすぎるため除外し、bitmapVersion を使って変更を検知する。
 * @param {Object|null} trapSpec
 * @returns {string}
 */
function _trapSpecKey(trapSpec) {
  if (!trapSpec) return 'null'
  const { bitmapData, ...rest } = trapSpec
  return JSON.stringify(rest)
}

let lastDirectGpuFormula
function supportsGpuIterationFunction(iterationFunction, maxIter = 1000) {
  if (lastDirectGpuFormula && lastDirectGpuFormula.expression === iterationFunction && lastDirectGpuFormula.maxIter === maxIter) return lastDirectGpuFormula.supported
  const history = getIterationHistoryRequirements(iterationFunction, maxIter)
  let supported = history.supportedOnGpu
  if (supported) {
    try {
      compileIterationToWGSL(iterationFunction ?? 'z^2 + c', { orbitHistory: !!history.historySize })
    } catch {
      supported = false
    }
  }
  lastDirectGpuFormula = { expression: iterationFunction, maxIter, supported }
  return supported
}

// 深いズームの差分シェーダーは通常描画のスレッド別配列より長い履歴を扱える。
function supportsCustomGpuView(view) {
  return canUseGpuAtZoom(view) && canPerturbOnGpu(view) &&
    (supportsGpuIterationFunction(view.iterationFunction, view.max_iter) ||
      (view.max_iter > MAX_DYNAMIC_HISTORY && usesIterationHistory(view.iterationFunction) && needsCustomDeepZoom(view, true)))
}

function getCpuTileSize(view, supersampling) {
  // 比較的軽い周期描画はタイルをまとめ、配色の転送やタスクの受け渡しを減らす。
  // カスタム Julia の重い軌道は、小さなタイルのままワーカー間で細かく分散する。
  return view._periodRotation != null && (view.requiredPrecision ?? 0) <= 58 &&
    view.max_iter <= 1000 && supersampling <= 2 &&
    (view.fractalType !== 'julia-custom' || getQuadraticOrbitVariant(view.iterationFunction) != null)
    ? ORBIT_PERIOD_CPU_TILE_SIZE
    : SQUARE_SIZE
}

function _orbitTrapColorPatternId(paletteObj) {
  if (paletteObj?._colorPatternId) return paletteObj._colorPatternId
  if (paletteObj?.id === 'orbit_trap_tia' || paletteObj?.trapSpec?.mode === 'tia') {
    return palette.COLOR_PATTERN.TIA_TRIANGLE
  }
  return null
}

function _orbitTrapGpuRenderKey(paletteObj) {
  if (!paletteObj?.trapSpec) return 'null'
  const colorPatternId = _orbitTrapColorPatternId(paletteObj) ?? ''
  return `${_trapSpecKey(paletteObj.trapSpec)}|color:${colorPatternId}:${paletteObj.inSetColor}:${paletteObj.patternColors ?? ''}:${paletteObj.patternCycles ?? ''}`
}

/**
 * Orbit Trap の Bitmap Image プレビューをアスペクト比を保って描画する。
 * @param {HTMLCanvasElement} preview
 * @param {HTMLCanvasElement} sourceCanvas
 * @param {string|null} backgroundColor
 */
function _drawOrbitTrapBitmapPreview(preview, sourceCanvas, backgroundColor = null) {
  if (!preview || !sourceCanvas || sourceCanvas.width <= 0 || sourceCanvas.height <= 0) return

  const pCtx = preview.getContext('2d')
  if (!pCtx) return

  const previewW = preview.width
  const previewH = preview.height
  const scale = Math.min(previewW / sourceCanvas.width, previewH / sourceCanvas.height)
  const drawW = Math.max(1, Math.round(sourceCanvas.width * scale))
  const drawH = Math.max(1, Math.round(sourceCanvas.height * scale))
  const dx = Math.round((previewW - drawW) / 2)
  const dy = Math.round((previewH - drawH) / 2)

  pCtx.clearRect(0, 0, previewW, previewH)
  if (backgroundColor) {
    pCtx.fillStyle = backgroundColor
    pCtx.fillRect(0, 0, previewW, previewH)
  }
  pCtx.imageSmoothingEnabled = false
  pCtx.drawImage(sourceCanvas, 0, 0, sourceCanvas.width, sourceCanvas.height, dx, dy, drawW, drawH)
}

function _drawOrbitTrapBitmapPreviewFromImageData(
  preview,
  bitmapData,
  bitmapWidth,
  bitmapHeight,
  backgroundColor = null
) {
  if (!preview || !bitmapData || bitmapWidth <= 0 || bitmapHeight <= 0) return

  const tmpCanvas = document.createElement('canvas')
  tmpCanvas.width = bitmapWidth
  tmpCanvas.height = bitmapHeight
  const tmpCtx = tmpCanvas.getContext('2d')
  if (!tmpCtx) return

  const imgData = tmpCtx.createImageData(bitmapWidth, bitmapHeight)
  imgData.data.set(bitmapData)
  tmpCtx.putImageData(imgData, 0, 0)
  preview.classList.remove('d-none')
  _drawOrbitTrapBitmapPreview(preview, tmpCanvas, backgroundColor)
}

/**
 * #RRGGBB 形式の色コードへ正規化する。
 * @param {string} value
 * @returns {string|null}
 */
function _normalizeOrbitTrapColorCode(value) {
  const raw = String(value ?? '').trim()
  const color = /^[0-9a-fA-F]{6}$/.test(raw) ? `#${raw}` : raw
  if (!/^#[0-9a-fA-F]{6}$/.test(color)) return null
  return color.toUpperCase()
}

/**
 * Bitmap Image の背景色を trapSpec から取り出す。
 * @param {Object|null} spec
 * @returns {string}
 */
function _getOrbitTrapBitmapBackgroundColor(spec) {
  return _normalizeOrbitTrapColorCode(spec?.bitmapBackgroundColor) ?? palette.DEFAULT_BITMAP_BACKGROUND_COLOR
}

/**
 * Bitmap Image 背景色の picker 入力を同期する。
 * @param {string} color
 */
function _syncOrbitTrapBitmapBackgroundInputs(color) {
  const normalized = _normalizeOrbitTrapColorCode(color) ?? palette.DEFAULT_BITMAP_BACKGROUND_COLOR
  const picker = document.getElementById('ot-bitmap-bg-color')
  if (picker) picker.value = normalized.toLowerCase()
}

function _loadImageFromSrc(src) {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error('Could not load the image.'))
    img.src = src
  })
}

const MAX_BITMAP_FILE_SIZE = 16 * 1024 * 1024
const MAX_BITMAP_DIMENSION = 4096
const MAX_BITMAP_PIXELS = 8 * 1024 * 1024

function _buildOrbitTrapBitmapRecordFromImage(img) {
  const w = img.naturalWidth
  const h = img.naturalHeight
  if (!w || !h || w > MAX_BITMAP_DIMENSION || h > MAX_BITMAP_DIMENSION || w * h > MAX_BITMAP_PIXELS) {
    throw new Error('Choose an image with at most 4096 pixels per side and 8,388,608 pixels in total.')
  }
  const tmpCanvas = document.createElement('canvas')
  tmpCanvas.width = w
  tmpCanvas.height = h
  const ctx = tmpCanvas.getContext('2d')
  if (!ctx) {
    throw new Error('ビットマップ画像の描画コンテキスト取得に失敗しました')
  }

  // Bitmap Image は読み込み時に左右反転して保持する。
  ctx.save()
  ctx.translate(w, 0)
  ctx.scale(-1, 1)
  ctx.drawImage(img, 0, 0, w, h)
  ctx.restore()

  const imageData = ctx.getImageData(0, 0, w, h)
  return {
    bitmapData: new Uint8ClampedArray(imageData.data),
    bitmapWidth: w,
    bitmapHeight: h,
    bitmapVersion: Date.now(),
  }
}

async function _loadOrbitTrapBitmapRecordFromBlob(blob) {
  if (blob.size > MAX_BITMAP_FILE_SIZE) throw new Error('Choose an image smaller than 16 MiB.')
  const url = URL.createObjectURL(blob)
  try {
    const img = await _loadImageFromSrc(url)
    return _buildOrbitTrapBitmapRecordFromImage(img)
  } finally {
    URL.revokeObjectURL(url)
  }
}

function _applyOrbitTrapBitmapRecord(customPalette, bitmapRecord) {
  if (!customPalette || !bitmapRecord?.bitmapData || bitmapRecord.bitmapWidth <= 0 || bitmapRecord.bitmapHeight <= 0) {
    return false
  }

  const appliedBitmapData = new Uint8ClampedArray(bitmapRecord.bitmapData)
  customPalette.updateTrapSpec({
    bitmapData: appliedBitmapData,
    bitmapWidth: bitmapRecord.bitmapWidth,
    bitmapHeight: bitmapRecord.bitmapHeight,
    bitmapVersion: bitmapRecord.bitmapVersion ?? Date.now(),
  })

  const preview = document.getElementById('ot-bitmap-preview')
  if (preview) {
    preview.classList.remove('d-none')
    _drawOrbitTrapBitmapPreviewFromImageData(
      preview,
      appliedBitmapData,
      bitmapRecord.bitmapWidth,
      bitmapRecord.bitmapHeight,
      _getOrbitTrapBitmapBackgroundColor(customPalette.trapSpec)
    )
  }

  return true
}

// ============================================================================

/**
 * Orbit trap 設定を UI コントロールに反映するヘルパー。
 * パラメータはパーマリンクから復元したオブジェクトを想定し、
 * bitmapData は扱わない。colorPattern が渡されれば対応入力も切り替える。
 *
 * @param {Object} spec  - 保存された TrapSpec
 * @param {string} [colorPatternId] - COLOR_PATTERN 値
 */
function _applyOrbitTrapSpecToUI(spec) {
  if (!spec) return
  const el = (id) => document.getElementById(id)
  const set = (id, v) => {
    const e = el(id)
    if (e) e.value = String(v)
  }

  if (el('ot-shape')) set('ot-shape', spec.shape || 'ring')
  if (el('ot-mode')) set('ot-mode', spec.mode || 'distance_closest')
  if (el('ot-size')) set('ot-size', spec.size != null ? spec.size : 0.5)
  if (el('ot-angle')) {
    let deg = spec.angle != null ? (spec.angle * 180) / Math.PI : 0
    // 1e-15 の誤差表示を避けるため丸める
    deg = Math.round(deg * 1e6) / 1e6
    set('ot-angle', deg)
  }
  if (el('ot-tx')) set('ot-tx', spec.tx != null ? spec.tx : 0)
  // 内部 ty はスクリーン Y 軸（下=正）なので UI 表示では符号を反転する（上=正の虚数）
  if (el('ot-ty')) set('ot-ty', spec.ty != null ? -spec.ty : 0)
  if (el('ot-threshold')) {
    const thr = spec.threshold == null || spec.threshold === Infinity ? 0 : spec.threshold
    set('ot-threshold', thr)
  }
  if (el('ot-start-iter')) set('ot-start-iter', spec.startIter != null ? spec.startIter : 0)
  if (el('ot-capture-step')) set('ot-capture-step', spec.captureStep != null ? spec.captureStep : 1)
  paletteComponent.editor.syncTrap()
  _syncOrbitTrapBitmapBackgroundInputs(_getOrbitTrapBitmapBackgroundColor(spec))

  // 一部 UI は shape/mode 依存で隠されている可能性があるため再表示
  paletteComponent._syncOrbitTrapCycleInputs()
  paletteComponent._updateOrbitTrapModeVisibility()
}

// ============================================================================
// 定数
// ============================================================================

const SQUARE_SIZE = 16 // 偶数である必要がある。全画面タスク時は -1
const ORBIT_PERIOD_CPU_TILE_SIZE = 32
const CPU_BATCH_SIZE = 4
const DEFAULT_ITERATIONS = 1000
const DEFAULT_FRACTAL_TYPE = 'mandelbrot'
const DEFAULT_ITERATION_FUNCTION = 'z^2 + c'
const DEFAULT_FRACTAL_PRESET_VALUE = 'preset:0'
const DEFAULT_WORKER_COUNT = Math.max(1, navigator.hardwareConcurrency || 4)

const MIN_PIXEL_SIZE = 1
const MAX_PIXEL_SIZE = 16
// 通常の倍率では float32 の GPU 直接描画の方が高速。
// この倍率を超えると細部を保つために Mandelbrot の摂動描画が必要になる。
const MANDELBROT_DIRECT_GPU_MAX_ZOOM = fxp.fromNumber(1.0e5)
const ORBIT_MAX_RELIABLE_ZOOM = fxp.fromNumber(1.0e14)
const IOS_ORBIT_LINE_PATH_MAX_RELIABLE_ZOOM = fxp.fromNumber(1.0e7)

// アニメーションと時間まわりの定数
const ANIMATION_CONSTANTS = {
  REDRAW_COOLDOWN: 500, // パーマリンク更新前の待機時間（ms）
  BUDDHA_REDRAW_DEBOUNCE: 16, // 待機時間（60fps で約 1 フレーム）
}

const PROGRESS_INDICATOR_CONSTANTS = {
  MIN_HIDDEN_INTERVAL_MS: 500,
  UPDATE_INTERVAL_MS: 100,
  // 間隔の空いたホイール操作も、ひと続きの操作として扱う。
  QUIET_MS: 400,
}

// 精度と計算まわりの定数
const PRECISION_CONSTANTS = {
  MIN_GPU_PRECISION: 64,
  MIN_CPU_PRECISION: 58,
  PRECISION_MARGIN: 5,
  DECIMAL_STRING_PRECISION: 30,
}

// リセットボタンで使う UI の既定値
const UI_DEFAULTS = {
  paletteDensity: 1,
  paletteRotate: 0,
  buddhaBrightness: BUDDHA_DEFAULT_BRIGHTNESS,
  buddhaGamma: BUDDHA_DEFAULT_GAMMA,
  buddhaRenderSpeed: 0,
  buddhaPointBatchSize: DEFAULT_RENDER_POINT_BATCH_SIZE,
}

const EMBEDDED_MODE = document.documentElement.classList.contains('embedded-mode')
const EMBEDDED_INITIAL_ZOOM_CORRECTION = {
  standardAspect: 4 / 3,
  standardFactor: 1,
  narrowAspect: 430 / 932,
  narrowFactor: 1.3,
  minFactor: 0.7,
  maxFactor: 2,
}
const INVERT_SCROLL_QUERY_KEY = 'invertScroll'

function clampNumber(value, min, max) {
  return Math.max(min, Math.min(max, value))
}

// 縮小では整数部の桁数が増えない。相対精度を保つため、倍率の先頭の小数ゼロを別に数える。
function zoomOutBits(zoom) {
  return zoom.bigInt > 0n && zoom.bigIntValue() === 0n ? zoom.scale - bitLength(zoom.bigInt) + 1 : 0
}

// 倍率に幅を掛けた値のビット数。極端な倍率では全桁どうしの掛け算に時間がかかるので、整数の幅はそのまま掛ける。
function zoomBits(zoom, width) {
  const scaled = Number.isInteger(width) ? new fxp.FxP(zoom.bigInt * BigInt(width), zoom.scale) : zoom.multiply(fxp.fromNumber(width, zoom.scale))
  return scaled.bits()
}

function zoomOutPrecision(zoom, precision) {
  return Math.max(precision, zoomOutBits(zoom) + 48)
}

// 座標の入力欄に表示する小数の上限桁数。これより深い画角では、表示から元の中心へは戻せない。
const MAX_COORDINATE_DIGITS = 100_000
// 長い反復を保つ共有リンクの、倍率の下限（二進の桁数）。幅が 256 画素以上なら、手順の数に上限のある描画で扱う画角になる。
const MIN_LONG_LINK_ZOOM = 16

function canRepresentZoom(zoom, width, height, center) {
  if (zoom.bigInt <= 0n) return false
  // 拡大時は従来どおり、Number へ戻らない高精度経路を使える。
  if (zoom.bigIntValue() > 0n) return true
  const value = zoom.withScale(zoomOutPrecision(zoom, 64)).toNumber()
  const halfWidth = 2 / value, halfHeight = halfWidth * (height > 0 && width > 0 ? height / width : 1)
  // Worker はタイルの座標を求める途中で画角とピクセル番号を掛ける。
  // 粗いプレビューの端数も含め、その途中計算まで有限である倍率を受け付ける。
  const pixelExtent = Math.max(width || 1, height || 1) + MAX_PIXEL_SIZE
  if (!(value > 0 && Number.isFinite(2 * Math.max(halfWidth, halfHeight) * pixelExtent))) return false
  return !center || (Number.isFinite(Math.abs(center[0].toNumber()) + halfWidth) &&
    Number.isFinite(Math.abs(center[1].toNumber()) + halfHeight))
}

// f32 に収まらない広い画角は、倍率を制限するのではなく CPU で描画する。
function canUseGpuAtZoom(view) {
  if (view.zoom.bigIntValue() > 0n) return true
  const value = view.zoom.toNumber()
  const halfWidth = 2 / value
  const halfHeight = halfWidth * (view.width > 0 && view.height > 0 ? view.height / view.width : 1)
  return Number.isFinite(Math.fround(2 * Math.max(halfWidth, halfHeight))) &&
    Number.isFinite(Math.fround(Math.abs(view.center[0].toNumber()) + halfWidth)) &&
    Number.isFinite(Math.fround(Math.abs(view.center[1].toNumber()) + halfHeight))
}

function scaledCanvasZoom(zoom, factor, precision, width, height) {
  if (!(factor > 0 && Number.isFinite(factor))) return null
  const extra = Math.max(0, Math.ceil(-Math.log2(factor)))
  const p = Math.max(zoom.scale, precision, zoomOutBits(zoom) + extra + 48)
  // ごく小さい係数は Number の整数化が0にならないよう、指数を分けて掛ける。
  const exponent = extra > 970 ? Math.min(extra, 1023) : 0
  const scaled = zoom.withScale(p).multiply(fxp.fromNumber(factor * 2 ** exponent, p))
  const candidate = exponent ? new fxp.FxP(scaled.bigInt >> BigInt(exponent), p) : scaled
  return canRepresentZoom(candidate, width, height) ? candidate : null
}

function shouldUseDirectMandelbrotGpu(renderer) {
  if (renderer?.fractalType !== 'mandelbrot' || !renderer?.mandelbrotCustomGpu?.available || !canUseGpuAtZoom(renderer)) return false
  if (!renderer.zoom.withScale(MANDELBROT_DIRECT_GPU_MAX_ZOOM.scale).leq(MANDELBROT_DIRECT_GPU_MAX_ZOOM)) {
    return false
  }

  // 直接描画は約 1,677 万反復で打ち切る。それより長い反復は、参照に沿って進める経路に任せる。
  if (renderer.max_iter > MAX_REFERENCE_LENGTH && renderer.requiredPrecision > 27) return false

  const zoom = renderer.zoom.toNumber()
  const width = renderer.width || renderer.canvas?.width || 0
  const height = renderer.height || renderer.canvas?.height || 0
  if (!Number.isFinite(zoom) || zoom <= 0 || width <= 0 || height <= 0) return false

  // 直接描画のシェーダーは座標を float32 で受け取る。表示域全体で隣接画素を区別できる間だけ使い、それ以上の倍率では摂動描画で細部を保つ。
  const pixelStep = 4 / (zoom * width)
  const halfWidth = 2 / zoom
  const halfHeight = (2 * height) / (zoom * width)
  const centerRe = renderer.center[0].toNumber()
  const centerIm = renderer.center[1].toNumber()
  const edges = [centerRe - halfWidth, centerRe + halfWidth, centerIm - halfHeight, centerIm + halfHeight]
  // 端の一点を丸めて比べると、float32 の間隔より細かい画素でも、丸めの境目をまたいだだけで区別できると誤る。
  return edges.every((edge) => pixelStep >= 2 ** (Math.floor(Math.log2(Math.abs(edge))) - 23))
}

function getBooleanQueryParam(key, defaultValue = false) {
  try {
    const raw = new URL(window.location.href).searchParams.get(key)
    if (raw == null) return defaultValue

    const normalized = raw.trim().toLowerCase()
    if (normalized === 'true') return true
    if (normalized === 'false') return false
  } catch (e) {
    console.warn(`クエリパラメータ ${key} の解析に失敗しました:`, e)
  }
  return defaultValue
}

const INVERT_SCROLL = getBooleanQueryParam(INVERT_SCROLL_QUERY_KEY)

function getEmbeddedViewportAspectRatio() {
  const width = window.innerWidth || document.documentElement?.clientWidth || 0
  const height = window.innerHeight || document.documentElement?.clientHeight || 0
  if (!(width > 0 && height > 0)) return EMBEDDED_INITIAL_ZOOM_CORRECTION.standardAspect
  return width / height
}

function getEmbeddedInitialZoomFactor() {
  if (!EMBEDDED_MODE) return 1

  const { standardAspect, standardFactor, narrowAspect, narrowFactor, minFactor, maxFactor } =
    EMBEDDED_INITIAL_ZOOM_CORRECTION
  const aspect = getEmbeddedViewportAspectRatio()
  const narrowness = (standardAspect - aspect) / (standardAspect - narrowAspect)
  const factor = standardFactor + narrowness * (narrowFactor - standardFactor)
  return clampNumber(factor, minFactor, maxFactor)
}

function applyEmbeddedInitialZoomCorrection(zoom) {
  if (!EMBEDDED_MODE) return zoom

  const scale = Number.isFinite(zoom?.scale) ? zoom.scale : 60
  const normalizedZoom = zoom.withScale(scale)
  return normalizedZoom.multiply(fxp.fromNumber(getEmbeddedInitialZoomFactor(), scale))
}

function getInitialFractalZoom(scale = 60, zoom = 1) {
  return applyEmbeddedInitialZoomCorrection(fxp.fromNumber(zoom, scale))
}

function getPresetCenter(preset) {
  // プリセットの虚部は上が正なので、内部座標に変換するときに符号を反転する。
  return [fxp.fromNumber(preset?.coordX ?? 0), fxp.fromNumber(-(preset?.coordY ?? 0))]
}

// ============================================================================
// DOM 要素キャッシュ
// ============================================================================

// DOM 要素をまとめて保持し、参照を安定させる
const DOM = {
  app: document.getElementById('app'),
  iterations: document.getElementById('max-iterations'),
  fullScreenButton: document.getElementById('fullscreen'),
  smoothToggle: document.getElementById('smooth'),
  resetButton: document.getElementById('reset'),
  gpuToggle: document.getElementById('gpu'),
  supersamplingToggle: document.getElementById('supersampling'),
  fractalTypeSelect: document.getElementById('fractalType'),
  iterationFunctionInput: document.getElementById('iterationFunction'),
  z0Components: document.getElementById('z0-components'),
  z0Real: document.getElementById('z0-real'),
  z0Imag: document.getElementById('z0-imag'),
  escapeRadius: document.getElementById('escape-radius'),
  buddha: {
    toggle: document.getElementById('buddha-toggle'),
    iterations: document.getElementById('buddha-iterations'),
    palette: document.getElementById('buddha-palette'),
    gpu: document.getElementById('buddha-gpu'),
    continuous: document.getElementById('buddha-continuous'),
    fixedSamples: document.getElementById('buddha-fixed-samples'),
    regenerateSeed: document.getElementById('buddha-regenerate-seed'),
    brightness: document.getElementById('buddha-brightness'),
    gamma: document.getElementById('buddha-gamma'),
    renderSpeed: document.getElementById('buddha-draw-speed'),
    pointBatchSize: document.getElementById('buddha-point-batch-size'),
    render: document.getElementById('buddha-render'),
    mode: document.getElementById('buddhaMode'),
    bandMode: document.getElementById('buddha-bandmode'),
    samplingRange: document.getElementById('buddha-sampling-range'),
  },
  palette: {
    density: document.getElementById('palette-density'),
    rotate: document.getElementById('palette-rotate'),
  },
  coords: {
    x: document.getElementById('coordX'),
    y: document.getElementById('coordY'),
    zoom: document.getElementById('coordZoom'),
    apply: document.getElementById('applyCoords'),
  },
}

// 反復関数に現在エラー表示が出ているかを保持する
let iterationFunctionHasError = false

// DOM 操作用ユーティリティ
const DOMHelpers = {
  /**
   * 反復関数入力のエラー表示を切り替える
   */
  setIterationFunctionError(hasError) {
    try {
      const label = document.querySelector("label[for='iterationFunction']")
      const input = DOM.iterationFunctionInput

      if (!label) return

      if (hasError) {
        label.classList.add('text-danger')
        input?.classList.add('is-invalid')
        iterationFunctionHasError = true
      } else {
        label.classList.remove('text-danger')
        input?.classList.remove('is-invalid')
        iterationFunctionHasError = false
      }
    } catch (e) {
      console.warn('Error toggling iteration function error state:', e)
    }
  },

  /**
   * 要素の値を安全に取得し、なければ既定値を返す
   */
  getElementValue(element, defaultValue = '') {
    return element?.value ?? defaultValue
  },

  /**
   * 要素の値を安全に設定する
   */
  setElementValue(element, value) {
    if (element) {
      element.value = String(value)
    }
  },

  /**
   * 要素の disabled 状態を切り替える
   */
  setDisabled(element, disabled) {
    if (element) {
      element.disabled = disabled
    }
  },
}

// 後方互換のために残している旧関数
function setIterationFunctionLabelError(on) {
  DOMHelpers.setIterationFunctionError(on)
}

/**
 * エラーメッセージ補助
 */
const ErrorHelpers = {
  /**
   * ログ出力用にエラーを整形する
   */
  format(error) {
    return error?.message ? error.message : String(error)
  },

  /**
   * 文脈付きで安全に console.warn する
   */
  warn(context, error) {
    console.warn(context, this.format(error))
  },

  /**
   * 文脈付きで安全に console.error する
   */
  error(context, error) {
    console.error(context, this.format(error))
  },
}

/**
 * コントロールを既定値へ戻す
 * @param {string} id - 要素 ID
 * @param {any} defaultValue - 設定する既定値
 */
function resetControlToDefault(id, defaultValue) {
  try {
    const el = document.getElementById(id)
    if (!el) return
    // 通常入力なら value を設定する
    el.value = String(defaultValue)
    const output = document.getElementById(`${id}-value`)
    if (output) output.textContent = el.value
  } catch (e) {
    console.warn(`Error resetting control ${id}:`, e)
  }
}

/**
 * 既定値を適用し、必要な再描画を行う
 * @param {string} controlId - 対象コントロール ID
 * @param {any} defaultValue - 適用する既定値
 * @param {Object} options - 任意設定
 * @param {Function} options.onApply - 適用後のコールバック
 */
function applyDefaultAndRefresh(controlId, defaultValue, options = {}) {
  resetControlToDefault(controlId, defaultValue)

  try {
    // 必要なら追加処理を実行する
    options.onApply?.(defaultValue)

    // Buddhabrot の状態に応じて再描画方法を切り替える
    if (BuddhabrotState.active || buddhaPreservedDisplay || BuddhabrotState.isViewEnabled()) {
      scheduleBuddhaRedraw()
    } else {
      redraw()
    }
  } catch (e) {
    console.warn(`Error applying default for ${controlId}:`, e)
  }
}

// ============================================================================
// ワーカーとフラクタル描画クラス
// ============================================================================

class MyWorker {
  constructor(taskqueue, resulthandler, errorHandler) {
    this.taskqueue = taskqueue
    this.resulthandler = resulthandler
    this.errorHandler = errorHandler
    // キャッシュ済み Blob URL からワーカーを作り、読み込みを使い回す。
    // 実体のワーカー準備が終わるまでは一時キューへ積んで待たせる。
    this.workerReady = false
    this._pendingMessages = []
    this.worker = null
    createWorkerFrom(mandelbrotWorkerScript, { type: 'module' })
      .then((w) => {
        this.worker = w
        this.worker.onmessage = (msg) => {
          // ワーカーのエラー通知は受けるが、結果処理自体は継続する
          if (msg.data.type === 'error') {
            if (this.errorHandler) {
              this.errorHandler(msg.data.message)
            }
          } else {
            this.onAnswer(msg.data)
          }
        }
        this.workerReady = true
        // 溜めていたメッセージを流す
        for (const m of this._pendingMessages) this.worker.postMessage(m)
        this._pendingMessages = []
      })
      .catch((e) => {
        console.error('Failed to create worker:', e)
        if (this.errorHandler) this.errorHandler(e?.message ? e.message : String(e))
      })
    this.busy = false
  }

  pickTask() {
    if (!this.busy && this.taskqueue.length > 0) {
      this.busy = true
      const first = this.taskqueue.pop()
      const tasks = [first]
      // タイルごとの座標計算を保ち、メッセージをまとめて送る。
      // 重いタイルは個別に処理し、描画結果の反映や中断を遅らせない。
      const batchSize =
        (first.fractalType === 'mandelbrot' && first.requiredPrecision > 58) ||
        first.maxIter > 4000 ||
        first.supersampling > 2
          ? 1
          : CPU_BATCH_SIZE
      while (tasks.length < batchSize && this.taskqueue.length > 0) {
        const next = this.taskqueue[this.taskqueue.length - 1]
        if (next.jobToken !== first.jobToken) break
        tasks.push(this.taskqueue.pop())
      }
      let trapSpec
      if (first.trapSpec) {
        const key = _trapSpecKey(first.trapSpec)
        if (key !== this._trapKey || first.trapSpec.bitmapData !== this._trapBitmap) {
          trapSpec = first.trapSpec
          this._trapKey = key
          this._trapBitmap = first.trapSpec.bitmapData
        }
      }
      // 同じジョブのタイルは位置と大きさだけが異なる。共通の設定を1回だけ送り、
      // 応答にもタスクを含めず、メインスレッドでの複製と復元を減らす。
      this._activeTasks = tasks
      const msg = {
        type: 'batch',
        trapSpec,
        shared: { ...first, trapSpec: undefined, useTrap: !!first.trapSpec },
        tasks: tasks.map(({ taskNumber, xOffset, yOffset, w, h }) => ({ taskNumber, xOffset, yOffset, w, h })),
      }
      if (this.workerReady && this.worker) {
        this.worker.postMessage(msg)
      } else {
        // ワーカー準備完了まではキューへ積む
        this._pendingMessages.push(msg)
      }
    }
  }

  borrowForPeriodRefinement() {
    if (this.busy || !this.workerReady) return null
    const worker = this.worker
    const { onmessage, onerror, onmessageerror } = worker
    this.busy = true
    return {
      worker,
      release: () => {
        worker.onmessage = onmessage
        worker.onerror = onerror
        worker.onmessageerror = onmessageerror
        this.busy = false
        this.pickTask()
      },
    }
  }

  onAnswer(answer) {
    if (answer.type === 'batch-answer') {
      const tasks = this._activeTasks
      this._activeTasks = null
      answer.answers.forEach((result, i) => {
        result.task = tasks[i]
        this.resulthandler(result)
      })
    } else {
      this.resulthandler(answer)
    }
    this.busy = false
    this.pickTask()
  }
}

class Mandelbrot {
  constructor(canvas, progress, paletteComponent) {
    this.canvas = canvas
    this.progress = progress
    this.taskqueue = []
    this.workers = []
    this.shownErrors = new Set() // 表示済みのエラーメッセージを記録する
    const workerCount = DEFAULT_WORKER_COUNT
    for (let i = 0; i < workerCount; i++) {
      const worker = new MyWorker(
        this.taskqueue,
        (result) => {
          this.onResult(result)
        },
        (errorMessage) => {
          this.handleWorkerError(errorMessage)
        },
      )
      this.workers.push(worker)
    }

    this.mandelbrotGpu = new mgpu.MandelbrotWebGPU(this, new WorkerContext(), (error) => this.gpuErrorCallback(error))

    this.mandelbrotCustomGpu = new mcgpu.MandelbrotCustomWebGPU(this, new WorkerContext(), (error) =>
      this.gpuErrorCallback(error),
    )
    this.orbitTrapGpu = new OrbitTrapWebGPU((error) => this.gpuErrorCallback(error))

    this.zoom = getInitialFractalZoom()
    this.center = [fxp.fromNumber(-0.5), fxp.fromNumber(0)]
    this.max_iter = DEFAULT_ITERATIONS
    this.smooth = true
    this.useGpu = true
    this.supersampling = 0 // 0=OFF, 2=2x2, 3=3x3, 4=4x4
    this.fractalType = 'mandelbrot' // 既定のフラクタル種別
    this.iterationFunction = 'z^2 + c' // 既定の反復式
    this.escapeRadius = 4.0 // 脱出判定に使う半径（0-4）

    this.palette = []
    this.paletteComponent = paletteComponent
    this.initPallete(false)
    this.paletteComponent.addListener(() => {
      // メイン側に Buddhabrot を表示している場合だけ、通常描画による上書きを防ぐ。
      // Julia 側の Buddhabrot はメイン側のパレット更新を妨げない。
      if (isMainCanvasInteractionBlockedByBuddhabrot()) return

      this.initPallete(true)
    })

    // 現在の描画ジョブ管理
    this.jobToken = null // 将来的には jobLevelToken のような名前が望ましい
    this.tasksLeft = 0
    this.jobId = 0
    this.jobLevel = 0
    this.viewRevision = 0
    this.activeGpuViewRevision = 0
    this.activeGpuScreen = null
    this.interactiveGpuRedraw = false
    this.currentInteractionGpuRedraw = false
    this._lastOrbitTrapGpuRenderKey = null
  }

  restartWorkers() {
    // 既存ワーカーを終了する
    for (const worker of this.workers) {
      try {
        if (worker?.worker && typeof worker.worker.terminate === 'function') {
          worker.worker.terminate()
        }
      } catch (e) {
        console.warn('Error terminating worker during restart:', e)
      }
    }
    // 新しいワーカーを作り直す
    this.workers = []
    const workerCount = DEFAULT_WORKER_COUNT
    for (let i = 0; i < workerCount; i++) {
      const worker = new MyWorker(
        this.taskqueue,
        (result) => {
          this.onResult(result)
        },
        (errorMessage) => {
          this.handleWorkerError(errorMessage)
        },
      )
      this.workers.push(worker)
    }
  }

  handleWorkerError(errorMessage) {
    // 同じエラーは 1 回だけ表示する
    if (!this.shownErrors.has(errorMessage)) {
      this.shownErrors.add(errorMessage)
      this.logError('Custom Function Error', errorMessage)
      console.info('デフォルトのマンデルブロ集合 (z^2 + c) を使用します。')
      DOMHelpers.setIterationFunctionError(true)
    }
  }

  logError(context, message) {
    console.error(`[${context}]`, message)
  }

  logWarning(context, message) {
    console.warn(`[${context}]`, message)
  }

  gpuErrorCallback(message) {
    console.log(`GPU error: ${message}`)

    // 必要なら CPU フォールバック表示へ切り替わるよう再描画する
    redraw()

    // Buddhabrot 描画中なら停止して消し、パンやズーム操作を戻す
    try {
      stopAndClearBuddha()
    } catch (e) {
      ErrorHelpers.warn('Error stopping Buddhabrot on GPU error:', e)
    }
  }

  resetStats() {
    this.stats = {
      highPrecisionCalculations: 0,
      lowPrecisionMisses: 0,
    }
  }

  setCenter(center) {
    this.center = center
    this.viewRevision++
    this._updatePrecision()
  }

  setZoom(zoom) {
    if (!canRepresentZoom(zoom, this.width, this.height)) return
    this.zoom = zoom
    this.viewRevision++
    this._updatePrecision()
  }

  _willUseGpuForCurrentRender() {
    if (!canUseGpuAtZoom(this)) return false
    if (this._canUseOrbitPeriodGpu()) return true
    return this._canUseOrbitTrapGpu() || this._canUseCustomGpu() ||
      (this.useGpu && !this.paletteComponent?.palette?.requiresCpu &&
        this.fractalType === 'mandelbrot' && this.mandelbrotGpu?.available)
  }

  _canUseCustomGpu() {
    const palette = this.paletteComponent?.palette
    return this.useGpu && ((this.fractalType === 'custom' && !palette?.requiresCpu) ||
      (palette?.trapSpec && canUseDeepOrbits(this))) &&
      this._customGpuFallbackJob !== this.jobId && this.mandelbrotCustomGpu?.available &&
      supportsCustomGpuView(this)
  }

  _updatePrecision() {
    this.requiredPrecision =
      zoomBits(this.zoom, this.width) +
      PRECISION_CONSTANTS.PRECISION_MARGIN
    // 極端なズームでも 1px 分の移動量が 0 に丸められないよう、精度に少し余裕を持たせる
    // 拡大時にタイル分割・GPU 切り替えで画素中心の下位桁が変わらないようにする。
    if (this.requiredPrecision > 27 && (this.fractalType === 'custom' || this.paletteComponent.palette.requiresCpu)) {
      this.precision = this.requiredPrecision + 48
    } else if (this.useGpu && !this.paletteComponent.palette.colorsOrbitPeriod && this.paletteComponent.palette.trapSpec?.mode !== 'tia') {
      this.precision = Math.max(PRECISION_CONSTANTS.MIN_GPU_PRECISION, Math.ceil(this.requiredPrecision / 8) * 8)
    } else {
      this.precision = Math.max(PRECISION_CONSTANTS.MIN_CPU_PRECISION, this.requiredPrecision)
    }
    // zoom と中心座標を新しい精度へ合わせる
    this.precision = zoomOutPrecision(this.zoom, this.precision)
    this.zoom = this.zoom.withScale(this.precision)
    this.center[0] = this.center[0].withScale(this.precision)
    this.center[1] = this.center[1].withScale(this.precision)
  }

  initOffscreens() {
    this.width = this.canvas.width
    this.height = this.canvas.height
    this.offscreens = []
    for (let scale = MAX_PIXEL_SIZE; scale >= MIN_PIXEL_SIZE; scale /= 2) {
      const offscreen = new Offscreen(this.canvas, scale, scale === MAX_PIXEL_SIZE, scale === MIN_PIXEL_SIZE)
      this.offscreens.push(offscreen)
    }
  }

  get renderSupersampling() {
    // Julia 用の品質設定を保持し、Julia を閉じた後はメイン表示にも戻す。
    return juliaState.active ? 0 : this.supersampling
  }

  // キャンバスサイズ変更時に offscreen バッファと精度関連状態を更新する
  resized() {
    try {
      this.initOffscreens()
      this._updatePrecision()
    } catch (e) {
      ErrorHelpers.warn('Error in fractal.resized():', e)
    }
  }

  initPallete(redraw) {
    if (preparedAnimation?.busy || animationUiPending) return
    const hadAnimation = !!preparedAnimation?.store
    if (hadAnimation) invalidateAnimation()
    this.palette = palette.initPallet(
      this.paletteComponent.palette,
      this.paletteComponent.density,
      this.paletteComponent.rotate,
      this.paletteComponent.exp,
      this.max_iter,
    )
    renderPalette(this.palette, this.paletteComponent.palette, this.paletteComponent.rotate)
    if (hadAnimation && redraw) {
      this.render(true)
      return
    }
    if (redraw) {
      // トラップ計算の仕様 (trapSpec) が変わった場合は再計算が必要。
      // OTパレットへの切り替え時、異なるOTパレット間の切り替え時、
      // あるいはOTパレットから通常パレットへ戻る場合にも再起動する。
      const paletteObj = this.paletteComponent?.palette
      const newTrapSpec = paletteObj?.trapSpec ?? null
      const newTrapKey = _trapSpecKey(newTrapSpec)
      const useOrbitTrapGpu = this._canUseOrbitTrapGpu()
      const newOrbitTrapGpuRenderKey = useOrbitTrapGpu ? _orbitTrapGpuRenderKey(paletteObj) : null
      const convergence = palette.getConvergenceSupersampling(this.paletteComponent, this.iterationFunction, this.renderSupersampling)
      const convergenceChanged = JSON.stringify(convergence) !== JSON.stringify(this._convergenceSupersampling ?? null)
      const periodRotation = paletteObj.colorsOrbitPeriod ? Number(this.paletteComponent.rotate) : null
      const periodChanged = !!paletteObj.showPeriodLabels !== !!this._showPeriodLabels ||
        JSON.stringify(paletteObj.periodStyle) !== this._periodStyleKey
      if (
        (this._skippedPixels && !paletteObj.supportsSmooth) ||
        convergenceChanged || periodChanged || periodRotation !== (this._periodRotation ?? null) ||
        newTrapKey !== this._lastTrapSpecKey ||
        newOrbitTrapGpuRenderKey !== this._lastOrbitTrapGpuRenderKey
      ) {
        this.render(true)
        return
      }
      // GPU で配色すると CPU の otData は同期されないため、表示中の RGBA 画像を CPU のパレットで再描画しない。
      if (useOrbitTrapGpu || convergence || periodRotation != null) return
      // GPU は全画素を1枚に描くため、CPU の段階描画のように下の段から重ねる必要はない。
      if (this.jobLevel < 0) {
        const screen = this.offscreens.includes(this.activeGpuScreen) ? this.activeGpuScreen : this.offscreens[this.offscreens.length - 1]
        screen?.render(this.palette, this.max_iter, this.smooth, this.paletteComponent.palette, this.paletteComponent.rotate)
        return
      }
      const lastScreenNr = this.jobLevel < 1 ? this.offscreens.length : this.jobLevel - 1
      for (let screenNr = 0; screenNr <= lastScreenNr; screenNr++) {
        this.offscreens[screenNr]?.render(this.palette, this.max_iter, this.smooth, this.paletteComponent.palette, this.paletteComponent.rotate)
      }
    }
  }

  _revokeJobToken() {
    if (this.jobToken) {
      if (this.mandelbrotCustomGpu?.newTask === this.jobToken) this.mandelbrotCustomGpu.newTask = null
      releaseJobToken(this.jobToken)
      this.jobToken = null
    }
  }

  _createJobToken(usesWorker = true) {
    this.jobToken = createJobToken(usesWorker)
  }

  _canUseOrbitPeriodGpu() {
    return this.useGpu && canUseGpuAtZoom(this) &&
      this.paletteComponent?.palette?.colorsOrbitPeriod &&
      this._customGpuFallbackJob !== this.jobId &&
      (canRenderOrbitPeriodWebGPU(this) || canUseDeepOrbits(this)) &&
      this.mandelbrotCustomGpu?.available
  }

  _canUseOrbitTrapGpu() {
    if (this._orbitTrapGpuFallbackJob === this.jobId || !canUseGpuAtZoom(this)) return false
    const paletteObj = this.paletteComponent?.palette
    const trapSpec = paletteObj?.trapSpec
    const colorPatternId = _orbitTrapColorPatternId(paletteObj)
    if (trapSpec?.mode === 'tia') {
      // 共通カーネルで描けない式と、描けなかったフレームだけを厳密計算へ回す。
      return this.useGpu && this.orbitTrapGpu?.available && canRenderTiaGpu(this) &&
        (this._customGpuFallbackJob === this.jobId || !canUseDeepOrbits(this))
    }
    const isSupportedOrbitTrapPalette = trapSpec && colorPatternId != null
    const hasSupportedTrap = trapSpec?.shape
    const supportedFractal = this.fractalType === 'mandelbrot' || this.fractalType === 'custom'
    // Orbit Trap 専用経路は float32 で直接反復する。深いズームでは差分計算または CPU 経路を使う。
    const precisionOk = !this.requiredPrecision || this.requiredPrecision <= 27
    return (
      this.useGpu &&
      (!usesIterationHistory(this.iterationFunction) || this.max_iter <= MAX_DYNAMIC_HISTORY) &&
      isSupportedOrbitTrapPalette &&
      hasSupportedTrap &&
      supportedFractal &&
      precisionOk &&
      this.orbitTrapGpu?.available
    )
  }

  startNextJob(resetCaches) {
    // どの描画経路でも使えるよう、先に offscreen バッファを確保する
    if (!this.offscreens || this.offscreens.length === 0) {
      try {
        this.initOffscreens()
        this._updatePrecision()
      } catch (e) {
        console.warn('startNextJob: failed to initialize offscreens', e)
      }
    }

    if (this._canUseOrbitTrapGpu()) {
      this.startNextOrbitTrapGpuJob(resetCaches)
      return
    }
    if (this._periodGpuFallbackJob !== this.jobId && this._canUseOrbitPeriodGpu()) {
      this.startNextCustomGpuJob(resetCaches, this._periodRotation)
      return
    }

    // Mandelbrot の GPU 経路。
    // 通常ズームでは1回の2D dispatchで済む直接計算を使う。深いズームだけ、
    // 高精度を維持できる摂動法へ切り替える。
    // Orbit trap パレット (requiresCpu=true) はCPU計算が必要なため GPU パスをスキップする。
    if (
      this.useGpu && canUseGpuAtZoom(this) &&
      !this.paletteComponent?.palette?.requiresCpu &&
      this.fractalType === 'mandelbrot' &&
      this.offscreens &&
      this.offscreens.length > 0
    ) {
      if (this._customGpuFallbackJob !== this.jobId && shouldUseDirectMandelbrotGpu(this)) {
        this.startNextCustomGpuJob(resetCaches)
        return
      }
      if (this._customGpuFallbackJob !== this.jobId && this.mandelbrotGpu?.available) {
        this.startNextGpuJob(resetCaches)
        return
      }
    }
    // カスタムフラクタルの GPU 経路
    // Orbit trap パレット (requiresCpu=true) はCPU計算が必要なため GPU パスをスキップする。
    if (this.offscreens?.length && this._canUseCustomGpu()) {
      this.startNextCustomGpuJob(resetCaches)
      return
    }
    this.jobLevel++
    if (
      !this.permalinkUpdated &&
      (this.jobLevel === this.offscreens.length ||
        Date.now() > this.jobStartTime + ANIMATION_CONSTANTS.REDRAW_COOLDOWN)
    ) {
      this.permalinkUpdated = true
      updatePermalink()
      // console.log(`Required precision: ${this.requiredPrecision} bits (zoom=${this.zoom.toNumber().toExponential(2)})`)
    }
    const tileSize = getCpuTileSize(this, this.renderSupersampling)
    if (this.jobLevel === 0) {
      let totalTasks = 0
      for (const screen of this.offscreens) {
        const w = screen.buffer.width
        const h = screen.buffer.height
        const rowsPerTask = tileSize === -1 ? h : tileSize
        const colsPerTask = tileSize === -1 ? w : tileSize
        totalTasks += Math.ceil(h / rowsPerTask) * Math.ceil(w / colsPerTask)
      }
      this.progress.start(totalTasks, { startedAt: this.jobStartTime, canvasInteractionAt: this.canvasInteractionAt })
    }

    this._revokeJobToken()
    let taskNumber = 0
    if (this.jobLevel < this.offscreens.length) {
      this._createJobToken()
      const screen = this.offscreens[this.jobLevel]
      const buffer = screen.buffer
      const w = buffer.width
      const h = buffer.height
      // z0 入力を先に読み、全 CPU タスクで使うハッシュへ反映する
      const z0Real = document.getElementById('z0-real') ? parseFloat(document.getElementById('z0-real').value) || 0 : 0
      const z0Imag = document.getElementById('z0-imag') ? parseFloat(document.getElementById('z0-imag').value) || 0 : 0
      const paramHash = `${this.max_iter}-${this.smooth}-${this.renderSupersampling}-${this.fractalType}-${this.iterationFunction}-${this.escapeRadius}-${this.z0Components}-${z0Real}-${z0Imag}-${JSON.stringify(this._convergenceSupersampling)}`

      const frameTopLeft = this.canvas2complex(0, 0)
      // 幅や高さがピクセルサイズで割り切れない場合に備えて切り上げる
      const roundup = (value) => Math.ceil(value / screen.scale) * screen.scale
      const frameBottomRight = this.canvas2complex(roundup(this.width), roundup(this.height))

      // 低精度側は行単位でも速いが、まずは重い計算に効く正方タイルを優先する
      // 通常配色で省略した画素は、符号などを直接参照する配色への切り替え時に再計算する。
      const skipTopLeft = this.jobLevel > 0 && !(screen.scale === 1 && this.renderSupersampling > 0) &&
        this.paletteComponent.palette.supportsSmooth !== false
      this._skippedPixels ||= skipTopLeft
      const rowsPerTask = tileSize === -1 ? h : tileSize
      const colsPerTask = tileSize === -1 ? w : tileSize
      // 先にタスクを集め、体感応答が良くなる順へ並べ替えられるようにする
      const tasksArr = []
      for (let i = 0; i < Math.ceil(h / rowsPerTask); i++) {
        const firstRow = i * rowsPerTask
        const lastRow = Math.min((i + 1) * rowsPerTask, h)
        for (let j = 0; j < Math.ceil(w / colsPerTask); j++) {
          const firstCol = j * colsPerTask
          const lastCol = Math.min((j + 1) * colsPerTask, w)
          const task = {
            type: 'task',
            jobId: this.jobId,
            jobToken: this.jobToken,
            pixelSize: screen.scale,
            taskNumber: taskNumber++,
            xOffset: firstCol,
            yOffset: firstRow,
            w: lastCol - firstCol,
            h: lastRow - firstRow,
            frameWidth: w,
            frameHeight: h,
            frameTopLeft: frameTopLeft,
            frameBottomRight: frameBottomRight,
            viewRevision: this.viewRevision,
            paramHash: paramHash,
            resetCaches: resetCaches,
            // skipTopLeft は前段結果を再利用する最適化。
            // ただし最終段で supersampling が有効な場合や特殊パレットでは無効にする。
            skipTopLeft,
            smooth: this.smooth,
            supersampling: screen.scale === 1 ? this.renderSupersampling : 0, // 最終パスのみ
            convergenceSupersampling: screen.scale === 1 ? this._convergenceSupersampling : null,
            periodRotation: this._periodRotation,
            periodStyle: this.paletteComponent.palette.periodStyle,
            showPeriodLabels: screen.last && this._showPeriodLabels,
            maxIter: this.max_iter,
            precision: this.precision,
            requiredPrecision: this.requiredPrecision,
            fractalType: this.fractalType,
            iterationFunction: this.iterationFunction,
            // UI の初期 z0 があれば使う
            z0Components: this.z0Components,
            z0Real: z0Real,
            z0Imag: z0Imag,
            escapeRadius: this.escapeRadius,
            // アクティブなパレットが OrbitTrapPalette の場合のみ trapSpec を付加する
            // worker 側はこの値を見てOrbit trap計算の有無を判断する
            trapSpec: this.paletteComponent?.palette?.trapSpec ?? null,
          }
          // 並べ替え用にタイル中心も持たせる
          task._center = [task.xOffset + Math.floor(task.w / 2), task.yOffset + Math.floor(task.h / 2)]
          tasksArr.push(task)
        }
      }

      // 並べ替え済みなら近い順でキューへ積む
      for (const t of tasksArr) this.taskqueue.push(t)
      this.tasksLeft = this.taskqueue.length
      for (const worker of this.workers) {
        worker.pickTask()
      }
    } else {
      // すべての段階が終わったら進捗表示を閉じる
      this.progress.finish()
    }
  }

  onResult(answer) {
    // GPU が有効で Mandelbrot 描画中なら GPU 側の結果処理へ回す
    // Orbit trap (requiresCpu=true) や f32 の範囲を超える画角は CPU の結果として扱う。
    if (
      this.useGpu && canUseGpuAtZoom(this) &&
      !this.paletteComponent?.palette?.requiresCpu &&
      this.fractalType === 'mandelbrot' &&
      this._customGpuFallbackJob !== this.jobId &&
      this.mandelbrotGpu?.available
    ) {
      this.onGpuResult(answer)
      return
    }
    // カスタムフラクタルでも GPU 有効時は GPU 結果処理へ回す
    if (this._canUseCustomGpu()) {
      this.onGpuResult(answer)
      return
    }
    // console.log(`Received answer from worker`)
    const task = answer.task
    if (task.jobToken !== this.jobToken) {
      return // 古い描画ジョブの結果は無視する
    }
    if (task.viewRevision !== this.viewRevision) {
      return // 表示位置が変わった後に完了した古い結果は無視する
    }
    if (answer.stats) {
      this.stats.highPrecisionCalculations += answer.stats.highPrecisionCalculations
      this.stats.lowPrecisionMisses += answer.stats.lowPrecisionMisses
    }

    // values がすべて 0 なら中断の可能性が高いので、回数制限付きで再投入する
    const MAX_RETRIES = 2
    try {
      if (answer.values) {
        let allZero = true
        for (let i = 0; i < answer.values.length; i++) {
          if (answer.values[i] !== 0) {
            allZero = false
            break
          }
        }
        if (allZero) {
          const taskObj = answer.task
          taskObj._retries = taskObj._retries ? taskObj._retries + 1 : 1
          if (taskObj._retries <= MAX_RETRIES) {
            // タスクを再投入し、tasksLeft は減らさない
            this.taskqueue.push(taskObj)
            // 再投入したタスクを拾えるようワーカーを起こす
            for (const worker of this.workers) {
              worker.pickTask()
            }
            return
          } else {
            // すべて 0 の結果は安全な代替値で埋めて描画可能にする
            if (answer.values) {
              answer.values.fill(2)
            }
            if (answer.smooth) {
              answer.smooth.fill(255)
            }
          }
        }
      }
    } catch (e) {
      console.warn('onResult: error while checking for all-zero values', e)
    }

    const offscreen = this.offscreens[this.jobLevel]
    offscreen.writeTile(answer, this.smooth)

    this.tasksLeft--
    this.progress.update()
    if (this.tasksLeft === 0) {
      // CPU は前段の画素を再利用するため、Julia 解除時は全段を最後にまとめて重ねる。
      if (!this.finalFrameOnly || offscreen.last) {
        const screens = this.finalFrameOnly ? this.offscreens : [offscreen]
        for (const screen of screens) {
          if (answer.rgba) screen.renderRgba(undefined, !!answer.orbitPeriods && screen.last)
          else screen.render(this.palette, this.max_iter, this.smooth, this.paletteComponent.palette, this.paletteComponent.rotate)
        }
      }
      // この段階の CPU 描画が成功したら、必要に応じてエラー表示を消す
      // ただしワーカー側でエラーが出ている間は勝手に消さない
      if (!iterationFunctionHasError) setIterationFunctionLabelError(false)
      this.startNextJob()
    }
  }

  startNextOrbitTrapGpuJob(resetCaches) {
    this._revokeJobToken()
    this._createJobToken(this.paletteComponent.palette.trapSpec.mode === 'tia')

    const screen = this.offscreens[this.offscreens.length - 1]
    this.activeGpuScreen = screen
    const w = screen.buffer.width
    const h = screen.buffer.height

    this.progress.start(null, {
      backend: 'WebGPU', startedAt: this.jobStartTime, canvasInteractionAt: this.canvasInteractionAt,
    })
    const frameTopLeft = this.canvas2complex(0, 0)
    const roundup = (value) => Math.ceil(value / screen.scale) * screen.scale
    const frameBottomRight = this.canvas2complex(roundup(this.width), roundup(this.height))
    const z0Real = document.getElementById('z0-real') ? parseFloat(document.getElementById('z0-real').value) || 0 : 0
    const z0Imag = document.getElementById('z0-imag') ? parseFloat(document.getElementById('z0-imag').value) || 0 : 0
    const paletteObj = this.paletteComponent.palette
    const { trapSpec, patternColors, patternCycles, inSetColor } = paletteObj
    this._lastOrbitTrapGpuRenderKey = _orbitTrapGpuRenderKey(paletteObj)
    const paramHash = `${this.max_iter}-${this.smooth}-${this.renderSupersampling}-${this.fractalType}-${this.iterationFunction}-${this.escapeRadius}-${this.z0Components}-${z0Real}-${z0Imag}-${this._lastOrbitTrapGpuRenderKey}`

    const task = {
      type: 'task',
      jobId: this.jobId,
      jobToken: this.jobToken,
      viewRevision: this.viewRevision,
      pixelSize: screen.scale,
      taskNumber: 0,
      xOffset: 0,
      yOffset: 0,
      w,
      h,
      frameWidth: w,
      frameHeight: h,
      frameTopLeft,
      frameBottomRight,
      paramHash,
      resetCaches,
      skipTopLeft: false,
      smooth: this.smooth,
      supersampling: this.renderSupersampling,
      maxIter: this.max_iter,
      precision: this.precision,
      requiredPrecision: this.requiredPrecision,
      fractalType: this.fractalType,
      iterationFunction: this.iterationFunction,
      z0Components: this.z0Components,
      z0: [z0Real, z0Imag],
      z0Real,
      z0Imag,
      escapeRadius: this.escapeRadius,
      animationQuick: this.currentInteractionGpuRedraw,
      trapSpec,
      colorPatternId: _orbitTrapColorPatternId(paletteObj),
      patternColors,
      patternCycles,
      inSetColor,
      borrowTiaWorker: trapSpec.mode === 'tia' ? () => {
        for (const candidate of this.workers) {
          const lease = candidate.borrowForPeriodRefinement?.()
          if (lease) return lease
        }
        return null
      } : undefined,
      onUpdate: (answer) => this.onGpuUpdate(answer),
    }
    this.activeGpuViewRevision = task.viewRevision
    if (trapSpec.mode === 'tia') task.onProgress = gpuProgressReporter(this, task)
    this.orbitTrapGpu.process(task)
  }

  startNextGpuJob(resetCaches) {
    this._revokeJobToken()
    this._createJobToken(false)

    const screen = getMainGpuRenderScreenForState(this)
    this.activeGpuScreen = screen
    const w = screen.buffer.width
    const h = screen.buffer.height

    this.progress.start(null, {
      backend: 'WebGPU', startedAt: this.jobStartTime, canvasInteractionAt: this.canvasInteractionAt,
    })
    const paramHash = `${this.max_iter}-${this.smooth}-${this.renderSupersampling}-${this.fractalType}-${this.iterationFunction}-${this.escapeRadius}`
    const frameTopLeft = this.canvas2complex(0, 0)
    // 幅や高さがピクセルサイズで割り切れない場合に備えて切り上げる
    const roundup = (value) => Math.ceil(value / screen.scale) * screen.scale
    const frameBottomRight = this.canvas2complex(roundup(this.width), roundup(this.height))

    const task = {
      type: 'task',
      jobId: this.jobId,
      jobToken: this.jobToken,
      viewRevision: this.viewRevision,
      pixelSize: screen.scale,
      taskNumber: 0,
      xOffset: 0,
      yOffset: 0,
      w: w,
      h: h,
      frameWidth: w,
      frameHeight: h,
      frameTopLeft: frameTopLeft,
      frameBottomRight: frameBottomRight,
      paramHash: paramHash,
      resetCaches: resetCaches,
      skipTopLeft: false,
      smooth: this.smooth,
      supersampling: this.renderSupersampling,
      maxIter: this.max_iter,
      precision: this.precision,
      requiredPrecision: this.requiredPrecision,
      fractalType: this.fractalType,
      iterationFunction: this.iterationFunction,
      escapeRadius: this.escapeRadius,
      animationQuick: this.currentInteractionGpuRedraw,
      readEscapeZ: false,
    }
    this.activeGpuViewRevision = task.viewRevision
    this.mandelbrotGpu.process(task, gpuProgressReporter(this, task))
  }

  startNextCustomGpuJob(resetCaches, periodRotation = null) {
    this._revokeJobToken()
    this._createJobToken(periodRotation != null)

    // 通常倍率の Mandelbrot もこの直接描画を使う。全画面・Hi DPI 操作中は軽量なオフスクリーンを保持する。
    const screen =
      this.fractalType === 'mandelbrot' && periodRotation == null
        ? getMainGpuRenderScreenForState(this)
        : this.offscreens[this.offscreens.length - 1]
    this.activeGpuScreen = screen
    const w = screen.buffer.width
    const h = screen.buffer.height

    this.progress.start(null, {
      backend: 'WebGPU', startedAt: this.jobStartTime, canvasInteractionAt: this.canvasInteractionAt,
    })
    // 先行計算していた paramHash は廃止済み
    const frameTopLeft = this.canvas2complex(0, 0)
    const roundup = (value) => Math.ceil(value / screen.scale) * screen.scale
    const frameBottomRight = this.canvas2complex(roundup(this.width), roundup(this.height))

    // z0 を UI から取得する
    const z0Real = document.getElementById('z0-real') ? parseFloat(document.getElementById('z0-real').value) || 0 : 0
    const z0Imag = document.getElementById('z0-imag') ? parseFloat(document.getElementById('z0-imag').value) || 0 : 0
    const paramHash = `${this.max_iter}-${this.smooth}-${this.renderSupersampling}-${this.fractalType}-${this.iterationFunction}-${this.escapeRadius}-${this.z0Components}-${z0Real}-${z0Imag}-${JSON.stringify(this._convergenceSupersampling)}`

    const task = {
      type: 'task',
      jobId: this.jobId,
      jobToken: this.jobToken,
      viewRevision: this.viewRevision,
      pixelSize: screen.scale,
      taskNumber: 0,
      xOffset: 0,
      yOffset: 0,
      w: w,
      h: h,
      frameWidth: w,
      frameHeight: h,
      frameTopLeft: frameTopLeft,
      frameBottomRight: frameBottomRight,
      paramHash: paramHash,
      resetCaches: resetCaches,
      skipTopLeft: false,
      smooth: this.smooth,
      supersampling: this.renderSupersampling,
      maxIter: this.max_iter,
      precision: this.precision,
      requiredPrecision: this.requiredPrecision,
      fractalType: this.fractalType,
      iterationFunction: this.iterationFunction,
      z0Components: this.z0Components,
      z0: [z0Real, z0Imag],
      z0Real,
      z0Imag,
      trapSpec: this.paletteComponent.palette.trapSpec,
      periodRotation,
      periodStyle: this.paletteComponent.palette.periodStyle,
      showPeriodLabels: periodRotation != null && this._showPeriodLabels,
      escapeRadius: this.escapeRadius,
      animationQuick: this.currentInteractionGpuRedraw,
      readEscapeZ: isConvergenceIteration(this.iterationFunction),
      convergenceSupersampling: this._convergenceSupersampling,
    }
    this.activeGpuViewRevision = task.viewRevision
    this.mandelbrotCustomGpu.process(task, gpuProgressReporter(this, task))
  }

  onGpuResult(_answer) {
    console.log(`Received worker answer`)
  }

  onGpuUpdate(answer) {
    // 現在のジョブトークンと一致しない GPU 更新は無視する
    if (answer.jobToken !== this.jobToken) {
      return
    }
    if (this.activeGpuViewRevision !== this.viewRevision) {
      if (answer.isFinished) {
        this.progress.finish({ showRenderTime: false })
        armGpuInteractiveRedraw()
      }
      return
    }

    if ((answer.periodGpuError || answer.customGpuError || answer.customCpuFallback || answer.fallbackToCpu) &&
      restartPendingGpuInteractiveRedraw()) return

    if (answer.periodGpuError) {
      console.warn('Orbit Period GPU rendering failed:', answer.periodGpuError)
      this._periodGpuFallbackJob = this.jobId
      this.startNextJob(true)
      return
    }

    if (answer.customGpuError || answer.customCpuFallback) {
      if (answer.customGpuError) console.warn('Direct WebGPU rendering failed:', answer.customGpuError)
      this._customGpuFallbackJob = this.jobId
      this.startNextJob(true)
      return
    }

    if (answer.fallbackToCpu) {
      this._orbitTrapGpuFallbackJob = this.jobId
      this.startNextJob(true)
      return
    }

    if (answer.error) {
      console.error('GPU rendering error:', answer.error)
      this.progress.finish({ showRenderTime: false })
      armGpuInteractiveRedraw()
      return
    }

    // GPU 更新成功時も、ワーカー由来のエラー表示が残っているなら消さない
    if (!iterationFunctionHasError) setIterationFunctionLabelError(false)

    const screen = this.activeGpuScreen || this.offscreens[this.offscreens.length - 1]
    if (this.finalFrameOnly && !answer.isFinished) return
    if (answer.tiaDiagnostics) this.progress?.setBackend(answer.tiaDiagnostics.corrected === answer.tiaDiagnostics.pixels ? 'CPU' : answer.tiaDiagnostics.corrected ? 'WebGPU + CPU' : 'WebGPU')
    if (answer.finishedOnCpu) this.progress?.setBackend('WebGPU + CPU', answer.undecided)
    if (answer.rgba) {
      screen.renderRgba(answer.rgba, !!answer.orbitPeriods, answer.orbitPeriods)
      if (answer.isFinished) this.progress.finish({ showRenderTime: !this.currentInteractionGpuRedraw })
      if (
        !this.permalinkUpdated &&
        (answer.isFinished || Date.now() > this.jobStartTime + ANIMATION_CONSTANTS.REDRAW_COOLDOWN)
      ) {
        this.permalinkUpdated = true
        updatePermalink()
      }
      reapplyPendingInteractiveTransform()
      if (answer.isFinished) armGpuInteractiveRedraw()
      return
    }

    screen.values.set(answer.values)
    if (this.smooth) {
      screen.smooth.set(answer.smooth)
    }
    if (answer.signs) {
      screen.signs.set(answer.signs)
    }
    if (answer.zreal) {
      screen.zreal.set(answer.zreal)
    }
    if (answer.zimag) {
      screen.zimag.set(answer.zimag)
    }
    // Orbit trapデータを格納 (GPU結果)
    if (answer.otData) screen.otData.set(answer.otData)

    // 配色とメインキャンバスへの転送も描画時間に含める。
    screen.render(this.palette, this.max_iter, this.smooth, this.paletteComponent.palette, this.paletteComponent.rotate)
    if (answer.isFinished) this.progress.finish({ showRenderTime: !this.currentInteractionGpuRedraw })

    reapplyPendingInteractiveTransform()

    if (
      !this.permalinkUpdated &&
      (answer.isFinished || Date.now() > this.jobStartTime + ANIMATION_CONSTANTS.REDRAW_COOLDOWN)
    ) {
      this.permalinkUpdated = true
      updatePermalink()
    }
    if (answer.isFinished) armGpuInteractiveRedraw()
  }

  async render(resetCaches, { finalFrameOnly = false, startedAt = Date.now(), canvasInteractionAt } = {}) {
    if (this === fractal && preparedAnimation) {
      if (preparedAnimation.busy || animationUiPending) {
        if (animationInvalidation) animationRedrawAfterStop = true
        return
      }
      invalidateAnimation()
      queueMicrotask(updateAnimationUi)
    }
    this.jobId++
    this.finalFrameOnly = finalFrameOnly
    this.taskqueue.length = 0
    this.jobLevel = -1
    this.jobStartTime = startedAt
    this.permalinkUpdated = false
    // 新しいフレームは Permalink や別の直接再描画から届くことがある。
    this._convergenceSupersampling = palette.getConvergenceSupersampling(
      this.paletteComponent, this.iterationFunction, this.renderSupersampling,
    )
    const periodRotation = this.paletteComponent.palette.colorsOrbitPeriod ? Number(this.paletteComponent.rotate) : null
    if ((periodRotation != null) !== (this._periodRotation != null) || this.paletteComponent.palette.trapSpec?.mode === 'tia') this._updatePrecision()
    this._periodRotation = periodRotation
    this.canvasInteractionAt = canvasInteractionAt
    this._skippedPixels = false
    this._periodStyleKey = JSON.stringify(this.paletteComponent.palette.periodStyle)
    this._showPeriodLabels = !!this.paletteComponent.palette.showPeriodLabels
    this._lastTrapSpecKey = _trapSpecKey(this.paletteComponent.palette.trapSpec)
    this._lastOrbitTrapGpuRenderKey = null
    this.currentInteractionGpuRedraw = !!this.interactiveGpuRedraw
    this.interactiveGpuRedraw = false
    this.resetStats()
    // console.log('Rendering...')
    this.startNextJob(resetCaches)
  }

  // キャンバス整数座標 x, y を固定小数点の複素数へ変換する
  canvas2complex(x, y) {
    return fxp.canvasPoint(this, x, y)
  }
}

// ============================================================================
// Julia セット描画
// ============================================================================

/**
 * Julia セット用の軽量レンダラー。
 * 専用ワーカープールと offscreen バッファを使う。
 * c の固定成分の参照値は setJuliaC() で設定する。
 * 表示は常に中心 (0,0)、zoom=1 の標準ビューとする。
 */
class JuliaRenderer {
  constructor(canvas, paletteComponent, progress = null) {
    this.canvas = canvas
    this.paletteComponent = paletteComponent
    this.progress = progress
    this.taskqueue = []
    this.workers = []
    this.jobToken = null
    this.jobId = 0
    this.jobLevel = 0
    this.tasksLeft = 0

    // Julia の固定成分とその参照値
    this.juliaComponents = 'both'
    this.juliaCRe = 0
    this.juliaCIm = 0

    // 描画設定はメイン側から毎回同期する
    this.max_iter = DEFAULT_ITERATIONS
    this.smooth = true
    this.supersampling = 0
    this.escapeRadius = 4.0
    this.useGpu = true
    this.precision = 64
    // フラクタル種別と反復関数もメイン側に合わせる
    this.fractalType = 'julia'
    this.iterationFunction = 'z^2 + c'
    this._lastOrbitTrapGpuRenderKey = null

    // 固定ビュー: center (0,0), zoom 1
    // 他の FxP 値と同じ scale を使い、乗除算の不整合を避ける
    this.zoom = fxp.fromNumber(1, 64)
    this.center = [fxp.fromNumber(0, 64), fxp.fromNumber(0, 64)]

    this.palette = []
    this.offscreens = null
    this.width = 0
    this.height = 0
    this.interactivePreviewFrame = null
    this.interactivePreviewTransform = null
    // 実行中の GPU ジョブと、その完了を待っている操作中の描画
    this.runningGpuJob = null
    this.previewAtJobStart = null
    this.deferredRender = null
    this.deferredRenderTimer = null

    // Julia 側は極端な並列化が不要なので、メインより少ないワーカー数にする
    const workerCount = Math.max(2, navigator.hardwareConcurrency || 2)
    for (let i = 0; i < workerCount; i++) {
      this.workers.push(
        new MyWorker(
          this.taskqueue,
          (r) => this.onResult(r),
          () => {},
        ),
      )
    }
    this.juliaGpu = new mcgpu.MandelbrotCustomWebGPU(this, new WorkerContext(), (error) => this.gpuErrorCallback(error))
    this.orbitTrapGpu = new OrbitTrapWebGPU((error) => this.gpuErrorCallback(error))
    this.syncSettings()
  }

  /** 共有 PaletteComponent から最新設定を取り込む */
  syncSettings(duringGesture = false) {
    const { palette: source, density, rotate, exp } = this.paletteComponent
    const inputs = [source, density, rotate, exp, this.max_iter]
    // 移動や拡大では配色が変わらない。反復の上限が大きいと表の作成だけで数 ms かかるため、操作中は使い回す。
    if (duringGesture && this._paletteInputs?.every((value, i) => value === inputs[i])) return
    this._paletteInputs = inputs
    this.palette = palette.initPallet(
      this.paletteComponent.palette,
      this.paletteComponent.density,
      this.paletteComponent.rotate,
      this.paletteComponent.exp,
      this.max_iter,
    )
  }

  handleWorkerError(errorMessage) {
    console.error('[Julia Custom Function Error]', errorMessage)
    setIterationFunctionLabelError(true)
  }

  gpuErrorCallback(message) {
    console.log(`Julia GPU error: ${message}`)
  }

  /**
   * 再計算せずにパレットだけ更新し、既存 offscreen を再描画する。
   * Mandelbrot 側の initPallete(true) 相当。
   */
  applyPalette() {
    this.syncSettings()
    if (!this.offscreens) return
    // トラップ変更時は反復データを再計算する。GPU の Orbit Trap フレームには RGBA だけが残る。
    const paletteObj = this.paletteComponent?.palette
    const newTrapSpec = paletteObj?.trapSpec ?? null
    const newTrapKey = _trapSpecKey(newTrapSpec)
    const useOrbitTrapGpu = this._canUseOrbitTrapGpu()
    const newOrbitTrapGpuRenderKey = useOrbitTrapGpu ? _orbitTrapGpuRenderKey(paletteObj) : null
    const convergence = palette.getConvergenceSupersampling(this.paletteComponent, this.iterationFunction, this.supersampling)
    const convergenceChanged = JSON.stringify(convergence) !== JSON.stringify(this._convergenceSupersampling ?? null)
    const periodRotation = paletteObj.colorsOrbitPeriod ? Number(this.paletteComponent.rotate) : null
    const periodChanged = !!paletteObj.showPeriodLabels !== !!this._showPeriodLabels ||
      JSON.stringify(paletteObj.periodStyle) !== this._periodStyleKey
    if (
      (this._skippedPixels && !paletteObj.supportsSmooth) ||
      convergenceChanged || periodChanged || periodRotation !== (this._periodRotation ?? null) ||
      newTrapKey !== this._lastTrapSpecKey ||
      newOrbitTrapGpuRenderKey !== this._lastOrbitTrapGpuRenderKey
    ) {
      this.render()
      return
    }
    if (useOrbitTrapGpu || convergence || periodRotation != null) return
    // GPU 描画では jobLevel が最終 offscreen を指したまま完了する。
    // CPU と同じ jobLevel - 1 にすると、表示中の最終フレームが再着色されない。
    const lastScreenNr = this._canUseGpu()
      ? this.jobLevel
      : this.jobLevel < 1
        ? this.offscreens.length - 1
        : this.jobLevel - 1
    this.interactivePreviewTransform = null
    // GPU は全画素を最後の1枚に描く。下の段から重ねるのは CPU の段階描画だけでよい。
    for (let i = this._canUseGpu() ? lastScreenNr : 0; i <= lastScreenNr; i++) {
      this.offscreens[i]?.render(this.palette, this.max_iter, this.smooth, this.paletteComponent.palette, this.paletteComponent.rotate)
    }
  }

  /** キャンバス寸法変更後に呼ぶ */
  resized() {
    this.interactivePreviewTransform = null
    this.initOffscreens()
  }

  // 次の正確なフレームを待つ間にも、連続する微小なスクロールを同じ基準画像から表示する。
  // 完成画像が届くまで累積した変形を使い、最近傍の微小移動消失や逐次再サンプリングを避ける。
  previewTransform(factor, tx, ty, { drag = false } = {}) {
    const canvas = this.canvas
    if (!canvas.width || !canvas.height || !(factor > 0 && Number.isFinite(factor)) ||
      !Number.isFinite(tx) || !Number.isFinite(ty)) return
    const frame = this.interactivePreviewFrame ??= document.createElement('canvas')
    if (!this.interactivePreviewTransform || frame.width !== canvas.width || frame.height !== canvas.height) {
      if (frame.width !== canvas.width) frame.width = canvas.width
      if (frame.height !== canvas.height) frame.height = canvas.height
      const frameContext = frame.getContext('2d')
      frameContext.clearRect(0, 0, frame.width, frame.height)
      frameContext.drawImage(canvas, 0, 0)
      this.interactivePreviewTransform = { scale: 1, tx: 0, ty: 0 }
    }

    const previous = this.interactivePreviewTransform
    const transform = {
      scale: previous.scale * factor,
      tx: factor * previous.tx + tx,
      ty: factor * previous.ty + ty,
    }
    if (!(transform.scale > 0 && Number.isFinite(transform.scale)) ||
      !Number.isFinite(transform.tx) || !Number.isFinite(transform.ty)) {
      this.interactivePreviewTransform = null
      return
    }
    this.interactivePreviewTransform = transform

    const ctx = canvas.getContext('2d')
    ctx.save()
    // メインCanvasと同様にGPUのドラッグは端画素を未計算領域へ引きずる。
    // 累積基準画像はそのまま使い、ズーム/ピンチのプレビューには適用しない。
    if (drag && (this._canUseOrbitTrapGpu() || this._canUseGpu())) {
      ctx.setTransform(1, 0, 0, 1, 0, 0)
      ctx.imageSmoothingEnabled = true
      drawClampedCanvasTransform(transform.scale, transform.tx, transform.ty, frame, canvas, { keepPreviousFrame: true })
      ctx.restore()
      return
    }
    // CPUドラッグは露出領域を直前の表示のまま残す。
    // 深いズームのメインCanvasと同様、ズームでは直前の表示を変形して未計算領域を引きずる。
    // 既計算部分は累積基準画像から描き直し、微小スクロールの消失や再サンプリングの劣化を避ける。
    ctx.imageSmoothingEnabled = true
    if (!drag && (previous.scale !== 1 || previous.tx !== 0 || previous.ty !== 0) &&
      (transform.tx > 0 || transform.ty > 0 ||
      transform.tx + transform.scale * canvas.width < canvas.width ||
      transform.ty + transform.scale * canvas.height < canvas.height)) {
      drawCanvasTransformKeepingPreviousFrame(factor, tx, ty, canvas, canvas)
    }
    ctx.setTransform(transform.scale, 0, 0, transform.scale, transform.tx, transform.ty)
    ctx.drawImage(frame, 0, 0)
    ctx.restore()
  }

  initOffscreens() {
    this.width = this.canvas.width
    this.height = this.canvas.height
    this.offscreens = []
    for (let scale = MAX_PIXEL_SIZE; scale >= MIN_PIXEL_SIZE; scale /= 2) {
      this.offscreens.push(new Offscreen(this.canvas, scale, scale === MAX_PIXEL_SIZE, scale === MIN_PIXEL_SIZE))
    }
  }

  // 軌道と詳細表示でも描画時と同じ初期座標から c を決める。
  juliaCAt(re, im) {
    const mask = juliaMask(true, this.juliaComponents)
    return [mask & 1 ? this.juliaCRe : re, mask & 2 ? this.juliaCIm : im]
  }

  /** Julia の固定成分の参照値を更新する */
  setJuliaC(re, im, center) {
    this.juliaFixed = center?.map(v => v.toJSON())
    this.juliaCRe = re
    this.juliaCIm = im
  }

  setZoom(zoom) {
    if (!canRepresentZoom(zoom, this.width, this.height)) return
    this.zoom = zoom
    this._updatePrecision()
  }

  _updatePrecision() {
    this.requiredPrecision = zoomBits(this.zoom, this.width || this.canvas.width) +
      PRECISION_CONSTANTS.PRECISION_MARGIN
    this.precision = Math.max(64, this.requiredPrecision + 48)
    this.precision = zoomOutPrecision(this.zoom, this.precision)
    this.zoom = this.zoom.withScale(this.precision)
    this.center = this.center.map(value => value.withScale(this.precision))
  }

  /** キャンバス座標を複素数 (FxP) へ変換する */
  canvas2complex(x, y) {
    return fxp.canvasPoint(this, x, y)
  }

  _revokeJobToken() {
    clearTimeout(this.deferredRenderTimer)
    this.deferredRender = null
    this.runningGpuJob = null
    if (this.jobToken) {
      if (this.juliaGpu?.newTask === this.jobToken) this.juliaGpu.newTask = null
      releaseJobToken(this.jobToken)
      this.jobToken = null
    }
  }
  _createJobToken(usesWorker = true) {
    this.jobToken = createJobToken(usesWorker)
  }

  _canUseGpu() {
    return (
      this.useGpu && canUseGpuAtZoom(this) &&
      this._customGpuFallbackJob !== this.jobId &&
      ((!this.paletteComponent?.palette?.requiresCpu && supportsCustomGpuView(this)) ||
        (this.paletteComponent.palette.colorsOrbitPeriod &&
          this._periodGpuFallbackJob !== this.jobId &&
          (canRenderOrbitPeriodWebGPU(this) || canUseDeepOrbits(this))) ||
        (this.paletteComponent.palette.trapSpec && canUseDeepOrbits(this))) &&
      this.juliaGpu?.available
    )
  }

  _canUseOrbitTrapGpu() {
    if (this._orbitTrapGpuFallbackJob === this.jobId || !canUseGpuAtZoom(this)) return false
    const paletteObj = this.paletteComponent?.palette
    const trapSpec = paletteObj?.trapSpec
    const colorPatternId = _orbitTrapColorPatternId(paletteObj)
    if (trapSpec?.mode === 'tia') {
      // 共通カーネルで描けない式と、描けなかったフレームだけを厳密計算へ回す。
      return this.useGpu && this.orbitTrapGpu?.available && canRenderTiaGpu(this) &&
        (this._customGpuFallbackJob === this.jobId || !canUseDeepOrbits(this))
    }
    return (
      this.useGpu &&
      this.requiredPrecision <= 27 &&
      (!usesIterationHistory(this.iterationFunction) || this.max_iter <= MAX_DYNAMIC_HISTORY) &&
      !!trapSpec &&
      colorPatternId != null &&
      !!trapSpec?.shape &&
      this.orbitTrapGpu?.available
    )
  }

  startNextJob() {
    if (this._canUseOrbitTrapGpu()) {
      this.startNextOrbitTrapGpuJob()
      return
    }
    if (this._canUseGpu()) {
      this.startNextGpuJob()
      return
    }

    // CPU 描画が GPU と一致するよう、ユーザー指定の z0 を読む
    const z0Real = document.getElementById('z0-real') ? parseFloat(document.getElementById('z0-real').value) || 0 : 0
    const z0Imag = document.getElementById('z0-imag') ? parseFloat(document.getElementById('z0-imag').value) || 0 : 0

    this.jobLevel++
    if (this.jobLevel >= this.offscreens.length) {
      if (this.progress) this.progress.finish()
      return
    }
    const tileSize = getCpuTileSize(this, this.supersampling)
    if (this.jobLevel === 0 && this.progress) {
      // 全レベルぶんのタスク数を先に数える
      let totalTasks = 0
      for (const s of this.offscreens) {
        const bw = s.buffer ? s.buffer.width : Math.ceil(this.canvas.width / s.scale)
        const bh = s.buffer ? s.buffer.height : Math.ceil(this.canvas.height / s.scale)
        const rpt = tileSize === -1 ? bh : tileSize
        const cpt = tileSize === -1 ? bw : tileSize
        totalTasks += Math.ceil(bh / rpt) * Math.ceil(bw / cpt)
      }
      this.progress.start(totalTasks, { canvasInteractionAt: this.canvasInteractionAt })
    }
    this._revokeJobToken()
    this._createJobToken()

    const screen = this.offscreens[this.jobLevel]
    const buffer = screen.buffer
    const w = buffer.width
    const h = buffer.height
    const frameTopLeft = this.canvas2complex(0, 0)
    const roundup = (v) => Math.ceil(v / screen.scale) * screen.scale
    const frameBottomRight = this.canvas2complex(roundup(this.width), roundup(this.height))
    // 通常配色で省略した画素は、符号などを直接参照する配色への切り替え時に再計算する。
    const skipTopLeft = this.jobLevel > 0 && !(screen.scale === 1 && this.supersampling > 0) &&
      this.paletteComponent.palette.supportsSmooth !== false
    this._skippedPixels ||= skipTopLeft
    const rowsPerTask = tileSize === -1 ? h : tileSize
    const colsPerTask = tileSize === -1 ? w : tileSize

    let taskNumber = 0
    for (let i = 0; i < Math.ceil(h / rowsPerTask); i++) {
      const yOffset = i * rowsPerTask
      const taskH = Math.min(rowsPerTask, h - yOffset)
      for (let j = 0; j < Math.ceil(w / colsPerTask); j++) {
        const xOffset = j * colsPerTask
        const taskW = Math.min(colsPerTask, w - xOffset)
        this.taskqueue.push({
          type: 'task',
          jobId: this.jobId,
          jobToken: this.jobToken,
          pixelSize: screen.scale,
          taskNumber: taskNumber++,
          xOffset,
          yOffset,
          w: taskW,
          h: taskH,
          frameWidth: w,
          frameHeight: h,
          frameTopLeft,
          frameBottomRight,
          // CPU 側で使えるよう z0 をワーカーへ渡す
          z0Real: z0Real,
          z0Imag: z0Imag,
          paramHash: `julia-${this.max_iter}-${this.smooth}-${this.supersampling}-${this.fractalType}-${this.iterationFunction}-${this.juliaComponents}-${this.juliaCRe}-${this.juliaCIm}-${this.escapeRadius}-${z0Real}-${z0Imag}-${JSON.stringify(this._convergenceSupersampling)}`,
          resetCaches: false,
          skipTopLeft,
          smooth: this.smooth,
          supersampling: screen.scale === 1 ? this.supersampling : 0,
          convergenceSupersampling: screen.scale === 1 ? this._convergenceSupersampling : null,
          periodRotation: this._periodRotation,
          periodStyle: this.paletteComponent.palette.periodStyle,
          showPeriodLabels: screen.last && this._showPeriodLabels,
          maxIter: this.max_iter,
          precision: this.precision,
          requiredPrecision: this.requiredPrecision,
          fractalType: this.fractalType,
          juliaComponents: this.juliaComponents,
          juliaFixed: this.juliaFixed,
          juliaRe: this.juliaCRe,
          juliaIm: this.juliaCIm,
          iterationFunction: this.iterationFunction,
          escapeRadius: this.escapeRadius,
          trapSpec: this.paletteComponent?.palette?.trapSpec ?? null,
        })
      }
    }
    this.tasksLeft = this.taskqueue.length
    for (const worker of this.workers) worker.pickTask()
  }

  startNextOrbitTrapGpuJob() {
    this._revokeJobToken()
    this._createJobToken(this.paletteComponent.palette.trapSpec.mode === 'tia')

    const screen = this.offscreens[this.offscreens.length - 1]
    const w = screen.buffer.width
    const h = screen.buffer.height
    this.jobLevel = this.offscreens.length - 1
    this.runningGpuJob = this.jobToken
    this.jobStartedAt = Date.now()

    if (this.progress) this.progress.start(null, { backend: 'WebGPU', canvasInteractionAt: this.canvasInteractionAt })
    const frameTopLeft = this.canvas2complex(0, 0)
    const roundup = (value) => Math.ceil(value / screen.scale) * screen.scale
    const frameBottomRight = this.canvas2complex(roundup(this.width), roundup(this.height))
    const z0Real = document.getElementById('z0-real') ? parseFloat(document.getElementById('z0-real').value) || 0 : 0
    const z0Imag = document.getElementById('z0-imag') ? parseFloat(document.getElementById('z0-imag').value) || 0 : 0
    const paletteObj = this.paletteComponent.palette
    const { trapSpec, patternColors, patternCycles, inSetColor } = paletteObj
    this._lastOrbitTrapGpuRenderKey = _orbitTrapGpuRenderKey(paletteObj)
    const task = {
      type: 'task',
      jobId: this.jobId,
      jobToken: this.jobToken,
      pixelSize: screen.scale,
      taskNumber: 0,
      xOffset: 0,
      yOffset: 0,
      w,
      h,
      frameWidth: w,
      frameHeight: h,
      frameTopLeft,
      frameBottomRight,
      paramHash: `julia-orbit-gpu-${this.max_iter}-${this.smooth}-${this.supersampling}-${this.fractalType}-${this.iterationFunction}-${this.juliaComponents}-${this.juliaCRe}-${this.juliaCIm}-${this.escapeRadius}-${z0Real}-${z0Imag}-${this._lastOrbitTrapGpuRenderKey}`,
      resetCaches: false,
      skipTopLeft: false,
      smooth: this.smooth,
      supersampling: this.supersampling,
      maxIter: this.max_iter,
      precision: this.precision,
      requiredPrecision: this.requiredPrecision,
      fractalType: this.fractalType,
      iterationFunction: this.iterationFunction,
      z0: [z0Real, z0Imag],
      z0Real,
      z0Imag,
      juliaComponents: this.juliaComponents,
      juliaFixed: this.juliaFixed,
      juliaRe: this.juliaCRe,
      juliaIm: this.juliaCIm,
      escapeRadius: this.escapeRadius,
      trapSpec,
      colorPatternId: _orbitTrapColorPatternId(paletteObj),
      patternColors,
      patternCycles,
      inSetColor,
      borrowTiaWorker: trapSpec.mode === 'tia' ? () => {
        for (const candidate of this.workers) {
          const lease = candidate.borrowForPeriodRefinement?.()
          if (lease) return lease
        }
        return null
      } : undefined,
      onUpdate: (answer) => this.onGpuUpdate(answer),
    }
    if (trapSpec.mode === 'tia') task.onProgress = gpuProgressReporter(this, task)
    this.orbitTrapGpu.process(task)
  }

  startNextGpuJob() {
    this._revokeJobToken()
    this._createJobToken(this._periodRotation != null)

    const screen = this.offscreens[this.offscreens.length - 1]
    const w = screen.buffer.width
    const h = screen.buffer.height
    this.jobLevel = this.offscreens.length - 1
    this.runningGpuJob = this.jobToken
    this.jobStartedAt = Date.now()

    if (this.progress) this.progress.start(null, { backend: 'WebGPU', canvasInteractionAt: this.canvasInteractionAt })

    const frameTopLeft = this.canvas2complex(0, 0)
    const roundup = (v) => Math.ceil(v / screen.scale) * screen.scale
    const frameBottomRight = this.canvas2complex(roundup(this.width), roundup(this.height))
    const z0Real = document.getElementById('z0-real') ? parseFloat(document.getElementById('z0-real').value) || 0 : 0
    const z0Imag = document.getElementById('z0-imag') ? parseFloat(document.getElementById('z0-imag').value) || 0 : 0
    const task = {
      type: 'task',
      jobId: this.jobId,
      jobToken: this.jobToken,
      pixelSize: screen.scale,
      taskNumber: 0,
      xOffset: 0,
      yOffset: 0,
      w,
      h,
      frameWidth: w,
      frameHeight: h,
      frameTopLeft,
      frameBottomRight,
      paramHash: `julia-gpu-${this.max_iter}-${this.smooth}-${this.supersampling}-${this.fractalType}-${this.iterationFunction}-${this.juliaComponents}-${this.juliaCRe}-${this.juliaCIm}-${this.escapeRadius}-${z0Real}-${z0Imag}-${JSON.stringify(this._convergenceSupersampling)}`,
      resetCaches: false,
      skipTopLeft: false,
      smooth: this.smooth,
      supersampling: this.supersampling,
      maxIter: this.max_iter,
      precision: this.precision,
      requiredPrecision: this.requiredPrecision,
      fractalType: this.fractalType,
      juliaComponents: this.juliaComponents,
      juliaFixed: this.juliaFixed,
      juliaRe: this.juliaCRe,
      juliaIm: this.juliaCIm,
      iterationFunction: this.iterationFunction,
      z0: [z0Real, z0Imag],
      trapSpec: this.paletteComponent.palette.trapSpec,
      periodRotation: this._periodRotation,
      periodStyle: this.paletteComponent.palette.periodStyle,
      showPeriodLabels: this._showPeriodLabels,
      escapeRadius: this.escapeRadius,
      readEscapeZ: isConvergenceIteration(this.iterationFunction),
      convergenceSupersampling: this._convergenceSupersampling,
    }
    this.juliaGpu.process(task, gpuProgressReporter(this, task))
  }

  onResult(answer) {
    const task = answer.task
    if (task.jobToken !== this.jobToken) return
    const offscreen = this.offscreens[this.jobLevel]
    if (!offscreen) return
    offscreen.writeTile(answer, this.smooth)
    this.tasksLeft--
    if (this.progress) this.progress.update()
    if (this.tasksLeft === 0) {
      this.interactivePreviewTransform = null
      if (answer.rgba) offscreen.renderRgba(undefined, !!answer.orbitPeriods)
      else offscreen.render(this.palette, this.max_iter, this.smooth, this.paletteComponent.palette, this.paletteComponent.rotate)
      this.startNextJob()
    }
  }

  onGpuUpdate(answer) {
    if (answer.jobToken !== this.jobToken) return

    // CPU へ切り替える代わりに、待っている最新の表示を描く。
    if ((answer.periodGpuError || answer.customGpuError || answer.customCpuFallback || answer.fallbackToCpu) &&
      this._startDeferredRender()) return

    if (answer.periodGpuError) {
      console.warn('Julia Orbit Period GPU rendering failed:', answer.periodGpuError)
      this._periodGpuFallbackJob = this.jobId
      this.jobLevel = -1
      this.startNextJob()
      return
    }

    if (answer.customGpuError || answer.customCpuFallback) {
      if (answer.customGpuError) console.warn('Julia WebGPU rendering failed:', answer.customGpuError)
      this._customGpuFallbackJob = this.jobId
      this.jobLevel = -1
      this.startNextJob()
      return
    }

    if (answer.fallbackToCpu) {
      this._orbitTrapGpuFallbackJob = this.jobId
      this.jobLevel = -1
      this.startNextJob()
      return
    }

    if (!iterationFunctionHasError) setIterationFunctionLabelError(false)

    const offscreen = this.offscreens[this.offscreens.length - 1]
    if (!offscreen) return
    const movedSinceStart = this._previewSinceJobStart()
    this.interactivePreviewTransform = null
    this.previewAtJobStart = null

    if (answer.tiaDiagnostics) this.progress?.setBackend(answer.tiaDiagnostics.corrected === answer.tiaDiagnostics.pixels ? 'CPU' : answer.tiaDiagnostics.corrected ? 'WebGPU + CPU' : 'WebGPU')
    if (answer.finishedOnCpu) this.progress?.setBackend('WebGPU + CPU', answer.undecided)
    if (answer.rgba) {
      offscreen.renderRgba(answer.rgba, !!answer.orbitPeriods, answer.orbitPeriods)
      this._gpuFramePresented(answer, movedSinceStart)
      return
    }

    offscreen.values.set(answer.values)
    if (this.smooth && answer.smooth) offscreen.smooth.set(answer.smooth)
    if (answer.signs) offscreen.signs.set(answer.signs)
    if (answer.zreal) offscreen.zreal.set(answer.zreal)
    if (answer.zimag) offscreen.zimag.set(answer.zimag)
    if (answer.otData) offscreen.otData.set(answer.otData)

    offscreen.render(this.palette, this.max_iter, this.smooth, this.paletteComponent.palette, this.paletteComponent.rotate)
    this._gpuFramePresented(answer, movedSinceStart)
  }

  _gpuFramePresented(answer, movedSinceStart) {
    // 描画中に動かした分は、完成した画像に重ねて現在の表示位置へ合わせる。
    if (movedSinceStart) {
      const { scale, tx, ty } = movedSinceStart
      this.previewTransform(scale, tx, ty, { drag: scale === 1 })
    }
    if (!answer.isFinished) return
    this.runningGpuJob = null
    this.progress?.finish()
    this._startDeferredRender()
  }

  _previewSinceJobStart() {
    const now = this.interactivePreviewTransform
    const start = this.previewAtJobStart
    if (!now || now === start) return null
    if (!start) return now
    const scale = now.scale / start.scale
    return { scale, tx: now.tx - scale * start.tx, ty: now.ty - scale * start.ty }
  }

  _startDeferredRender() {
    const options = this.deferredRender
    if (!options) return false
    this.render({ ...options, waitForRunningJob: false })
    return true
  }

  async render({ canvasInteractionAt, waitForRunningJob = canvasInteractionAt != null } = {}) {
    if (!this.canvas.width || !this.canvas.height) return
    // 操作中は実行中の GPU 描画を待ち、取り消し続けて画面が更新されなくなるのを防ぐ。
    if (waitForRunningJob && this.runningGpuJob && this.runningGpuJob === this.jobToken) {
      this.progress?.supersedeCanvasStatus()
      this.deferredRender = { canvasInteractionAt }
      clearTimeout(this.deferredRenderTimer)
      this.deferredRenderTimer = setTimeout(() => this._startDeferredRender(),
        Math.max(0, GPU_INTERACTIVE_STALL_LIMIT_MS - (Date.now() - this.jobStartedAt)))
      return
    }
    // 手動座標・配色・リサイズなどは以前のジェスチャーの変形を引き継がない。
    if (canvasInteractionAt == null) this.interactivePreviewTransform = null
    this.previewAtJobStart = this.interactivePreviewTransform
    if (!this.offscreens || this.offscreens.length === 0) this.initOffscreens()
    this.jobId++
    this._updatePrecision()
    this.canvasInteractionAt = canvasInteractionAt
    // 実行中ジョブがあれば中断する
    this._revokeJobToken()
    this.taskqueue.length = 0
    this.jobLevel = -1
    this._convergenceSupersampling = palette.getConvergenceSupersampling(
      this.paletteComponent, this.iterationFunction, this.supersampling,
    )
    this._periodRotation = this.paletteComponent.palette.colorsOrbitPeriod ? Number(this.paletteComponent.rotate) : null
    this._skippedPixels = false
    this._periodStyleKey = JSON.stringify(this.paletteComponent.palette.periodStyle)
    this._showPeriodLabels = !!this.paletteComponent.palette.showPeriodLabels
    this._lastTrapSpecKey = _trapSpecKey(this.paletteComponent.palette.trapSpec)
    this._lastOrbitTrapGpuRenderKey = null
    this.startNextJob()
  }
}

let gpuJobSerial = 0

// Worker は Blob URL の取り消しを同期リクエストで検出して計算を中断する。
// GPU だけで完結するジョブは番号の比較で足りるため、ブラウザープロセスとの同期通信を伴う URL を作らない。
function createJobToken(usesWorker) {
  return usesWorker ? URL.createObjectURL(new Blob()) : `gpu:${++gpuJobSerial}`
}

function releaseJobToken(token) {
  if (token.startsWith('blob:')) URL.revokeObjectURL(token)
}

// 1行が短いタイルでは、行ごとに subarray を作るより要素を直接写す方が速い。
function copyTile(target, targetWidth, source, { xOffset, yOffset, w, h }) {
  for (let row = 0, from = 0; row < h; row++) {
    let to = (yOffset + row) * targetWidth + xOffset
    if (w > 64) {
      target.set(source.subarray(from, from + w), to)
      from += w
    } else {
      for (const end = from + w; from < end;) target[to++] = source[from++]
    }
  }
}

class Offscreen {
  constructor(canvas, scale, first, last) {
    this.canvas = canvas
    this.scale = scale
    this.first = first
    this.last = last
    this.maincontext = canvas.getContext('2d')

    this.offscreen = document.createElement('canvas')
    this.offscreen.width = Math.ceil(this.canvas.width / scale)
    this.offscreen.height = Math.ceil(this.canvas.height / scale)
    this.offscreencontext = this.offscreen.getContext('2d')
    this.buffer = this.offscreencontext.createImageData(this.offscreen.width, this.offscreen.height)
    this.rgba = new Uint32Array(this.buffer.data.buffer)
    this.values = new Int32Array(this.buffer.width * this.buffer.height)
    this.smooth = new Uint8Array(this.buffer.width * this.buffer.height)
    this.signs = new Int8Array(this.buffer.width * this.buffer.height)
    this.zreal = new Float32Array(this.buffer.width * this.buffer.height)
    this.zimag = new Float32Array(this.buffer.width * this.buffer.height)
    // Orbit trapデータ用バッファ
    this.otData = new Float32Array(this.buffer.width * this.buffer.height)

    this.smoothscreen = document.createElement('canvas')
    this.smoothscreen.width = this.offscreen.width
    this.smoothscreen.height = this.offscreen.height
    this.smoothscreencontext = this.smoothscreen.getContext('2d')
    this.smoothbuffer = this.smoothscreencontext.createImageData(this.smoothscreen.width, this.smoothscreen.height)
  }

  /** CPU の1タイル分の結果を画面用バッファへ反映する */
  writeTile(answer, withSmooth) {
    const { task } = answer
    const width = this.buffer.width
    if (answer.rgba) {
      copyTile(this.rgba, width, new Uint32Array(answer.rgba.buffer, answer.rgba.byteOffset, task.w * task.h), task)
      if (answer.orbitPeriods) {
        this.orbitPeriods ??= new Uint32Array(width * this.buffer.height)
        copyTile(this.orbitPeriods, width, answer.orbitPeriods, task)
      }
      return
    }
    copyTile(this.values, width, answer.values, task)
    if (withSmooth && answer.smooth) copyTile(this.smooth, width, answer.smooth, task)
    if (answer.signs) copyTile(this.signs, width, answer.signs, task)
    if (answer.zreal) copyTile(this.zreal, width, answer.zreal, task)
    if (answer.zimag) copyTile(this.zimag, width, answer.zimag, task)
    if (answer.otData) copyTile(this.otData, width, answer.otData, task)
  }

  renderRgba(rgba, showPeriodLabels = false, orbitPeriods = this.orbitPeriods) {
    if (rgba) this.buffer.data.set(rgba)
    this.offscreencontext.putImageData(this.buffer, 0, 0)
    if (showPeriodLabels && orbitPeriods) {
      const pixelRatio = this.canvas.clientWidth ? this.buffer.width / this.canvas.clientWidth : 1
      drawOrbitPeriodLabels(this.offscreencontext, orbitPeriods, pixelRatio)
    }
    this.orbitPeriods = null
    this.maincontext.imageSmoothingEnabled = false
    this.maincontext.drawImage(
      this.offscreen,
      0,
      0,
      this.offscreen.width * this.scale,
      this.offscreen.height * this.scale,
    )
    onNormalBuddhabrotSourcePresented(this.canvas)
  }

  render(palette, _max_iter, withSmooth, paletteObj = null, rotate = 0) {
    const bufferData = this.buffer.data // Uint8ClampedArray
    const smoothData = this.smoothbuffer.data // Uint8ClampedArray
    const values = this.values // Int32Array
    const smooth = this.smooth // Uint8Array
    const signs = this.signs // Int8Array

    // ピクセル着色はパレットオブジェクト側へ委譲する
    if (paletteObj) {
      paletteObj.renderPixels(
        bufferData,
        smoothData,
        values,
        smooth,
        signs,
        palette,
        withSmooth,
        this.zreal,
        this.zimag,
        this.otData,
        rotate,
      )
    } else {
      // paletteObj がない場合は lookup buffer を直接使う
      for (let i = 0; i < values.length; i++) {
        const iter = values[i]
        bufferData[i * 4] = palette[iter * 4]
        bufferData[i * 4 + 1] = palette[iter * 4 + 1]
        bufferData[i * 4 + 2] = palette[iter * 4 + 2]
        bufferData[i * 4 + 3] = palette[iter * 4 + 3]
      }
    }

    this.offscreencontext.putImageData(this.buffer, 0, 0)
    this.maincontext.imageSmoothingEnabled = false
    this.maincontext.drawImage(
      this.offscreen,
      0,
      0,
      this.offscreen.width * this.scale,
      this.offscreen.height * this.scale,
    )
    if (withSmooth && paletteObj?.supportsSmooth) {
      this.smoothscreencontext.putImageData(this.smoothbuffer, 0, 0)
      this.maincontext.drawImage(
        this.smoothscreen,
        0,
        0,
        this.smoothscreen.width * this.scale,
        this.smoothscreen.height * this.scale,
      )
    }

    onNormalBuddhabrotSourcePresented(this.canvas)
  }
}

const RENDER_PROGRESS_LABELS = {
  rendering: 'Rendering…',
  tiles: 'CPU tiles',
  pixels: 'Calculated pixels',
  gpuRows: 'GPU rows',
  correction: 'CPU refinement',
  samples: 'Sample attempts',
  presenting: 'Preparing image…',
}

function gpuProgressReporter(renderer, task) {
  return (stage, done, total) => {
    if (task.jobToken !== renderer.jobToken ||
        (task.viewRevision != null && task.viewRevision !== renderer.viewRevision)) return
    renderer.progress?.report(stage, done, total)
  }
}

class ProgressMonitor {
  constructor(indicator, timeElementId = 'renderTimeValue') {
    this.indicator = indicator
    this.label = indicator.querySelector('.render-indicator-label')
    this.canvasName = indicator.getAttribute('aria-label')
    this.timeElementId = timeElementId
    this.activeTimeElementId = timeElementId
    this.lastHiddenAt = Number.NEGATIVE_INFINITY
    this.finishedAt = null
    this.lastStartAt = Number.NEGATIVE_INFINITY
    this.quietSince = null
    this.completed = true
    this.showTimer = null
    this.finishTimer = null
  }

  start(tasks, {
    timeElementId = this.timeElementId, backend = 'CPU', continuous = false, startedAt, canvasInteractionAt,
    stage = tasks == null ? 'rendering' : 'tiles',
  } = {}) {
    const sameInteraction = canvasInteractionAt != null && canvasInteractionAt === this.canvasInteractionAt &&
      !this.canvasStatusSuperseded
    this._cancelPendingStatus()
    if (canvasInteractionAt != null && !sameInteraction && !this.indicator.hidden) this._hide()
    this.continuous = continuous
    this.backend = backend
    this.undecided = 0
    this.canvasInteractionAt = canvasInteractionAt
    this.canvasStatusSuperseded = false
    // スライダーなどで描画が続くときも、途中の Render time を次々に表示しない。
    const now = Date.now()
    const consecutive = now - this.lastStartAt < PROGRESS_INDICATOR_CONSTANTS.QUIET_MS
    this.quietSince = canvasInteractionAt ?? (consecutive ? now : null)
    this.lastStartAt = now
    if (timeElementId) ProgressMonitor.statusOwner = this
    this.activeTimeElementId = timeElementId
    this.stage = stage
    this.tasks = tasks
    this.done = 0
    this.completed = false
    this.startTime = startedAt ?? Date.now()
    this.finishedAt = null

    this._clearProgressText()
    if (continuous) {
      // 上限のない標本数は既存の Samples 表示だけを更新する。
      this._hide()
      this._showBackend()
    } else {
      if (canvasInteractionAt != null) this._showPreviousRenderTime()
      else this._hidePreviousRenderTime()
      this._showWithCooldown()
    }
  }

  _showBackend() {
    if (ProgressMonitor.statusOwner !== this) return
    const badge = document.getElementById('render-backend')
    if (badge.textContent !== this.backend) badge.textContent = this.backend
    badge.title = this.undecided ? t('{count} pixels drawn as interior are undecided', { count: this.undecided }) : ''
  }

  // undecided は、内側と確かめられないまま内側の色で描いた画素の数。
  setBackend(backend, undecided = 0) {
    this.backend = backend
    this.undecided = undecided
    if (this.continuous || !this.indicator.hidden) this._showBackend()
  }

  _hidePreviousRenderTime() {
    if (!this.activeTimeElementId || ProgressMonitor.statusOwner !== this) return
    const el = document.getElementById(this.activeTimeElementId)
    if (el && el.style.visibility !== 'hidden') el.style.visibility = 'hidden'
  }

  _showPreviousRenderTime() {
    if (!this.activeTimeElementId || ProgressMonitor.statusOwner !== this) return
    const el = document.getElementById(this.activeTimeElementId)
    if (el?.textContent && el.style.visibility === 'hidden') el.style.visibility = 'visible'
  }

  _clearProgressText() {
    if (ProgressMonitor.statusOwner !== this) return
    const el = document.getElementById('render-progress')
    if (el.textContent) el.textContent = ''
  }

  update(amount = 1) {
    if (amount > 0 && this.tasks > 0 && this.done < this.tasks) {
      this.report(this.stage, this.done + amount, this.tasks)
    }
  }

  report(stage, done = 0, total = null) {
    if (this.completed || this.continuous || this.canvasStatusSuperseded) return
    const phaseChanged = this.stage !== stage
    const next = total > 0 ? Math.min(done, total) : 0
    if (!phaseChanged && next <= this.done) return
    this.stage = stage
    this.tasks = total
    this.done = next
    if (this.indicator.hidden) return
    const now = Date.now()
    if (phaseChanged || next === total || now - this.lastUpdate >= PROGRESS_INDICATOR_CONSTANTS.UPDATE_INTERVAL_MS) {
      this._draw(now)
    }
  }

  finish(options = {}) {
    this._cancelPendingStatus()
    this.completed = true
    // 表示を待った時間は含めない。停止／完了が重複しても最初の時刻を使う。
    if (this.finishedAt === null) this.finishedAt = Date.now()
    this._hide()
    if (ProgressMonitor.statusOwner !== this) return

    if (options.showRenderTime === false || this.canvasStatusSuperseded || !this.activeTimeElementId) {
      this._showPreviousRenderTime()
      ProgressMonitor.statusOwner = null
      return
    }

    const publish = () => {
      this.finishTimer = null
      if (ProgressMonitor.statusOwner !== this) return
      const el = document.getElementById(this.activeTimeElementId)
      if (el) {
        const time = (this.finishedAt - this.startTime).toFixed(0) + 'ms'
        if (el.textContent !== time) el.textContent = time
        if (el.style.visibility !== 'visible') el.style.visibility = 'visible'
      }
      this._showBackend()
      ProgressMonitor.statusOwner = null
    }
    const wait = this.quietSince == null ? 0 : this.quietSince + PROGRESS_INDICATOR_CONSTANTS.QUIET_MS - Date.now()
    if (wait > 0) this.finishTimer = window.setTimeout(publish, wait)
    else publish()
  }

  supersedeCanvasStatus() {
    if (this.canvasInteractionAt == null) return
    this.canvasStatusSuperseded = true
    this._cancelPendingStatus()
    if (!this.indicator.hidden) this._hide()
    this._showPreviousRenderTime()
  }

  _draw(now = Date.now()) {
    const measured = this.tasks > 0
    const phase = measured && this.done === this.tasks ? 'presenting' : this.stage
    const stageLabel = t(RENDER_PROGRESS_LABELS[phase])
    const percent = measured && this.done < this.tasks ? Math.floor((100 * this.done) / this.tasks) : null
    const text = percent == null ? stageLabel : t('{stage} {progress}%', { stage: stageLabel, progress: percent })
    this.lastUpdate = now
    // ライブリージョンにしない。同じ整数値で DOM を更新しない。
    if (this.phaseLabel !== phase) {
      this.indicator.setAttribute('aria-label', t('{canvas}: {stage}', { canvas: t(this.canvasName), stage: stageLabel }))
      this.phaseLabel = phase
    }
    if (this.percent !== percent) {
      if (percent == null) this.indicator.removeAttribute('aria-valuenow')
      else {
        this.indicator.setAttribute('aria-valuenow', percent)
        this.indicator.style.setProperty('--render-fraction', percent / 100)
      }
      this.percent = percent
    }
    if (this.label.textContent !== text) this.label.textContent = text
    if (ProgressMonitor.statusOwner === this) {
      const status = document.getElementById('render-progress')
      if (status.textContent !== text) status.textContent = text
    }
  }

  _showWithCooldown() {
    // 操作中は最後に隠した時刻と直近の入力のうち新しい方から 500ms 待つ。
    const hiddenSince = Math.max(this.lastHiddenAt, this.canvasInteractionAt ?? Number.NEGATIVE_INFINITY)
    const wait = PROGRESS_INDICATOR_CONSTANTS.MIN_HIDDEN_INTERVAL_MS - (Date.now() - hiddenSince)
    if (!this.indicator.hidden || (wait <= 0 && this.canvasInteractionAt == null)) {
      this._show()
      return
    }

    this.showTimer = window.setTimeout(() => {
      this.showTimer = null
      if (!this.completed && !this.canvasStatusSuperseded) this._show()
    }, Math.max(0, wait))
  }

  _show() {
    this._hidePreviousRenderTime()
    this._showBackend()
    this._draw()
    if (this.indicator.hidden) this.indicator.hidden = false
  }

  _hide() {
    if (!this.indicator.hidden) this.indicator.hidden = true
    this.lastHiddenAt = Date.now()
    this._clearProgressText()
  }

  _cancelPendingStatus() {
    if (this.showTimer != null) {
      window.clearTimeout(this.showTimer)
      this.showTimer = null
    }
    if (this.finishTimer != null) {
      window.clearTimeout(this.finishTimer)
      this.finishTimer = null
    }
  }
}

function renderPalette(palette, paletteObj, rotate = 0) {
  if (!palette || EMBEDDED_MODE) return
  const ctx = paletteCanvasElement.getContext('2d')
  const width = paletteCanvasElement.offsetWidth
  const height = paletteCanvasElement.offsetHeight
  paletteCanvasElement.width = width
  paletteCanvasElement.height = height

  // プレビュー描画もパレットオブジェクト側へ委譲する
  if (paletteObj) {
    paletteObj.renderPreview(ctx, width, height, palette, rotate)
    return
  }

  // paletteObj がない場合は単純な lookup buffer 表示にする
  const offset = 4
  const paletteSize = palette.length / 4 - offset
  for (let i = 0; i < paletteSize; i++) {
    const colorIndex = i + offset
    const pos = Math.floor((i * width) / paletteSize)
    const w = Math.floor(((i + 1) * width) / paletteSize) - pos
    const r = palette[colorIndex * 4]
    const g = palette[colorIndex * 4 + 1]
    const b = palette[colorIndex * 4 + 2]
    ctx.fillStyle = `rgb(${r},${g},${b})`
    ctx.fillRect(pos, 0, w, height)
  }
}

function initSettingsKeyboard(settings, body, mobile) {
  const viewport = window.visualViewport
  if (!viewport) return
  const app = document.body
  let width = 0
  let shift = 0
  let releaseTimer = null

  function release() {
    clearTimeout(releaseTimer)
    releaseTimer = null
    width = 0
    shift = 0
    settings.classList.remove('editing')
    settings.style.removeProperty('translate')
    app.style.removeProperty('--app-height')
  }

  function scheduleRelease() {
    clearTimeout(releaseTimer)
    releaseTimer = setTimeout(release, 350)
  }

  function adjust() {
    if (!width) return
    if (!mobile.matches || width !== window.innerWidth) {
      release()
      return
    }
    // iOS のキーボード収納中は最後の画面変化から待ち直す。
    if (releaseTimer !== null) scheduleRelease()

    // 設定欄の寸法は変えず、キーボードの上にスクロール領域を移す。
    const bounds = body.getBoundingClientRect()
    const top = bounds.top - shift
    const bottom = bounds.bottom - shift
    const visibleBottom = viewport.offsetTop + viewport.height
    shift = Math.min(0, visibleBottom - bottom)
    if (top + shift < viewport.offsetTop) shift = viewport.offsetTop - top
    settings.style.translate = `0 ${shift}px`

    const field = document.activeElement
    if (releaseTimer !== null || !body.contains(field)) return
    // Safari の自動スクロール後にも、入力欄と直前のラベルを見える位置に戻す。
    const rect = field.getBoundingClientRect()
    const space = Math.min(bounds.height, viewport.height)
    const margin = Math.min(24, Math.max(0, space - rect.height - 4))
    const start = top + shift + margin
    const end = top + shift + space - 4
    if (rect.bottom > end) body.scrollTop += rect.bottom - end
    else if (rect.top < start) body.scrollTop += rect.top - start
  }

  body.addEventListener('focusin', (event) => {
    if (!mobile.matches || !event.target.matches('textarea, input[type=text], input[type=number], input:not([type])')) return
    clearTimeout(releaseTimer)
    releaseTimer = null
    if (!width) {
      // キーボード開閉中の dvh の変化で描画バッファが作り直されるのを防ぐ。
      width = window.innerWidth
      settings.classList.add('editing')
      app.style.setProperty('--app-height', `${app.getBoundingClientRect().height}px`)
    }
    requestAnimationFrame(adjust)
  })
  body.addEventListener('focusout', () => {
    // 次の入力欄へのフォーカス移動とキーボードの収納を待つ。
    if (width) scheduleRelease()
  })
  viewport.addEventListener('resize', adjust)
  viewport.addEventListener('scroll', adjust)
  window.addEventListener('resize', adjust)
}

// 設定欄の項目をメニューのすぐ下までスクロールする。initSettingsNavigation() で設定する。
let scrollToSettingsSection

function initSettingsNavigation() {
  const scroll = document.querySelector('.settings-scroll')
  const body = document.querySelector('.settings-body')
  const pinned = document.querySelector('.settings-pinned')
  const navigation = document.querySelector('.settings-jumps')
  const jumps = [...navigation.querySelectorAll('button')]
  const sections = jumps.map((button) => document.getElementById(button.getAttribute('aria-controls')))
  const mobile = matchMedia('(max-width: 959px)')
  const preview = document.getElementById('julia-mb-preview-wrap')
  const coordinates = document.getElementById('panel-navigate')
  let selected = 0

  // 画面幅に応じてメニュー、プレビュー、座標入力の位置を切り替える。
  function arrangeSettings() {
    if (mobile.matches) {
      body.before(navigation)
      body.prepend(preview)
      document.getElementById('animation-panel').before(coordinates)
    } else {
      pinned.append(navigation)
      document.getElementById('panel-explore').prepend(preview)
      document.getElementById('mandelbrot').append(coordinates)
    }
    body.scrollTop = scroll.scrollTop = 0
    updateCurrentSection()
  }

  mobile.addEventListener('change', arrangeSettings)
  arrangeSettings()
  initSettingsKeyboard(document.getElementById('settings'), body, mobile)

  function scrollTarget() {
    return getComputedStyle(body).overflowY === 'auto' ? body : scroll
  }

  // 固定されたメニューのすぐ下に項目の先頭を合わせる。
  function scrollToSection(section) {
    const target = scrollTarget()
    // 高さが小さい画面ではナビゲーションだけが固定される。
    const offset = target === body && !mobile.matches ? pinned.offsetHeight || navigation.offsetHeight : 0
    target.scrollTop += section.getBoundingClientRect().top - target.getBoundingClientRect().top - offset
  }

  function updateCurrentSection() {
    const target = scrollTarget()
    const top = navigation.getBoundingClientRect().bottom + 1
    // 末尾では見出しを上端まで移動できないため、表示中の移動先を優先する。
    const atEnd = target.scrollHeight - target.scrollTop <= target.clientHeight + 1
    if (!atEnd || !jumps[selected]?.offsetHeight || sections[selected].getBoundingClientRect().top < top - 2) {
      selected = jumps.findIndex((button) => button.offsetHeight)
      for (const [index, section] of sections.entries()) {
        if (jumps[index].offsetHeight && section.getBoundingClientRect().top <= top) selected = index
      }
    }
    for (const [index, button] of jumps.entries()) {
      if (index === selected) button.setAttribute('aria-current', 'location')
      else button.removeAttribute('aria-current')
    }
  }

  body.addEventListener('scroll', updateCurrentSection)
  scroll.addEventListener('scroll', updateCurrentSection)
  const observer = new ResizeObserver(updateCurrentSection)
  observer.observe(body)
  for (const section of sections) observer.observe(section)
  for (const [index, button] of jumps.entries()) {
    button.addEventListener('click', () => {
      const section = sections[index]
      if (!mobile.matches && section.id === 'panel-explore') scrollTarget().scrollTop = 0
      else scrollToSection(section)
      section.focus({ preventScroll: true })
      selected = index
      updateCurrentSection()
    })
  }
  return scrollToSection
}

function initMenu() {
  const menuToggle = document.getElementById('menu-toggle')
  menuToggle.addEventListener('click', (_e) => {
    const menu = document.getElementById('settings')
    const hidden = menu.classList.toggle('hidden')
    menuToggle.classList.toggle('hidden', hidden)
    menuToggle.setAttribute('aria-expanded', String(!hidden))
    const description = t(hidden ? 'Show settings' : 'Hide settings')
    menuToggle.setAttribute('aria-label', description)
    menuToggle.setAttribute('title', description)
    if (!isFullscreenActive() || document.getElementById('mandelbrot').classList.contains('canvas-reduced')) scheduleResize()
  })
}

initMenu()

/** PC でキャンバス上に表示する座標入力の開閉と位置を管理する。 */
function initCanvasNavigation() {
  const panel = document.getElementById('panel-navigate')
  const toggle = document.getElementById('navigate-toggle')
  toggle.addEventListener('click', () => {
    const collapsed = panel.classList.toggle('collapsed')
    toggle.setAttribute('aria-expanded', String(!collapsed))
    const description = t(collapsed ? 'Show coordinates' : 'Hide coordinates')
    toggle.setAttribute('aria-label', description)
    toggle.setAttribute('title', description)
  })
  for (const input of [DOM.coords.x, DOM.coords.y, DOM.coords.zoom]) {
    input.addEventListener('keydown', (event) => {
      if (event.key !== 'Enter' || event.isComposing) return
      event.preventDefault()
      DOM.coords.apply.click()
    })
  }

  // キャンバス下端の詳細表示に重ならないよう、その高さだけ座標入力を上げる。
  const view = document.getElementById('mandelbrot')
  const details = [document.getElementById('detail-popup'), document.getElementById('julia-detail-popup')]
  const observer = new ResizeObserver(() => {
    const heights = view.classList.contains('canvas-reduced') ? [] :
      details.filter((detail) => view.contains(detail)).map((detail) => detail.offsetHeight)
    view.style.setProperty('--detail-height', `${Math.max(0, ...heights)}px`)
  })
  for (const detail of details) observer.observe(detail)
}

initCanvasNavigation()

// functionPresets を fractalType セレクトへ追加する
try {
  if (DOM.fractalTypeSelect && Array.isArray(functionPresets) && functionPresets.length) {
    // まずは単純に option として追加する
    for (let i = 0; i < functionPresets.length; i++) {
      const opt = document.createElement('option')
      // 組み込み種別と衝突しない値にする
      opt.value = `preset:${i}`
      // 選択されたプリセットを特定できるよう index を保持する
      opt.dataset.presetIndex = String(i)
      // ラベルがあれば使い、なければ式を表示する
      const preset = functionPresets[i]
      const label = preset?.label ? preset.label : preset?.expr ? preset.expr : String(preset)
      opt.textContent = t(label)
      DOM.fractalTypeSelect.appendChild(opt)
      // プリセット数が非常に多い場合は遅延追加も検討余地あり
    }
  }
} catch (e) {
  console.warn('Could not add functionPresets to fractalType select', e)
}

function hasFractalTypeOption(value) {
  if (!DOM.fractalTypeSelect || value == null) return false
  return Array.from(DOM.fractalTypeSelect.options).some((option) => option.value === value)
}

function getFractalPresetValueForType(fractalType) {
  const idx = functionPresets.findIndex((preset) => (preset?.fractalType || 'custom') === fractalType)
  return idx >= 0 ? `preset:${idx}` : null
}

function applyPresetFormula(preset, selectedValue, fractalType) {
  const expr = preset.expr || String(preset)
  if (DOM.iterationFunctionInput) DOM.iterationFunctionInput.value = expr
  fractal.fractalType = fractalType
  fractal.label = preset.label || preset.expr
  fractal.iterationFunction = expr
  fractal.dataPresetIndex = selectedValue
}

function normalizeFractalTypeParams(params = {}) {
  const fallback = {
    fractalType: DEFAULT_FRACTAL_TYPE,
    iterationFunction: DEFAULT_ITERATION_FUNCTION,
    fractalDataPresetIndex: DEFAULT_FRACTAL_PRESET_VALUE,
  }
  const rawFractalType = typeof params.fractalType === 'string' ? params.fractalType : ''
  const rawPresetValue = typeof params.fractalDataPresetIndex === 'string' ? params.fractalDataPresetIndex : ''
  const presetMatch = rawPresetValue.match(/^preset:(-?\d+)$/)
  let presetIndex = presetMatch ? Number.parseInt(presetMatch[1], 10) : NaN
  const savedFormula = typeof params.iterationFunction === 'string' ? params.iterationFunction : ''
  // 保存時とプリセットの並びが異なる場合は、保存された式で選び直す。
  if (rawFractalType === 'custom' && presetIndex >= 0 && savedFormula &&
    functionPresets[presetIndex]?.expr !== savedFormula) {
    presetIndex = functionPresets.findIndex((entry) =>
      (entry.fractalType || 'custom') === rawFractalType && entry.expr === savedFormula)
  }
  const preset = presetIndex >= 0 ? functionPresets[presetIndex] : null
  const presetValue = `preset:${presetIndex}`
  const hasKnownFractalType = rawFractalType === DEFAULT_FRACTAL_TYPE || rawFractalType === 'custom'

  if (rawFractalType && !hasKnownFractalType) return fallback

  if (preset && hasFractalTypeOption(presetValue)) {
    const fractalType = preset.fractalType || 'custom'
    if (rawFractalType && rawFractalType !== fractalType) return fallback
    return {
      fractalType,
      iterationFunction: preset.expr || params.iterationFunction || fallback.iterationFunction,
      fractalDataPresetIndex: presetValue,
    }
  }

  if (rawFractalType === 'custom' && hasFractalTypeOption('preset:-1')) {
    return {
      fractalType: 'custom',
      iterationFunction: params.iterationFunction || fallback.iterationFunction,
      fractalDataPresetIndex: 'preset:-1',
    }
  }

  if (rawFractalType === DEFAULT_FRACTAL_TYPE) {
    const presetValue = getFractalPresetValueForType(DEFAULT_FRACTAL_TYPE) || fallback.fractalDataPresetIndex
    return {
      fractalType: DEFAULT_FRACTAL_TYPE,
      iterationFunction: params.iterationFunction || fallback.iterationFunction,
      fractalDataPresetIndex: presetValue,
    }
  }

  return fallback
}

const canvasElement = document.getElementById('mandelbrot-canvas')
const progressElement = document.getElementById('render-indicator')
const paletteCanvasElement = document.getElementById('palette-canvas')
const fullResToggle = document.getElementById('fullres')
const canvasScaleSelect = document.getElementById('canvas-scale')
const canvasSizeWarning = document.getElementById('canvas-size-warning')
const canvasSizeReduce = document.getElementById('canvas-size-reduce')
const canvasSizeDismiss = document.getElementById('canvas-size-dismiss')
const canvasSizeDismissedKey = 'fractal-laboratory:canvas-size-warning-dismissed'
let canvasSizeWarningDismissed = false
try {
  canvasSizeWarningDismissed = !EMBEDDED_MODE && sessionStorage.getItem(canvasSizeDismissedKey) === '1'
} catch (_e) {
  // ストレージを利用できなくても、現在のページでは閉じられるようにする。
}
const canvasResolutionOutput = document.getElementById('canvas-resolution')

const tempCanvas = document.createElement('canvas')

function createPaletteColorEditor(containerId, defaults, labels, applyColors, onChange, resetId, updateEvent = 'input') {
  const container = document.getElementById(containerId)
  const defaultValues = defaults.map((rgb) => `#${rgb.map((channel) => channel.toString(16).padStart(2, '0')).join('')}`)
  const inputs = defaultValues.map((value, index) => {
    const field = document.createElement('div')
    const label = document.createElement('label')
    const input = document.createElement('input')
    input.id = `${containerId}-${index + 1}`
    input.type = 'color'
    input.className = 'form-control form-control-color form-control-sm w-100 p-1'
    input.value = value
    label.htmlFor = input.id
    label.textContent = t(labels[index])
    field.append(label, input)
    container.appendChild(field)
    return input
  })
  const read = () => inputs.map((input) => input.value)
  const apply = () => applyColors(read().map((hex) => (
    [1, 3, 5].map((offset) => Number.parseInt(hex.slice(offset, offset + 2), 16))
  )))
  container.addEventListener(updateEvent, () => {
    apply()
    onChange()
  })
  const editor = {
    read,
    set(values) {
      inputs.forEach((input, i) => {
        const value = Array.isArray(values) ? values[i] : null
        input.value = typeof value === 'string' && /^#[0-9a-f]{6}$/i.test(value) ? value : defaultValues[i]
      })
      apply()
    },
  }
  if (resetId) {
    document.getElementById(resetId).addEventListener('click', () => {
      editor.set()
      onChange()
    })
  }
  return editor
}

function createOrbitTrapColorEditor(onChange) {
  const custom = palette.CUSTOM_ORBIT_TRAP_PALETTE
  const { COSINE_RGB, HSL_CAPTURE, TIA_TRIANGLE } = palette.COLOR_PATTERN
  const patterns = [
    [COSINE_RGB, 'ot-cosine-colors', ['Dark Color', 'Light Color']],
    [HSL_CAPTURE, 'ot-hsl-colors', ['Base Color']],
    [TIA_TRIANGLE, 'ot-tia-colors', ['Dark Color', 'Midpoint Color', 'Light Color']],
  ]
  const editors = patterns.map(([pattern, container, labels]) => [pattern, createPaletteColorEditor(
    container, palette.DEFAULT_ORBIT_TRAP_PATTERN_COLORS[pattern], labels,
    (colors) => custom.setPatternColors(pattern, colors), onChange,
  )])
  const inside = createPaletteColorEditor('ot-inside-color', [[0, 0, 0]], ['Inside Set'], ([color]) => {
    custom.inSetColor = color
  }, onChange)
  return {
    read() {
      return {
        ...Object.fromEntries(editors.map(([pattern, editor]) => [pattern, editor.read()])),
        inside: inside.read(),
      }
    },
    set(values) {
      for (const [pattern, editor] of editors) {
        const wasCrossPreset = pattern === COSINE_RGB && values?.useCrossColors === true
        editor.set(wasCrossPreset ? undefined : values?.[pattern])
      }
      inside.set(Array.isArray(values) ? [values[3]] : values?.inside)
    },
  }
}

let customPaletteEditors

class PaletteComponent {
  constructor() {
    this.listeners = []
    this.palette = palette.getPalette('mandelbrot')
    this.density = String(1)
    this.rotate = String(0)
    // this.exp = 0.9
  }

  init() {
    const select = (item) => {
      this.setPalette(item)
      this.notifyListeners()
      updateAnimationUi()
      updatePermalink()
    }
    this.editor = initPaletteEditor(select)
    this.trap = palette.CUSTOM_ORBIT_TRAP_PALETTE
    this.normal = this.palette
    document.getElementById('palette-editor-reset').addEventListener('click', () => {
      invalidateAnimation()
      // エディターの全カスタム枠を戻し、選択中の配色とエディター外の調整は保つ。
      this.editor.restore()
      select(this.normal)
    })
    document.getElementById('trap-enabled').addEventListener('change', (event) => {
      // 上の通常配色欄の高さが変わってもスイッチを同じ位置に保つ。
      const scroll = document.querySelector('.settings-scroll')
      const target = getComputedStyle(scroll).overflowY === 'auto' ? scroll : scroll.parentElement
      const top = event.target.getBoundingClientRect().top
      select(event.target.checked ? this.trap : this.normal)
      target.scrollTop += event.target.getBoundingClientRect().top - top
    })

    let _permalinkDebounceTimer = null
    const _debouncedUpdatePermalink = () => {
      clearTimeout(_permalinkDebounceTimer)
      _permalinkDebounceTimer = setTimeout(() => updatePermalink(), 300)
    }

    this.densitySlider = document.getElementById('palette-density')
    this.densitySlider.addEventListener('input', () => {
      this.setDensity(this.densitySlider.value, true, false)
      _debouncedUpdatePermalink()
    })

    this.densityInput = document.getElementById('palette-density-input')
    if (this.densityInput) {
      this.densityInput.addEventListener('input', () => {
        const val = parseFloat(this.densityInput.value)
        if (!Number.isNaN(val)) {
          this.setDensity(val, false, true)
          _debouncedUpdatePermalink()
        }
      })
    }

    this.rotateSlider = document.getElementById('palette-rotate')
    this.rotateSlider.addEventListener('input', () => {
      this.setRotate(this.rotateSlider.value, true)
      _debouncedUpdatePermalink()
    })

    this.rotateInput = document.getElementById('palette-rotate-input')
    this.rotateInput.value = this.rotate
    this.rotateInput.addEventListener('input', () => {
      if (this.rotateInput.validity.valid && this.rotateInput.value !== '') this.setRotate(this.rotateInput.value)
    })
    this.rotateInput.addEventListener('change', () => { this.rotateInput.value = this.rotate })
    this.setPalette(this.palette)

    // Orbit Trap カスタムパネルを初期化する
    this._initOrbitTrapPanel()
  }

  setPalette(palette) {
    if (!palette) return
    if (palette.trapSpec && palette !== this.trap) {
      // プリセットの形状を編集可能な設定に写し、画像データと編集済みの色は保持する。
      this.trap.updateTrapSpec({
        size: 1, angle: 0, tx: 0, ty: 0, threshold: Infinity, startIter: 0, captureStep: 1,
        shape: 'ring', ...palette.trapSpec,
      })
      this.trap.setColorPattern(palette._colorPatternId)
      palette = this.trap
    }
    this.palette = palette
    this.densitySlider.disabled = !!palette.colorsOrbitPeriod
    if (this.densityInput) this.densityInput.disabled = !!palette.colorsOrbitPeriod
    const resetDensity = document.getElementById('reset-palette-density')
    if (resetDensity) resetDensity.disabled = !!palette.colorsOrbitPeriod
    this._updateOrbitTrapPanel(palette.id)
    if (palette.trapSpec) _applyOrbitTrapSpecToUI(palette.trapSpec)
    else this.normal = palette
    document.getElementById('trap-enabled').checked = !!palette.trapSpec
    document.querySelector('[aria-controls="panel-trap"]').classList.toggle('active', !!palette.trapSpec)
    this.editor.sync(this.normal, !!palette.trapSpec)
    document.getElementById('palette-editor').hidden = !!palette.trapSpec
    document.getElementById('palette-canvas').hidden = !!palette.trapSpec
    document.getElementById('palette-options').hidden = !!palette.trapSpec || !!palette.condition || !!palette.color
    document.getElementById('smooth-option').hidden = !palette.supportsSmooth
  }

  restorePalette(data) {
    this.normal = this.editor.restore(data)
    const active = palette.getPalette(data?.id ?? 'mandelbrot')
    this.setPalette(active.trapSpec ? active : this.normal)
  }

  setDensity(density, skipControl, skipInput) {
    // スライダー値との比較がぶれないよう文字列で保持する
    this.density = String(density)
    // document.getElementById("palette-density-label").innerText = "Density (" + density + ")"
    if (!skipControl) this.densitySlider.value = this.density
    if (!skipInput && this.densityInput) this.densityInput.value = this.density
    this.notifyListeners()
  }

  setRotate(rotate, skipControl) {
    // スライダー値との比較がぶれないよう文字列で保持する
    this.rotate = String(rotate)
    // document.getElementById("palette-rotate-label").innerText = "Rotate (" + rotate + ")"
    if (!skipControl) this.rotateSlider.value = this.rotate
    this.rotateInput.value = this.rotate
    this.notifyListeners()
  }

  addListener(listener) {
    this.listeners.push(listener)
  }

  notifyListeners() {
    if (this.palette?.trapSpec) this.editor.syncTrap()
    for (const listener of this.listeners) {
      listener(this.palette)
    }
  }

  /**
   * Orbit Trap カスタム設定パネルを初期化する。
   * `orbit_trap_custom` パレット選択時のみパネルを表示し、
   * UIの変更をリアルタイムにtrapSpecへ反映する。
   */
  _initOrbitTrapPanel() {
    const panel = document.getElementById('orbit-trap-panel')
    if (!panel) return

    const customPalette = palette.CUSTOM_ORBIT_TRAP_PALETTE

    // UI変更時に設定を反映してレンダリングをトリガーする
    // bitmapのように非同期な場合を除いてsnapshot全体を再描画する
    const applyChanges = () => {
      this.notifyListeners()
      // パーマリンクにも反映
      updatePermalink()
    }
    this._initOrbitTrapCycleInputs(applyChanges)
    this._updateOrbitTrapPanel(this.palette?.id)
    _applyOrbitTrapSpecToUI(customPalette.trapSpec)

    // 形状
    const shapeSelect = document.getElementById('ot-shape')
    shapeSelect?.addEventListener('change', () => {
      customPalette.updateTrapSpec({ shape: shapeSelect.value })
      this._updateOrbitTrapModeVisibility()
      applyChanges()
    })

    // モード
    const modeSelect = document.getElementById('ot-mode')
    modeSelect?.addEventListener('change', () => {
      customPalette.updateTrapSpec({ mode: modeSelect.value })
      this._updateOrbitTrapModeVisibility()
      applyChanges()
    })

    // サイズ
    const sizeInput = document.getElementById('ot-size')
    sizeInput?.addEventListener('input', () => {
      const v = parseFloat(sizeInput.value)
      if (!Number.isNaN(v) && v >= 0) {
        customPalette.updateTrapSpec({ size: v })
        applyChanges()
      }
    })

    // --- Angle (度入力 → ラジアンに変換してtrapSpecへ) ---
    const angleInput = document.getElementById('ot-angle')
    angleInput?.addEventListener('input', () => {
      const v = parseFloat(angleInput.value)
      if (!Number.isNaN(v)) {
        customPalette.updateTrapSpec({ angle: (v * Math.PI) / 180 })
        applyChanges()
      }
    })

    // 中心の X 座標
    const txInput = document.getElementById('ot-tx')
    txInput?.addEventListener('input', () => {
      const v = parseFloat(txInput.value)
      if (!Number.isNaN(v)) {
        customPalette.updateTrapSpec({ tx: v })
        applyChanges()
      }
    })

    // 中心の Y 座標
    const tyInput = document.getElementById('ot-ty')
    tyInput?.addEventListener('input', () => {
      const v = parseFloat(tyInput.value)
      if (!Number.isNaN(v)) {
        // UI は「上=正の虚数」表示のため、内部座標（下=正）に変換して格納する
        customPalette.updateTrapSpec({ ty: -v })
        applyChanges()
      }
    })

    // --- Threshold (0入力時はInfinityに変換) ---
    const thresholdInput = document.getElementById('ot-threshold')
    thresholdInput?.addEventListener('input', () => {
      const v = parseFloat(thresholdInput.value)
      if (!Number.isNaN(v) && v >= 0) {
        customPalette.updateTrapSpec({ threshold: v === 0 ? Infinity : v })
        applyChanges()
      }
    })

    // 開始反復番号
    const startIterInput = document.getElementById('ot-start-iter')
    startIterInput?.addEventListener('input', () => {
      const v = parseInt(startIterInput.value, 10)
      if (!Number.isNaN(v) && v >= 0) {
        customPalette.updateTrapSpec({ startIter: v })
        applyChanges()
      }
    })

    // --- Capture Step (N番目の反復) ---
    const captureStepInput = document.getElementById('ot-capture-step')
    captureStepInput?.addEventListener('input', () => {
      const v = parseInt(captureStepInput.value, 10)
      if (!Number.isNaN(v) && v >= 1) {
        customPalette.updateTrapSpec({ captureStep: v })
        applyChanges()
      }
    })

    // ビットマップ背景
    const bitmapBgColorInput = document.getElementById('ot-bitmap-bg-color')
    const applyBitmapBackgroundColor = (value) => {
      const color = _normalizeOrbitTrapColorCode(value)
      if (!color) return false
      _syncOrbitTrapBitmapBackgroundInputs(color)
      customPalette.updateTrapSpec({ bitmapBackgroundColor: color })
      const preview = document.getElementById('ot-bitmap-preview')
      if (preview) {
        _drawOrbitTrapBitmapPreviewFromImageData(
          preview,
          customPalette.trapSpec?.bitmapData,
          customPalette.trapSpec?.bitmapWidth ?? 0,
          customPalette.trapSpec?.bitmapHeight ?? 0,
          color
        )
      }
      applyChanges()
      return true
    }
    bitmapBgColorInput?.addEventListener('input', () => {
      applyBitmapBackgroundColor(bitmapBgColorInput.value)
    })
    document.getElementById('trap-editor-reset').addEventListener('click', () => {
      invalidateAnimation()
      // 配色だけを戻す。形状・捕捉条件・アップロード画像は保持する。
      customPalette.restorePatternSettings()
      customPaletteEditors.orbitTrap.set()
      this._syncOrbitTrapCycleInputs()
      applyBitmapBackgroundColor(palette.DEFAULT_BITMAP_BACKGROUND_COLOR)
      updateAnimationUi()
    })

    // --- Orbit trap パネルのリセットボタン ---
    const otResetBtn = document.getElementById('ot-reset')
    otResetBtn?.addEventListener('click', () => {
      // 既定の trapSpec と色パターンへ戻す
      customPalette.resetTrapSpec()
      customPaletteEditors.orbitTrap.set()
      _applyOrbitTrapSpecToUI(customPalette.trapSpec)
      applyChanges()
    })

    // --- Bitmap ファイル選択 ---
    const bitmapFileInput = document.getElementById('ot-bitmap-file')
    let bitmapSelection = 0
    bitmapFileInput?.addEventListener('change', async () => {
      const selection = ++bitmapSelection
      bitmapFileInput.setCustomValidity('')
      const file = bitmapFileInput.files?.[0]
      if (!file) return
      try {
        const bitmapRecord = await _loadOrbitTrapBitmapRecordFromBlob(file)
        if (selection !== bitmapSelection || bitmapFileInput.files?.[0] !== file) return
        _applyOrbitTrapBitmapRecord(customPalette, bitmapRecord)
        applyChanges()
      } catch (e) {
        if (selection !== bitmapSelection || bitmapFileInput.files?.[0] !== file) return
        bitmapFileInput.value = ''
        bitmapFileInput.setCustomValidity(e?.message || 'Could not load the image.')
        bitmapFileInput.reportValidity()
        bitmapFileInput.setCustomValidity('')
      }
    })
  }

  _initOrbitTrapCycleInputs(applyChanges) {
    const custom = palette.CUSTOM_ORBIT_TRAP_PALETTE
    this.orbitTrapCycleInputs = Object.keys(palette.DEFAULT_ORBIT_TRAP_CYCLES).map((pattern) => {
      const input = document.getElementById(`ot-${pattern.replaceAll('_', '-')}-cycles`)
      input.addEventListener('change', () => {
        const previous = custom.patternSettings[pattern].cycles
        if (Number.isFinite(input.valueAsNumber)) custom.setPatternCycles(pattern, input.valueAsNumber)
        const value = custom.patternSettings[pattern].cycles
        input.value = String(value)
        if (previous !== value) applyChanges()
      })
      return { pattern, input }
    })
  }

  _syncOrbitTrapCycleInputs() {
    const { patternSettings } = palette.CUSTOM_ORBIT_TRAP_PALETTE
    for (const { pattern, input } of this.orbitTrapCycleInputs ?? []) {
      input.value = String(patternSettings[pattern].cycles)
    }
  }

  /**
   * パレットIDに応じてOrbit Trap設定パネルの表示/非表示を切り替える。
   * @param {string|null|undefined} paletteId
   */
  _updateOrbitTrapPanel(paletteId) {
    const panel = document.getElementById('orbit-trap-panel')
    if (!panel) return
    if (paletteId === 'orbit_trap_custom') {
      panel.classList.remove('d-none')
      this._updateOrbitTrapModeVisibility()
    } else {
      panel.classList.add('d-none')
    }
  }

  /**
   * Shape / Mode の選択値に応じてサブグループの表示を更新する。
   * 不要なUIを隠すことで操作ミスを防ぐ。
   */
  _updateOrbitTrapModeVisibility() {
    const shapeSelect = document.getElementById('ot-shape')
    const modeSelect = document.getElementById('ot-mode')
    if (!shapeSelect || !modeSelect) return

    const shape = shapeSelect.value
    const mode = modeSelect.value
    // TIA は形状を参照しないため、形状関連 UI をすべて非表示にする
    const isTia = mode === 'tia'
    const secondaryRow = document.getElementById('ot-secondary-controls-row')
    const shapeGroup = document.getElementById('ot-shape-group')
    const sizeGroup = document.getElementById('ot-size-group')
    const angleGroup = document.getElementById('ot-angle-group')
    const isBitmap = shape === 'bitmap'

    // Shape / Size / Center: TIA や point は無関係なので非表示
    const hideSize = isTia || shape === 'point'
    shapeGroup?.classList.toggle('d-none', isTia)
    sizeGroup?.classList.toggle('d-none', hideSize)
    document.getElementById('ot-center-group')?.classList.toggle('d-none', isTia)

    secondaryRow?.classList.toggle('d-none', isTia)

    // サイズラベルを調整（ラインは半長さとして扱う）。
    // point/​tia ではサイズコントロール自体が隠れているのでここでは強調不要。
    const sizeLabel = sizeGroup?.querySelector('label')
    const sizeInput = sizeGroup?.querySelector('input')
    if (sizeLabel && sizeInput) {
      if (shape === 'line') {
        sizeLabel.textContent = t('Half‑length')
        sizeInput.title = t('Half the length of the line segment')
      } else {
        sizeLabel.textContent = t('Size')
        sizeInput.title = t('Size of the shape (radius or side length)')
      }
    }

    // Angle: 回転が意味を持つ形状かつ TIA 以外のとき表示
    const shapesWithAngle = ['line', 'parabola', 'triangle', 'square', 'bitmap']
    angleGroup?.classList.toggle('d-none', isTia || !shapesWithAngle.includes(shape))

    // bitmap 使用時は色が画像由来なので color は不要。
    // ただし TIA は shape を参照しないため、内部的に bitmap が残っていても表示する。
    const useBitmapColors = isBitmap && !isTia
    document.getElementById('ot-bitmap-group')?.classList.toggle('d-none', !useBitmapColors)
    document.getElementById('ot-bitmap-bg-color-group')?.classList.toggle('d-none', !useBitmapColors)
    document.getElementById('ot-color-pattern-group')?.classList.toggle('d-none', useBitmapColors)
    document.getElementById('ot-pattern-settings')?.classList.toggle('d-none', useBitmapColors)
    const colorPattern = this.trap._colorPatternId
    for (const field of document.querySelectorAll('#ot-pattern-settings [data-orbit-color-pattern]')) {
      field.classList.toggle('d-none', field.dataset.orbitColorPattern !== colorPattern)
    }

    // Threshold 行は capture_first / distance_farthest / distance_average のときだけ表示
    const modesWithThreshold = ['capture_first', 'distance_farthest', 'distance_average']
    document.getElementById('ot-threshold-group')?.classList.toggle('d-none', !modesWithThreshold.includes(mode))

    // Start Iter は capture_first のときだけ表示する
    document.getElementById('ot-start-iter-group')?.classList.toggle('d-none', mode !== 'capture_first')

    // Capture Step は capture_step のときだけ表示する
    document.getElementById('ot-step-group')?.classList.toggle('d-none', mode !== 'capture_step')
  }
}

const paletteComponent = new PaletteComponent()

// Buddhabrot 状態の集中管理
const BuddhabrotState = {
  runner: null,
  active: false,
  preservedDisplay: false,
  lockedByFractalChange: false,
  targetKind: null,

  isViewEnabled() {
    return DOM.buddha.toggle?.checked
  },

  reset() {
    this.runner = null
    this.active = false
    this.preservedDisplay = false
    this.targetKind = null
  },

  setActive(value) {
    this.active = value
  },

  lockByFractalChange() {
    this.lockedByFractalChange = true
    selectNormalBuddhabrotSource({ keepPreviousImage: true })
  },
}

// 後方互換のための旧グローバル変数
let buddhaRunner = null
let buddhaActive = false
let buddhaPreservedDisplay = false
let buddhaLockedByFractalChange = false
let lastBuddhaRenderParams = null
const fixedBuddhaSamples = new FixedBuddhabrotSamples()

function getBuddhaSamplingRange(renderer, kind) {
  if (DOM.buddha.samplingRange?.value !== 'initial') {
    return { samplingCenter: undefined, samplingZoom: undefined, samplingRadius: undefined }
  }
  // Initial View は式から求めた取得領域を画面座標へ変換して使う。
  const range = getInitialBuddhabrotSamplingRange({
    iterationFunction: renderer.iterationFunction || 'z^2 + c',
    fractalType: kind === 'julia' ? 'julia-custom' : renderer.fractalType,
    z0Components: renderer.z0Components,
    z0Real: Number(document.getElementById('z0-real')?.value || 0),
    z0Imag: Number(document.getElementById('z0-imag')?.value || 0),
    escapeRadius: renderer.escapeRadius ?? 4,
  })
  return { ...range, samplingCenter: { x: range.samplingCenter.x, y: 0 - range.samplingCenter.y } }
}

function applyFixedBuddhaSamples(params, kind, baseline = params) {
  // アニメーションの Prepare は Continuous が ON でも有限描画なので、画面の切り替えではなくこの描画のサンプル数で判定する。
  const continuous = params.samples === CONTINUOUS_SAMPLES
  if (DOM.buddha.fixedSamples?.checked) {
    const fixed = fixedBuddhaSamples.apply(params, kind, baseline)
    // Continuous では新しい点を取得する。脱出する開始座標のない表示域へ移動した場合にも、固定済みの取得範囲を保つ。
    return continuous ? { ...fixed, sampleSeed: undefined } : fixed
  }
  // 固定を有効にしたときに直前の有限描画と同じ座標を使えるよう、固定前から再現可能な元シードを保持する。
  const { sampleSeed, samplingAspect, fixedSampling, convergenceView, ...unlocked } = params
  return { ...unlocked, sampleSeed: continuous ? undefined : fixedBuddhaSamples.createSeed() }
}
let realtimeBuddhaDrag = null
// ズームや移動の元になる画像と、その画像を描いた表示位置。次の画像が表示されるまで使い続ける。
let realtimeBuddhaFrame = null

function syncBuddhaRenderSlowdownUi() {
  const value = DOM.buddha.renderSpeed.value
  const delay = getBuddhabrotRenderDelay(value)
  document.getElementById('buddha-draw-speed-value').textContent = value
  for (const control of [DOM.buddha.pointBatchSize, document.getElementById('reset-buddha-point-batch-size')]) {
    // アニメーションのロック中は解除後の状態だけを更新する。
    if (animationLockedControls.has(control)) animationLockedControls.set(control, delay === 0)
    else control.disabled = delay === 0
  }
  return delay
}

function syncBuddhaPointBatchSize(samplesOverride = null) {
  const slider = DOM.buddha.pointBatchSize
  if (!slider) return DEFAULT_RENDER_POINT_BATCH_SIZE
  const running = buddhaRunner?.running
  let samples = DOM.buddha.continuous?.checked ? CONTINUOUS_SAMPLES : samplesOverride
  if (samples === null) {
    samples = parseInt(DOM.buddha.iterations?.value, 10)
    if (Number.isNaN(samples)) samples = 100000
    const ss = parseInt(DOM.supersamplingToggle?.value, 10) || 0
    if (ss > 1) samples = Math.floor(samples * ss * ss)
  }
  const maximum = running && samplesOverride === null
    ? buddhaRunner.maxRenderPointBatchSize
    : getRenderPointBatchLimit(samples)
  const size = normalizeRenderPointBatchSize(slider.value, maximum)
  slider.max = String(maximum)
  slider.value = String(size)
  const valueDisplay = document.getElementById('buddha-point-batch-size-value')
  if (valueDisplay) valueDisplay.textContent = String(size)
  if (running) buddhaRunner.setRenderPointBatchSize?.(size)
  return size
}

// 旧グローバル変数と BuddhabrotState を同期する
Object.defineProperty(window, 'buddhaRunner', {
  get: () => BuddhabrotState.runner,
  set: (v) => {
    BuddhabrotState.runner = v
  },
})
Object.defineProperty(window, 'buddhaActive', {
  get: () => BuddhabrotState.active,
  set: (v) => {
    BuddhabrotState.active = v
  },
})
Object.defineProperty(window, 'buddhaPreservedDisplay', {
  get: () => BuddhabrotState.preservedDisplay,
  set: (v) => {
    BuddhabrotState.preservedDisplay = v
  },
})
Object.defineProperty(window, 'buddhaLockedByFractalChange', {
  get: () => BuddhabrotState.lockedByFractalChange,
  set: (v) => {
    BuddhabrotState.lockedByFractalChange = v
  },
})

/**
 * Buddhabrot 用パレットの選択肢を追加する
 */
function populateBuddhaPaletteSelect() {
  const sel = document.getElementById('buddha-palette')
  if (!sel) return
  // Buddhabrot 専用パレット定義を使う
  BUDDHA_PALETTES.forEach((p) => {
    const opt = document.createElement('option')
    opt.value = p.id
    opt.textContent = t(p.name)
    sel.appendChild(opt)
  })
  sel.addEventListener('change', syncBuddhaPalettePanel)
  syncBuddhaPalettePanel()
}

function syncBuddhaPalettePanel() {
  document.getElementById('buddha-custom-panel').classList.toggle(
    'd-none', DOM.buddha.palette.value !== CUSTOM_BUDDHA_PALETTE.id,
  )
}

// buddha-gpu トグルも初期状態をそろえる
try {
  const bgpuInit = document.getElementById('buddha-gpu')
  if (bgpuInit) {
    bgpuInit.checked = false
    // 有効・無効の判断は後段ロジックに任せる
  }
} catch (e) {
  ErrorHelpers.warn('Error initializing buddha-gpu toggle state:', e)
}

// 選んだ表示と、サンプリング中に一時表示する画像を別々に扱う。
const buddhaViewDisplay = { selected: false, phase: 'idle', kind: 'main', presented: false, request: 0 }

function syncBuddhabrotViewUi() {
  const { selected, phase } = buddhaViewDisplay
  const group = document.getElementById('canvas-view')
  const normal = document.getElementById('canvas-view-normal')
  const buddha = document.getElementById('canvas-view-buddhabrot')
  const announcement = document.getElementById('buddha-view-announcement')
  const locked = animationControlsLocked
  const busy = phase === 'rendering' || phase === 'preview' || phase === 'finishing'
  // 復元待ちの選択と、共有リンクに入れる確定表示は別にする。
  const requestedBuddha = selected || phase === 'buddha-pending'
  normal.checked = !requestedBuddha
  buddha.checked = requestedBuddha
  // 描画中は別の表示を選べないが、選択済みのラジオはフォーカス可能なままにする。
  normal.disabled = locked || (requestedBuddha && (busy || DOM.buddha.toggle.disabled))
  buddha.disabled = locked || (!requestedBuddha && (busy || DOM.buddha.toggle.disabled))
  document.getElementById('canvas-view-target').hidden = !juliaState.active
  const describedBy = juliaState.active ? 'canvas-view-target buddha-view-announcement' : 'buddha-view-announcement'
  if (group.getAttribute('aria-describedby') !== describedBy) group.setAttribute('aria-describedby', describedBy)
  const message =
    locked ? t('View switching is unavailable during animation.') :
    phase === 'rendering' ? t('Rendering Buddhabrot. Stop to switch views.') :
    phase === 'preview' ? t('Showing a Buddhabrot preview. Stop to switch views.') :
    phase === 'finishing' ? t('Showing the completed Buddhabrot image…') :
    phase === 'normal-pending' ? t('Switching to the normal image…') :
    phase === 'buddha-pending' ? t('Switching to the Buddhabrot image…') :
    phase === 'failed' ? t('Could not display the Buddhabrot image. Use Render to try again.') :
    selected ? t('Showing Buddhabrot.') :
    !buddha.disabled ? t('Showing the normal image.') :
    t('Choose Render Buddhabrot to make this view available.')
  // 状態は画面に表示せず、設定を閉じていても読み上げで伝える。
  if (!EMBEDDED_MODE && announcement.textContent !== message) announcement.textContent = message
}

function selectNormalBuddhabrotSource({ keepPreviousImage = false, disableBuddha = true } = {}) {
  const state = buddhaViewDisplay
  if (keepPreviousImage && (state.selected || state.presented)) {
    state.kind = juliaState.active ? 'julia' : 'main'
    state.phase = 'normal-pending'
  } else if (state.phase !== 'normal-pending') state.phase = 'idle'
  state.selected = false
  state.presented = false
  DOM.buddha.toggle.checked = false
  DOM.buddha.toggle.disabled = disableBuddha
  syncBuddhabrotViewUi()
}

function onNormalBuddhabrotSourcePresented(canvas) {
  if (buddhaViewDisplay.phase !== 'normal-pending' || getBuddhabrotDisplayCanvas(buddhaViewDisplay.kind) !== canvas) return
  buddhaViewDisplay.phase = 'idle'
  syncBuddhabrotViewUi()
}

function onBuddhabrotImagePresented(kind) {
  realtimeBuddhaFrame = null
  const state = buddhaViewDisplay
  if (kind !== state.kind) return
  state.presented = true
  if (state.phase === 'rendering') {
    state.phase = 'preview'
    syncBuddhabrotViewUi()
  } else if (state.phase === 'finishing' || state.phase === 'buddha-pending') {
    if (state.phase === 'finishing') {
      finishBuddhabrotProgress(kind)
      hideInactiveBuddhabrotProgress(kind)
    }
    state.selected = true
    state.phase = 'idle'
    DOM.buddha.toggle.checked = true
    DOM.buddha.toggle.disabled = false
    syncBuddhabrotViewUi()
    updatePermalink()
  }
}

function showBuddhabrotViewError() {
  const state = buddhaViewDisplay
  if (!state.presented) {
    buddhaActive = false
    buddhaPreservedDisplay = false
    selectNormalBuddhabrotSource()
  } else {
    state.selected = true
    DOM.buddha.toggle.checked = true
    DOM.buddha.toggle.disabled = false
  }
  state.phase = 'failed'
  syncBuddhabrotViewUi()
  updatePermalink()
}

// 保存結果を切り替えるだけ。新しい標本の計算は描画・停止ボタンと既存の再描画経路に任せる。
async function changeBuddhabrotView(showBuddha) {
  const state = buddhaViewDisplay
  const toggle = DOM.buddha.toggle
  const lockedByAnimation = !!preparedAnimation?.busy || animationUiPending
  if (toggle.disabled || lockedByAnimation || (showBuddha && buddhaLockedByFractalChange)) {
    toggle.checked = state.selected
    syncBuddhabrotViewUi()
    return
  }
  const target = getBuddhabrotTargetSnapshot()
  const request = ++state.request
  toggle.checked = showBuddha
  if (!showBuddha) {
    // 通常描画へ戻した後の古い GPU / Worker の結果を描かない。
    buddhaDisplaySuppressed = true
    buddhaDensityDrawGeneration++
    buddhaRunnerGeneration++
    buddhaRenderRequestGeneration++
    buddhaRenderPending = false
    buddhaRedrawScheduled = false
    fullscreenBuddhaRestartGeneration++
    fullscreenBuddhaResizeRedrawGeneration++
    if (fullscreenBuddhaResizeRedrawRafId != null) {
      cancelAnimationFrame(fullscreenBuddhaResizeRedrawRafId)
      fullscreenBuddhaResizeRedrawRafId = null
    }
  }
  const renderRequest = buddhaRenderRequestGeneration
  try {
    if (!savedBuddhaImageData && savedBuddhaImageDataPromise) await savedBuddhaImageDataPromise
  } catch (_error) { /* 密度が残っていれば下で描き直す。 */ }
  if (request !== state.request || renderRequest !== buddhaRenderRequestGeneration) return

  if (!showBuddha) {
    const needsRedraw = buddhaActive || buddhaPreservedDisplay || savedBuddhaImageData
    if (needsRedraw) {
      const kind = BuddhabrotState.targetKind || target.kind
      if (buddhaActive) stopBuddhaPreserveDisplay()
      selectNormalBuddhabrotSource({ keepPreviousImage: true, disableBuddha: false })
      invalidateAnimation()
      fractal.initPallete(false)
      redrawBuddhabrotSourceView(kind)
    } else {
      selectNormalBuddhabrotSource()
    }
    updatePermalink()
    return
  }

  const hasSavedFrame = savedBuddhaImageData?.targetKind === target.kind
  const hasDensity = BuddhabrotState.targetKind === target.kind && buddhaRunner?.densityR?.length
  if (!hasSavedFrame && !hasDensity) {
    selectNormalBuddhabrotSource()
    return
  }
  state.kind = target.kind
  state.phase = 'buddha-pending'
  buddhaDisplaySuppressed = false
  invalidateAnimation()
  if (target.kind === 'julia') cancelActiveJuliaRender()
  else cancelActiveMainRender()
  syncBuddhabrotViewUi()
  if (hasSavedFrame) {
    try {
      if (target.kind === 'julia') {
        clearJuliaOrbitCanvas()
        if (detailEnabled) _renderDetailIndicator()
        juliaCanvasElement.style.cursor = ''
      }
      restoreSavedImageToCanvas(savedBuddhaImageData, target.canvas)
      BuddhabrotState.targetKind = target.kind
      buddhaActive = true
      onBuddhabrotImagePresented(target.kind)
      return
    } catch (error) {
      console.warn('Error restoring saved Buddhabrot image:', error)
      discardSavedBuddhaImageData()
    }
  }

  if (hasDensity) {
    buddhaActive = true
    drawBuddhaDensityChannels(
      buddhaRunner.densityR, buddhaRunner.densityG, buddhaRunner.densityB,
      buddhaRunner.width, buddhaRunner.height, buddhaRunner.palette, buddhaRunner.brightness, buddhaRunner.gamma,
    )
    return
  }

  // キャッシュを使えない場合も勝手に描画を始めない。
  selectNormalBuddhabrotSource()
}

document.getElementById('canvas-view-normal').addEventListener('change', (event) => {
  if (event.target.checked) void changeBuddhabrotView(false)
})
document.getElementById('canvas-view-buddhabrot').addEventListener('change', (event) => {
  if (event.target.checked) void changeBuddhabrotView(true)
})
// 旧来の内部フックからも同じ表示切替だけを行う。
DOM.buddha.toggle.addEventListener('change', () => { void changeBuddhabrotView(DOM.buddha.toggle.checked) })

// Buddhabrot の GPU 利用設定トグルを接続する
const buddhaGpuToggle = document.getElementById('buddha-gpu')
if (buddhaGpuToggle) {
  buddhaGpuToggle.addEventListener('change', (_e) => {
    try {
      redrawBuddhaForExecutionSettingChange()
    } catch (e) {
      console.warn('Error handling buddha-gpu toggle change:', e)
    }
  })
}

/**
 * パレット ID から設定オブジェクトを作る
 * @param {string} id - パレット ID
 * @returns {Object} パレット設定オブジェクト
 */
function buildPaletteFromId(id) {
  // まず Buddhabrot 専用パレットを探す
  const bp = getBuddhaPalette(id)
  if (bp) {
    return buildBuddhaStops(id)
  }

  // なければ通常パレットで代用する
  const p = palette.getPalette(id)
  const colors = []
  try {
    const samples = [0, 50, 100]
    const weights = [0.9, 0.085, 0.015]
    for (let i = 0; i < samples.length; i++) {
      const v = samples[i]
      let c
      try {
        c = p.getColor(v, 0)
      } catch (_e) {
        c = [255, 255, 255]
      }
      colors.push({ color: c, weight: weights[i] })
    }
  } catch (_e) {
    colors.push({ color: [255, 255, 255], weight: 0.9 })
    colors.push({ color: [0, 0, 255], weight: 0.085 })
    colors.push({ color: [128, 0, 128], weight: 0.015 })
  }
  return colors
}

function getCurrentJuliaCFromMain() {
  return {
    components: document.getElementById('julia-components').value,
    re: fractal.center[0].toNumber ? fractal.center[0].toNumber() : 0,
    im: 0 - fractal.center[1].toNumber(),
  }
}

function syncJuliaRendererSettingsFromMain(duringGesture = false) {
  if (!juliaState?.renderer) return null
  const renderer = juliaState.renderer
  renderer.max_iter = fractal.max_iter
  renderer.smooth = fractal.smooth
  renderer.supersampling = fractal.supersampling
  renderer.escapeRadius = fractal.escapeRadius !== undefined ? fractal.escapeRadius : 4.0
  renderer.useGpu = fractal.useGpu
  if (selectedFractalType() === 'custom') {
    renderer.fractalType = 'julia-custom'
    renderer.iterationFunction = fractal.iterationFunction
  } else {
    renderer.fractalType = 'julia'
    renderer.iterationFunction = 'z^2 + c'
  }
  renderer.syncSettings(duringGesture)
  const juliaC = getCurrentJuliaCFromMain()
  if (juliaPinnedOrbit && (renderer.juliaCRe !== juliaC.re || renderer.juliaCIm !== juliaC.im ||
    renderer.juliaComponents !== juliaC.components)) {
    _clearPinnedJuliaOrbit()
  }
  renderer.juliaComponents = juliaC.components
  renderer.setJuliaC(juliaC.re, juliaC.im, fractal.center)
  return { renderer, juliaC }
}

function getBuddhabrotTargetSnapshot() {
  if (juliaState?.active && juliaState.renderer && juliaCanvasElement) {
    const synced = syncJuliaRendererSettingsFromMain()
    const renderer = synced?.renderer || juliaState.renderer
    const juliaC = synced?.juliaC || getCurrentJuliaCFromMain()
    return {
      kind: 'julia',
      canvas: juliaCanvasElement,
      renderer,
      fractalType: renderer.fractalType || 'julia',
      iterationFunction: renderer.iterationFunction || 'z^2 + c',
      juliaComponents: juliaC.components,
      juliaRe: juliaC.re,
      juliaIm: juliaC.im,
    }
  }
  return {
    kind: 'main',
    canvas: canvasElement,
    renderer: fractal,
    fractalType: fractal?.fractalType || 'mandelbrot',
    iterationFunction: fractal?.iterationFunction || '',
    juliaRe: undefined,
    juliaIm: undefined,
  }
}

function getBuddhabrotDisplayCanvas(targetKind = BuddhabrotState.targetKind) {
  if (targetKind === 'julia' && juliaCanvasElement) return juliaCanvasElement
  return canvasElement
}

function getBuddhabrotProgressMonitor(targetKind = BuddhabrotState.targetKind) {
  if (targetKind === 'julia') return juliaState?.renderer?.progress || null
  return fractal?.progress || null
}

function hideProgressMonitor(progressMonitor) {
  if (!progressMonitor) return
  try {
    progressMonitor._cancelPendingStatus()
    progressMonitor._hide()
  } catch (e) {
    console.warn('Error hiding progress monitor:', e?.message ? e.message : e)
  }
}

function hideInactiveBuddhabrotProgress(targetKind = BuddhabrotState.targetKind) {
  hideProgressMonitor(getBuddhabrotProgressMonitor(targetKind === 'julia' ? 'main' : 'julia'))
}

function setBuddhabrotRenderButton(canStop) {
  if (buddhaRenderButtonIsStop === canStop) return
  buddhaRenderButtonIsStop = canStop
  const button = DOM.buddha.render
  button.textContent = t(canStop ? 'Stop' : 'Render Buddhabrot')
  button.title = t(canStop ? 'Stop Buddhabrot' : 'Start Buddhabrot rendering.')
  button.classList.toggle('btn-primary', !canStop)
  button.classList.toggle('btn-outline-danger', canStop)
}

function finishBuddhabrotProgress(targetKind = BuddhabrotState.targetKind, options = {}) {
  setBuddhabrotRenderButton(false)
  const progressMonitor = getBuddhabrotProgressMonitor(targetKind)
  if (!progressMonitor) return
  try {
    progressMonitor.finish?.(options)
  } catch (e) {
    console.warn('Error finishing Buddhabrot progress:', e?.message ? e.message : e)
    hideProgressMonitor(progressMonitor)
  }
}

function hasVisibleOrRunningBuddhabrot() {
  return (
    buddhaActive ||
    buddhaPreservedDisplay ||
    !!buddhaRunner ||
    !!savedBuddhaImageData ||
    !!savedBuddhaImageDataPromise ||
    BuddhabrotState.isViewEnabled()
  )
}

function isJuliaCanvasInteractionBlockedByBuddhabrot() {
  return buddhaRenderPending || buddhaActive || BuddhabrotState.isViewEnabled()
}

function isBuddhabrotViewShownOnJulia() {
  return (
    BuddhabrotState.targetKind === 'julia' &&
    BuddhabrotState.isViewEnabled() &&
    (buddhaActive || buddhaPreservedDisplay || !!buddhaRunner || !!savedBuddhaImageData)
  )
}

// ドラッグとピンチはポインターイベントで処理し、ホイールも同じ描画セッションを使う。
function canNavigateBuddhabrot(kind) {
  return lastBuddhaRenderParams &&
    BuddhabrotState.targetKind === kind && (buddhaActive || BuddhabrotState.isViewEnabled())
}

function cancelRealtimeBuddhaDrag({ keepFrame = false } = {}) {
  if (!keepFrame) realtimeBuddhaFrame = null
  const drag = realtimeBuddhaDrag
  if (!drag) return
  realtimeBuddhaDrag = null
  clearTimeout(drag.wheelTimer)
  clearTimeout(drag.renderTimer)
  drag.canvas.classList.remove('canvas-dragging')
  for (const id of drag.pointers.keys()) {
    if (drag.canvas.hasPointerCapture(id)) drag.canvas.releasePointerCapture(id)
  }
}

function startRealtimeBuddhaRender(drag) {
  if (realtimeBuddhaDrag !== drag || !drag.changed || drag.renderStarted) return
  drag.renderStarted = true
  // 操作中も通常の描画を使う。同じ位置でのボタン解放時に描画を始め直さない。
  const rendering = startBuddhaRender({ navigation: drag, showEmptyPreview: !!DOM.buddha.continuous?.checked })
  const generation = buddhaRenderRequestGeneration
  rendering.catch((error) => {
    if (generation === buddhaRenderRequestGeneration) {
      buddhaRenderPending = false
      setBuddhabrotRenderButton(false)
      showBuddhabrotViewError()
    }
    console.warn('Could not render Buddhabrot after navigation:', error)
  })
}

function finishRealtimeBuddhaDrag() {
  const drag = realtimeBuddhaDrag
  if (!drag) return
  if (drag.changed) {
    showZoomFactor()
    updatePermalink()
    startRealtimeBuddhaRender(drag)
  }
  // 次の画像が届く前に操作を再開しても、同じ元画像から表示する。
  cancelRealtimeBuddhaDrag({ keepFrame: true })
}

function beginRealtimeBuddhaNavigation(canvas, kind) {
  if (realtimeBuddhaDrag) return realtimeBuddhaDrag.canvas === canvas ? realtimeBuddhaDrag : null
  const renderer = kind === 'julia' ? juliaState.renderer : fractal
  const drag = {
    canvas, renderer, kind, changed: false, renderStarted: false, orbitTapCandidate: true,
    pointers: new Map(),
  }
  realtimeBuddhaDrag = drag
  return drag
}

function getRealtimeBuddhaFrameView(renderer) {
  return {
    center: { x: renderer.center[0].toNumber(), y: renderer.center[1].toNumber() },
    zoom: renderer.zoom.toNumber(),
    // 元画像から深いズームまで続けて操作できるよう、浅い画角でも固定小数点の座標を残す。
    fixedView: { zoom: renderer.zoom.toJSON(), center: renderer.center.map(value => value.toJSON()) },
  }
}

// 表示中の画像を、操作の元画像として一度だけ取り込む。
function getRealtimeBuddhaFrame(canvas, renderer) {
  const frame = realtimeBuddhaFrame
  if (frame?.canvas === canvas && frame.image.width === canvas.width && frame.image.height === canvas.height) return frame
  const image = document.createElement('canvas')
  image.width = canvas.width
  image.height = canvas.height
  image.getContext('2d').drawImage(canvas, 0, 0)
  realtimeBuddhaFrame = { canvas, image, view: getRealtimeBuddhaFrameView(renderer) }
  return realtimeBuddhaFrame
}

// 拡大済みの表示を重ねて加工すると、入力のたびに一部の行と列だけが複製され、画像がブロック状に崩れる。
// 毎回元画像から現在の表示位置へ描き、縮小で戻したときも元の範囲を復元する。
function drawRealtimeBuddhaFrame(frame, renderer) {
  const { canvas, image, view } = frame
  const { width, height } = canvas
  const { scale, x, y } = getBuddhabrotFrameTransform(width, height, view, getRealtimeBuddhaFrameView(renderer))
  const ctx = canvas.getContext('2d')
  ctx.save()
  ctx.fillStyle = 'black'
  ctx.fillRect(0, 0, width, height)
  // 通常描画は補間を無効にしたまま残すため、ここで有効にする。
  ctx.imageSmoothingEnabled = true
  // 高倍率でも描画先の座標が巨大にならないよう、元画像の表示範囲を切り出す。
  ctx.drawImage(image, -x / scale, -y / scale, width / scale, height / scale, 0, 0, width, height)
  ctx.restore()
}

// 移動を伴わない押下はクリックとして扱い、実際に表示が変わるまで現在の描画と進捗を保つ。
function activateRealtimeBuddhaNavigation(drag) {
  if (drag.changed && !drag.renderStarted) return
  drag.changed = true
  drag.renderStarted = false
  clearBuddhaContinuousStop()
  buddhaRunnerGeneration++
  buddhaDensityDrawGeneration++
  buddhaRenderRequestGeneration++
  buddhaRenderPending = false
  buddhaRunner?.stop?.()
  buddhaRunner?.terminate?.()
  buddhaRunner = null
  discardSavedBuddhaImageData()
  savedFractalImageData = null
  finishBuddhabrotProgress(drag.kind, { showRenderTime: false })
  buddhaActive = true
  buddhaPreservedDisplay = false
  DOM.buddha.toggle.checked = true
  DOM.buddha.toggle.disabled = !!DOM.buddha.continuous?.checked
  syncBuddhabrotViewUi()
}

function transformRealtimeBuddhaView(drag, previous, current, factor = 1) {
  const { renderer, canvas, kind } = drag
  const rect = canvas.getBoundingClientRect()
  if (!(rect.width > 0 && rect.height > 0)) return
  const px = (previous.x - rect.left) * canvas.width / rect.width
  const py = (previous.y - rect.top) * canvas.height / rect.height
  const x = (current.x - rect.left) * canvas.width / rect.width
  const y = (current.y - rect.top) * canvas.height / rect.height
  const oldZoom = renderer.zoom
  const nextZoom = scaledCanvasZoom(oldZoom, factor, renderer.precision, canvas.width, canvas.height) ?? oldZoom
  const p = Math.max(oldZoom.scale, nextZoom.scale)
  const appliedFactor = nextZoom.withScale(p).divide(oldZoom.withScale(p)).toNumber()
  if (!(appliedFactor > 0 && Number.isFinite(appliedFactor)) || (appliedFactor === 1 && x === px && y === py)) return
  const units = fxp.fromNumber(canvas.width / 4, p)
  const oldScale = oldZoom.withScale(p).multiply(units)
  const newScale = nextZoom.withScale(p).multiply(units)
  if (oldScale.bigInt <= 0n || newScale.bigInt <= 0n) return
  const center = [canvas.width / 2, canvas.height / 2].map((half, axis) =>
    renderer.center[axis].withScale(p)
      .add(fxp.fromNumber((axis ? py : px) - half, p).divide(oldScale))
      .subtract(fxp.fromNumber((axis ? y : x) - half, p).divide(newScale)),
  )
  if (!canRepresentZoom(nextZoom, canvas.width, canvas.height, center)) return
  const frame = getRealtimeBuddhaFrame(canvas, renderer)
  activateRealtimeBuddhaNavigation(drag)
  drag.interactionAt = Date.now()
  renderer.setZoom(nextZoom)
  if (kind === 'main') renderer.setCenter(center)
  else renderer.center = center.map(value => value.withScale(renderer.precision))
  drawRealtimeBuddhaFrame(frame, renderer)
  if (kind === 'main') showZoomFactor()
  else refreshCoordinateGrid()
  // 連続入力にはすぐ表示中の画像で追従し、座標が落ち着いてから新しい標本を計算する。
  // ポインターを押したまま止まった場合も、通常の進捗付きで描画を進められる。
  if (drag.pointers.size) {
    clearTimeout(drag.renderTimer)
    drag.renderTimer = setTimeout(() => startRealtimeBuddhaRender(drag), BUDDHA_REDRAW_DELAY_MS)
  }
  // 移動中は通常の重ね合わせ更新処理が呼ばれない。固定した軌道は再投影し、ホバー位置はジェスチャーを追従させる。
  if (kind === 'main' && mainOrbitHoverActive) {
    ;[lastX, lastY] = toGraphicsCoordinates(current.x, current.y)
  } else if (kind === 'julia' && juliaOrbitHoverActive) {
    juliaLastOrbitClientX = current.x
    juliaLastOrbitClientY = current.y
  }
  _refreshActiveOrbitOverlays()
}

function realtimeBuddhaGesture(pointers) {
  const [a, b] = [...pointers.values()]
  return b ? { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, distance: Math.hypot(a.x - b.x, a.y - b.y) } : a
}

function initRealtimeBuddhaDrag(canvas, kind) {
  addCanvasInteractionListener(canvas, 'pointerdown', (event) => {
    if (!canNavigateBuddhabrot(kind) || event.button !== 0 || isCanvasContextClick(event)) return
    const drag = beginRealtimeBuddhaNavigation(canvas, kind)
    if (!drag || drag.pointers.size >= 2) return
    event.preventDefault()
    event.stopImmediatePropagation()
    clearTimeout(drag.wheelTimer)
    if (drag.pointers.size > 0) drag.orbitTapCandidate = false
    drag.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY })
    canvas.setPointerCapture(event.pointerId)
    canvas.classList.add('canvas-dragging')
  }, { capture: true })
  addCanvasInteractionListener(canvas, 'pointermove', (event) => {
    const drag = realtimeBuddhaDrag
    if (!drag || drag.canvas !== canvas || !drag.pointers.has(event.pointerId)) return
    event.preventDefault()
    event.stopImmediatePropagation()
    const previous = realtimeBuddhaGesture(drag.pointers)
    drag.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY })
    const current = realtimeBuddhaGesture(drag.pointers)
    const factor = previous.distance >= 8 && current.distance >= 8 ? current.distance / previous.distance : 1
    if (previous.x === current.x && previous.y === current.y && factor === 1) return
    transformRealtimeBuddhaView(drag, previous, current, factor)
  }, { capture: true })
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    addCanvasInteractionListener(canvas, type, (event) => {
      const drag = realtimeBuddhaDrag
      if (!drag || drag.canvas !== canvas || !drag.pointers.has(event.pointerId)) return
      event.preventDefault()
      event.stopImmediatePropagation()
      drag.pointers.delete(event.pointerId)
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId)
      if (!drag.pointers.size) {
        const pinOrbit = event.type === 'pointerup' && !drag.changed && drag.orbitTapCandidate && orbitDrawEnabled
        finishRealtimeBuddhaDrag()
        // Buddhabrot のクリックとタップはポインターイベントで扱う。単一ポインターが動かずに離れた場合だけ Orbit に渡し、互換クリックは抑止する。
        if (pinOrbit) {
          if (kind === 'julia') _togglePinnedJuliaOrbitAtClient(event.clientX, event.clientY)
          else _togglePinnedOrbitAtClient(event.clientX, event.clientY)
        }
      }
    }, { capture: true })
  }
  addCanvasInteractionListener(canvas, 'wheel', (event) => {
    if (!canNavigateBuddhabrot(kind)) return
    event.preventDefault()
    event.stopImmediatePropagation()
    const delta = getWheelZoomDelta(event)
    if (!delta) return
    const drag = beginRealtimeBuddhaNavigation(canvas, kind)
    if (!drag) return
    const position = { x: event.clientX, y: event.clientY }
    transformRealtimeBuddhaView(drag, position, position, scaleFactor ** Math.max(-100, Math.min(100, -delta)))
    clearTimeout(drag.wheelTimer)
    drag.wheelTimer = setTimeout(() => {
      if (realtimeBuddhaDrag === drag && !drag.pointers.size) finishRealtimeBuddhaDrag()
    }, BUDDHA_REDRAW_DELAY_MS)
  }, { capture: true, passive: false })
  // ポインターイベントで処理するときは旧タッチ移動ハンドラーを抑止する。
  for (const type of ['touchstart', 'touchmove', 'touchend', 'touchcancel', 'click']) {
    addCanvasInteractionListener(canvas, type, (event) => {
      if (!canNavigateBuddhabrot(kind)) return
      event.preventDefault()
      event.stopImmediatePropagation()
    }, { capture: true, passive: false })
  }
}

function isMainCanvasInteractionBlockedByBuddhabrot() {
  return (buddhaActive || BuddhabrotState.isViewEnabled()) && !isBuddhabrotViewShownOnJulia()
}

function hasJuliaBuddhabrotState() {
  return BuddhabrotState.targetKind === 'julia' || savedBuddhaImageData?.targetKind === 'julia'
}

function lockBuddhabrotViewToggle() {
  buddhaLockedByFractalChange = true
  selectNormalBuddhabrotSource({ keepPreviousImage: true })
}

function invalidateJuliaBuddhabrotView({ clearVisible = false } = {}) {
  if (!hasJuliaBuddhabrotState()) return false
  buddhaRenderRequestGeneration++
  buddhaRenderPending = false
  if (clearVisible && (BuddhabrotState.isViewEnabled() || buddhaActive)) {
    stopAndClearBuddha()
  } else {
    if (BuddhabrotState.targetKind === 'julia' && buddhaRunner?.running) {
      buddhaRunner.stop()
    }
    finishBuddhabrotProgress(BuddhabrotState.targetKind, { showRenderTime: false })
    hideInactiveBuddhabrotProgress(BuddhabrotState.targetKind)
    buddhaActive = false
    buddhaPreservedDisplay = false
    discardSavedBuddhaImageData()
    savedFractalImageData = null
    BuddhabrotState.targetKind = null
  }
  lockBuddhabrotViewToggle()
  return true
}

function restoreSavedImageToCanvas(savedImageData, canvas) {
  const ctx = canvas.getContext('2d')
  CanvasHelpers.restoreImage(ctx, savedImageData, canvas.width, canvas.height)
}

function restoreFractalDisplayAfterClearingBuddha(targetKind = savedFractalImageData?.targetKind) {
  if (!savedFractalImageData) return false
  if (targetKind !== savedFractalImageData.targetKind) return false
  const canvas = getBuddhabrotDisplayCanvas(targetKind)
  if (!canvas) return false
  restoreSavedImageToCanvas(savedFractalImageData, canvas)
  return true
}

function restoreOrRedrawFractalDisplayAfterClearingBuddha(targetKind = 'main') {
  const currentState = FractalStateHelpers.getCurrentState(targetKind)
  const canRestore =
    savedFractalImageData &&
    savedFractalImageData.targetKind === targetKind &&
    FractalStateHelpers.stateMatches(savedFractalImageData, currentState)
  if (canRestore && restoreFractalDisplayAfterClearingBuddha(targetKind)) return true
  redrawBuddhabrotSourceView(targetKind)
  return false
}

function redrawBuddhabrotSourceView(targetKind = BuddhabrotState.targetKind) {
  if (targetKind === 'julia') {
    redrawJulia()
    return
  }

  // Buddhabrot 表示中の fullscreen resize は表示 canvas だけを更新するため、
  // View OFF 後に通常 renderer が古い offscreen 寸法のままになり得る。
  // 現在の canvas 全体を通常フラクタルで更新できるよう、ここで同期する。
  if (
    canvasElement.width > 0 &&
    canvasElement.height > 0 &&
    (fractal.width !== canvasElement.width || fractal.height !== canvasElement.height)
  ) {
    resizeTmpCanvas()
    fractal.resized()
  }
  // 現在の表示域の画像が届くまで直前の画像を残し、Worker や GPU の起動中に白い背景が見えるのを防ぐ。
  // 上で同期した原寸のオフスクリーン画像でキャンバス全体を置き換える。
  redraw()
}

function discardSavedBuddhaImageData() {
  savedBuddhaImageCaptureGeneration += 1
  if (savedBuddhaImageData?.type === 'bitmap' && typeof savedBuddhaImageData.bitmap?.close === 'function') {
    savedBuddhaImageData.bitmap.close()
  }
  savedBuddhaImageData = null
  savedBuddhaImageDataPromise = null
}

let buddhaFiniteSampleValue = null
let buddhaContinuousSampleCount = 0
let buddhaContinuousSampleDisplayTime = -Infinity
let buddhaContinuousStopped = false

function updateBuddhaContinuousSamples(total, force = false) {
  if (!DOM.buddha.continuous?.checked) return
  buddhaContinuousSampleCount = Math.floor(total)
  const now = performance.now()
  if (!force && now - buddhaContinuousSampleDisplayTime < 500) return
  buddhaContinuousSampleDisplayTime = now
  DOM.buddha.iterations.value = String(buddhaContinuousSampleCount)
}

function isBuddhaFixedSamplesLocked() {
  return !!DOM.buddha.continuous?.checked && !buddhaContinuousStopped
}

function syncBuddhaFixedSamplesUi() {
  const locked = isBuddhaFixedSamplesLocked()
  if (DOM.buddha.fixedSamples) {
    DOM.buddha.fixedSamples.disabled = locked
  }
  if (DOM.buddha.regenerateSeed) {
    DOM.buddha.regenerateSeed.disabled = locked || !DOM.buddha.fixedSamples?.checked
  }
}

function clearBuddhaContinuousStop() {
  if (!buddhaContinuousStopped) return
  buddhaContinuousStopped = false
  syncBuddhaFixedSamplesUi()
}

function syncBuddhaContinuousModeUi() {
  const input = DOM.buddha.iterations
  const enabled = !!DOM.buddha.continuous?.checked
  if (!enabled) buddhaContinuousStopped = false
  syncBuddhaFixedSamplesUi()
  if (enabled && !input.readOnly) {
    buddhaFiniteSampleValue = input.value
    updateBuddhaContinuousSamples(0, true)
  } else if (!enabled && input.readOnly && buddhaFiniteSampleValue !== null) {
    input.value = buddhaFiniteSampleValue
    buddhaFiniteSampleValue = null
  }
  input.readOnly = enabled
  input.title = t(enabled ? 'Total computed samples in this continuous render (updated periodically)'
    : 'Total number of orbit samples for Buddhabrot rendering. More samples = higher quality but longer render time')
  syncBuddhaPointBatchSize()
}

function wrapContinuousBuddhaRunner(runner, callbacks = runner) {
  return new BuddhabrotContinuousRunner({
    runner,
    createCpuRunner: () => new BuddhabrotRunner({ workerCount: Math.max(1, DEFAULT_WORKER_COUNT) }),
    onProgress: callbacks.onProgress, onChunk: callbacks.onChunk, onComplete: callbacks.onComplete,
  })
}

let buddhaRenderSettingsSignature = null

function getBuddhaRenderSettingsSignature() {
  return JSON.stringify([
    DOM.buddha.palette?.value,
    DOM.buddha.palette?.value === CUSTOM_BUDDHA_PALETTE.id ? CUSTOM_BUDDHA_PALETTE.bands : null,
    DOM.buddha.mode?.value,
    DOM.buddha.bandMode?.value,
    DOM.buddha.samplingRange?.value,
  ])
}

function redrawBuddhaForRenderSettingChange() {
  if (!buddhaActive && !BuddhabrotState.isViewEnabled()) return
  const sampleValue = DOM.buddha.iterations?.value?.trim()
  const samples = Number(sampleValue)
  // 数値を入力している途中は現在の表示を保つ。
  if (!DOM.buddha.continuous?.checked && (!sampleValue || !Number.isSafeInteger(samples) || samples < 0)) return
  // 描画モードやパレットの変更に対して一度だけ描画する。
  if (getBuddhaRenderSettingsSignature() === buddhaRenderSettingsSignature) return
  const rendering = startBuddhaRender()
  const generation = buddhaRenderRequestGeneration
  rendering.catch((error) => {
    if (generation === buddhaRenderRequestGeneration) buddhaRenderPending = false
    console.warn('Could not redraw Buddhabrot after a setting change:', error)
  })
}

// GPU などの実行条件を変えたときや、有限描画へ戻すときは、現在表示中の
// Buddhabrot を新しい runner で描画し直す。
function redrawBuddhaForExecutionSettingChange({ showIfHidden = false } = {}) {
  if (!showIfHidden && !buddhaActive && !BuddhabrotState.isViewEnabled()) return
  const sampleValue = DOM.buddha.iterations?.value?.trim()
  const samples = Number(sampleValue)
  // Continuous へ切り替える際は、syncBuddhaContinuousModeUi() が 0 を表示する。
  // 有限描画へ戻す際は復元済みの値を検証して、不完全な入力で表示を消さない。
  if (!DOM.buddha.continuous?.checked && (!sampleValue || !Number.isSafeInteger(samples) || samples < 0)) return
  const rendering = startBuddhaRender()
  const generation = buddhaRenderRequestGeneration
  rendering.catch((error) => {
    if (generation === buddhaRenderRequestGeneration) buddhaRenderPending = false
    console.warn('Could not redraw Buddhabrot after an execution setting change:', error)
  })
}

/**
 * Buddhabrot の描画ジョブを開始する
 * @async
 * @throws {Error} 描画を開始できない場合
 */
function getBuddhaRenderParams(target, { samples, renderDelay, brightness, gamma, pal }) {
  const targetRenderer = target.renderer
  const mode = document.getElementById('buddhaMode')?.value || 'buddha'
  return applyFixedBuddhaSamples({
    renderDelay,
    samples: samples,
    renderPointBatchSize: syncBuddhaPointBatchSize(samples),
    maxIter: targetRenderer.max_iter,
    width: target.canvas.width,
    height: target.canvas.height,
    center: {
      x: targetRenderer.center[0].toNumber ? targetRenderer.center[0].toNumber() : -0.5,
      y: targetRenderer.center[1].toNumber ? targetRenderer.center[1].toNumber() : 0,
    },
    fixedView: fixedBuddhabrotView(targetRenderer),
    juliaFixed: targetRenderer.juliaFixed,
    zoom: targetRenderer.zoom.toNumber ? targetRenderer.zoom.toNumber() : 1,
    ...getBuddhaSamplingRange(targetRenderer, target.kind),
    // Buddhabrot 専用 supersampling UI があれば読む
    supersampling: targetRenderer.supersampling,
    palette: pal,
    mode: mode,
    fractalType: target.fractalType,
    brightness: brightness,
    gamma: gamma,
    iterationFunction: target.iterationFunction,
    // UI 側で指定された初期 z0 があれば含める
    z0Components: fractal.z0Components,
    z0Real: document.getElementById('z0-real') ? parseFloat(document.getElementById('z0-real').value) : undefined,
    z0Imag: document.getElementById('z0-imag') ? parseFloat(document.getElementById('z0-imag').value) : undefined,
    escapeRadius: targetRenderer.escapeRadius !== undefined ? targetRenderer.escapeRadius : 4.0,
    juliaComponents: target.juliaComponents,
    juliaRe: target.juliaRe,
    juliaIm: target.juliaIm,
    gpu: (() => {
      try {
        const bel = document.getElementById('buddha-gpu')
        if (bel) return !!bel.checked
        const el = document.getElementById('gpu')
        return el ? !!el.checked : false
      } catch (_e) {
        return false
      }
    })(),
    // 両モードとも画面で選択された Band Mode を使用する。
    buddhaBandMode: DOM.buddha.bandMode?.value === 'perPoint' ? 'perPoint' : 'perTrajectory',
  }, target.kind)
}

async function startBuddhaRender({
  preserveSourceRender = false, captureFractalImage = true, animationFrameParams = null,
  showEmptyPreview = false, navigation = null,
} = {}) {
  clearBuddhaContinuousStop()
  if (!animationFrameParams) invalidateAnimation()
  queueMicrotask(updateAnimationUi)
  buddhaDisplaySuppressed = false
  if (!navigation) cancelRealtimeBuddhaDrag()
  const target = getBuddhabrotTargetSnapshot()
  buddhaRenderSettingsSignature = getBuddhaRenderSettingsSignature()
  const targetCanvas = target.canvas
  const targetRenderer = target.renderer
  // 呼び出し時点で Buddhabrot 表示中だったかを覚えておく
  const wasBuddhaActive = !!buddhaActive
  const targetWasShowingBuddha =
    BuddhabrotState.targetKind === target.kind && (wasBuddhaActive || BuddhabrotState.isViewEnabled())
  const renderRequestGeneration = ++buddhaRenderRequestGeneration
  buddhaRenderPending = true
  const isBuddhaRenderRequestCurrent = () => renderRequestGeneration === buddhaRenderRequestGeneration
  const abortIfBuddhaRenderCanceled = () => {
    if (isBuddhaRenderRequestCurrent()) return false
    // 待機状態は現在の要求だけが管理する。新しい設定での描画開始時に古い要求の GPU 初期化が完了する場合がある。
    return true
  }

  // 新しい Buddhabrot が完成するまでは View 表示を切り替えられないようにする。
  // 既に同じ対象で表示中なら、OFF に戻さず表示状態のまま固定する。
  const viewToggle = DOM.buddha.toggle
  buddhaViewDisplay.kind = target.kind
  buddhaViewDisplay.phase = 'rendering'
  buddhaViewDisplay.presented = buddhaViewDisplay.selected && targetWasShowingBuddha
  viewToggle.checked = targetWasShowingBuddha
  viewToggle.disabled = !animationFrameParams
  syncBuddhabrotViewUi()

  // 通常フラクタル描画が進行中なら止め、Buddhabrot に計算資源を譲る
  try {
    if (!preserveSourceRender && typeof fractal !== 'undefined' && fractal) {
      fractal._revokeJobToken?.()
      // 古い CPU タスクが再実行されないようキューを空にする
      if (Array.isArray(fractal.taskqueue)) fractal.taskqueue.length = 0
      // GPU 側にも停止を促す
      if (fractal.mandelbrotGpu) fractal.mandelbrotGpu.newTask = null
      if (fractal.mandelbrotCustomGpu) fractal.mandelbrotCustomGpu.newTask = null
      if (fractal.orbitTrapGpu) fractal.orbitTrapGpu.newTask = null
    }
    if (target.kind === 'julia' && juliaState.renderer) {
      juliaState.renderer._revokeJobToken?.()
      if (Array.isArray(juliaState.renderer.taskqueue)) juliaState.renderer.taskqueue.length = 0
      if (juliaState.renderer.juliaGpu) juliaState.renderer.juliaGpu.newTask = null
      if (juliaState.renderer.orbitTrapGpu) juliaState.renderer.orbitTrapGpu.newTask = null
    }
  } catch (e) {
    console.warn('Error attempting to stop normal fractal render before Buddhabrot start:', e?.message ? e.message : e)
  }

  // すでに Buddhabrot 実行中なら一度止めてからやり直す。
  // View ON で再レンダーする場合は、既存表示を消さずに新しい結果へ差し替える。
  try {
    // View を閉じると停止済みの描画処理のコールバックは無効になる。移動で buddhaPreservedDisplay は解除されても描画処理は残るため、再開前に非稼働の描画処理を作り直す。
    if (!buddhaActive && buddhaRunner) {
      buddhaRunner.terminate?.()
      buddhaRunner = null
      buddhaPreservedDisplay = false
    }
    if (buddhaActive) {
      if (targetWasShowingBuddha) {
        buddhaRunnerGeneration++
        buddhaRedrawScheduled = false
        if (buddhaRunner?.running) {
          buddhaRunner.stop()
        }
        buddhaRunner?.terminate?.()
        buddhaRunner = null
        buddhaPreservedDisplay = false
        BuddhabrotState.targetKind = target.kind
      } else {
        stopAndClearBuddha(true)
      }
    }
  } catch (e) {
    console.warn('Error stopping existing Buddhabrot before starting new one:', e?.message ? e.message : e)
  }
  const continuous = !!DOM.buddha.continuous?.checked
  let samples = continuous ? CONTINUOUS_SAMPLES : parseInt(document.getElementById('buddha-iterations').value, 10)
  if (Number.isNaN(samples)) samples = 100000
  // 専用 supersampling UI は廃止済み。fractal 側の値があれば使う
  const ss = targetRenderer?.supersampling ? parseInt(targetRenderer.supersampling, 10) : 0
  if (!continuous && ss > 1) samples = Math.floor(samples * ss * ss)

  const palId = document.getElementById('buddha-palette').value
  // Buddhabrot 専用パレットがあればそのまま渡し、なければ通常パレットから組み立てる
  // GPU と CPU で同じ累積バンド値になるよう、正規化済み stops は常に作る
  const rawPal = buildPaletteFromId(palId)
  const pal = Array.isArray(rawPal)
    ? { bands: rawPal, gradient: getBuddhaPalette(palId)?.gradient === true }
    : rawPal

  const brightness = parseFloat(document.getElementById('buddha-brightness')?.value) || BUDDHA_DEFAULT_BRIGHTNESS
  const gamma = parseFloat(document.getElementById('buddha-gamma')?.value) || BUDDHA_DEFAULT_GAMMA
  const _rawRenderDelay = parseFloat(document.getElementById('buddha-draw-speed')?.value) || 0
  const renderDelay = getBuddhabrotRenderDelay(_rawRenderDelay)
  const renderPointBatchSize = syncBuddhaPointBatchSize(samples)

  BuddhabrotState.targetKind = target.kind
  if (target.kind === 'julia') {
    _refreshActiveOrbitOverlays()
    if (detailEnabled) _renderDetailIndicator()
    if (juliaCanvasElement) juliaCanvasElement.style.cursor = ''
  }

  // 後で戻せるよう、通常フラクタル側の画像を必要時だけ保存する
  if (!wasBuddhaActive && captureFractalImage) {
    try {
      const currentState = FractalStateHelpers.getCurrentState(target.kind)

      if (targetWasShowingBuddha) {
        // View ON の Buddhabrot 画像を通常フラクタルの復元元として保存しない。
        // 座標変更後の再描画では、復元ではなく正規レンダーへ戻す。
        if (!savedFractalImageData || !FractalStateHelpers.stateMatches(savedFractalImageData, currentState)) {
          savedFractalImageData = null
        }
      } else if (!savedFractalImageData || !FractalStateHelpers.stateMatches(savedFractalImageData, currentState)) {
        // getImageData の読み戻し警告を避けるため、まず createImageBitmap を優先する。
        // startBuddhaRender は async なのでここで await できる。
        let captured = false
        if (typeof createImageBitmap === 'function') {
          const bitmap = await createImageBitmap(targetCanvas)
          savedFractalImageData = {
            ...currentState,
            type: 'bitmap',
            bitmap: bitmap,
            width: targetCanvas.width,
            height: targetCanvas.height,
          }
          captured = true
        }

        if (!captured) {
          // だめなら同期読み戻しへ切り替える。
          // 警告を減らすため、一度一時キャンバスへ描いてから getImageData を呼ぶ。
          tempCanvas.width = targetCanvas.width
          tempCanvas.height = targetCanvas.height
          let tempCtx
          try {
            tempCtx = tempCanvas.getContext('2d', {
              willReadFrequently: true,
            })
          } catch (_e) {
            tempCtx = tempCanvas.getContext('2d')
          }
          // 対象キャンバスを一時キャンバスへ描き写す
          tempCtx.clearRect(0, 0, tempCanvas.width, tempCanvas.height)
          tempCtx.drawImage(targetCanvas, 0, 0)
          const img = tempCtx.getImageData(0, 0, tempCanvas.width, tempCanvas.height)
          savedFractalImageData = {
            ...currentState,
            type: 'imageData',
            imageData: img,
          }
        }
      }
    } catch (e) {
      // cross-origin などで getImageData が失敗しても、既存の保存画像は消さない。
      // 読み戻せないだけで通常フラクタルのキャッシュを失わないようにする。
      console.warn('Could not capture canvas ImageData for buddhabrot preservation:', e?.message ? e.message : e)
    }
  }
  if (abortIfBuddhaRenderCanceled()) return

  // 新しい画像が届くまで直前のキャンバスを保持する。黒い計算結果も到着後に表示する。

  // 必要なら runner を作る。
  // ただし GPU runner が残っていて GPU トグルが OFF なら停止し、CPU runner を作り直す。

  // 判定には Buddhabrot 専用 GPU トグルを使い、通常 GPU トグルとは独立させる。
  const gpuEl = document.getElementById('buddha-gpu') || document.getElementById('gpu')
  // 単精度 2 個の組か参照軌道との差分で描ける画角は、標本の取得から加算まで GPU だけで行う。
  const plannedParams = getBuddhaRenderParams(target, { samples, renderDelay, brightness, gamma, pal })
  plannedParams.maxIter = Math.min(MAX_SAMPLE_ITERATIONS, targetRenderer.max_iter)
  const gpuSupported = canExtendBuddhabrot(plannedParams, targetCanvas.width) ||
    (!plannedParams.fixedView && !plannedParams.fixedSampling && supportsGpuIterationFunction(target.iterationFunction, plannedParams.maxIter))
  const wantGpu = !!gpuEl?.checked && gpuSupported && canUseGpuAtZoom(targetRenderer)
  if (!wantGpu && buddhaRunner) {
    const isGpuRunner =
      (buddhaRunner.constructor && buddhaRunner.constructor.name === 'BuddhabrotWebGPU') ||
      typeof buddhaRunner.devicePromise !== 'undefined'
    if (isGpuRunner) {
      buddhaRunner.terminate?.()
      buddhaRunner = null
    }
  }

  if (!buddhaRunner) {
    // 密度差分は受信時に統合する。高精度 WebGPU の全速プレビューだけ、配色と表示をまとめる。
    let drawFrame = null
    let drawTimer = null
    let lastDrawAt = performance.now()
    let hasDeepGpu = false
    const runnerGeneration = ++buddhaRunnerGeneration
    const cancelDraw = () => {
      if (drawFrame != null) cancelAnimationFrame(drawFrame)
      if (drawTimer != null) clearTimeout(drawTimer)
      drawFrame = drawTimer = null
    }
    const scheduleDraw = () => {
      if (drawFrame != null || buddhaRunnerGeneration !== runnerGeneration || (hasDeepGpu && !buddhaRunner?.running)) return
      if (hasDeepGpu && !preserveSourceRender && buddhaRunner.renderDelay === 0) {
        const wait = lastDrawAt + BUDDHABROT_GPU_PREVIEW_INTERVAL_MS - performance.now()
        if (wait > 0) {
          drawTimer ??= setTimeout(() => {
            drawTimer = null
            scheduleDraw()
          }, wait)
          return
        }
      }
      cancelDraw()
      drawFrame = requestAnimationFrame(() => {
        drawFrame = null
        const runner = buddhaRunner
        if (!runner || buddhaRunnerGeneration !== runnerGeneration || (hasDeepGpu && !runner.running)) return
        lastDrawAt = performance.now()
        try {
          const palNow = runner.palette || pal
          drawBuddhaDensityChannels(
            runner.densityR,
            runner.densityG,
            runner.densityB,
            runner.width,
            runner.height,
            palNow,
            runner.brightness,
            runner.gamma,
          )
        } catch (e) {
          console.warn('Error drawing buddha density in scheduled rAF:', e?.message ? e.message : e)
        }
      })
    }

    try {
      const runnerOptions = {
        workerCount: Math.max(1, DEFAULT_WORKER_COUNT),
        width: targetCanvas.width,
        height: targetCanvas.height,
        maxIter: targetRenderer.max_iter,
        samples: samples,
        renderDelay: renderDelay,
        renderPointBatchSize,
        onProgress: (data) => {
          // delta が来る場合はその差分で進捗を進める
          try {
            // 完全消去または再実行で無効化済みになったジョブの通知は反映しない。
            if (buddhaRunnerGeneration !== runnerGeneration) return
            const progressMonitor = buddhaActive ? getBuddhabrotProgressMonitor() : null
            if (data?.cpuFallback) progressMonitor?.setBackend('CPU')
            if (data?.deepGpu) {
              hasDeepGpu = true
              progressMonitor?.setBackend('WebGPU + CPU')
            }
            if (data?.continuous) {
              updateBuddhaContinuousSamples(data.total, data.force)
              return
            }
            if (typeof data?.delta === 'number') progressMonitor?.update(data.delta)
          } catch (e) {
            console.warn('Error updating progress from BuddhabrotRunner onProgress:', e?.message ? e.message : e)
          }
        },
        onChunk: (chunk, presentedChunks) => {
          // 進捗更新は別で行うので、ここでは描画予約だけ行う
          try {
            if (buddhaRunnerGeneration !== runnerGeneration) return
            if (chunk.presentationId !== undefined) {
              if (hasDeepGpu) cancelDraw()
              // 1ステップ分を同期描画し、次のステップの待ち時間はこの描画完了後から数える。
              drawBuddhaDensityChannels(
                buddhaRunner.densityR,
                buddhaRunner.densityG,
                buddhaRunner.densityB,
                buddhaRunner.width,
                buddhaRunner.height,
                buddhaRunner.palette || pal,
                buddhaRunner.brightness,
                buddhaRunner.gamma,
                true,
                presentedChunks,
              )
            } else {
              // 予約した全体描画より先に即時チャンクが届くことがある。Slowdown を再度有効にしたら部分更新用キャッシュを作り直す。
              cpuBuddhaColorMaps.delete(buddhaRunner.densityR)
              scheduleDraw()
            }
          } catch (e) {
            console.warn('Error scheduling buddha draw:', e?.message ? e.message : e)
          }
        },
        onComplete: (result) => {
          // 最後に受け取った密度は表示間隔を待たずに反映する。
          if (hasDeepGpu) cancelDraw()
          // stop() は WebGPU の提出済みコマンドを取り消せないため、停止後にも
          // 部分密度の完了通知が届く。表示保持中はこれを描画し、完全消去または
          // 再実行で世代が変わった場合だけ無視する。
          if (buddhaRunnerGeneration !== runnerGeneration) return
          queueMicrotask(() => {
            syncBuddhaPointBatchSize()
            updateAnimationUi()
          })
          if (result.error) {
            finishBuddhabrotProgress(undefined, { showRenderTime: false })
            hideInactiveBuddhabrotProgress()
            showBuddhabrotViewError()
            return
          }
          setBuddhabrotRenderButton(false)
          if (buddhaDisplaySuppressed) finishBuddhabrotProgress(undefined, { showRenderTime: false })
          if (!(result.aborted && buddhaViewDisplay.selected)) {
            getBuddhabrotProgressMonitor()?.report('presenting')
            buddhaViewDisplay.phase = 'finishing'
            syncBuddhabrotViewUi()
          }
          // 画像がキャンバスに届くまでプレビューと確定表示を区別する。
          try {
            drawBuddhaDensityChannels(
              buddhaRunner.densityR,
              buddhaRunner.densityG,
              buddhaRunner.densityB,
              result.width,
              result.height,
              pal,
              buddhaRunner.brightness,
              buddhaRunner.gamma,
            )
          } catch (e) {
            console.warn('Error drawing final buddha density on complete:', e?.message ? e.message : e)
            finishBuddhabrotProgress(undefined, { showRenderTime: false })
          }
          // 通常フラクタルへ戻せるよう、savedFractalImageData は保持したままにする

          // 途中停止後は古い画像を掴んでいることがあるため、ここで取り直しておく
          if (buddhaPreservedDisplay) {
            requestAnimationFrame(() => {
              if (buddhaRunnerGeneration !== runnerGeneration || buddhaDisplaySuppressed) return
              try {
                const displayCanvas = getBuddhabrotDisplayCanvas(BuddhabrotState.targetKind)
                const captureTargetKind = BuddhabrotState.targetKind
                const captureGeneration = ++savedBuddhaImageCaptureGeneration
                if (typeof createImageBitmap === 'function') {
                  savedBuddhaImageDataPromise = createImageBitmap(displayCanvas).then((bitmap) => {
                    if (captureGeneration !== savedBuddhaImageCaptureGeneration) {
                      bitmap.close?.()
                      return
                    }
                    savedBuddhaImageData = {
                      type: 'bitmap',
                      bitmap,
                      width: displayCanvas.width,
                      height: displayCanvas.height,
                      targetKind: captureTargetKind,
                    }
                    savedBuddhaImageDataPromise = null
                  })
                } else {
                  tempCanvas.width = displayCanvas.width
                  tempCanvas.height = displayCanvas.height
                  let tCtx
                  try {
                    tCtx = tempCanvas.getContext('2d', {
                      willReadFrequently: true,
                    })
                  } catch (_) {
                    tCtx = tempCanvas.getContext('2d')
                  }
                  tCtx.clearRect(0, 0, tempCanvas.width, tempCanvas.height)
                  tCtx.drawImage(displayCanvas, 0, 0)
                  savedBuddhaImageData = {
                    type: 'imageData',
                    imageData: tCtx.getImageData(0, 0, tempCanvas.width, tempCanvas.height),
                    width: tempCanvas.width,
                    height: tempCanvas.height,
                    targetKind: captureTargetKind,
                  }
                }
              } catch (e) {
                console.warn('Error re-capturing Buddhabrot image after stop:', e?.message ? e.message : e)
              }
            })
          }
        },
      }
      const runner = wantGpu
        ? await createBuddhaRunner({ ...runnerOptions, useGpu: true })
        : new BuddhabrotRunner(runnerOptions)
      if (abortIfBuddhaRenderCanceled()) {
        runner.terminate?.()
        return
      }
      buddhaRunner = runner
    } catch (e) {
      console.error('index.js: error creating buddhaRunner', e?.message ? e.message : e, e)
    }
  }

  // runner の設定を更新して開始する
  const targetWidth = targetCanvas.width
  const targetHeight = targetCanvas.height
  if (abortIfBuddhaRenderCanceled()) return

  buddhaRunner.width = targetWidth
  buddhaRunner.height = targetHeight
  buddhaRunner.maxIter = Math.min(MAX_SAMPLE_ITERATIONS, targetRenderer.max_iter)
  // 有限描画では完了済みの標本試行を設定した予算に対して数える。
  try {
    if (samples > 0) {
      // 既存の逆側進捗表示は開始前に閉じる
      hideInactiveBuddhabrotProgress(target.kind)
      const progress = getBuddhabrotProgressMonitor(target.kind)
      // Julia は通常時間を表示しないが、Buddhabrot は共通の Render time を使う。
      setBuddhabrotRenderButton(true)
      progress?.start(samples, {
        timeElementId: 'renderTimeValue',
        backend: buddhaRunner.devicePromise ? 'WebGPU' : 'CPU',
        continuous,
        canvasInteractionAt: navigation?.interactionAt,
        stage: 'samples',
      })
    }
  } catch (e) {
    console.warn('Error starting progress for buddha samples:', e?.message ? e.message : e)
  }
  // pal は {color, weight} の stop 配列としてワーカーへ渡す
  buddhaRunner.palette = pal
  // アクティブ扱いにして、操作を制限する
  buddhaActive = true
  buddhaPreservedDisplay = false
  buddhaRenderPending = false
  // 手動開始時は、フラクタル変更由来のロックを解除する
  buddhaLockedByFractalChange = false
  // view トグルはここでは有効化せず、描画完了時に有効化する

  if (continuous) buddhaRunner = wrapContinuousBuddhaRunner(buddhaRunner)
  const runnerToStart = buddhaRunner
  if (!runnerToStart || typeof runnerToStart.start !== 'function') {
    console.error('index.js: runnerToStart.start is not available', runnerToStart)
  }
  const renderParams = getBuddhaRenderParams(target, { samples, renderDelay, brightness, gamma, pal })
  // 停止表示中のアニメーションフレームは、同じ有限サンプル列で調整可能な密度を復元する。連続描画は通常の累積方式に戻る。
  if (animationFrameParams && !continuous) renderParams.sampleSeed = animationFrameParams.sampleSeed
  // 移動中は指定サンプル数の処理が終わる前に途中画像を表示する。サンプル数や計算条件は維持する。
  renderParams.interactive = preserveSourceRender
  renderParams.showEmptyPreview = showEmptyPreview
  lastBuddhaRenderParams = renderParams
  if (continuous) {
    if (viewToggle) {
      viewToggle.checked = true
      viewToggle.disabled = !animationFrameParams
    }
  }
  await runnerToStart.start(renderParams)
}

// 実行中の Buddhabrot を停止し、バッファとキャンバスを消去する
/**
 * Buddhabrot の描画状態をすべて停止・消去する
 * @param {boolean} suppressToggleChange - true ならトグル状態を変えない
 * @param {object} options
 * @param {boolean} options.preserveCanvas - 次の描画結果が届くまで現在の画像を残す
 */
function stopAndClearBuddha(suppressToggleChange = false, { preserveCanvas = false } = {}) {
  cancelRealtimeBuddhaDrag()
  lastBuddhaRenderParams = null
  buddhaRunnerGeneration++
  buddhaRedrawScheduled = false
  if (buddhaRunner?.running) {
    buddhaRunner.stop()
  }
  buddhaActive = false
  // 完全消去時は保持表示モードも解除する
  buddhaPreservedDisplay = false

  if (buddhaRunner) {
    // density バッファを消す
    if (buddhaRunner.densityR) buddhaRunner.densityR.fill(0)
    if (buddhaRunner.densityG) buddhaRunner.densityG.fill(0)
    if (buddhaRunner.densityB) buddhaRunner.densityB.fill(0)
  }

  // 再起動トリガーを残さないよう runner を完全に破棄する
  if (buddhaRunner) {
    // terminate() を持たない実装もあるため、存在確認して呼ぶ
    buddhaRunner.terminate?.()
    buddhaRunner = null
  }

  if (lastHighResBuddhaBitmap && typeof lastHighResBuddhaBitmap.close === 'function') {
    lastHighResBuddhaBitmap.close()
  }
  lastHighResBuddhaBitmap = null
  discardSavedBuddhaImageData()
  _lastHighResBuddhaCanvas = null

  if (!preserveCanvas) {
    const displayCanvas = getBuddhabrotDisplayCanvas()
    const ctx = displayCanvas.getContext('2d')
    ctx.save()
    ctx.fillStyle = 'black'
    ctx.fillRect(0, 0, displayCanvas.width, displayCanvas.height)
    ctx.restore()
  }

  // 停止時のトグル状態を整える
  // 明示的に抑止されていない場合だけトグル更新を行う。
  if (!suppressToggleChange) selectNormalBuddhabrotSource({ keepPreviousImage: preserveCanvas })

  // 進捗が積み上がらないようリセットする
  try {
    finishBuddhabrotProgress(BuddhabrotState.targetKind, { showRenderTime: false })
    hideInactiveBuddhabrotProgress(BuddhabrotState.targetKind)
  } catch (e) {
    console.warn('Error finishing progress in stopAndClearBuddha():', e?.message ? e.message : e)
  }
  BuddhabrotState.targetKind = null
}

// 新しい描画結果が届くまで表示中の画像を残し、古い非同期結果での上書きも防ぐ。
function stopBuddhaForFractalRedraw() {
  buddhaRenderRequestGeneration++
  buddhaDensityDrawGeneration++
  buddhaRenderPending = false
  try {
    stopAndClearBuddha(false, { preserveCanvas: true })
  } catch (e) {
    ErrorHelpers.warn('Error stopping Buddhabrot before fractal redraw:', e)
  }
}

// Buddhabrot ワーカーだけ止め、表示中のキャンバスは残す
function stopBuddhaPreserveDisplay() {
  cancelRealtimeBuddhaDrag()
  updateBuddhaContinuousSamples(buddhaContinuousSampleCount, true)
  const displayCanvas = getBuddhabrotDisplayCanvas()
  // 停止時は最終画像の取得や GPU の非同期読み戻しに先立って表示を固定する。
  if (buddhaRunner?.continuous || buddhaRunner?.running) finishBuddhabrotProgress()
  if (buddhaRunner?.running) {
    buddhaRunner.stop()
  }

  buddhaActive = false
  syncBuddhaPointBatchSize()

  // 最終描画を残したまま停止し、後から brightness/gamma だけ再適用できるようにする
  buddhaPreservedDisplay = true

  // キャプチャ前に CPU 側で同期描画し、最新の蓄積結果を画面へ反映させておく
  try {
    if (
      buddhaRunner?.densityR &&
      buddhaRunner.densityR.length > 0 &&
      buddhaRunner.width > 0 &&
      buddhaRunner.height > 0
    ) {
      const rBuf = buddhaRunner.densityR
      const gBuf = buddhaRunner.densityG
      const bBuf = buddhaRunner.densityB
      const width = buddhaRunner.width
      const height = buddhaRunner.height
      const brightness = buddhaRunner.brightness ?? BUDDHA_DEFAULT_BRIGHTNESS
      const gamma = buddhaRunner.gamma ?? BUDDHA_DEFAULT_GAMMA
      const len = width * height

      // 3 チャンネル合計で最大値を求める
      let max = 0
      for (let i = 0; i < len; i++) {
        const v = (rBuf[i] || 0) + (gBuf[i] || 0) + (bBuf[i] || 0)
        if (v > max) max = v
      }

      if (max > 0) {
        const off = document.createElement('canvas')
        off.width = width
        off.height = height
        const offCtx = off.getContext('2d')
        const img = offCtx.createImageData(width, height)
        new CpuDensityColorMap(rBuf, gBuf, bBuf, width, height, img.data).update(brightness, gamma)
	        offCtx.putImageData(img, 0, 0)

	        const mainCtx = displayCanvas.getContext('2d')
	        const scale = Math.min(displayCanvas.width / width, displayCanvas.height / height)
	        const drawW = Math.max(1, Math.round(width * scale))
	        const drawH = Math.max(1, Math.round(height * scale))
	        const dx = Math.round((displayCanvas.width - drawW) / 2)
	        const dy = Math.round((displayCanvas.height - drawH) / 2)
	        mainCtx.clearRect(0, 0, displayCanvas.width, displayCanvas.height)
	        mainCtx.drawImage(off, 0, 0, width, height, dx, dy, drawW, drawH)
	      }
	    }
	  } catch (e) {
	    console.warn('Error flushing density to canvas in stopBuddhaPreserveDisplay():', e?.message ? e.message : e)
  }

  // 今見えている Buddhabrot キャンバスを保存し、後で view 切り替え時に戻せるようにする
  // まず createImageBitmap を優先し、だめなら同期読み戻しへ切り替える。
  const captureTargetKind = BuddhabrotState.targetKind
  const captureGeneration = ++savedBuddhaImageCaptureGeneration
  if (savedBuddhaImageData?.type === 'bitmap' && typeof savedBuddhaImageData.bitmap?.close === 'function') {
    savedBuddhaImageData.bitmap.close()
  }
  savedBuddhaImageData = null
  savedBuddhaImageDataPromise = null
  if (typeof createImageBitmap === 'function') {
    try {
      savedBuddhaImageDataPromise = createImageBitmap(displayCanvas).then((bitmap) => {
        if (captureGeneration !== savedBuddhaImageCaptureGeneration) {
          bitmap.close?.()
          return
        }
        savedBuddhaImageData = {
          type: 'bitmap',
          bitmap: bitmap,
          width: displayCanvas.width,
          height: displayCanvas.height,
          targetKind: captureTargetKind,
        }
        savedBuddhaImageDataPromise = null
      })
    } catch (_err) {
      // 下の同期読み戻しへ切り替える
      savedBuddhaImageDataPromise = null
    }
  }
  // createImageBitmap が使えない、または失敗した場合は同期読み戻しに切り替える
  if (!savedBuddhaImageData && !savedBuddhaImageDataPromise) {
    tempCanvas.width = displayCanvas.width
    tempCanvas.height = displayCanvas.height
    let tempCtx
    try {
      tempCtx = tempCanvas.getContext('2d', { willReadFrequently: true })
    } catch (_err) {
      tempCtx = tempCanvas.getContext('2d')
    }
    tempCtx.clearRect(0, 0, tempCanvas.width, tempCanvas.height)
    tempCtx.drawImage(displayCanvas, 0, 0)
    const img = tempCtx.getImageData(0, 0, tempCanvas.width, tempCanvas.height)
    savedBuddhaImageData = {
      type: 'imageData',
      imageData: img,
      width: tempCanvas.width,
      height: tempCanvas.height,
      targetKind: captureTargetKind,
    }
  }
  // 停止後の UI トグル状態を整える
  try {
    const toggle = document.getElementById('buddha-toggle')
    if (toggle) {
      // 現在の表示は残すがトグルは OFF のままにする。
      // フラクタル種類変更でロックされていない限り、再表示できるよう無効化はしない。
      toggle.checked = false
      if (typeof buddhaLockedByFractalChange !== 'undefined' && buddhaLockedByFractalChange) {
        toggle.disabled = true
      } else {
        toggle.disabled = false
      }
    }
  } catch (e) {
    console.warn('Error disabling buddha toggle in stopBuddhaPreserveDisplay():', e?.message ? e.message : e)
  }
  // 再開時に進捗が積み上がらないようリセットする
  try {
    finishBuddhabrotProgress(BuddhabrotState.targetKind, { showRenderTime: false })
    hideInactiveBuddhabrotProgress(BuddhabrotState.targetKind)
  } catch (e) {
    console.warn('Error finishing progress in stopBuddhaPreserveDisplay():', e?.message ? e.message : e)
  }
}

const cpuBuddhaColorMaps = new WeakMap()

function drawBuddhaDensityChannels(
  rBuf, gBuf, bBuf, width, height, _pal, brightness = BUDDHA_DEFAULT_BRIGHTNESS, gamma = BUDDHA_DEFAULT_GAMMA,
  synchronous = false, presentedChunks, preserveEmpty = false,
) {
  if (buddhaDisplaySuppressed) return
  // Buddhabrot が非アクティブなら早めに抜ける
  // ただし保持表示モード中は、既存 density バッファの再マッピングだけ許可する
  if (!buddhaActive && !buddhaPreservedDisplay) return
  // colorMapDensity() / createImageBitmap() は非同期で完了する。連続 Render 時に
  // 古い密度の bitmap が新しい結果より後に返ってキャンバスを巻き戻さないよう、
  // この描画要求が最新かを完了時にも確認する。
  const drawGeneration = ++buddhaDensityDrawGeneration
  const displayTargetKind = BuddhabrotState.targetKind || getBuddhabrotTargetSnapshot().kind
  const displayCanvas = getBuddhabrotDisplayCanvas(displayTargetKind)

  let cpuFrame = null
  let cpuUpdate = null
  if (synchronous) {
    cpuFrame = cpuBuddhaColorMaps.get(rBuf)
    if (!cpuFrame || cpuFrame.mapper.g !== gBuf || cpuFrame.mapper.b !== bBuf ||
      cpuFrame.off.width !== width || cpuFrame.off.height !== height) {
      const off = document.createElement('canvas')
      off.width = width
      off.height = height
      const offCtx = off.getContext('2d')
      const img = offCtx.createImageData(width, height)
      cpuFrame = { off, offCtx, img, mapper: new CpuDensityColorMap(rBuf, gBuf, bBuf, width, height, img.data) }
      cpuBuddhaColorMaps.set(rBuf, cpuFrame)
    }
    cpuUpdate = cpuFrame.mapper.update(brightness, gamma, presentedChunks)
  } else {
    // 全速・GPU 描画や表示変更では差分通知なしに同じバッファが変わるため、遅延描画の再開時に作り直す。
    cpuBuddhaColorMaps.delete(rBuf)
  }

  // 3 チャンネル合計の最大値を求める
  let max = 0
  const len = width * height
  if (cpuUpdate) {
    max = cpuUpdate.max
  } else {
    for (let i = 0; i < len; i++) {
      const v = (rBuf[i] || 0) + (gBuf[i] || 0) + (bBuf[i] || 0)
      if (v > max) max = v
    }
  }
  if (max === 0) {
    // サイズ変更だけで、次の結果がまだないキャンバスを黒く塗り直さない。
    if (preserveEmpty) return
    // Preset-04 の黒 band だけが選ばれた場合も、前回の画像を残さず今回の
    // 計算結果として黒いキャンバスへ更新する。drawGeneration はこの関数の
    // 先頭で更新済みなので、古い非同期 bitmap の後着も抑止される。
    const ctx = displayCanvas.getContext('2d')
    ctx.save()
    ctx.fillStyle = 'black'
    ctx.fillRect(0, 0, displayCanvas.width, displayCanvas.height)
    ctx.restore()
    _lastHighResBuddhaCanvas = null
    if (lastHighResBuddhaBitmap && typeof lastHighResBuddhaBitmap.close === 'function') {
      lastHighResBuddhaBitmap.close()
    }
    lastHighResBuddhaBitmap = null
    onBuddhabrotImagePresented(displayTargetKind)
    return
  }

  // CPU フォールバック描画用の offscreen キャンバスを用意する
  const off = cpuFrame?.off || document.createElement('canvas')
  if (!cpuFrame) {
    off.width = width
    off.height = height
  }
  const offCtx = cpuFrame?.offCtx || off.getContext('2d')

  // 使える場合は GPU 側のカラーマッピングを試す
  let usedGpu = false
  try {
    if (!synchronous && typeof colorMapDensity === 'function') {
      usedGpu = true
      colorMapDensity({
        rBuf,
        gBuf,
        bBuf,
        width,
        height,
        brightness,
        gamma,
	      }).then((bitmap) => {
	        if (drawGeneration !== buddhaDensityDrawGeneration) {
	          bitmap.close?.()
	          return
	        }
	        try {
	          _lastHighResBuddhaCanvas = null
	          if (lastHighResBuddhaBitmap && typeof lastHighResBuddhaBitmap.close === 'function') {
	            lastHighResBuddhaBitmap.close()
	          }
	          lastHighResBuddhaBitmap = bitmap
	          const mainCtx = displayCanvas.getContext('2d')
	          mainCtx.save()
	          mainCtx.clearRect(0, 0, displayCanvas.width, displayCanvas.height)
	          mainCtx.imageSmoothingEnabled = true
	          const scale = Math.min(displayCanvas.width / width, displayCanvas.height / height)
	          const drawW = Math.max(1, Math.round(width * scale))
	          const drawH = Math.max(1, Math.round(height * scale))
	          const dx = Math.round((displayCanvas.width - drawW) / 2)
	          const dy = Math.round((displayCanvas.height - drawH) / 2)
	          mainCtx.drawImage(bitmap, 0, 0, width, height, dx, dy, drawW, drawH)
	          mainCtx.restore()
	          onBuddhabrotImagePresented(displayTargetKind)
	        } catch (err) {
          console.warn('Error drawing bitmap from colorMapDensity:', err?.message ? err.message : err)
        }
      }).catch(error => {
        if (drawGeneration !== buddhaDensityDrawGeneration) return
        console.warn('Buddhabrot GPU coloring failed; using CPU coloring:', error)
        drawBuddhaDensityChannels(rBuf, gBuf, bBuf, width, height, _pal, brightness, gamma, true)
      })
    }
  } catch (e) {
    console.warn('colorMapDensity failed, falling back to CPU path:', e?.message ? e.message : e)
    usedGpu = false
  }

  // CPU フォールバック経路
  if (!usedGpu) {
    const img = cpuFrame?.img || offCtx.createImageData(width, height)
    if (!cpuFrame) {
      mapBuddhabrotFrame(rBuf, gBuf, bBuf, img.data, brightness, gamma)
    }

    if (cpuUpdate) {
      offCtx.putImageData(img, 0, 0, cpuUpdate.x, cpuUpdate.y, cpuUpdate.width, cpuUpdate.height)
    } else {
      offCtx.putImageData(img, 0, 0)
    }
	    _lastHighResBuddhaCanvas = off

	    const mainCtx = displayCanvas.getContext('2d')
	    const srcW = width
	    const srcH = height
	    const dstW = displayCanvas.width
	    const dstH = displayCanvas.height
	    if (srcW === 0 || srcH === 0 || dstW === 0 || dstH === 0) return
    const scale = Math.min(dstW / srcW, dstH / srcH)
    const drawW = Math.max(1, Math.round(srcW * scale))
    const drawH = Math.max(1, Math.round(srcH * scale))
    const dx = Math.round((dstW - drawW) / 2)
    const dy = Math.round((dstH - drawH) / 2)

    const drawDensity = (source) => {
      mainCtx.save()
      try {
        mainCtx.clearRect(0, 0, dstW, dstH)
        mainCtx.imageSmoothingEnabled = true
        mainCtx.drawImage(source, 0, 0, srcW, srcH, dx, dy, drawW, drawH)
        onBuddhabrotImagePresented(displayTargetKind)
      } finally {
        mainCtx.restore()
      }
    }
    if (!synchronous && typeof createImageBitmap === 'function') {
      createImageBitmap(off)
        .then((bitmap) => {
          if (drawGeneration !== buddhaDensityDrawGeneration) {
            bitmap.close?.()
            return
          }
          if (lastHighResBuddhaBitmap && typeof lastHighResBuddhaBitmap.close === 'function') {
            lastHighResBuddhaBitmap.close()
          }
          lastHighResBuddhaBitmap = bitmap
          drawDensity(bitmap)
        })
        .catch(() => {
          if (drawGeneration === buddhaDensityDrawGeneration) drawDensity(off)
        })
    } else {
      drawDensity(off)
    }
  }
}

// density バッファがなく、保存済み画像だけがある場合の簡易再マッピング処理。
// brightness / gamma の変更を、保存画像へ近似的に反映して描き直す。
function remapSavedBuddhaImage(brightness, gamma) {
  try {
    if (!savedBuddhaImageData) return
    const displayCanvas = getBuddhabrotDisplayCanvas(savedBuddhaImageData.targetKind)
    // 加工可能な ImageData を取り出す
    let imgData = null
    if (savedBuddhaImageData.type === 'imageData' && savedBuddhaImageData.imageData) {
      // キャッシュ済み画像を壊さないよう複製する
      const src = savedBuddhaImageData.imageData
      imgData = new ImageData(new Uint8ClampedArray(src.data), src.width, src.height)
    } else if (savedBuddhaImageData.type === 'bitmap' && savedBuddhaImageData.bitmap) {
      try {
        tempCanvas.width = savedBuddhaImageData.width
        tempCanvas.height = savedBuddhaImageData.height
        const tctx = tempCanvas.getContext('2d')
        tctx.clearRect(0, 0, tempCanvas.width, tempCanvas.height)
        tctx.drawImage(savedBuddhaImageData.bitmap, 0, 0)
        imgData = tctx.getImageData(0, 0, tempCanvas.width, tempCanvas.height)
      } catch (e) {
        console.warn('Could not extract ImageData from saved bitmap for remap:', e)
        return
      }
    } else {
      return
    }

    const data = imgData.data
    // 各チャンネルへ単純な brightness / gamma 補正をかける
    for (let i = 0; i < data.length; i += 4) {
      for (let c = 0; c < 3; c++) {
        const v = data[i + c] / 255 // 0..1
        // 近似式: pow(v * brightness, gamma)
        let nv = Math.min(1, v * brightness) ** gamma
        nv = Math.max(0, Math.min(1, nv))
        data[i + c] = Math.round(nv * 255)
      }
      // alpha はそのまま維持する
    }

	    // 補正後画像を中央寄せ・拡大縮小してメインキャンバスへ描く
	    try {
	      const ctx = displayCanvas.getContext('2d')
	      ctx.save()
	      ctx.clearRect(0, 0, displayCanvas.width, displayCanvas.height)
	      // 拡大縮小して描画する
	      const scale = Math.min(displayCanvas.width / imgData.width, displayCanvas.height / imgData.height)
	      const drawW = Math.max(1, Math.round(imgData.width * scale))
	      const drawH = Math.max(1, Math.round(imgData.height * scale))
	      const dx = Math.round((displayCanvas.width - drawW) / 2)
	      const dy = Math.round((displayCanvas.height - drawH) / 2)
      // 補正後画像は一時 offscreen キャンバスへ置いてから描く
      const off = document.createElement('canvas')
      off.width = imgData.width
      off.height = imgData.height
      const offCtx = off.getContext('2d')
      offCtx.putImageData(imgData, 0, 0)
      ctx.imageSmoothingEnabled = true
      ctx.drawImage(off, 0, 0, imgData.width, imgData.height, dx, dy, drawW, drawH)
      ctx.restore()
    } catch (e) {
      console.warn('Error drawing remapped saved buddha image:', e)
    }
  } catch (e) {
    console.warn('remapSavedBuddhaImage failed:', e)
  }
}

const fractal = new Mandelbrot(canvasElement, new ProgressMonitor(progressElement), paletteComponent)

// 詳細ポップアップの状態
let detailPopup = null
let juliaDetailPopup = null
let detailEnabled = false
let detailCenterDot = null
let juliaDetailCenterDot = null

// 少数桁をそろえて表示する簡易フォーマッタ
function _fmt(num) {
  return typeof num === 'number' ? num.toFixed(6) : String(num)
}

/**
 * メインの座標入力と同じ精度ロジックで FxP 座標を十進文字列へ変換する。
 */
function formatFxPCoord(fxp) {
  // updateCoordinateInputs と同じ考え方で zoom 指数を求める
  const zoomExp = decimalExponent(fractal.zoom)
  const precisionCap = MAX_COORDINATE_DIGITS
  const precision = Math.max(15, Math.min(fractal.precision, zoomExp + 10, precisionCap))
  return fxpToDecimalString(fxp, precision)
}

/**
 * 座標表示と同じ精度方針で実数値を文字列化する。
 * z には FxP 値がないため、計算した桁数で toFixed 相当の表示に寄せる。
 */
function formatFloatWithCoordPrecision(val) {
  const zoomBigInt = fractal.zoom.bigIntValue()
  const zoomStr = zoomBigInt.toString()
  const zoomExp = zoomStr.length - 1
  const precisionCap = 100
  const precision = Math.max(15, Math.min(fractal.precision, zoomExp + 10, precisionCap))
  if (typeof val !== 'number' || !Number.isFinite(val)) return String(val)
  return val.toFixed(precision)
}

// Julia 集合の状態
const juliaCanvasElement = document.getElementById('julia-canvas')
const juliaProgressElement = document.getElementById('julia-render-indicator')

const juliaState = {
  active: false,
  /** @type {JuliaRenderer|null} */
  renderer: null,
}

if (juliaCanvasElement) {
  juliaState.renderer = new JuliaRenderer(
    juliaCanvasElement,
    paletteComponent,
    juliaProgressElement ? new ProgressMonitor(juliaProgressElement, null) : null,
  )
  // Julia 側のパレットもメイン側に追従させる。
  // 再計算はせず、既存 offscreen データへの再適用だけ行う。
  paletteComponent.addListener(() => {
    // 実行中・完了後・Stop 後の Julia Buddhabrot 表示を保持する。
    if (isBuddhabrotViewShownOnJulia()) return
    if (juliaState.active && juliaState.renderer) {
      juliaState.renderer.applyPalette()
    }
  })
}

// なめらかな移動用のアニメーション状態と補助関数
const animationLockedControls = new Map()
let animationControlsLocked = false
let animationGpuAvailable = false

function isBuddhabrotAnimation() {
  return BuddhabrotState.targetKind === 'main' && !buddhaDisplaySuppressed &&
    (buddhaActive || buddhaPreservedDisplay || BuddhabrotState.isViewEnabled())
}

function animationUnavailableReason() {
  if (!isBuddhabrotAnimation() && !animationGpuAvailable) return t('WebGPU is unavailable in this browser.')
  if (!AnimationStore.supported()) return t('Animation requires temporary storage (OPFS and Web Locks).')
  if (!isBuddhabrotAnimation() && !fractal.useGpu) return t('Enable GPU to prepare an animation.')
  if (juliaState.active) return t('Animation is unavailable in Julia mode.')
  if (!isBuddhabrotAnimation() && !selectAnimationGpu(fractal)) return t('The current formula, palette or zoom cannot be rendered with WebGPU.')
  return ''
}

// 準備済みのアニメーションを表示する前に密度更新のコールバックを止める。
function stopBuddhabrotForAnimationPlayback() {
  if (!buddhaRenderPending && !buddhaActive && !buddhaPreservedDisplay && !BuddhabrotState.isViewEnabled()) return
  buddhaRenderRequestGeneration++
  buddhaDensityDrawGeneration++
  buddhaRenderPending = false
  stopAndClearBuddha()
}

function selectAnimationGpu(view, { analysis = false } = {}) {
  if (!view.useGpu || !supportsCustomGpuView(view)) return null
  if (!analysis && view._canUseOrbitTrapGpu()) return 'orbit'
  if (!analysis && view.paletteComponent.palette.requiresCpu) {
    return view.paletteComponent.palette.trapSpec && canUseDeepOrbits(view) && view.mandelbrotCustomGpu.available ? 'direct' : null
  }
  if (view.fractalType === 'mandelbrot') {
    return shouldUseDirectMandelbrotGpu(view) ? 'direct' : view.mandelbrotGpu.available ? 'perturbation' : null
  }
  return view.fractalType === 'custom' && view.mandelbrotCustomGpu.available && canPerturbOnGpu(view) ? 'direct' : null
}

function animationAdjustmentError() {
  const input = document.getElementById('anim-min-iterations')
  let message = ''
  if (!isBuddhabrotAnimation() && document.getElementById('anim-auto-adjust').checked) {
    try {
      if (input.validity.badInput) throw new Error('Invalid minimum')
      resolveAnimationMinimum(input.value, fractal.max_iter)
    } catch {
      message = t('Minimum iterations must be a positive safe integer.')
    }
  }
  input.setCustomValidity(message)
  return message
}

// 座標は式に対応するため、式を変えた後は再生前の位置を案内しない。
function canReturnFromAnimation() {
  const view = animationReturnView
  if (
    !view || preparedAnimation.busy || animationUiPending || juliaState.active ||
    view.fractalType !== fractal.fractalType || view.iterationFunction !== fractal.iterationFunction
  )
    return false
  const same = (a, b) => {
    const scale = Math.min(a.scale, b.scale)
    return a.withScale(scale).bigInt === b.withScale(scale).bigInt
  }
  return !same(view.zoom, fractal.zoom) || view.center.some((value, i) => !same(value, fractal.center[i]))
}

function updateAnimationReturnButton() {
  if (preparedAnimation) document.getElementById('anim-return').hidden = !canReturnFromAnimation()
}

// 設定欄の時間とフレームレートで、現在の表示を終点とする経路の条件。
function currentAnimationRoute() {
  const route = {
    // プリセットは選択時と同じ中心から、手入力のカスタム式は原点から始める。
    startCenter: getPresetCenter(functionPresets[parseInt(DOM.fractalTypeSelect.value.split(':')[1], 10)]),
    startZoom: getInitialFractalZoom(fractal.precision),
    targetCenter: [...fractal.center],
    targetZoom: fractal.zoom,
    fps: Number(document.getElementById('anim-fps').value),
  }
  const seconds = document.getElementById('anim-duration-fixed').checked
    ? Number(document.getElementById('anim-duration').value)
    : automaticAnimationSeconds({ ...route, width: fractal.width, height: fractal.height })
  return { ...route, seconds }
}

function formatAnimationTime(seconds) {
  const whole = Math.floor(seconds)
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`
}

// 倍率の常用対数を表示用にする。大きい値は、拡大率の表示と同じ指数で表す。
function formatZoomFactor(digits) {
  if (digits >= 15) {
    const exponent = Math.floor(digits)
    return `${(Math.floor(10 ** (digits - exponent) * 10) / 10).toFixed(1)}e${exponent}`
  }
  return new Intl.NumberFormat(document.documentElement.lang || 'en', { notation: 'compact', maximumSignificantDigits: 3 })
    .format(10 ** digits)
}

// 再生時間と、必要な容量と動きの速さの目安として、フレーム数と、1 秒間に変わる倍率を示す。
function updateAnimationDurationUi() {
  const input = document.getElementById('anim-duration')
  const automatic = !document.getElementById('anim-duration-fixed').checked
  let path = preparedAnimation.path
  try {
    path ??= createAnimationPath(currentAnimationRoute())
  } catch {
    // 経路を作れない条件は、フレームの生成を始めたときに理由を示す。
  }
  if (automatic && path) input.value = path.duration / 1000
  let time = formatAnimationTime(Number(input.value))
  if (automatic) time = t('{time} (auto)', { time })
  document.getElementById('anim-duration-value').value = time
  input.setAttribute('aria-valuetext', time)
  document.getElementById('anim-estimate').textContent = !path ? '' : t(path.peakDigits > 0
    ? '{frames} frames. The zoom changes by up to ×{factor} per second.'
    : '{frames} frames.', { frames: path.count.toLocaleString(), factor: formatZoomFactor(path.peakDigits) })
}

function updateAnimationPosition() {
  const { path, position } = preparedAnimation
  if (!path) return
  const seek = document.getElementById('anim-seek')
  seek.max = path.count - 1
  // 操作中のつまみは動かさない。
  if (!animationSeeking) seek.value = position
  const time = `${formatAnimationTime(seek.value / path.fps)} / ${formatAnimationTime((path.count - 1) / path.fps)}`
  document.getElementById('anim-time').value = time
  seek.setAttribute('aria-valuetext', time)
}

function updateAnimationUi() {
  if (!preparedAnimation) return
  const busy = preparedAnimation.busy || animationUiPending || !!animationInvalidation
  const gpu = DOM.gpuToggle
  if (preparedAnimation.state === 'playing' && !animationLockedControls.has(gpu)) {
    animationLockedControls.set(gpu, gpu.disabled)
    gpu.disabled = true
  }
  // buddha-toggle は描画側が更新する非表示の状態で、操作はラジオ側で止める。控えた値を書き戻すと、破棄中に終わった描画の結果を失う。
  const exceptions = new Set(['anim-play', 'anim-seek', 'gpu', 'buddha-toggle'])
  if (busy && !animationControlsLocked) {
    animationControlsLocked = true
    miniCopyFinder.cancel()
    for (const control of document.querySelectorAll(
      '#settings input, #settings select, #settings button, #settings textarea, #navigate-fields :is(input, button), #fullscreen',
    )) {
      if (exceptions.has(control.id) || control.closest('.settings-jumps, #canvas-view')) continue
      if (!animationLockedControls.has(control)) animationLockedControls.set(control, control.disabled)
      control.disabled = true
    }
  } else if (!busy && animationControlsLocked) {
    animationControlsLocked = false
    for (const [control, disabled] of animationLockedControls) control.disabled = disabled
    animationLockedControls.clear()
  }
  syncBuddhabrotViewUi()
  updateAnimationReturnButton()
  const reason = animationUnavailableReason()
  const adjustmentError = animationAdjustmentError()
  document.getElementById('anim-auto-adjust').closest('.form-check').classList.toggle('d-none', isBuddhabrotAnimation())
  document.getElementById('anim-iteration-settings').classList.toggle(
    'd-none', isBuddhabrotAnimation() || !document.getElementById('anim-auto-adjust').checked,
  )
  document.getElementById('anim-prepare').disabled =
    busy || !!reason || !!adjustmentError || preparedAnimation.state === 'ready'
  const playButton = document.getElementById('anim-play')
  const canStop = preparedAnimation.busy || animationUiPending
  // 設定欄の開閉はキャンバスのサイズを変えて画像を消すため、再描画できない準備中と再生中は操作させない。
  document.getElementById('menu-toggle').disabled = canStop
  const { state, path, position } = preparedAnimation
  const playing = state === 'playing'
  // 止めたまま位置だけを操作している間は、表示を切り替えない。
  playButton.textContent = t(playing ? (preparedAnimation.scrubbing ? 'Play' : 'Pause') : canStop ? 'Stop' : 'Play')
  playButton.classList.toggle('btn-success', playing || !canStop)
  playButton.classList.toggle('btn-outline-danger', !playing && canStop)
  playButton.disabled = (!canStop && (busy || !!reason || preparedAnimation.state !== 'ready')) ||
    (canStop && preparedAnimation.stopping)
  const unavailable = !!animationInvalidation || animationUiPending || !!reason || state !== 'ready'
  for (const id of ['anim-player', 'anim-save']) document.getElementById(id).classList.toggle('d-none', !path)
  document.getElementById('anim-seek').disabled = !playing && unavailable
  document.getElementById('anim-save').disabled = unavailable
  updateAnimationPosition()
  if (!busy) updateAnimationDurationUi()
  document.getElementById('anim-fps-value').value = `${document.getElementById('anim-fps').value} fps`
  document.getElementById('anim-progress').value = preparedAnimation.progress
  document.getElementById('anim-progress-value').value =
    `${preparedAnimation.progress === 100 ? 100 : Math.floor(preparedAnimation.progress)}%`
  document.getElementById('anim-progress-row').classList.toggle('d-none', state !== 'preparing' && state !== 'saving')
  document.getElementById('anim-status').textContent =
    (preparedAnimation.error && t(preparedAnimation.error)) ||
    reason ||
    adjustmentError ||
    t({
      idle: 'The current view is the destination.',
      preparing: preparedAnimation.phase === 'analysis' ? 'Analyzing zoom depths…' : 'Preparing frames…',
      ready: position > 0 && position < path?.count - 1
        ? 'Paused. Select Play to resume from this position.'
        : 'Select Play to start the animation from the beginning.',
      playing: preparedAnimation.scrubbing ? 'Paused. Select Play to resume from this position.' : 'Playing…',
      saving: 'Saving video…',
    }[state])
}

function invalidateAnimation() {
  preparedBuddhabrotParams = null
  animationSetupGeneration++
  if (!preparedAnimation || animationInvalidation || (!preparedAnimation.store && !preparedAnimation.busy)) return
  animationInvalidation = preparedAnimation
    .discard()
    .catch((error) => {
      preparedAnimation.reportError(error, 'cleanup')
    })
    .finally(() => {
      animationInvalidation = null
      updateAnimationUi()
      if (animationRedrawAfterStop) {
        animationRedrawAfterStop = false
        redraw()
      }
    })
}

async function prepareAnimation() {
  if (
    preparedAnimation.busy || preparedAnimation.state === 'ready' || animationUiPending ||
    animationUnavailableReason() || animationAdjustmentError()
  )
    return
  animationUiPending = true
  const setupGeneration = ++animationSetupGeneration
  updateAnimationUi()
  let session
  try {
    if (animationInvalidation) await animationInvalidation
    clearPendingInteractiveRedrawState()
    clearTimeout(redrawTimeout)
    redrawTimeout = null
    cancelActiveMainRender()
    // 既存のデバイス処理が終了してからエラースコープを開始する。
    await Promise.allSettled([
      fractal.mandelbrotGpu.running,
      fractal.mandelbrotCustomGpu.running,
      fractal.orbitTrapGpu.running,
    ])
    if (
      setupGeneration !== animationSetupGeneration ||
      (!isBuddhabrotAnimation() && !fractal.useGpu)
    )
      return
    const route = currentAnimationRoute()
    const { startZoom, targetCenter, targetZoom } = route
    const targetMaxIter = fractal.max_iter
    const targetDensity = Number(fractal.paletteComponent.density)
    const minimum = document.getElementById('anim-min-iterations').value
    const buddhaAnimation = isBuddhabrotAnimation()
    const autoAdjust = !buddhaAnimation && document.getElementById('anim-auto-adjust').checked
    const path = createAnimationPath(route)
    // 座標計算は継承し、変化する値は独立して保持する。
    const view = Object.assign(Object.create(Mandelbrot.prototype), fractal, {
      center: [...targetCenter],
      zoom: targetZoom,
    })
    if (buddhaAnimation) {
      const ss = Number(fractal.supersampling) || 0
      const sampleValue = parseInt(buddhaFiniteSampleValue ?? DOM.buddha.iterations.value, 10)
      const samples = Math.floor((Number.isNaN(sampleValue) ? 100000 : sampleValue) * (ss > 1 ? ss * ss : 1))
      const palId = document.getElementById('buddha-palette').value
      const rawPal = buildPaletteFromId(palId)
      const params = getBuddhaRenderParams(getBuddhabrotTargetSnapshot(), {
        samples,
        renderDelay: 0,
        brightness: parseFloat(document.getElementById('buddha-brightness').value) || BUDDHA_DEFAULT_BRIGHTNESS,
        gamma: parseFloat(document.getElementById('buddha-gamma').value) || BUDDHA_DEFAULT_GAMMA,
        pal: Array.isArray(rawPal) ? { bands: rawPal, gradient: getBuddhaPalette(palId)?.gradient === true } : rawPal,
      })
      session = new AnimationBuddhabrotSession({
        view, params, workerCount: Math.max(1, DEFAULT_WORKER_COUNT),
        samplingRange: (frameView) => getBuddhaSamplingRange(frameView, 'main'),
      })
    } else session = new AnimationGpuSession({
      view, path,
      sources: {
        direct: fractal.mandelbrotCustomGpu,
        perturbation: fractal.mandelbrotGpu,
        orbit: fractal.orbitTrapGpu,
      },
      select: selectAnimationGpu,
      workerCount: animationWorkerCount(view),
      z0Components: fractal.z0Components,
      z0: ['z0-real', 'z0-imag'].map((id) => Number(document.getElementById(id)?.value) || 0),
      colorPatternId: _orbitTrapColorPatternId(fractal.paletteComponent.palette),
      createScreen: () => {
        const canvas = document.createElement('canvas')
        canvas.width = view.width
        canvas.height = view.height
        return new Offscreen(canvas, 1, true, true)
      },
    })
    await preparedAnimation.prepare(path, (frame, signal, position) => session.prepareFrame(frame, signal, position), {
      concurrency: () => session.concurrency ?? 1,
      // 自動で決めた長さだけを調整する。画像は不透明な色の可逆圧縮なので、無圧縮の容量を上限とみなす。
      frameBytes: document.getElementById('anim-duration-fixed').checked ? 0 : 4 * view.width * view.height,
      analyze: autoAdjust ? (signal, report) => analyzeAnimationPath(
        { path, startZoom, targetZoom, targetCenter, minimum, targetMaxIter, targetDensity },
        (frame, probeSignal) => session.probe(frame, probeSignal), signal, report,
      ) : undefined,
    })
    preparedBuddhabrotParams = buddhaAnimation && preparedAnimation.state === 'ready' ? session.params : null
    preparedAnimationView = {
      center: targetCenter, zoom: targetZoom, fractalType: view.fractalType, iterationFunction: view.iterationFunction,
    }
  } catch (error) {
    preparedAnimation.reportError(error)
  } finally {
    session?.dispose()
    animationUiPending = false
    updateAnimationUi()
  }
}

async function playAnimation() {
  if (animationInvalidation || animationUiPending || animationUnavailableReason()) return
  animationReturnView = preparedAnimationView
  await showAnimationFrames()
}

// スライダーの位置のフレームを表示する。
async function seekAnimation(index) {
  animationSeeking = true
  animationSeekIndex = index
  updateAnimationPosition()
  if (preparedAnimation.hold(index)) return
  // 再生の終了処理と重なったときは、それを待ってから、最後に指定された位置を表示する。
  if (preparedAnimation.busy) {
    await preparedAnimation.operation
    if (preparedAnimation.hold(animationSeekIndex)) return
  }
  if (preparedAnimation.state !== 'ready' || animationInvalidation || animationUiPending || animationUnavailableReason()) return
  animationReturnView = preparedAnimationView
  const showing = showAnimationFrames({ start: animationSeekIndex, scrub: true })
  if (!animationSeeking) preparedAnimation.release()
  await showing
}

function finishAnimationSeek() {
  if (!animationSeeking) return
  animationSeeking = false
  preparedAnimation.release()
}

async function saveAnimationVideo() {
  if (animationInvalidation || animationUiPending || animationUnavailableReason()) return
  const video = await preparedAnimation.save(encodeAnimationVideo)
  if (video) downloadBlob(video, `fractal-animation-${Date.now()}.mp4`)
}

async function showAnimationFrames(options) {
  fractal.progress.supersedeCanvasStatus()
  clearPendingInteractiveRedrawState()
  const buddhaParams = preparedBuddhabrotParams
  const buddhaAnimation = !!buddhaParams
  stopBuddhabrotForAnimationPlayback()
  cancelActiveMainRender()
  _clearPinnedOrbits()
  await preparedAnimation.play((image, frame) => {
    fractal.setZoom(frame.zoom)
    fractal.setCenter([...frame.center])
    const context = canvasElement.getContext('2d')
    context.clearRect(0, 0, canvasElement.width, canvasElement.height)
    context.drawImage(image, 0, 0)
    savedFractalImageData = null
    if (buddhaAnimation) {
      // 再生時に通常描画の処理とパラメーターを消去するため、表示フレームに準備時の設定を再接続する。完了・停止後はその画角からホイールやドラッグで移動できる。
      lastBuddhaRenderParams = {
        ...buddhaParams,
        width: canvasElement.width, height: canvasElement.height,
        center: { x: fractal.center[0].toNumber(), y: fractal.center[1].toNumber() },
        zoom: fractal.zoom.toNumber(),
        fixedView: fixedBuddhabrotView(fractal),
      }
      BuddhabrotState.targetKind = 'main'
      buddhaPreservedDisplay = true
      DOM.buddha.toggle.checked = true
      buddhaViewDisplay.selected = true
      buddhaViewDisplay.presented = true
      buddhaViewDisplay.kind = 'main'
      buddhaViewDisplay.phase = 'idle'
      syncBuddhabrotViewUi()
      // 再生中の操作は表示切り替えのラジオ側で止める。通常描画の処理は再生前に View を一時無効にした際にクリア済み。
      DOM.buddha.toggle.disabled = false
      savedBuddhaImageData = {
        type: 'imageData', imageData: context.getImageData(0, 0, canvasElement.width, canvasElement.height),
        width: canvasElement.width, height: canvasElement.height, targetKind: 'main',
      }
    }
    updateCoordinateInputs()
    showZoomFactor()
    _refreshActiveOrbitOverlays()
    updateAnimationPosition()
  }, options)
  if (buddhaParams && BuddhabrotState.targetKind === 'main' && BuddhabrotState.isViewEnabled()) {
    // PNG 再生には密度バッファがない。表示中の画角を通常描画に引き継ぎ、露出、View の切り替え、移動を再開できるようにする。
    // 設定や表示が変わるまで、準備済みフレームを再生用に保持する。
    startBuddhaRender({ captureFractalImage: false, animationFrameParams: buddhaParams })
      .catch((error) => console.warn('Could not restore Buddhabrot rendering after animation:', error))
  }
  updatePermalink()
}

async function returnFromAnimation() {
  if (!canReturnFromAnimation()) return
  // 終点のフレームが残っていれば、再計算せずに表示し、続けて再生できる状態も保つ。
  if (preparedAnimation.state === 'ready' && !!preparedBuddhabrotParams === isBuddhabrotAnimation()) {
    await showAnimationFrames({ start: preparedAnimation.path.count - 1 })
  }
  // フレームを破棄した後や、読み出せなかったときは描き直す。
  if (canReturnFromAnimation()) {
    const { center, zoom } = animationReturnView
    clearPendingInteractiveRedrawState()
    if (isBuddhabrotAnimation()) {
      _clearPinnedOrbits()
      fractal.setZoom(zoom)
      fractal.setCenter([...center])
      savedFractalImageData = null
      showZoomFactor()
      _refreshActiveOrbitOverlays()
      updatePermalink()
      startBuddhaRender({ captureFractalImage: false })
        .catch((error) => console.warn('Could not render Buddhabrot at the view before playback:', error))
    } else moveMainView([...center], zoom)
  }
  // 押したボタンは消えるため、キーボード操作の位置を隣の操作へ移す。
  const play = document.getElementById('anim-play')
  ;(play.disabled ? document.getElementById('animation-panel') : play).focus({ preventScroll: true })
}

function initAnimationControls() {
  preparedAnimation = new PreparedAnimation({ changed: updateAnimationUi })
  document.getElementById('anim-prepare').addEventListener('click', prepareAnimation)
  document.getElementById('anim-return').addEventListener('click', returnFromAnimation)
  document.getElementById('anim-play').addEventListener('click', () => {
    if (preparedAnimation.busy || animationUiPending) {
      animationSetupGeneration++
      preparedAnimation.stop()
    } else {
      playAnimation()
    }
  })
  document.getElementById('anim-save').addEventListener('click', saveAnimationVideo)
  const seek = document.getElementById('anim-seek')
  seek.addEventListener('input', () => { seekAnimation(Number(seek.value)) })
  // 再生中につまみを押したら、動かす前から時間を止める。
  seek.addEventListener('pointerdown', () => {
    if (preparedAnimation.hold()) animationSeeking = true
  })
  // 値が元に戻ると change が届かないことがあるため、指を離したことも調べる。
  seek.addEventListener('change', finishAnimationSeek)
  seek.addEventListener('blur', finishAnimationSeek)
  for (const type of ['pointerup', 'pointercancel']) document.addEventListener(type, finishAnimationSeek)
  document.getElementById('anim-reset').addEventListener('click', () => {
    const duration = document.getElementById('anim-duration')
    const fps = document.getElementById('anim-fps')
    duration.value = duration.defaultValue
    document.getElementById('anim-duration-fixed').checked = false
    fps.value = fps.defaultValue
    const autoAdjust = document.getElementById('anim-auto-adjust')
    autoAdjust.checked = autoAdjust.defaultChecked
    document.getElementById('anim-min-iterations').value = ''
    invalidateAnimation()
    updateAnimationUi()
  })
  document.getElementById('anim-duration').addEventListener('input', () => {
    document.getElementById('anim-duration-fixed').checked = true
  })
  for (const id of ['anim-duration', 'anim-fps', 'anim-auto-adjust', 'anim-min-iterations'])
    document.getElementById(id).addEventListener('input', () => {
      invalidateAnimation()
      updateAnimationUi()
    })
  // 準備中は Stop と GPU 切り替えで中断できる。再生中に操作できるのは一時停止と再生位置のみ。
  for (const type of [
    'pointerdown',
    'pointermove',
    'mousedown',
    'mousemove',
    'touchstart',
    'touchmove',
    'wheel',
    'dblclick',
    'click',
    'input',
    'change',
  ]) {
    document.addEventListener(
      type,
      (event) => {
        const target = event.target
        const allowed = target.closest?.('#anim-play, #anim-seek, .settings-jumps button, #navigate-toggle') ||
          (!animationLockedControls.has(DOM.gpuToggle) && target.closest?.('#gpu'))
        if (
          (preparedAnimation.busy || animationUiPending) &&
          !allowed &&
          (target.closest?.('canvas, .canvas-wrap') ||
            (!['wheel', 'touchstart', 'touchmove', 'pointermove', 'mousemove'].includes(type) &&
              target.closest?.('#settings, #panel-navigate')))
        ) {
          event.preventDefault()
          event.stopImmediatePropagation()
          return
        }
        if (
          (type === 'input' || type === 'change') &&
          !target.id?.startsWith('anim-') &&
          !target.closest?.('#canvas-view') && target.id !== 'buddha-toggle' &&
          !['coordX', 'coordY', 'coordZoom'].includes(target.id) &&
          (!target.closest?.('#buddhabrot-section') || isBuddhabrotAnimation())
        ) {
          invalidateAnimation()
          queueMicrotask(updateAnimationUi)
        }
      },
      { capture: true, passive: false },
    )
  }
  document.getElementById('buddhabrot-section').addEventListener('change', (event) => {
    // 表示の切替自身が更新を行う。画像取得待ちの切替を設定変更として中断しない。
    if (event.target.closest('#canvas-view') || event.target === DOM.buddha.toggle) return
    invalidateAnimation()
    queueMicrotask(updateAnimationUi)
  })
  if (AnimationStore.supported())
    AnimationStore.cleanup().catch((error) => {
      preparedAnimation.reportError(error, 'cleanup')
      updateAnimationUi()
    })
  Promise.allSettled([
    fractal.mandelbrotGpu.devicePromise,
    fractal.mandelbrotCustomGpu.devicePromise,
    fractal.orbitTrapGpu.devicePromise,
  ]).then((results) => {
    const devices = results
      .filter((result) => result.status === 'fulfilled' && result.value)
      .map((result) => result.value)
    animationGpuAvailable = devices.length > 0
    for (const device of devices)
      device.lost.then(() => {
        animationGpuAvailable = false
        invalidateAnimation()
        preparedAnimation.reportError(new Error('WebGPU device lost'))
        updateAnimationUi()
      })
    updateAnimationUi()
  })
  updateAnimationUi()
}

/**
 * キャンバス操作補助
 */
const CanvasHelpers = {
  /**
   * ImageData または Bitmap を安全にキャンバスへ戻す
   * @param {CanvasRenderingContext2D} ctx - キャンバスコンテキスト
   * @param {Object} imageData - 保存画像オブジェクト
   * @param {number} canvasWidth - キャンバス幅
   * @param {number} canvasHeight - キャンバス高
   */
  restoreImage(ctx, imageData, canvasWidth, canvasHeight) {
    try {
      if (imageData.type === 'imageData' && imageData.imageData) {
        ctx.putImageData(imageData.imageData, 0, 0)
      } else if (imageData.type === 'bitmap' && imageData.bitmap) {
        this.drawBitmapScaled(ctx, imageData, canvasWidth, canvasHeight)
      } else if (imageData.imageData) {
        ctx.putImageData(imageData.imageData, 0, 0)
      }
    } catch (e) {
      console.warn('Error restoring image to canvas:', e)
    }
  },

  /**
   * Bitmap をキャンバス内に収まるよう拡大縮小して描く
   */
  drawBitmapScaled(ctx, imageData, canvasWidth, canvasHeight) {
    ctx.save()
    ctx.clearRect(0, 0, canvasWidth, canvasHeight)
    ctx.imageSmoothingEnabled = true

    const scale = Math.min(canvasWidth / imageData.width, canvasHeight / imageData.height)

    const drawW = Math.max(1, Math.round(imageData.width * scale))
    const drawH = Math.max(1, Math.round(imageData.height * scale))
    const dx = Math.round((canvasWidth - drawW) / 2)
    const dy = Math.round((canvasHeight - drawH) / 2)

    ctx.drawImage(imageData.bitmap, 0, 0, imageData.width, imageData.height, dx, dy, drawW, drawH)

    ctx.restore()
  },
}

/**
 * 入力値検証ユーティリティ
 */
const _Validators = {
  /**
   * 数値が有限で有効かを確認する
   */
  isValidNumber(value) {
    return typeof value === 'number' && Number.isFinite(value)
  },

  /**
   * 文字列が妥当な十進数表現かを確認する
   */
  isValidDecimalString(str) {
    if (!str || typeof str !== 'string') return false
    const trimmed = str.trim()
    return /^-?\d*\.?\d+([eE][+-]?\d+)?$/.test(trimmed)
  },

  /**
   * 整数入力を解析して範囲チェックする
   */
  parseInteger(value, defaultValue = 0, min = -Infinity, max = Infinity) {
    const parsed = parseInt(value, 10)
    if (!Number.isFinite(parsed)) return defaultValue
    return Math.max(min, Math.min(max, parsed))
  },

  /**
   * 実数入力を解析して範囲チェックする
   */
  parseFloat(value, defaultValue = 0, min = -Infinity, max = Infinity) {
    const parsed = parseFloat(value)
    if (!Number.isFinite(parsed)) return defaultValue
    return Math.max(min, Math.min(max, parsed))
  },
}

/**
 * フラクタル状態比較ユーティリティ
 */
const FractalStateHelpers = {
  /**
   * 比較用に現在のフラクタル状態を取得する
   */
  getCurrentState(targetKind = 'main') {
    const isJuliaTarget = targetKind === 'julia' && juliaState?.renderer
    const renderer = isJuliaTarget ? juliaState.renderer : fractal
    const juliaC = isJuliaTarget ? getCurrentJuliaCFromMain() : null
    const juliaType = selectedFractalType() === 'custom' ? 'julia-custom' : 'julia'
    const juliaIterationFunction = selectedFractalType() === 'custom' ? fractal.iterationFunction : 'z^2 + c'
    const curCenterX = fxpToDecimalString(renderer.center[0], 30)
    const curCenterY = fxpToDecimalString(renderer.center[1], 30)

    return {
      targetKind: isJuliaTarget ? 'julia' : 'main',
      iterationFunction: isJuliaTarget ? juliaIterationFunction : renderer.iterationFunction || '',
      fractalType: isJuliaTarget ? juliaType : renderer.fractalType || '',
      centerStr: `${curCenterX}|${curCenterY}`,
      zoomStr: fxpToDecimalString(renderer.zoom, 30),
      paletteId: paletteComponent?.palette?.id || null,
      paletteSettings: paletteComponent.palette.trapSpec ? _orbitTrapGpuRenderKey(paletteComponent.palette) :
        JSON.stringify([paletteEdits()[paletteComponent.palette.id], paletteComponent.palette.waves && waveSettings()]),
      paletteDensity: paletteComponent ? String(paletteComponent.density) : null,
      paletteRotate: paletteComponent ? String(paletteComponent.rotate) : null,
      supersampling: isJuliaTarget ? fractal.supersampling : renderer.supersampling,
      fullres: DOM.app?.querySelector('#fullres')?.checked || false,
      canvasScale: canvasScaleSelect.value,
      escapeRadius: isJuliaTarget ? fractal.escapeRadius : renderer.escapeRadius,
      z0Components: isJuliaTarget ? null : fractal.z0Components,
      juliaCStr: isJuliaTarget ? `${juliaC.components}|${juliaC.re}|${juliaC.im}` : null,
    }
  },

  /**
   * 保存状態と現在状態が一致するか比較する
   */
  stateMatches(savedState, currentState) {
    return (
      savedState.targetKind === currentState.targetKind &&
      savedState.iterationFunction === currentState.iterationFunction &&
      savedState.fractalType === currentState.fractalType &&
      savedState.centerStr === currentState.centerStr &&
      savedState.zoomStr === currentState.zoomStr &&
      savedState.paletteId === currentState.paletteId && savedState.paletteSettings === currentState.paletteSettings &&
      savedState.paletteDensity === currentState.paletteDensity &&
      savedState.paletteRotate === currentState.paletteRotate &&
      savedState.supersampling === currentState.supersampling &&
      savedState.fullres === currentState.fullres && savedState.canvasScale === currentState.canvasScale &&
      savedState.escapeRadius === currentState.escapeRadius &&
      savedState.z0Components === currentState.z0Components &&
      savedState.juliaCStr === currentState.juliaCStr
    )
  },
}

// 通常フラクタル表示の画像を保持し、Buddhabrot を閉じたときに
// 再描画せず元へ戻せるようにする。
// savedFractalImageData には次のオブジェクトを入れる:
// { imageData: ImageData, iterationFunction: string, fractalType: string }
let savedFractalImageData = null

// 最後に保持した Buddhabrot 表示を保存し、表示のオンオフ時に
// 再描画せず復元できるようにする。保持内容は
// { imageData: ImageData, width, height }。
let savedBuddhaImageData = null
// savedBuddhaImageData 用の createImageBitmap 完了待ち Promise
let savedBuddhaImageDataPromise = null
// 古い非同期キャプチャが後から完了して保存画像を巻き戻さないようにする
let savedBuddhaImageCaptureGeneration = 0

// ダウンロード用に直近の高解像度 Buddhabrot キャンバスを保持する
let _lastHighResBuddhaCanvas = null
// 描画に使った直近の ImageBitmap を保持し、差し替え時に close できるようにする
let lastHighResBuddhaBitmap = null
// 非同期の密度色変換が古いレンダーを後着で描かないようにする世代番号
let buddhaDensityDrawGeneration = 0
// View OFF 後の Worker / WebGPU / ImageBitmap 完了通知が、通常フラクタルの
// 描画を上書きしないための表示ゲート。
let buddhaDisplaySuppressed = false
// 破棄済み runner から飛んでくる遅延描画を無効化するための世代番号
let buddhaRunnerGeneration = 0
// runner 生成前の非同期 Buddhabrot 開始リクエストをキャンセルするための世代番号
let buddhaRenderRequestGeneration = 0
let buddhaRenderPending = false
let buddhaRenderButtonIsStop = false

// 明るさとガンマの連続更新をまとめ、高解像度での重い再描画を減らす
let buddhaRedrawScheduled = false
function scheduleBuddhaRedraw() {
  if (buddhaRedrawScheduled) return
  buddhaRedrawScheduled = true
  const generation = buddhaRunnerGeneration
  requestAnimationFrame(() => {
    buddhaRedrawScheduled = false
    const toggle = document.getElementById('buddha-toggle')
    if (buddhaDisplaySuppressed || (toggle && !toggle.checked && !buddhaPreservedDisplay)) return

    const runner = buddhaRunner
    if (!runner || buddhaRunnerGeneration !== generation) return
    drawBuddhaDensityChannels(
      runner.densityR,
      runner.densityG,
      runner.densityB,
      runner.width,
      runner.height,
      runner.palette,
      runner.brightness,
      runner.gamma,
    )
  })
}

let redrawTimeout = null

const COORDINATE_GRID_MAJOR_TARGET_PX = 240
const COORDINATE_GRID_MINOR_DIVISIONS = 10
const COORDINATE_GRID_MAX_LINES = 600

// 格子を描いたままの重ね合わせキャンバス
const paintedCoordinateGrids = new Set()

function _getCoordinateGridCanvas(isJulia = false) {
  return document.getElementById(isJulia ? 'julia-coordinate-grid-canvas' : 'coordinate-grid-canvas')
}

function _clearCoordinateGridCanvas(isJulia = false) {
  const overlayCanvas = _getCoordinateGridCanvas(isJulia)
  // 消去済みなら、操作のたびに寸法を読んで同期レイアウトを起こさない。
  if (overlayCanvas && !paintedCoordinateGrids.has(overlayCanvas)) return
  paintedCoordinateGrids.delete(overlayCanvas)
  const ownerCanvas = isJulia ? document.getElementById('julia-canvas') : canvasElement
  const size = _syncOverlayCanvasToDisplay(overlayCanvas, ownerCanvas)
  if (size) overlayCanvas.getContext('2d').clearRect(0, 0, size[0], size[1])
}

function _chooseCoordinateGridMajorStep(scalePxPerUnit) {
  if (!Number.isFinite(scalePxPerUnit) || scalePxPerUnit <= 0) return 1
  const rawStep = COORDINATE_GRID_MAJOR_TARGET_PX / scalePxPerUnit
  const exponent = Math.floor(Math.log10(rawStep))
  const base = 10 ** exponent
  const normalized = rawStep / base
  const nice = normalized <= 1.5 ? 1 : normalized <= 3 ? 2 : normalized <= 7 ? 5 : 10
  return nice * base
}

function _formatCoordinateGridNumber(value, step, suffix = '') {
  if (!Number.isFinite(value)) return ''
  const threshold = Math.abs(step) * 1e-8
  let v = Math.abs(value) < threshold ? 0 : value
  if (Math.abs(v) >= 10000 || (Math.abs(v) > 0 && Math.abs(v) < 0.001)) {
    return `${v.toExponential(1).replace('+', '')}${suffix}`
  }
  const decimals = step >= 1 ? 0 : Math.min(15, Math.ceil(-Math.log10(step)) + 2)
  let text = v.toFixed(decimals)
  text = text.replace(/(\.\d*?[1-9])0+$/, '$1').replace(/\.0+$/, '')
  if (text === '-0') text = '0'
  return `${text}${suffix}`
}

function _drawCoordinateGridLabel(ctx, text, x, y) {
  if (!text) return
  ctx.save()
  ctx.lineWidth = 3
  ctx.lineJoin = 'round'
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.85)'
  ctx.strokeText(text, x, y)
  ctx.fillStyle = 'rgba(235, 240, 255, 0.88)'
  ctx.fillText(text, x, y)
  ctx.restore()
}

function _strokeCoordinateGridPath(ctx, lineWidth, lineColor, outlineWidth = lineWidth + 0.75) {
  ctx.save()
  ctx.lineWidth = outlineWidth
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.12)'
  ctx.stroke()
  ctx.lineWidth = lineWidth
  ctx.strokeStyle = lineColor
  ctx.stroke()
  ctx.restore()
}

function _forEachCoordinateGridLine(minValue, maxValue, step, callback) {
  if (!Number.isFinite(minValue) || !Number.isFinite(maxValue) || !Number.isFinite(step) || step <= 0) return
  const span = maxValue - minValue
  if (!Number.isFinite(span) || span <= 0) return
  let effectiveStep = step
  while (span / effectiveStep > COORDINATE_GRID_MAX_LINES) {
    effectiveStep *= 2
  }
  const first = Math.ceil((minValue - effectiveStep * 1e-8) / effectiveStep) * effectiveStep
  for (let value = first, count = 0; value <= maxValue + effectiveStep * 1e-8 && count < COORDINATE_GRID_MAX_LINES; value += effectiveStep, count++) {
    callback(Math.abs(value) < effectiveStep * 1e-8 ? 0 : value)
  }
}

function _syncOverlayCanvasToDisplay(overlayCanvas, ownerCanvas) {
  if (!overlayCanvas || !ownerCanvas) return null
  const width = Math.max(1, Math.round(overlayCanvas.offsetWidth || ownerCanvas.offsetWidth || ownerCanvas.width || 1))
  const height = Math.max(1, Math.round(overlayCanvas.offsetHeight || ownerCanvas.offsetHeight || ownerCanvas.height || 1))
  if (overlayCanvas.width !== width) overlayCanvas.width = width
  if (overlayCanvas.height !== height) overlayCanvas.height = height
  return [width, height]
}

function _canDrawCoordinateGridReliably(zoom) {
  if (!_isOrbitZoomWithinLimit(zoom, ORBIT_MAX_RELIABLE_ZOOM)) return false
  if (_isIOSLikeBrowser()) {
    return _isOrbitZoomWithinLimit(zoom, IOS_ORBIT_LINE_PATH_MAX_RELIABLE_ZOOM)
  }
  return true
}

function _drawCoordinateGridForView(overlayCanvas, ownerCanvas, center, zoom) {
  const size = _syncOverlayCanvasToDisplay(overlayCanvas, ownerCanvas)
  if (!size) return
  const [width, height] = size
  const ctx = overlayCanvas.getContext('2d')
  ctx.clearRect(0, 0, width, height)
  paintedCoordinateGrids.add(overlayCanvas)

  if (!_canDrawCoordinateGridReliably(zoom)) return

  const zoomValue = zoom?.toNumber ? zoom.toNumber() : Number(zoom)
  if (!Number.isFinite(zoomValue) || zoomValue <= 0) return
  const centerX = center?.[0]?.toNumber ? center[0].toNumber() : Number(center?.[0] ?? 0)
  const centerY = center?.[1]?.toNumber ? center[1].toNumber() : Number(center?.[1] ?? 0)
  if (!Number.isFinite(centerX) || !Number.isFinite(centerY)) return

  const scale = (zoomValue * width) / 4
  const minX = centerX - width / (2 * scale)
  const maxX = centerX + width / (2 * scale)
  const minY = centerY - height / (2 * scale)
  const maxY = centerY + height / (2 * scale)
  const majorStep = _chooseCoordinateGridMajorStep(scale)
  const minorStep = majorStep / COORDINATE_GRID_MINOR_DIVISIONS
  const axisEpsilon = minorStep * 1e-6
  const toScreenX = (x) => width / 2 + (x - centerX) * scale
  const toScreenY = (y) => height / 2 + (y - centerY) * scale

  ctx.save()
  ctx.lineCap = 'butt'

  ctx.beginPath()
  _forEachCoordinateGridLine(minX, maxX, minorStep, (x) => {
    if (Math.abs(x / majorStep - Math.round(x / majorStep)) < 1e-6) return
    const sx = Math.round(toScreenX(x)) + 0.5
    ctx.moveTo(sx, 0)
    ctx.lineTo(sx, height)
  })
  _forEachCoordinateGridLine(minY, maxY, minorStep, (y) => {
    if (Math.abs(y / majorStep - Math.round(y / majorStep)) < 1e-6) return
    const sy = Math.round(toScreenY(y)) + 0.5
    ctx.moveTo(0, sy)
    ctx.lineTo(width, sy)
  })
  _strokeCoordinateGridPath(ctx, 1, 'rgba(255, 255, 255, 0.10)', 1.25)

  ctx.beginPath()
  _forEachCoordinateGridLine(minX, maxX, majorStep, (x) => {
    if (Math.abs(x) < axisEpsilon) return
    const sx = Math.round(toScreenX(x)) + 0.5
    ctx.moveTo(sx, 0)
    ctx.lineTo(sx, height)
  })
  _forEachCoordinateGridLine(minY, maxY, majorStep, (y) => {
    if (Math.abs(y) < axisEpsilon) return
    const sy = Math.round(toScreenY(y)) + 0.5
    ctx.moveTo(0, sy)
    ctx.lineTo(width, sy)
  })
  _strokeCoordinateGridPath(ctx, 0.9, 'rgba(255, 255, 255, 0.24)', 1.6)

  ctx.beginPath()
  const yAxisX = toScreenX(0)
  const xAxisY = toScreenY(0)
  if (yAxisX >= 0 && yAxisX <= width) {
    const sx = Math.round(yAxisX) + 0.5
    ctx.moveTo(sx, 0)
    ctx.lineTo(sx, height)
  }
  if (xAxisY >= 0 && xAxisY <= height) {
    const sy = Math.round(xAxisY) + 0.5
    ctx.moveTo(0, sy)
    ctx.lineTo(width, sy)
  }
  _strokeCoordinateGridPath(ctx, 1.2, 'rgba(255, 255, 255, 0.42)', 2)

  ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'
  ctx.textBaseline = 'middle'
  const labelY = Math.min(height - 12, Math.max(12, xAxisY + 12))
  const preferredLabelX = Math.max(4, yAxisX + 6)

  ctx.textAlign = 'center'
  _forEachCoordinateGridLine(minX, maxX, majorStep, (x) => {
    const sx = toScreenX(x)
    if (sx < -20 || sx > width + 20) return
    _drawCoordinateGridLabel(ctx, _formatCoordinateGridNumber(x, majorStep), sx, labelY)
  })

  ctx.textAlign = 'left'
  _forEachCoordinateGridLine(minY, maxY, majorStep, (y) => {
    if (Math.abs(y) < axisEpsilon) return
    const sy = toScreenY(y)
    if (sy < -12 || sy > height + 12) return
    const text = _formatCoordinateGridNumber(-y, majorStep, 'i')
    const textWidth = ctx.measureText(text).width
    const labelX = clampNumber(preferredLabelX, 4, Math.max(4, width - textWidth - 5))
    _drawCoordinateGridLabel(ctx, text, labelX, sy)
  })

  ctx.restore()
}

function drawMainCoordinateGrid() {
  if (!fractal) return
  if (!coordinateGridEnabled) {
    _clearCoordinateGridCanvas(false)
    return
  }
  const overlayCanvas = _getCoordinateGridCanvas(false)
  const view = typeof _getMainOrbitRenderView === 'function' ? _getMainOrbitRenderView() : { center: fractal.center, zoom: fractal.zoom }
  _drawCoordinateGridForView(overlayCanvas, canvasElement, view.center, view.zoom)
}

function drawJuliaCoordinateGrid() {
  const renderer = juliaState?.renderer
  const ownerCanvas = renderer?.canvas || document.getElementById('julia-canvas')
  const overlayCanvas = _getCoordinateGridCanvas(true)
  if (!coordinateGridEnabled) {
    _clearCoordinateGridCanvas(true)
    return
  }
  if (!juliaState?.active || !renderer) {
    const size = _syncOverlayCanvasToDisplay(overlayCanvas, ownerCanvas)
    if (size) overlayCanvas.getContext('2d').clearRect(0, 0, size[0], size[1])
    return
  }
  _drawCoordinateGridForView(overlayCanvas, ownerCanvas, renderer.center, renderer.zoom)
}

function refreshCoordinateGrid() {
  drawMainCoordinateGrid()
  drawJuliaCoordinateGrid()
}

/**
 * フラクタルを再描画する
 * @async
 * @param {boolean} resetCaches - アルゴリズムのキャッシュを初期化するか
 * @param {number} cooldown - 再描画前に待つ任意のミリ秒
 * @param {{finalFrameOnly?: boolean, startedAt?: number, canvasInteractionAt?: number}} options - 完成画像だけの反映、計測、操作時の表示を指定する
 */
async function redraw(resetCaches, cooldown, options) {
  if (resetCaches) stopBuddhaForFractalRedraw()
  showZoomFactor()
  if (redrawTimeout) {
    clearTimeout(redrawTimeout)
    redrawTimeout = null
  }

  // Buddhabrot 実行中で reset を要求していない場合は、進行中の処理や表示を
  // 壊さないよう通常の再描画を行わない。resetCaches が true なら、先に停止と
  // 消去を済ませてから通常描画へ進める。
  if (buddhaActive && !resetCaches && !isBuddhabrotViewShownOnJulia()) {
    return
  }

  if (cooldown) {
    redrawTimeout = setTimeout(() => {
      fractal.render(resetCaches, options)
      redrawTimeout = null
      // Julia が有効なら待機後にそちらも再描画する
      if (juliaState.active) redrawJulia()
      if (detailEnabled) _renderDetailIndicator()
    }, cooldown)
  } else {
    // メイン描画と並行して Julia Buddhabrot を開始する。メイン描画の完了を待つと更新が遅れ、ドラッグ中は更新できなくなることもある。
    const juliaBuddhabrotVisible = isBuddhabrotViewShownOnJulia()
    if (juliaBuddhabrotVisible) redrawJulia()
    await fractal.render(resetCaches, options)
    // 通常の Julia は従来どおり再描画する。
    if (juliaState.active && !juliaBuddhabrotVisible) redrawJulia({ waitForRunningJob: options?.canvasInteractionAt != null })
    if (detailEnabled) _renderDetailIndicator()
  }
}

function showZoomFactor() {
  // 座標入力欄を現在値に更新する
  updateCoordinateInputs()
  refreshCoordinateGrid()
}

let juliaBuddhabrotSourceRedrawFrame = null

function scheduleJuliaBuddhabrotSourceRedraw() {
  // 移動の終了を待たず、同じフレームのイベントをまとめる。
  if (juliaBuddhabrotSourceRedrawFrame !== null) return
  juliaBuddhabrotSourceRedrawFrame = requestAnimationFrame(() => {
    juliaBuddhabrotSourceRedrawFrame = null
    if (!juliaState.active || !isBuddhabrotViewShownOnJulia()) return
    const c = getCurrentJuliaCFromMain()
    if (
      lastBuddhaRenderParams?.juliaComponents === c.components &&
      lastBuddhaRenderParams?.juliaRe === c.re && lastBuddhaRenderParams?.juliaIm === c.im &&
      lastBuddhaRenderParams?.maxIter === fractal.max_iter
    ) return
    // メインと Julia Buddhabrot は別々に描画し、メインの描画を続けながら最新の c に対応する Julia 画像に更新する。
    const rendering = startBuddhaRender({ preserveSourceRender: true })
    const generation = buddhaRenderRequestGeneration
    rendering.catch((error) => {
      if (generation === buddhaRenderRequestGeneration) buddhaRenderPending = false
      console.warn('Could not redraw Julia Buddhabrot after source navigation:', error)
    })
  })
}

/**
 * 現在の Mandelbrot 中心を c として Julia 集合を描画する。
 * 反復回数、スムーズ描画、パレット設定はメイン表示と同期する。
 */
function redrawJulia(options) {
  if (!juliaState.active || !juliaState.renderer) return
  updatePermalink()
  if (isBuddhabrotViewShownOnJulia()) {
    scheduleJuliaBuddhabrotSourceRedraw()
    return
  }
  if (isJuliaCanvasInteractionBlockedByBuddhabrot()) return
  const synced = syncJuliaRendererSettingsFromMain(options?.canvasInteractionAt != null)
  if (!synced) return
  const renderer = synced.renderer
  // ピクセルサイズは resizeToCanvasSize() 済みなので、オフスクリーンだけ確認する
  const jCanvas = document.getElementById('julia-canvas')
  if (jCanvas && jCanvas.width > 0 && jCanvas.height > 0) {
    if (
      !renderer.offscreens ||
      renderer.offscreens.length === 0 ||
      renderer.width !== jCanvas.width ||
      renderer.height !== jCanvas.height
    ) {
      renderer.resized()
    }
  }
  // 以前はメイン表示とズームを同期していたが、現在は Julia 側で独立管理する
  drawJuliaCoordinateGrid()
  renderer.render(options)
  if (detailEnabled) _renderDetailIndicator()
}

/**
 * 十進数文字列をズーム入力欄で使う指数表記へ整形する。
 */
function formatDecimalToScientific(decimalStr) {
  decimalStr = (decimalStr || '').trim()
  if (!decimalStr) return '0.0e0'
  let sign = ''
  if (decimalStr[0] === '-') {
    sign = '-'
    decimalStr = decimalStr.substring(1)
  }

  if (/^0+(?:\.0*)?$/.test(decimalStr)) return `${sign}0.0e0`

  let intPart = decimalStr
  let fracPart = ''
  const dotIndex = decimalStr.indexOf('.')
  if (dotIndex !== -1) {
    intPart = decimalStr.substring(0, dotIndex)
    fracPart = decimalStr.substring(dotIndex + 1)
  }

  intPart = intPart.replace(/^0+/, '')

  if (intPart.length > 0) {
    const all = intPart + fracPart
    const exp = intPart.length - 1
    const first = all[0] || '0'
    const second = all[1] || '0'
    return `${sign}${first}.${second}e${exp}`
  }

  const nz = fracPart.match(/[^0]/)
  if (!nz) return `${sign}0.0e0`
  const idx = nz.index
  const exp = -(idx + 1)
  const first = fracPart[idx] || '0'
  const second = fracPart[idx + 1] || '0'
  return `${sign}${first}.${second}e${exp}`
}

function formatZoomValueForInput(zoom) {
  const long = longScientific(zoom)
  if (long) return long
  const digits = Math.max(PRECISION_CONSTANTS.DECIMAL_STRING_PRECISION, Math.ceil(zoomOutBits(zoom) * Math.LOG10E * Math.LN2) + 2)
  return formatDecimalToScientific(fxpToDecimalString(zoom, digits))
}

/**
 * 現在のフラクタル状態を座標入力欄へ反映する
 */
function updateCoordinateInputs() {
  // ズーム量に応じて必要な桁数を決める
  const zoomExp = decimalExponent(fractal.zoom)

  // 整形済みの zoom 表記を使う
  const zoomFormatted = formatZoomValueForInput(fractal.zoom)

  // zoom の指数と現在の精度から、入力欄へ表示する桁数を決める。
  // 極端なズームでは内部の fractal.precision を優先しつつ、変換が重くなりすぎない
  // よう上限を設ける。これで深いズーム時の微小な座標差も入力欄に見える。
  const precisionCap = MAX_COORDINATE_DIGITS
  // 中心座標入力欄に何桁の小数を表示するか決める。
  const precision = Math.max(15, Math.min(fractal.precision, zoomExp + 10, precisionCap))

  // FxP を高精度の十進文字列へ変換する
  const x = fxpToDecimalString(fractal.center[0], precision)
  const y = fxpToDecimalString(fractal.center[1], precision)

  // スクリーン Y 軸（下方向が正）と数学の虚数軸（上方向が正）は逆向きのため、
  // UI 表示では符号を反転して「画面上 = 正の虚数」になるよう変換する。
  const displayY = negateDecimalString(y)

  // 現在値で入力欄を更新する
  document.getElementById('coordX').value = x
  document.getElementById('coordY').value = displayY
  document.getElementById('coordZoom').value = zoomFormatted
  for (const input of [DOM.coords.x, DOM.coords.y, DOM.coords.zoom]) clearLimitError(input)
  updateAnimationReturnButton()
  updateMiniCopyPrediction()
}

/**
 * 十進数文字列の符号を反転して返す。
 * 例: '-1.23' → '1.23' / '0.5' → '-0.5' / '0' → '0'
 * スクリーン Y 軸（下が正）と数学的虚数軸（上が正）の変換に使用する。
 */
function negateDecimalString(s) {
  s = s.trim()
  if (!s || s === '0') return '0'
  return s.startsWith('-') ? s.slice(1) : `-${s}`
}

let lastX = canvasElement.width / 2
let lastY = canvasElement.height / 2
let dragStart = null
let juliaDragStart = null
let juliaLastTouchDistance = null
let juliaLastTouchCenter = null
let gpuInteractiveRedrawTimer = null
let gpuInteractiveFinalizeTimer = null
let gpuInteractiveRedrawPending = false
let gpuInteractiveNeedsFinalRedraw = false
let gpuInteractiveRequestedAt
let lastGpuInteractiveRedrawAt = 0
let pendingInteractivePanDx = 0
let pendingInteractivePanDy = 0
let pendingInteractivePinchView = null
let pendingInteractiveTransformScale = 1
let pendingInteractiveTransformTx = 0
let pendingInteractiveTransformTy = 0
let orbitDrawEnabled = false // 軌道表示が有効か
let orbitMode = 'lines+dots' // 'lines+dots' | 'lines' | 'dots'
let orbitGradientEnabled = false
let coordinateGridEnabled = false
// 軌道の固定表示。キャンバスをクリックすると、その点に軌道を固定する。
// 固定中は {clientX, clientY}、未固定なら null。
let pinnedOrbit = null
let juliaPinnedOrbit = null
let mainOrbitHoverActive = false
let juliaOrbitHoverActive = false
// Julia Buddhabrot 中にも最後のホバー位置へ軌道を重ねられるようにする。
// この座標は表示専用で、パン・ズームなどの操作には使わない。
let juliaLastOrbitClientX = null
let juliaLastOrbitClientY = null
let orbitTouchTapCandidate = false
let orbitTouchStart = null
let juliaOrbitTouchTapCandidate = false
let suppressOrbitClickUntil = 0
let suppressJuliaOrbitClickUntil = 0
// ドラッグ検出用。mousedown→mousemove のドラッグが起きたら true にし、
// ドラッグ直後の click で固定の切り替えが起きないようにする。
let _orbitPinDragged = false
let _juliaPinDragged = false
const TOUCH_CLICK_SUPPRESS_MS = 700
const GPU_INTERACTIVE_REDRAW_INTERVAL_MS = 50
// 重い描画は完了まで待ち、途中で取り消し続けて画面が更新されなくなるのを防ぐ。これより長い描画は最新の表示を優先する。
const GPU_INTERACTIVE_STALL_LIMIT_MS = 300
const GPU_WHEEL_FINAL_REDRAW_DELAY_MS = 80
const BUDDHA_REDRAW_DELAY_MS = 150
// let dragged = false

function isMainRenderGpuPath() {
  return !!fractal?._willUseGpuForCurrentRender?.()
}

function shouldRedrawMainGpuDuringInteraction() {
  return !fractal?._canUseOrbitPeriodGpu()
}

function usesReducedGpuPreview(renderer) {
  return renderer?.fractalType === 'mandelbrot' && (fullResUsesPhysicalPixels() || isFullscreenActive())
}

function getMainGpuRenderScreenForState(renderer) {
  const screens = renderer?.offscreens || []
  const finalScreen = screens[screens.length - 1]
  if (!renderer?.currentInteractionGpuRedraw || !usesReducedGpuPreview(renderer)) {
    return finalScreen
  }

  const targetScale = Math.max(2, getWindowDevicePixelRatio())
  let selected = finalScreen
  let selectedScore = Number.POSITIVE_INFINITY
  for (const screen of screens) {
    if (!screen || screen.scale <= 1) continue
    const score = Math.abs(screen.scale - targetScale)
    if (score < selectedScore || (score === selectedScore && screen.scale < selected.scale)) {
      selected = screen
      selectedScore = score
    }
  }
  return selected || finalScreen
}

function cancelActiveMainRender() {
  try {
    fractal.progress.supersedeCanvasStatus()
    const hadActiveJob = !!fractal.jobToken
    fractal._revokeJobToken?.()
    if (Array.isArray(fractal.taskqueue)) fractal.taskqueue.length = 0
    if (fractal.mandelbrotGpu) fractal.mandelbrotGpu.newTask = null
    if (fractal.mandelbrotCustomGpu) fractal.mandelbrotCustomGpu.newTask = null
    if (fractal.orbitTrapGpu) fractal.orbitTrapGpu.newTask = null
    if (hadActiveJob) fractal.progress?.finish?.({ showRenderTime: false })
  } catch (e) {
    console.warn('Error canceling active fractal render:', e?.message ? e.message : e)
  }
}

function cancelActiveJuliaRender() {
  try {
    const renderer = juliaState?.renderer
    if (!renderer) return
    const hadActiveJob = !!renderer.jobToken
    renderer._revokeJobToken?.()
    if (Array.isArray(renderer.taskqueue)) renderer.taskqueue.length = 0
    if (renderer.juliaGpu) renderer.juliaGpu.newTask = null
    if (renderer.orbitTrapGpu) renderer.orbitTrapGpu.newTask = null
    if (hadActiveJob) renderer.progress?.finish?.({ showRenderTime: false })
  } catch (e) {
    console.warn('Error canceling active Julia render:', e?.message ? e.message : e)
  }
}

function stopRenderingForJuliaToggleDuringBuddhabrot() {
  const shouldClearBuddhabrot = hasVisibleOrRunningBuddhabrot()
  const hadBuddhabrotWork = buddhaRenderPending || shouldClearBuddhabrot
  if (!hadBuddhabrotWork) return false

  // startBuddhaRender() が runner 生成前の await 中でも、続きで描画を始めないようにする。
  buddhaRenderRequestGeneration++
  buddhaRenderPending = false

  cancelActiveMainRender()
  cancelActiveJuliaRender()

  if (shouldClearBuddhabrot) {
    stopAndClearBuddha(false, { preserveCanvas: true })
  } else {
    finishBuddhabrotProgress(BuddhabrotState.targetKind, { showRenderTime: false })
    hideInactiveBuddhabrotProgress(BuddhabrotState.targetKind)
    selectNormalBuddhabrotSource({ keepPreviousImage: true })
  }

  return true
}

const scaleFactor = 1.03 // ズームを滑らかに保ちつつ 1 スクロールあたり約 3% にする
const SCROLL_ZOOM_SENSITIVITY = 1.2 // 2 本指スクロールとマウスホイールの共通感度
const TRACKPAD_PINCH_ZOOM_SENSITIVITY = 12 // 大きくすると同じピンチ量で拡大・縮小が速くなる

function zoomWithClicks(clicks, cooldown, options = {}) {
  zoomWithFactor(scaleFactor ** clicks, cooldown, options)
}

function getWheelZoomDelta(evt) {
  let delta = 0
  if (typeof evt.deltaY === 'number' && evt.deltaY !== 0) {
    let pixelDelta = evt.deltaY
    if (evt.deltaMode === 1) pixelDelta *= 16
    else if (evt.deltaMode === 2) pixelDelta *= window.innerHeight || 800
    delta = -pixelDelta / 40
  } else {
    delta = evt.wheelDelta ? evt.wheelDelta / 40 : evt.detail ? -evt.detail : 0
  }
  // Chrome などではトラックパッドのピンチが ctrlKey 付きの wheel イベントとして届く。
  const sensitivity = evt.type === 'wheel' && evt.ctrlKey
    ? TRACKPAD_PINCH_ZOOM_SENSITIVITY
    : SCROLL_ZOOM_SENSITIVITY
  return (INVERT_SCROLL ? delta : -delta) * sensitivity
}

function hasPendingInteractivePan() {
  return pendingInteractivePanDx !== 0 || pendingInteractivePanDy !== 0
}

function hasPendingInteractiveTransform() {
  return (
    pendingInteractiveTransformScale !== 1 || pendingInteractiveTransformTx !== 0 || pendingInteractiveTransformTy !== 0
  )
}

function accumulateInteractivePan(dx, dy) {
  pendingInteractivePanDx += dx
  pendingInteractivePanDy += dy
}

function trackPendingInteractivePanTransform(dx, dy) {
  pendingInteractiveTransformTx += dx
  pendingInteractiveTransformTy += dy
}

function trackPendingInteractiveScaleTransform(factor, x, y) {
  pendingInteractiveTransformTx = factor * pendingInteractiveTransformTx + (1 - factor) * x
  pendingInteractiveTransformTy = factor * pendingInteractiveTransformTy + (1 - factor) * y
  pendingInteractiveTransformScale *= factor
}

function resetPendingInteractiveTransform() {
  pendingInteractiveTransformScale = 1
  pendingInteractiveTransformTx = 0
  pendingInteractiveTransformTy = 0
}

function shouldUseClampedGpuPreview() {
  // 操作中にも GPU で再描画する場合は、次のフレームが届くまで露出領域を端色で埋める。
  return isMainRenderGpuPath() && shouldRedrawMainGpuDuringInteraction()
}

function copyCanvasToTempCanvas(sourceCanvas = canvasElement) {
  if (tempCanvas.width !== sourceCanvas.width) tempCanvas.width = sourceCanvas.width
  if (tempCanvas.height !== sourceCanvas.height) tempCanvas.height = sourceCanvas.height
  const tempCtx = tempCanvas.getContext('2d')
  tempCtx.setTransform(1, 0, 0, 1, 0, 0)
  tempCtx.clearRect(0, 0, tempCanvas.width, tempCanvas.height)
  tempCtx.drawImage(sourceCanvas, 0, 0)
}

function drawClampedCanvasTransform(scale, tx, ty, sourceCanvas = tempCanvas, destinationCanvas = canvasElement,
  { keepPreviousFrame = false } = {}) {
  const width = destinationCanvas.width
  const height = destinationCanvas.height
  const ctx = destinationCanvas.getContext('2d')
  const clamp = (value, min, max) => Math.max(min, Math.min(max, value))
  const transformedRight = tx + scale * width
  const transformedBottom = ty + scale * height
  const xBands = [
    [0, clamp(tx, 0, width), 0, 1],
    [clamp(tx, 0, width), clamp(transformedRight, 0, width), null, null],
    [clamp(transformedRight, 0, width), width, width - 1, 1],
  ]
  const yBands = [
    [0, clamp(ty, 0, height), 0, 1],
    [clamp(ty, 0, height), clamp(transformedBottom, 0, height), null, null],
    [clamp(transformedBottom, 0, height), height, height - 1, 1],
  ]

  ctx.save()
  ctx.setTransform(1, 0, 0, 1, 0, 0)
  // Juliaでは小数座標の境界に透過隙間を作らないよう、直前の表示を下地に残す。
  if (!keepPreviousFrame) ctx.clearRect(0, 0, width, height)
  ctx.setTransform(scale, 0, 0, scale, tx, ty)
  ctx.drawImage(sourceCanvas, 0, 0)
  ctx.restore()

  // 変形後の画像の外側だけを、直前フレームの対応する端色で引き延ばす。
  // Juliaの露出帯もメインの最近傍方式と同じ端画素を使い、内部の滑らかな補間は維持する。
  if (keepPreviousFrame) {
    ctx.save()
    ctx.imageSmoothingEnabled = false
  }
  for (let row = 0; row < yBands.length; row++) {
    for (let column = 0; column < xBands.length; column++) {
      if (row === 1 && column === 1) continue
      const [top, bottom, sourceY, sourceHeight] = yBands[row]
      const [left, right, sourceX, sourceWidth] = xBands[column]
      const destinationWidth = right - left
      const destinationHeight = bottom - top
      if (destinationWidth <= 0 || destinationHeight <= 0) continue

      const sx = sourceX == null ? (left - tx) / scale : sourceX
      const sy = sourceY == null ? (top - ty) / scale : sourceY
      const sw = sourceWidth == null ? destinationWidth / scale : sourceWidth
      const sh = sourceHeight == null ? destinationHeight / scale : sourceHeight
      ctx.drawImage(sourceCanvas, sx, sy, sw, sh, left, top, destinationWidth, destinationHeight)
    }
  }
  if (keepPreviousFrame) ctx.restore()
}

function drawCanvasTransformKeepingPreviousFrame(
  scale,
  tx,
  ty,
  sourceCanvas = tempCanvas,
  destinationCanvas = canvasElement,
) {
  const ctx = destinationCanvas.getContext('2d')
  ctx.save()
  ctx.setTransform(scale, 0, 0, scale, tx, ty)
  ctx.drawImage(sourceCanvas, 0, 0)
  ctx.restore()
}

function clearPendingInteractiveRedrawState() {
  if (gpuInteractiveRedrawTimer != null) {
    clearTimeout(gpuInteractiveRedrawTimer)
    gpuInteractiveRedrawTimer = null
  }
  if (gpuInteractiveFinalizeTimer != null) {
    clearTimeout(gpuInteractiveFinalizeTimer)
    gpuInteractiveFinalizeTimer = null
  }
  gpuInteractiveRedrawPending = false
  gpuInteractiveNeedsFinalRedraw = false
  gpuInteractiveRequestedAt = undefined
  pendingInteractivePinchView = null
  pendingInteractivePanDx = 0
  pendingInteractivePanDy = 0
  resetPendingInteractiveTransform()
}

function reapplyPendingInteractiveTransform() {
  if (!hasPendingInteractiveTransform()) return
  if (pendingInteractivePinchView != null) {
    copyCanvasToTempCanvas()
    drawCanvasTransformKeepingPreviousFrame(
      pendingInteractiveTransformScale,
      pendingInteractiveTransformTx,
      pendingInteractiveTransformTy,
    )
    return
  }
  if (shouldUseClampedGpuPreview()) {
    copyCanvasToTempCanvas()
    drawClampedCanvasTransform(
      pendingInteractiveTransformScale,
      pendingInteractiveTransformTx,
      pendingInteractiveTransformTy,
    )
    return
  }
  if (tempCanvas.width !== canvasElement.width) tempCanvas.width = canvasElement.width
  if (tempCanvas.height !== canvasElement.height) tempCanvas.height = canvasElement.height

  const tempCtx = tempCanvas.getContext('2d')
  tempCtx.setTransform(1, 0, 0, 1, 0, 0)
  tempCtx.clearRect(0, 0, tempCanvas.width, tempCanvas.height)
  tempCtx.drawImage(canvasElement, 0, 0)

  const ctx = canvasElement.getContext('2d')
  ctx.save()
  ctx.setTransform(1, 0, 0, 1, 0, 0)
  ctx.clearRect(0, 0, canvasElement.width, canvasElement.height)
  ctx.setTransform(
    pendingInteractiveTransformScale,
    0,
    0,
    pendingInteractiveTransformScale,
    pendingInteractiveTransformTx,
    pendingInteractiveTransformTy,
  )
  ctx.drawImage(tempCanvas, 0, 0)
  ctx.restore()
}

function hasPendingInteractiveView() {
  return pendingInteractivePinchView != null || hasPendingInteractivePan()
}

function ensurePendingInteractivePinchView() {
  if (!pendingInteractivePinchView) {
    const p = fractal.precision
    let center = [fractal.center[0].withScale(p), fractal.center[1].withScale(p)]
    const zoom = fractal.zoom.withScale(p)
    if (hasPendingInteractivePan()) {
      center = _centerAfterPixelDelta(center, zoom, pendingInteractivePanDx, pendingInteractivePanDy, p)
      pendingInteractivePanDx = 0
      pendingInteractivePanDy = 0
    }
    pendingInteractivePinchView = {
      center,
      zoom,
    }
  }
  return pendingInteractivePinchView
}

function commitPendingInteractivePan() {
  if (!hasPendingInteractivePan()) return false
  const dx = pendingInteractivePanDx
  const dy = pendingInteractivePanDy
  pendingInteractivePanDx = 0
  pendingInteractivePanDy = 0
  applyPixelDeltaToCenter(dx, dy)
  return true
}

function startGpuInteractiveRedrawNow(options = {}) {
  if (!isMainRenderGpuPath()) {
    clearPendingInteractiveRedrawState()
    return
  }
  // 解像度を下げる場合を除き、操作中も最終描画と同じ条件で計算する。入力が増えない限り、
  // ホイール停止時に実行中の計算を中断して同じ画像を作り直す必要はない。
  const finalRedraw = options.final === true || !usesReducedGpuPreview(fractal)
  if (pendingInteractivePinchView) {
    fractal.setZoom(pendingInteractivePinchView.zoom)
    fractal.setCenter(pendingInteractivePinchView.center)
    pendingInteractivePinchView = null
    pendingInteractivePanDx = 0
    pendingInteractivePanDy = 0
  } else {
    commitPendingInteractivePan()
  }
  resetPendingInteractiveTransform()
  lastGpuInteractiveRedrawAt = Date.now()
  fractal.interactiveGpuRedraw = !finalRedraw
  gpuInteractiveNeedsFinalRedraw = !finalRedraw
  cancelActiveMainRender()
  // Mandelbrot の最終描画は render 開始時から計測し、操作時刻は表示の制御に使う。
  const startedAt = finalRedraw && fractal.fractalType === 'mandelbrot' ? undefined : gpuInteractiveRequestedAt
  redraw(false, 0, { startedAt, canvasInteractionAt: gpuInteractiveRequestedAt })
}

function scheduleGpuInteractiveRedraw() {
  // 最後に要求された画面の待ち時間を、先行ジョブやタイマーによる待機も含めて測る。
  gpuInteractiveRequestedAt = Date.now()
  fractal.progress.supersedeCanvasStatus()
  // 新しい操作で、ホイール停止時の完了処理を取り消す。ホイール入力の場合はこの関数から戻った直後に改めて予約する。
  if (gpuInteractiveFinalizeTimer != null) {
    clearTimeout(gpuInteractiveFinalizeTimer)
    gpuInteractiveFinalizeTimer = null
  }
  gpuInteractiveRedrawPending = true
  // 周期パレットでは操作中に直前の画像を変形し、GPU 再計算は操作終了時まで遅らせる。
  if (!shouldRedrawMainGpuDuringInteraction()) return
  armGpuInteractiveRedraw()
}

function armGpuInteractiveRedraw() {
  if (!gpuInteractiveRedrawPending || !shouldRedrawMainGpuDuringInteraction()) return
  if (gpuInteractiveRedrawTimer != null) clearTimeout(gpuInteractiveRedrawTimer)
  // 前の描画が 50 ms を超えたときは、その完了を待って次を始める。
  const interval = fractal.progress.completed ? GPU_INTERACTIVE_REDRAW_INTERVAL_MS : GPU_INTERACTIVE_STALL_LIMIT_MS
  gpuInteractiveRedrawTimer = setTimeout(() => {
    gpuInteractiveRedrawTimer = null
    if (!gpuInteractiveRedrawPending) return
    gpuInteractiveRedrawPending = false
    startGpuInteractiveRedrawNow()
  }, Math.max(0, interval - (Date.now() - lastGpuInteractiveRedrawAt)))
}

// CPU へ切り替わる前に保留中の移動を確定し、最新の表示で描き直す。
function restartPendingGpuInteractiveRedraw() {
  if (!gpuInteractiveRedrawPending || !shouldRedrawMainGpuDuringInteraction()) return false
  if (gpuInteractiveRedrawTimer != null) clearTimeout(gpuInteractiveRedrawTimer)
  gpuInteractiveRedrawTimer = null
  gpuInteractiveRedrawPending = false
  startGpuInteractiveRedrawNow()
  return true
}

function scheduleGpuInteractiveFinalRedraw() {
  if (gpuInteractiveFinalizeTimer != null) clearTimeout(gpuInteractiveFinalizeTimer)
  gpuInteractiveFinalizeTimer = setTimeout(() => {
    gpuInteractiveFinalizeTimer = null
    flushGpuInteractiveRedraw()
  }, GPU_WHEEL_FINAL_REDRAW_DELAY_MS)
}

function flushGpuInteractiveRedraw() {
  if (!isMainRenderGpuPath()) {
    clearPendingInteractiveRedrawState()
    return
  }
  if (gpuInteractiveRedrawTimer != null) {
    clearTimeout(gpuInteractiveRedrawTimer)
    gpuInteractiveRedrawTimer = null
  }
  if (gpuInteractiveFinalizeTimer != null) {
    clearTimeout(gpuInteractiveFinalizeTimer)
    gpuInteractiveFinalizeTimer = null
  }
  if (
    !gpuInteractiveRedrawPending &&
    !gpuInteractiveNeedsFinalRedraw &&
    !hasPendingInteractiveView() &&
    !hasPendingInteractiveTransform()
  ) {
    return
  }
  gpuInteractiveRedrawPending = false
  startGpuInteractiveRedrawNow({ final: true })
}

function zoomWithFactor(factor, cooldown, options = {}) {
  const buddhaOnJuliaView = isBuddhabrotViewShownOnJulia()
  if (!(factor > 0 && Number.isFinite(factor)) || isMainCanvasInteractionBlockedByBuddhabrot()) return
  // 表示中の Julia Buddhabrot は保持し、redrawJulia() で新しい c を反映する。
  if (!buddhaOnJuliaView) invalidateJuliaBuddhabrotView({ clearVisible: true })
  // stopBuddhaPreserveDisplay は runner が実行中のときだけ呼ぶ。
  // 停止済みで呼ぶと density バッファが同期描画され、ズームのたびに
  // Buddhabrot が一瞬フラクタルの上へ重なって見えてしまう。
  try {
    if (!buddhaOnJuliaView && buddhaRunner?.running) {
      stopBuddhaPreserveDisplay()
    }
  } catch (e) {
    console.warn('Error stopping buddha preserve display in zoomWithFactor():', e?.message ? e.message : e)
  }
  // ユーザーが明示的にズームしたら、Buddha トグルをロックして無効化する
  try {
    if (!buddhaOnJuliaView) {
      buddhaLockedByFractalChange = true
      buddhaPreservedDisplay = false
      selectNormalBuddhabrotSource({ keepPreviousImage: true })
    }
    // main 側を動かすと、元の Julia スナップショットは古くなる。
    savedFractalImageData = null
  } catch (e) {
    console.warn('Error disabling buddha toggle on zoom:', e?.message ? e.message : e)
  }
  const deferGestureRedraw = options.gesture && isMainRenderGpuPath()
  if (deferGestureRedraw) {
    if (detailEnabled) _renderDetailIndicator()
    const pendingView = ensurePendingInteractivePinchView()
    const zoomedPendingView = _zoomViewAroundCanvasPoint(
      pendingView.center,
      pendingView.zoom,
      factor,
      lastX,
      lastY,
      fractal.precision,
    )
    if (!zoomedPendingView.zoomChanged) return
    pendingInteractivePinchView = {
      center: zoomedPendingView.center,
      zoom: zoomedPendingView.zoom,
    }
    trackPendingInteractiveScaleTransform(zoomedPendingView.appliedFactor, lastX, lastY)
    scaleCanvas(zoomedPendingView.appliedFactor, lastX, lastY)
    scheduleGpuInteractiveRedraw()
  } else {
    const zoomedView = _zoomViewAroundCanvasPoint(fractal.center, fractal.zoom, factor, lastX, lastY, fractal.precision)
    if (!zoomedView.zoomChanged) return

    // 新しい中心座標とズームを反映する
    fractal.setZoom(zoomedView.zoom)
    fractal.setCenter(zoomedView.center)
    if (detailEnabled) _renderDetailIndicator()
    scaleCanvas(zoomedView.appliedFactor, lastX, lastY)
    redraw(false, cooldown, { canvasInteractionAt: options.gesture ? Date.now() : undefined })
  }
  refreshCoordinateGrid()
  _refreshActiveOrbitOverlays()
}

function handleScroll(evt) {
  // Buddhabrot 表示中、またはトグルがオンならホイールズームを無効化する
  if (isMainCanvasInteractionBlockedByBuddhabrot()) {
    // ページ全体のズームやスクロールを防ぐ
    if (evt && typeof evt.preventDefault === 'function') evt.preventDefault()
    return
  }

  updateMousePos(evt)
  const delta = getWheelZoomDelta(evt)
  if (delta) {
    zoomWithClicks(-delta, 0, { gesture: evt.type === 'wheel' })
    if (evt.type === 'wheel' && isMainRenderGpuPath()) scheduleGpuInteractiveFinalRedraw()
  }
  evt.preventDefault()
}

/** Julia キャンバス用のマウスホイールズーム処理。 */
function handleJuliaScroll(evt) {
  if (!juliaState.active || !juliaState.renderer) {
    evt.preventDefault()
    return
  }
  if (isJuliaCanvasInteractionBlockedByBuddhabrot()) {
    evt.preventDefault()
    return
  }
  const delta = getWheelZoomDelta(evt)
  if (!delta) {
    evt.preventDefault()
    return
  }

  const factor = scaleFactor ** -delta
  const renderer = juliaState.renderer
  const rect = renderer.canvas.getBoundingClientRect()
  const mouseX = (evt.clientX - rect.left) * (renderer.canvas.width / rect.width)
  const mouseY = (evt.clientY - rect.top) * (renderer.canvas.height / rect.height)
  const view = _zoomViewAroundCanvasPoint(renderer.center, renderer.zoom, factor, mouseX, mouseY, renderer.precision, renderer)
  if (!view.zoomChanged) {
    evt.preventDefault()
    return
  }
  invalidateJuliaBuddhabrotView()
  renderer.setZoom(view.zoom)
  renderer.center = view.center.map(value => value.withScale(renderer.precision))
  if (detailEnabled) _renderDetailIndicator()

  renderer.previewTransform(view.appliedFactor, (1 - view.appliedFactor) * mouseX,
    (1 - view.appliedFactor) * mouseY)
  redrawJulia({ canvasInteractionAt: Date.now() })
  _refreshPinnedOrbits()
  // Julia キャンバスで軌道表示が有効かつ未固定なら、現在のマウス位置で描き直す
  if (orbitDrawEnabled && !juliaPinnedOrbit && juliaState.active && juliaState.renderer) {
    try {
      drawOrbitOnJuliaCanvas(evt.clientX, evt.clientY)
    } catch (_e) {}
  }
  evt.preventDefault()
}

function _juliaCanvasCoords(evt) {
  const renderer = juliaState.renderer
  const rect = renderer.canvas.getBoundingClientRect()
  return [
    (evt.clientX - rect.left) * (renderer.canvas.width / rect.width),
    (evt.clientY - rect.top) * (renderer.canvas.height / rect.height),
  ]
}

function _juliaCanvasCoordsFromClient(clientX, clientY) {
  const renderer = juliaState.renderer
  const rect = renderer.canvas.getBoundingClientRect()
  return [
    (clientX - rect.left) * (renderer.canvas.width / rect.width),
    (clientY - rect.top) * (renderer.canvas.height / rect.height),
  ]
}

function _juliaDocMouseMove(evt) {
  if (!juliaState.active || !juliaState.renderer || !juliaDragStart) return
  if (isJuliaCanvasInteractionBlockedByBuddhabrot()) {
    _endJuliaDrag()
    if (evt?.cancelable) evt.preventDefault()
    return
  }
  if ((evt.buttons & 1) === 0) {
    _endJuliaDrag()
    return
  }

  const renderer = juliaState.renderer
  const [x, y] = _juliaCanvasCoords(evt)

  const dx = x - juliaDragStart[0]
  const dy = y - juliaDragStart[1]
  if (dx !== 0 || dy !== 0) invalidateJuliaBuddhabrotView()
  if (detailEnabled) _renderDetailIndicator()

  const p = renderer.precision
  const w_fx = fxp.fromNumber(renderer.width, p)
  const scale_fx = renderer.zoom.withScale(p).multiply(w_fx).divide(fxp.fromNumber(4, p))
  const dxFx = fxp.fromNumber(-dx, p).divide(scale_fx)
  const dyFx = fxp.fromNumber(-dy, p).divide(scale_fx)

  renderer.center = [renderer.center[0].withScale(p).add(dxFx), renderer.center[1].withScale(p).add(dyFx)]

  // ホイールやピンチと同じ基準画像にパン変形も合成する。
  renderer.previewTransform(1, dx, dy, { drag: true })

  juliaDragStart = [x, y]
  _juliaPinDragged = true
  redrawJulia({ canvasInteractionAt: Date.now() })
  _refreshPinnedOrbits()
}

function _endJuliaDrag() {
  juliaDragStart = null
  juliaCanvasElement?.classList.remove('canvas-dragging')
  document.removeEventListener('mousemove', _juliaDocMouseMove)
  document.removeEventListener('mouseup', _endJuliaDrag)
}

function onJuliaMouseDown(evt) {
  if (evt.button !== 0 || isCanvasContextClick(evt)) return
  if (!juliaState.active || !juliaState.renderer) return
  if (isJuliaCanvasInteractionBlockedByBuddhabrot()) {
    if (evt?.cancelable) evt.preventDefault()
    return
  }
  _juliaPinDragged = false
  juliaDragStart = _juliaCanvasCoords(evt)
  juliaCanvasElement?.classList.add('canvas-dragging')
  // ポインターが他要素へ乗ってもドラッグを続けられるよう、
  // document レベルで監視する。
  document.addEventListener('mousemove', _juliaDocMouseMove)
  document.addEventListener('mouseup', _endJuliaDrag)
}

function onJuliaMouseMove(evt) {
  if (evt.type === 'mousemove') {
    juliaOrbitHoverActive = true
    juliaLastOrbitClientX = evt.clientX
    juliaLastOrbitClientY = evt.clientY
  }
  if (isJuliaCanvasInteractionBlockedByBuddhabrot()) {
    if (juliaCanvasElement) juliaCanvasElement.style.cursor = ''
    // Buddhabrot は Julia の操作を禁止するが、Orbit は独立した表示用
    // オーバーレイなので、表示中の画像を変えずに重ねられる。
    if (orbitDrawEnabled && isBuddhabrotViewShownOnJulia() && !juliaPinnedOrbit) {
      try {
        drawOrbitOnJuliaCanvas(evt.clientX, evt.clientY)
      } catch (_) {}
    }
    return
  }
  // 固定した Julia 軌道のマーカー付近では、解除できることが分かるようポインター表示にする
  if (orbitDrawEnabled && juliaPinnedOrbit && juliaState.active && juliaState.renderer) {
    const renderer = juliaState.renderer
    const rect = renderer.canvas.getBoundingClientRect()
    const px_c = (evt.clientX - rect.left) * (renderer.canvas.width / rect.width)
    const py_c = (evt.clientY - rect.top) * (renderer.canvas.height / rect.height)
    const jZoom = renderer.zoom.toNumber ? renderer.zoom.toNumber() : 1
    const jW = renderer.canvas.width,
      jH = renderer.canvas.height
    const scale = (jZoom * jW) / 4
    const jCenterX = renderer.center[0].toNumber ? renderer.center[0].toNumber() : 0
    const jCenterY = renderer.center[1].toNumber ? renderer.center[1].toNumber() : 0
    const jOrbitCanvas = document.getElementById('julia-orbit-canvas')
    const ow = jOrbitCanvas ? jOrbitCanvas.offsetWidth : jW
    const oh = jOrbitCanvas ? jOrbitCanvas.offsetHeight : jH
    const ax = (px_c / jW) * ow
    const ay = (py_c / jH) * oh
    const [bx, by] = renderer.requiredPrecision > 54
      ? orbitProjection(renderer, renderer.canvas, ow, oh).marker(juliaPinnedOrbit.point)
      : [(((juliaPinnedOrbit.re - jCenterX) * scale + jW / 2) / jW) * ow,
         (((juliaPinnedOrbit.im - jCenterY) * scale + jH / 2) / jH) * oh]
    if (juliaCanvasElement)
      juliaCanvasElement.style.cursor = Math.sqrt((ax - bx) ** 2 + (ay - by) ** 2) < 8 ? 'pointer' : ''
  } else {
    if (juliaCanvasElement) juliaCanvasElement.style.cursor = ''
  }
  // 軌道表示が有効なら Julia キャンバスへ描く。
  // 固定済みのときはホバーによる再描画を行わない。
  if (orbitDrawEnabled && juliaState.active && !juliaPinnedOrbit) {
    try {
      drawOrbitOnJuliaCanvas(evt.clientX, evt.clientY)
    } catch (_e) {}
  }
  // ドラッグ中の本処理は document 側の _juliaDocMouseMove が担当する。
  // ここでは非ドラッグ時のカーソル表示だけを素早く保つ。
}

function onJuliaMouseUp() {
  _endJuliaDrag()
}

function _updateIterations(delta) {
  setIterations(fractal.max_iter + delta)
}

/** 最大反復回数を入力欄へ表示する。指数はズーム欄と同じく「+」を付けない（1e100）。 */
function showIterations() {
  DOM.iterations.value = String(fractal.max_iter).replace('e+', 'e')
}

/**
 * 最大反復回数を設定する
 * @param {number} value - 反復回数
 * @returns {boolean} 値が変わったとき true
 */
function setIterations(value) {
  // 空の入力（0 になる）や有限でない値を防ぐ。
  if (!Number.isFinite(value) || value < 1) {
    // 表示は現在の有効な値へ戻す
    showIterations()
    return false
  }
  const newIter = Math.max(1, Math.floor(value))
  const changed = newIter !== fractal.max_iter
  fractal.max_iter = newIter
  // 値が同じでも、端数や「1e+100」のような入力を表示用の表記へそろえる。
  showIterations()
  if (changed) {
    _clearPinnedOrbits()
    fractal.initPallete()
    // Buddhabrot は次の描画要求時に最新値を読む。実行中の runner は変更せず、
    // 異なる反復上限のサンプルが同じ density に混ざることを防ぐ。
    // 反復回数の変更をパーマリンクへすぐ反映する
    updatePermalink()

    return true
  }
  return false
}

/**
 * 指定した中心と拡大率へ移動し、通常のフラクタルを描画する
 */
function moveMainView(center, zoom) {
  stopBuddhaForFractalRedraw()
  // 明示的に表示を変えたので、Buddha トグルをロックして無効化する
  buddhaLockedByFractalChange = true
  selectNormalBuddhabrotSource({ keepPreviousImage: true })
  _clearPinnedOrbits()
  fractal.setZoom(zoom)
  fractal.setCenter(center)
  // 表示が変わるので保存済み画像を無効化する
  savedFractalImageData = null
  redraw()
  _refreshActiveOrbitOverlays()
  updatePermalink()
}

// これより長い座標は、変換の間に画面が止まる。
const LONG_COORDINATE_TEXT = 2 ** 17
let coordinateRequest = 0

/**
 * 入力欄の座標をフラクタル表示へ適用する
 */
async function applyCoordinates() {
  try {
    const xStr = document.getElementById('coordX').value.trim()
    const yStr = document.getElementById('coordY').value.trim()
    const zoomStr = document.getElementById('coordZoom').value.trim()

    if (!xStr || !yStr || !zoomStr) {
      alert(t('Please fill in all coordinate fields (Real, Imaginary, and Zoom)'))
      return
    }

    const outside = [DOM.coords.x, DOM.coords.y, DOM.coords.zoom].filter((input) => !checkInputLimit(input))
    if (outside.length) {
      outside[0].focus()
      return
    }

    // 高精度文字列パーサーで解釈し、現在の座標系スケールで検証する
    const approximate = Number(zoomStr)
    if (approximate === 0) {
      // 非ゼロの仮数が Number で0になった場合は、正でも画角が表現できない。
      const nonzero = /[1-9]/.test(zoomStr.split(/[eE]/, 1)[0])
      alert(t(nonzero ? 'Invalid coordinate values. Please enter valid numbers.' : 'Zoom must be greater than 0'))
      return
    }
    const zoomScale = approximate > 0 && approximate < 1
      ? Math.max(fractal.center[0].scale, Math.ceil(-Math.log2(approximate)) + 48)
      : fractal.center[0].scale
    const zoom = parseDecimalString(zoomStr, zoomScale)
    // 一度に深い倍率を入力しても、中心の下位桁を現在の表示精度で切り捨てない。
    const currentScale = Math.max(fractal.center[0].scale, (zoom?.bits() ?? 0) + 72)
    // 数百万桁の変換は秒単位かかるので、間で画面へ制御を返す。その間に別の操作で画角が変わったら、適用をやめる。
    const long = Math.max(xStr.length, yStr.length) > LONG_COORDINATE_TEXT
    const parse = long ? parseLongDecimal : parseDecimalString
    const { center: before, zoom: beforeZoom } = fractal, request = ++coordinateRequest
    const pending = parse(xStr, currentScale)
    const x = long ? await pending : pending
    // UI は「上 = 正の虚数」表示のため、内部座標系（上 = 負の虚数）に戻すため符号を反転する。
    const pendingY = parse(negateDecimalString(yStr), currentScale)
    const y = long ? await pendingY : pendingY
    if (long && (request !== coordinateRequest || fractal.center !== before || fractal.zoom !== beforeZoom)) return

    if (!x || !y || !zoom || (zoom.bigInt > 0n && !canRepresentZoom(zoom, fractal.width, fractal.height, [x, y]))) {
      alert(t('Invalid coordinate values. Please enter valid numbers.'))
      return
    }

    // zoom は正でなければならない
    if (zoom.bigInt <= 0n) {
      alert(t('Zoom must be greater than 0'))
      return
    }

    // アニメーション用の目標値を準備する
    const targetCenter = [x, y]
    const targetZoom = zoom

    // 座標適用では、現在のフラクタル種別や反復式は上書きしない。
    // fractal.fractalType と関連 UI を維持する。

    // 再描画中に表示が丸まらないよう入力値を保持する
    const preservedInputs = {
      x: xStr,
      y: yStr,
      zoom: zoomStr,
    }

    moveMainView(targetCenter, targetZoom)

    // 表示上の精度落ちを避けるため、再描画後に入力値を戻す
    setTimeout(() => {
      document.getElementById('coordX').value = preservedInputs.x
      document.getElementById('coordY').value = preservedInputs.y
      const appliedTargetZoom = fractal.zoom.withScale(targetZoom.scale).bigInt === targetZoom.bigInt
      document.getElementById('coordZoom').value = appliedTargetZoom
        ? preservedInputs.zoom
        : formatZoomValueForInput(fractal.zoom)
    }, 0)
  } catch (error) {
    console.error('Error applying coordinates:', error)
    alert(t('Error applying coordinates: {detail}', { detail: error.message }))
  }
}

// 小さな相似形への移動
const miniCopyFinder = new MiniCopyFinder()

const miniCopyButtons = ['mini-copy-nearby', 'mini-copy-random'].map((id) => {
  const button = document.getElementById(id)
  return { button, label: button.textContent, title: button.title }
})
// 探索中で、キャンセルに切り替えているボタン
let miniCopyCancelButton = null

function showMiniCopyState(message, started = miniCopyCancelButton) {
  miniCopyCancelButton = miniCopyFinder.busy ? started : null
  for (const { button, label, title } of miniCopyButtons) {
    const cancels = button === miniCopyCancelButton
    button.textContent = cancels ? t('Cancel') : label
    button.title = cancels ? t('Cancel the search') : title
    button.classList.toggle('btn-primary', !cancels)
    button.classList.toggle('btn-outline-danger', cancels)
  }
  document.getElementById('mini-copy-status').textContent = message
}

function onMiniCopyClick(event) {
  const button = event.currentTarget
  if (button !== miniCopyCancelButton) moveToMiniCopy(button.id === 'mini-copy-nearby')
  // ダブルクリックの2回目で、始めたばかりの探索を取り消さない。
  else if (event.detail < 2) miniCopyFinder.cancel()
}

/** 設定した深さの範囲（倍率の log2）。読めないか上限を超える欄を wrong に入れる。 */
function miniCopyRange() {
  const inputs = ['mini-copy-min-zoom', 'mini-copy-max-zoom'].map((id) => document.getElementById(id))
  const [least, most] = inputs.map(({ value }) => log2Of(value))
  const wrong = inputs.find((input) => Number.isNaN(log2Of(input.value)) || !checkInputLimit(input))
  return { least, most, wrong, first: inputs[0] }
}

/** いまの式と配色で、倍率 2^least より深い相似形を描ける反復回数の上限。 */
function miniCopyIterationLimit(least) {
  const formula = fractal.iterationFunction, palette = fractal.paletteComponent?.palette
  return iterationLimit(formula, deltaProgram(formula), !!(palette?.colorsOrbitPeriod || palette?.trapSpec), least > LEAST_BITS)
}

const miniCopyPredictor = new MiniCopyFinder()
let miniCopyPrediction = '', miniCopyPredictionTimer = 0

/** ランダムな移動で必要になる反復回数の目安を、式か深さの範囲が変わったときに求め直す。 */
function updateMiniCopyPrediction() {
  const { least, most, wrong } = miniCopyRange(), { z0Real, z0Imag, z0Components, iterationFunction: formula, escapeRadius: radius } = fractal
  const aspect = fractal.height / fractal.width, limit = miniCopyIterationLimit(least)
  const key = JSON.stringify([least, most, !!wrong, formula, z0Real, z0Imag, z0Components, radius, aspect, limit])
  if (key === miniCopyPrediction) return
  miniCopyPrediction = key
  clearTimeout(miniCopyPredictionTimer)
  miniCopyPredictor.cancel()
  const output = document.getElementById('mini-copy-prediction')
  output.textContent = ''
  if (wrong || least > most || z0Components !== 'both') return
  miniCopyPredictionTimer = setTimeout(async () => {
    const result = await miniCopyPredictor.predict({ formula, z0: [z0Real, z0Imag], radius, aspect, least, most, longest: longestPeriod(limit) })
    if (key !== miniCopyPrediction || !result?.answer) return
    const [low, high] = [result.answer.low, result.answer.high].map((period) =>
      Number(iterationsFor(period, limit).toPrecision(2)).toLocaleString('en-US'))
    output.textContent = low === high
      ? t('Expected Max iterations: about {low}', { low })
      : t('Expected Max iterations: about {low} to {high}', { low, high })
  }, 300)
}

/** 画面の中心に最も近いか、全体からランダムに選んだ小さな相似形へ移動する。 */
async function moveToMiniCopy(nearby) {
  const { least, most, wrong, first } = miniCopyRange()
  // 深さの範囲は、ランダムな移動だけで使う。
  if (!nearby && (wrong || least > most)) {
    miniCopyFinder.cancel()
    showMiniCopyState(t(wrong ? 'Enter a valid depth, such as 1e50.' : 'Set the minimum depth no greater than the maximum depth.'))
    ;(wrong ?? first).focus()
    return
  }
  const settings = () => JSON.stringify([
    fractal.viewRevision, fractal.iterationFunction, fractal.z0Real, fractal.z0Imag, fractal.z0Components, fractal.max_iter,
  ])
  const before = settings()
  const { center, zoom, max_iter: iterations } = fractal
  const view = { center: center.map(({ bigInt, scale }) => ({ bigInt, scale })), zoom: { bigInt: zoom.bigInt, scale: zoom.scale } }
  // 前に移動した核が見えていれば、探し直さない。
  const shownCoil = () => {
    const { scale } = center[0], [x, y] = center.map(({ bigInt }) => bigInt)
    return coilShown({ formula: fractal.iterationFunction, start: [fractal.z0Real, fractal.z0Imag], center: [x, -y], bits: scale, zoom })
  }
  // 画素の座標を初期値に使う設定では、相似形の中心を決められない。
  const searching = fractal.z0Components === 'both' && miniCopyFinder.find({
    formula: fractal.iterationFunction,
    z0: [fractal.z0Real, fractal.z0Imag],
    radius: fractal.escapeRadius,
    aspect: fractal.height / fractal.width,
    nearby,
    view,
    ...(nearby ? { coil: shownCoil() } : { least, most, longest: longestPeriod(miniCopyIterationLimit(least)) }),
  })
  if (searching) showMiniCopyState(t('Searching…'), document.getElementById(nearby ? 'mini-copy-nearby' : 'mini-copy-random'))
  const result = searching ? await searching : { unsupported: true }
  // 取り消したときは、次の探索がすでに始まっていれば、その表示を残す。
  if (!result) {
    if (!miniCopyFinder.busy) showMiniCopyState('')
    return
  }
  if (result.error) console.error('Error searching for a mini copy:', result.error)
  if (!result.answer) {
    showMiniCopyState(t(result.unsupported
      ? 'Mini copies cannot be searched with this formula or z0.'
      : result.error ? 'The search failed. Please try again.'
        : nearby ? 'No mini copy was found.'
          : result.shallow ? 'Mini copies are rare at this depth. Raise the maximum depth.'
            : 'This depth cannot be reached with the current formula and palette. Lower the minimum depth.'))
    return
  }
  // 探している間に別の操作で表示や設定が変わったら、移動しない。
  if (settings() !== before) {
    showMiniCopyState('')
    return
  }
  if (nearby && result.answer.nucleus.centered) {
    showMiniCopyState(t('The nearest mini copy is already shown.'))
    return
  }
  rememberCoil(result.answer.coil)
  const { answer } = result, fixed = (value) => new fxp.FxP(value.bigInt, value.scale)
  // 前の移動先や設定の値が大きすぎても小さすぎても、移動先に必要な回数へ合わせる。
  const needed = iterationsFor(answer.nucleus.period, miniCopyIterationLimit(answer.zoom.bigInt.toString(16).length * 4 - answer.zoom.scale - 4))
  setIterations(needed)
  moveMainView(answer.center.map(fixed), fixed(answer.zoom))
  const values = { zoom: formatZoomValueForInput(fractal.zoom).replace(/(\.\d\d)\d+/, '$1'), iterations: needed }
  showMiniCopyState(needed !== iterations
    ? t('Moved to a mini copy at zoom {zoom}. Max iterations set to {iterations}.', values)
    : t('Moved to a mini copy at zoom {zoom}.', values))
}

// 軌道の共通処理

/** 現在の反復式をコンパイルし、失敗時は z^2+c に戻す。 */
function _getIterFn() {
  try {
    return compileIterationFunction(DOM.iterationFunctionInput?.value || 'z^2 + c')
  } catch (_e) {
    return (zr, zi, cr, ci) => [zr * zr - zi * zi + cr, 2 * zr * zi + ci]
  }
}

// 画素に依存する初期値は、原点から始まる摂動法を避けて通常のカスタム式と同じ精度で描く。
// プリセットの選択や Julia 側の描画方式は変更しない。
function selectedFractalType() {
  return DOM.fractalTypeSelect.value === DEFAULT_FRACTAL_PRESET_VALUE ? 'mandelbrot' : fractal.fractalType
}

function syncZ0Controls() {
  fractal.z0Components = DOM.z0Components.value
  const mask = coordinateMask(false, fractal)
  DOM.z0Real.disabled = !!(mask & 4)
  DOM.z0Imag.disabled = !!(mask & 8)
  if (selectedFractalType() === 'mandelbrot') {
    fractal.fractalType = mask || Number(DOM.z0Real.value) || Number(DOM.z0Imag.value) ? 'custom' : 'mandelbrot'
  }
}

function _getZ0Inputs(re, im) {
  const mask = coordinateMask(false, fractal)
  return [
    mask & 4 ? re : (parseFloat(DOM.z0Real.value) || 0),
    mask & 8 ? im : (parseFloat(DOM.z0Imag.value) || 0),
  ]
}

/**
 * 高精度 FxP 複素座標を orbit キャンバスの CSS ピクセル座標へ変換する。
 * 深いズームで Float64 の桁落ちを避けるため FxP 演算を使う。
 * @param {FxP} reFxp - 実部（FxP の桁数は任意）
 * @param {FxP} imFxp - 虚部（FxP の桁数は任意）
 * @param {number} ow  - orbit キャンバスの CSS 幅
 * @param {number} oh  - orbit キャンバスの CSS 高さ
 * @returns {[number, number]} [cssX, cssY]
 */
function _getMainOrbitRenderView() {
  const prec = fractal.precision
  let center = [fractal.center[0].withScale(prec), fractal.center[1].withScale(prec)]
  let zoom = fractal.zoom.withScale(prec)

  if (pendingInteractivePinchView) {
    center = [pendingInteractivePinchView.center[0].withScale(prec), pendingInteractivePinchView.center[1].withScale(prec)]
    zoom = pendingInteractivePinchView.zoom.withScale(prec)
  }
  if (hasPendingInteractivePan()) {
    center = _centerAfterPixelDelta(center, zoom, pendingInteractivePanDx, pendingInteractivePanDy, prec)
  }

  return { center, zoom }
}

function _isIOSLikeBrowser() {
  const platform = navigator.platform || ''
  const ua = navigator.userAgent || ''
  return /iPad|iPhone|iPod/.test(ua) || (platform === 'MacIntel' && navigator.maxTouchPoints > 1)
}

function _isOrbitZoomWithinLimit(zoom, limit) {
  if (!zoom || !limit) return false
  try {
    return zoom.withScale(limit.scale).leq(limit)
  } catch (_) {
    const zoomNumber = zoom.toNumber ? zoom.toNumber() : Number(zoom)
    const limitNumber = limit.toNumber ? limit.toNumber() : Number(limit)
    return Number.isFinite(zoomNumber) && Number.isFinite(limitNumber) && zoomNumber <= limitNumber
  }
}

function _canDrawOrbitReliably(renderer = fractal) {
  if (!_isOrbitZoomWithinLimit(renderer?.zoom, ORBIT_MAX_RELIABLE_ZOOM)) return false

  // iOS Safari/WebKit は長いパスをデスクトップより早く描画できなくなる場合がある。グラデーションでは線分ごとに描くため、この厳しい上限は iOS 系の通常線描画だけに適用する。
  const drawsSingleLinePath = orbitMode !== 'dots' && !orbitGradientEnabled
  if (_isIOSLikeBrowser() && drawsSingleLinePath) {
    return _isOrbitZoomWithinLimit(renderer?.zoom, IOS_ORBIT_LINE_PATH_MAX_RELIABLE_ZOOM)
  }

  return true
}

function _paintFixedOrbit(ctx, renderer, view, point, julia) {
  const projection = orbitProjection(view, renderer.canvas, ctx.canvas.width, ctx.canvas.height)
  const [cx, cy] = projection.marker(point)
  const { orbit, escaped } = fixedOverlayOrbit(renderer, point, projection, _getZ0Inputs(0, 0), _getOrbitBailout(renderer))
  _paintOrbitOnCtx(ctx, orbit, escaped, projection.screen, null, null, cx, cy, julia, projection.segment)
}

function _fxpComplexToOrbitCss(reFxp, imFxp, ow, oh, view = null) {
  const prec = fractal.precision
  const orbitView = view || _getMainOrbitRenderView()
  const fw = fractal.width,
    fh = fractal.height
  // scale = zoom * fw / 4（複素平面 1 単位あたりのピクセル数）
  const scale_fxp = orbitView.zoom.withScale(prec).multiply(fxp.fromNumber(fw, prec)).divide(fxp.fromNumber(4, prec))
  const dre = reFxp.withScale(prec).subtract(orbitView.center[0])
  const dim = imFxp.withScale(prec).subtract(orbitView.center[1])
  const dre_px = dre.multiply(scale_fxp).toNumber()
  const dim_px = dim.multiply(scale_fxp).toNumber()
  return [((dre_px + fw / 2) / fw) * ow, ((dim_px + fh / 2) / fh) * oh]
}

// 軌道の表示と Details は一反復ずつ計算するので、画面を止めない点数で打ち切る。桁数が多いほど点を減らす。
const MAX_ORBIT_POINTS = 2 ** 20
function orbitPointLimit(maxIter, bits = 0) {
  const points = bits > 1000 ? Math.max(16, Math.floor(2 ** 30 / bits / Math.max(1, bits / 2 ** 15))) : MAX_ORBIT_POINTS
  return Math.min(maxIter, points)
}

function _getOrbitBailout(renderer = fractal) {
  if (isConvergenceIteration(renderer?.iterationFunction)) return Infinity
  if (renderer?.smooth && renderer.fractalType !== 'custom' && renderer.fractalType !== 'julia-custom') {
    return BAILOUT_SMOOTH
  }
  const escapeRadius = renderer?.escapeRadius ?? fractal.escapeRadius ?? 4
  return escapeRadius * escapeRadius
}

/**
 * 指定した高精度複素点での Mandelbrot 軌道を BigInt 演算で求める。
 * 深いズームで Float64 では区別できない近接ピクセルも正確に判定できる。
 * 標準 Mandelbrot（z0=0、iterFn=z^2+c）でのみ有効。
 * @param {FxP} cReFxp - c の実部
 * @param {FxP} cImFxp - c の虚部
 * @param {number} bailout - 描画側と同じ脱出判定値
 * @returns {{ orbit: Array<[number,number]>, escaped: boolean }}
 */
function _computeOrbitHighPrec(cReFxp, cImFxp, bailout = _getOrbitBailout()) {
  const prec = fractal.precision
  const bigScale = BigInt(prec)
  const re = cReFxp.withScale(prec).bigInt
  const im = -cImFxp.withScale(prec).bigInt
  // mandelbrot_high_precision は z=0 から z=z^2+c を反復し、[itersMarker, zq, seq] を返す
  // seq は z1 以降の [[z_real, z_imag, zq], ...] で、z0=[0,0] は暗黙扱い
  // iterMarker=2 は max_iter 到達、そうでなければ脱出
  const [iterMarker, , seq] = mandelbrot_high_precision(re, im, orbitPointLimit(fractal.max_iter, prec), bailout, bigScale, prec)
  const escaped = iterMarker !== 2
  const orbit = [[0, 0], ...seq.map(([zr, zi]) => [zr, zi])]
  return { orbit, escaped }
}

/**
 * 開始値 z0 とパラメータ c から軌道点を求める。
 * 停止条件は描画処理と揃えている:
 *   ① |z|² > bailout なら escaped = true
 *   ② iter === maxIter なら escaped = false（集合内・黒）
 * @param {number} maxIter - 最大反復回数（fractal.max_iter を渡す）
 * @param {number} bailout - 描画側と同じ脱出判定値
 * @returns {{ orbit: Array<[number,number]>, escaped: boolean }}
 */
function _computeOrbitPoints(z0r, z0i, cr, ci, iterFn, _complexToScreen, maxIter, bailout = _getOrbitBailout()) {
  maxIter = Math.min(maxIter, 2 ** 20)
  const orbit = [[z0r, z0i]]
  const history = { z: [] }
  let zr = z0r,
    zi = z0i,
    escaped = !Number.isFinite(zr) || !Number.isFinite(zi) ||
      Math.abs(zr) >= 1e20 || Math.abs(zi) >= 1e20 || zr * zr + zi * zi > bailout
  for (let iter = 0; !escaped && iter < maxIter; iter++) {
    let nzr, nzi, converged
    try {
      ;[nzr, nzi, converged] = iterFn(zr, zi, cr, ci, iter, history)
    } catch (_e) {
      escaped = true
      break
    }
    // Infinity/NaN は SAFE_SENTINEL と同様に脱出扱いにする
    if (!Number.isFinite(nzr) || !Number.isFinite(nzi) || Math.abs(nzr) >= 1e20 || Math.abs(nzi) >= 1e20) {
      escaped = true
      break
    }
    if (converged) break
    zr = nzr
    zi = nzi
    // ① bailout 超過で脱出（描画側の while 終了条件と同じ）
    if (zr * zr + zi * zi > bailout) {
      escaped = true
      orbit.push([zr, zi])
      break
    }
    orbit.push([zr, zi])
  }
  // ループ完走時は escaped=false のままなので、集合内として扱う
  return { orbit, escaped }
}

function _getOrbitGradientColor(iterationIndex, totalIterations) {
  const ratio = Math.min(1, Math.max(0, iterationIndex / Math.max(1, totalIterations)))
  const hue = 58 - ratio * 54
  return `hsl(${hue}, 100%, 50%)`
}

/**
 * 事前計算した軌道をキャンバスへ描画する。
 * @param ctx             クリア済みの 2D コンテキスト
 * @param orbit           [[re,im], ...]
 * @param escaped         軌道が脱出したか
 * @param complexToScreen (re,im) → [px,py]
 * @param markerRe/Im     選択位置のマーカー用の複素座標
 * @param directCx/Cy     任意の事前計算済み CSS 座標
 *                        （深いズームでの Float64 桁落ちを避けるため、指定時は
 *                         マーカーに complexToScreen を使わない）
 * @param compactStartDot マーカー内の始点を通常の軌道点と同じ大きさにする
 */
function _paintOrbitOnCtx(
  ctx,
  orbit,
  escaped,
  complexToScreen,
  markerRe,
  markerIm,
  directCx = null,
  directCy = null,
  compactStartDot = false,
  segment = null,
) {
  const lineColor = escaped ? 'rgba(255, 90, 90, 0.85)' : 'rgba(100, 180, 255, 0.85)'
  const dotColor = escaped ? 'rgba(255, 90, 90, 1)' : 'rgba(100, 180, 255, 1)'
  const dotRadius = 2.5
  const firstDotRadius = compactStartDot ? dotRadius : 4
  const lastDotRadius = 3.5

  if (orbitMode !== 'dots') {
    ctx.lineWidth = 1.5
    if (segment) {
      for (let k = 1; k < orbit.length; k++) {
        const line = segment(orbit[k - 1], orbit[k])
        if (!line) continue
        ctx.beginPath()
        ctx.strokeStyle = orbitGradientEnabled ? _getOrbitGradientColor(k, orbit.length - 1) : lineColor
        ctx.moveTo(line[0], line[1])
        ctx.lineTo(line[2], line[3])
        ctx.stroke()
      }
    } else if (orbitGradientEnabled) {
      const gradientTotalIterations = Math.max(1, orbit.length - 1)
      for (let k = 1; k < orbit.length; k++) {
        const [x0, y0] = complexToScreen(orbit[k - 1][0], orbit[k - 1][1])
        const [x1, y1] = complexToScreen(orbit[k][0], orbit[k][1])
        ctx.beginPath()
        ctx.strokeStyle = _getOrbitGradientColor(k, gradientTotalIterations)
        ctx.moveTo(x0, y0)
        ctx.lineTo(x1, y1)
        ctx.stroke()
      }
    } else {
      ctx.beginPath()
      ctx.strokeStyle = lineColor
      const [x0, y0] = complexToScreen(orbit[0][0], orbit[0][1])
      ctx.moveTo(x0, y0)
      for (let k = 1; k < orbit.length; k++) {
        const [xk, yk] = complexToScreen(orbit[k][0], orbit[k][1])
        ctx.lineTo(xk, yk)
      }
      ctx.stroke()
    }
  }

  if (orbitMode !== 'lines') {
    const gradientTotalIterations = Math.max(1, orbit.length - 1)
    for (let k = 0; k < orbit.length; k++) {
      const [xk, yk] = complexToScreen(orbit[k][0], orbit[k][1])
      const isFirst = k === 0
      const isLast = k === orbit.length - 1
      ctx.beginPath()
      ctx.arc(xk, yk, isFirst ? firstDotRadius : isLast ? lastDotRadius : dotRadius, 0, Math.PI * 2)
      ctx.fillStyle = orbitGradientEnabled
        ? _getOrbitGradientColor(k, gradientTotalIterations)
        : isFirst
          ? 'rgba(255, 240, 60, 1)'
          : isLast
            ? 'rgba(255, 255, 255, 0.95)'
            : dotColor
      ctx.fill()
    }
  } else {
    // 線のみ表示でも、終点だけは白い点を描く
    const last = orbit[orbit.length - 1]
    const [xl, yl] = complexToScreen(last[0], last[1])
    ctx.beginPath()
    ctx.arc(xl, yl, lastDotRadius, 0, Math.PI * 2)
    ctx.fillStyle = orbitGradientEnabled
      ? _getOrbitGradientColor(orbit.length - 1, Math.max(1, orbit.length - 1))
      : 'rgba(255, 255, 255, 0.95)'
    ctx.fill()
  }

  // 直接計算した CSS 座標があれば使い、深いズーム時の Float64 桁落ちを避ける
  const [cx, cy] = directCx !== null ? [directCx, directCy] : complexToScreen(markerRe, markerIm)
  const [firstX, firstY] = complexToScreen(...orbit[0])
  const [lastX, lastY] = complexToScreen(...orbit[orbit.length - 1])
  // 始点や終点に重なる場合も、点の縁と輪の内側の間に 0.5 px の間隔を空ける。
  const markerDotRadius = orbitMode !== 'lines' && Math.hypot(firstX - cx, firstY - cy) < 0.25
    ? firstDotRadius
    : Math.hypot(lastX - cx, lastY - cy) < 0.25
      ? lastDotRadius
      : dotRadius
  ctx.strokeStyle = '#132031'
  ctx.lineWidth = 2
  ctx.beginPath()
  ctx.arc(cx, cy, markerDotRadius + 0.5 + ctx.lineWidth / 2, 0, Math.PI * 2)
  ctx.stroke()
  ctx.strokeStyle = '#ffffff'
  ctx.lineWidth = 1.5
  ctx.stroke()
}

// 軌道表示
function clearOrbitCanvas() {
  const orbitCanvas = document.getElementById('orbit-canvas')
  if (!orbitCanvas) return
  orbitCanvas.getContext('2d').clearRect(0, 0, orbitCanvas.width, orbitCanvas.height)
  // 軌道の反復回数表示 UI は廃止されたため更新不要
}

/**
 * 現在の表示変換を使って、固定した複素点の Mandelbrot 軌道を描画する。
 * 表示のパンやズーム後に、固定した軌道を置き直すときに使う。
 *
 * @param cReal   c の実部（Float64。周期検出と相対位置の基準に使う）
 * @param cImag   c の画面座標での虚部（Float64、下が正）
 * @param refPixX 任意: fractal キャンバスの物理ピクセル X（ホバー時のマーカー用）
 * @param refPixY 任意: fractal キャンバスの物理ピクセル Y
 * @param cReFxp  任意: FxP 実部。どのズームでも高精度な軌道とマーカーを描ける
 * @param cImFxp  任意: 画面座標での FxP 虚部
 */
function drawOrbitOnCanvasAtComplex(cReal, cImag, refPixX = null, refPixY = null, cReFxp = null, cImFxp = null) {
  const orbitCanvas = document.getElementById('orbit-canvas')
  if (!orbitCanvas) return
  const ow = orbitCanvas.offsetWidth,
    oh = orbitCanvas.offsetHeight
  if (ow < 1 || oh < 1) return
  if (orbitCanvas.width !== ow || orbitCanvas.height !== oh) {
    orbitCanvas.width = ow
    orbitCanvas.height = oh
  }
  const ctx = orbitCanvas.getContext('2d')
  ctx.clearRect(0, 0, ow, oh)

  const orbitView = _getMainOrbitRenderView()
  if (fractal.requiredPrecision > 54 || !_canDrawOrbitReliably(orbitView)) {
    if (cReFxp && cImFxp) _paintFixedOrbit(ctx, fractal, orbitView, [cReFxp, cImFxp], false)
    return
  }

  const zoomVal = orbitView.zoom.toNumber ? orbitView.zoom.toNumber() : 1
  const fw = fractal.width,
    fh = fractal.height
  const scale = (zoomVal * fw) / 4
  const centerX = orbitView.center[0].toNumber ? orbitView.center[0].toNumber() : 0
  const centerY = orbitView.center[1].toNumber ? orbitView.center[1].toNumber() : 0

  // マーカーの位置は、使える中で最も精度の高い方法で求める:
  //   1. FxP 演算（どのズームでも Float64 の桁落ちを避ける）
  //   2. 物理ピクセルをそのまま使う（ホバー時、複素座標へ戻さない）
  //   3. Float64 計算式（低ズーム向け。zoom > 約 1e12 ではずれる可能性あり）
  let baseCssX, baseCssY
  if (cReFxp !== null && cImFxp !== null) {
    try {
      ;[baseCssX, baseCssY] = _fxpComplexToOrbitCss(cReFxp, cImFxp, ow, oh, orbitView)
    } catch (_) {
      baseCssX = refPixX !== null ? (refPixX * ow) / fw : (((cReal - centerX) * scale + fw / 2) / fw) * ow
      baseCssY = refPixY !== null ? (refPixY * oh) / fh : (((cImag - centerY) * scale + fh / 2) / fh) * oh
    }
  } else if (refPixX !== null) {
    baseCssX = (refPixX * ow) / fw
    baseCssY = (refPixY * oh) / fh
  } else {
    baseCssX = (((cReal - centerX) * scale + fw / 2) / fw) * ow
    baseCssY = (((cImag - centerY) * scale + fh / 2) / fh) * oh
  }

  // 軌道点 (re, im) をカーソル基準のキャンバス座標へ変換する。
  // (r - cReal) を使うことで、近い値どうしの Float64 桁落ちを抑える。
  const cIm = 0 - cImag
  const complexToOrbit = (r, i) => [
    baseCssX + (((r - cReal) * scale) / fw) * ow,
    baseCssY + (((cIm - i) * scale) / fh) * oh,
  ]

  // 標準 Mandelbrot かつ z0=[0,0] なら BigInt 経路で軌道を計算する。
  // これにより、どのズームでも正しい反復回数と脱出判定を得られる。
  const [z0Real, z0Imag] = _getZ0Inputs(cReal, cIm)
  let orbit, escaped
  const bailout = _getOrbitBailout(fractal)
  if (cReFxp !== null && cImFxp !== null && fractal.fractalType === 'mandelbrot' && z0Real === 0 && z0Imag === 0) {
    try {
      ;({ orbit, escaped } = _computeOrbitHighPrec(cReFxp, cImFxp, bailout))
    } catch (_) {
      // BigInt が使えない場合（例: 精度不足）は Float64 計算へ戻す
      const iterFn = _getIterFn()
      ;({ orbit, escaped } = _computeOrbitPoints(
        z0Real,
        z0Imag,
        cReal,
        cIm,
        iterFn,
        complexToOrbit,
        fractal.max_iter,
        bailout,
      ))
    }
  } else {
    const iterFn = _getIterFn()
    ;({ orbit, escaped } = _computeOrbitPoints(
      z0Real,
      z0Imag,
      cReal,
      cIm,
      iterFn,
      complexToOrbit,
      fractal.max_iter,
      bailout,
    ))
  }

  // 軌道の反復回数表示 UI は廃止されたため更新しない
  _paintOrbitOnCtx(ctx, orbit, escaped, complexToOrbit, cReal, cImag, baseCssX, baseCssY)
}

function drawOrbitOnCanvas(clientX, clientY) {
  const [px, py] = toGraphicsCoordinates(clientX, clientY)
  // fractal.canvas2complex は FxP 演算を使うため、深いズームでも
  // Float64 の桁落ちを避けた正確な複素座標を得られる。
  const [cReFxp, cImFxp] = fractal.canvas2complex(px, py)
  const cReal = cReFxp.toNumber ? cReFxp.toNumber() : 0
  const cImag = cImFxp.toNumber ? cImFxp.toNumber() : 0
  drawOrbitOnCanvasAtComplex(cReal, cImag, px, py, cReFxp, cImFxp)
}

function _refreshMainOrbitOverlayAtLastPoint() {
  if (!orbitDrawEnabled || !mainOrbitHoverActive) {
    clearOrbitCanvas()
    return
  }
  try {
    const orbitView = _getMainOrbitRenderView()
    const [cReFxp, cImFxp] = _canvas2complexForView(lastX, lastY, orbitView.center, orbitView.zoom, fractal.precision)
    const cReal = cReFxp.toNumber ? cReFxp.toNumber() : 0
    const cImag = cImFxp.toNumber ? cImFxp.toNumber() : 0
    drawOrbitOnCanvasAtComplex(cReal, cImag, lastX, lastY, cReFxp, cImFxp)
  } catch (_) {
    clearOrbitCanvas()
  }
}

function _refreshActiveOrbitOverlays() {
  if (!orbitDrawEnabled) return
  if (pinnedOrbit) {
    _refreshPinnedOrbits()
  } else {
    _refreshMainOrbitOverlayAtLastPoint()
  }
  if (orbitDrawEnabled && juliaPinnedOrbit && juliaState?.active) {
    try {
      drawOrbitOnJuliaCanvasAtComplex(juliaPinnedOrbit.re, juliaPinnedOrbit.im, null, null, juliaPinnedOrbit.point)
    } catch (_) {}
  } else if (
    juliaState?.active &&
    juliaOrbitHoverActive &&
    juliaLastOrbitClientX !== null &&
    juliaLastOrbitClientY !== null
  ) {
    try {
      drawOrbitOnJuliaCanvas(juliaLastOrbitClientX, juliaLastOrbitClientY)
    } catch (_) {}
  } else if (!juliaOrbitHoverActive) {
    clearJuliaOrbitCanvas()
  }
}

// Julia の軌道表示
function clearJuliaOrbitCanvas() {
  const jOrbitCanvas = document.getElementById('julia-orbit-canvas')
  if (!jOrbitCanvas) return
  jOrbitCanvas.getContext('2d').clearRect(0, 0, jOrbitCanvas.width, jOrbitCanvas.height)
  // 軌道の反復回数表示 UI は廃止されたため更新不要
}

/**
 * 現在の Julia 表示変換を使って、固定した複素点 z0 の軌道を描画する。
 * Julia 表示をパンやズームしたあと、固定軌道を置き直すときに使う。
 *
 * @param z0Real    初期 z0 点の実部（Float64）
 * @param z0Imag    初期 z0 点の画面座標での虚部（Float64、下が正）
 * @param refPixX   任意: z0Real に対応する Julia キャンバスの物理ピクセル X
 * @param refPixY   任意: z0Imag に対応する Julia キャンバスの物理ピクセル Y
 */
function drawOrbitOnJuliaCanvasAtComplex(z0Real, z0Imag, refPixX = null, refPixY = null, point = null) {
  if (!juliaState.active || !juliaState.renderer) return
  const jOrbitCanvas = document.getElementById('julia-orbit-canvas')
  if (!jOrbitCanvas) return
  const ow = jOrbitCanvas.offsetWidth,
    oh = jOrbitCanvas.offsetHeight
  if (ow < 1 || oh < 1) return
  if (jOrbitCanvas.width !== ow || jOrbitCanvas.height !== oh) {
    jOrbitCanvas.width = ow
    jOrbitCanvas.height = oh
  }
  const ctx = jOrbitCanvas.getContext('2d')
  ctx.clearRect(0, 0, ow, oh)

  const renderer = juliaState.renderer
  if (renderer.requiredPrecision > 54 || !_canDrawOrbitReliably(renderer)) {
    const fixed = point ?? renderer.canvas2complex(refPixX, refPixY)
    _paintFixedOrbit(ctx, renderer, renderer, fixed, true)
    return
  }

  const jZoom = renderer.zoom.toNumber ? renderer.zoom.toNumber() : 1
  const jW = renderer.canvas.width,
    jH = renderer.canvas.height
  const scale = (jZoom * jW) / 4
  const jCenterX = renderer.center[0].toNumber ? renderer.center[0].toNumber() : 0
  const jCenterY = renderer.center[1].toNumber ? renderer.center[1].toNumber() : 0
  const z0Im = 0 - z0Imag
  const [cReal, cImag] = renderer.juliaCAt(z0Real, z0Im)

  const baseCssX = refPixX !== null ? (refPixX * ow) / jW : (((z0Real - jCenterX) * scale + jW / 2) / jW) * ow
  const baseCssY = refPixY !== null ? (refPixY * oh) / jH : (((z0Imag - jCenterY) * scale + jH / 2) / jH) * oh

  const complexToOrbit = (r, i) => [
    baseCssX + (((r - z0Real) * scale) / jW) * ow,
    baseCssY + (((z0Im - i) * scale) / jH) * oh,
  ]

  const iterFn = _getIterFn()
  const maxIter = juliaState.renderer?.max_iter ?? fractal.max_iter
  const bailout = _getOrbitBailout(renderer)
  const { orbit, escaped } = _computeOrbitPoints(
    z0Real,
    z0Im,
    cReal,
    cImag,
    iterFn,
    complexToOrbit,
    maxIter,
    bailout,
  )

  // 軌道の反復回数表示 UI は廃止されたため更新しない
  _paintOrbitOnCtx(ctx, orbit, escaped, complexToOrbit, z0Real, z0Imag, baseCssX, baseCssY, true)
}

function drawOrbitOnJuliaCanvas(clientX, clientY) {
  if (!juliaState.active || !juliaState.renderer) return
  const renderer = juliaState.renderer
  const rect = renderer.canvas.getBoundingClientRect()
  const px = (clientX - rect.left) * (renderer.canvas.width / rect.width)
  const py = (clientY - rect.top) * (renderer.canvas.height / rect.height)
  const jZoom = renderer.zoom.toNumber ? renderer.zoom.toNumber() : 1
  const jW = renderer.canvas.width,
    jH = renderer.canvas.height
  const scale = (jZoom * jW) / 4
  const jCenterX = renderer.center[0].toNumber ? renderer.center[0].toNumber() : 0
  const jCenterY = renderer.center[1].toNumber ? renderer.center[1].toNumber() : 0
  const z0Real = (px - jW / 2) / scale + jCenterX
  const z0Imag = (py - jH / 2) / scale + jCenterY
  // マーカーを高精度に置けるよう、物理ピクセル座標も渡す
  drawOrbitOnJuliaCanvasAtComplex(z0Real, z0Imag, px, py)
}

/** 軌道の反復回数表示要素を更新する。 */
function _updateOrbitIterCount(_count) {
  // no-op: 反復回数表示 UI は廃止されたが、呼び出し互換のため残している
}

/**
 * 現在の表示変換で、固定済みの軌道をすべて描き直す。
 * パンやズームで座標変換が変わったあとに呼ぶ。
 */
function _refreshPinnedOrbits() {
  if (orbitDrawEnabled && pinnedOrbit) {
    try {
      drawOrbitOnCanvasAtComplex(
        pinnedOrbit.re,
        pinnedOrbit.im,
        null,
        null,
        pinnedOrbit.reFxp || null,
        pinnedOrbit.imFxp || null,
      )
    } catch (_) {}
  }
  if (orbitDrawEnabled && juliaPinnedOrbit && juliaState?.active) {
    try {
      drawOrbitOnJuliaCanvasAtComplex(juliaPinnedOrbit.re, juliaPinnedOrbit.im, null, null, juliaPinnedOrbit.point)
    } catch (_) {}
  }
}

function _clearPinnedMainOrbit() {
  pinnedOrbit = null
  clearOrbitCanvas()
}

function _clearPinnedJuliaOrbit() {
  juliaPinnedOrbit = null
  clearJuliaOrbitCanvas()
}

/** 固定した軌道と対応する描画をすべて消す。 */
function _clearPinnedOrbits() {
  _clearPinnedMainOrbit()
  _clearPinnedJuliaOrbit()
}

function _getClientCoordinatesFromEvent(evt) {
  if (evt.touches && evt.touches.length > 0) {
    return [evt.touches[0].clientX, evt.touches[0].clientY]
  }
  if (evt.changedTouches && evt.changedTouches.length > 0) {
    return [evt.changedTouches[0].clientX, evt.changedTouches[0].clientY]
  }
  if (typeof evt.clientX !== 'undefined' && typeof evt.clientY !== 'undefined') {
    return [evt.clientX, evt.clientY]
  }
  return [(evt.pageX || 0) - (window.scrollX || 0), (evt.pageY || 0) - (window.scrollY || 0)]
}

function _togglePinnedOrbitAtClient(clientX, clientY) {
  const [px, py] = toGraphicsCoordinates(clientX, clientY)
  const orbitView = _getMainOrbitRenderView()
  const zoomVal = orbitView.zoom.toNumber()
  const fw = fractal.width,
    fh = fractal.height
  const scale = (zoomVal * fw) / 4
  const centerX = orbitView.center[0].toNumber()
  const centerY = orbitView.center[1].toNumber()
  if (pinnedOrbit) {
    // 可能なら FxP を使い、オーバーレイ上のピクセル座標で比較する。
    const orbitCanvas = document.getElementById('orbit-canvas')
    const ow = orbitCanvas ? orbitCanvas.offsetWidth : fw
    const oh = orbitCanvas ? orbitCanvas.offsetHeight : fh
    // クリック位置は物理ピクセルから直接求める
    const ax = (px / fw) * ow
    const ay = (py / fh) * oh
    let bx, by
    if (pinnedOrbit.reFxp && pinnedOrbit.imFxp) {
      try {
        ;[bx, by] = _fxpComplexToOrbitCss(pinnedOrbit.reFxp, pinnedOrbit.imFxp, ow, oh, orbitView)
      } catch (_) {
        bx = (((pinnedOrbit.re - centerX) * scale + fw / 2) / fw) * ow
        by = (((pinnedOrbit.im - centerY) * scale + fh / 2) / fh) * oh
      }
    } else {
      bx = (((pinnedOrbit.re - centerX) * scale + fw / 2) / fw) * ow
      by = (((pinnedOrbit.im - centerY) * scale + fh / 2) / fh) * oh
    }
    if (Math.sqrt((ax - bx) ** 2 + (ay - by) ** 2) < 8) {
      _clearPinnedMainOrbit()
      return
    }
  }
  // マーカーと軌道は、同じピクセルから求めた複素座標を使う。
  const [reFxp, imFxp] = _canvas2complexForView(px, py, orbitView.center, orbitView.zoom)
  const re = reFxp.toNumber()
  const im = imFxp.toNumber()
  pinnedOrbit = { re, im, reFxp, imFxp }
  try {
    drawOrbitOnCanvasAtComplex(re, im, px, py, reFxp, imFxp)
  } catch (_) {}
}

function _togglePinnedJuliaOrbitAtClient(clientX, clientY) {
  const renderer = juliaState.renderer
  // Julia Buddhabrot の描画中も軌道は独立した重ね合わせとして扱う。
  if (!juliaState.active || !renderer) return
  const [px, py] = toGraphicsCoordinatesOnCanvas(renderer.canvas, clientX, clientY)
  const jZoom = renderer.zoom.toNumber ? renderer.zoom.toNumber() : 1
  const jW = renderer.canvas.width,
    jH = renderer.canvas.height
  const scale = (jZoom * jW) / 4
  const jCenterX = renderer.center[0].toNumber ? renderer.center[0].toNumber() : 0
  const jCenterY = renderer.center[1].toNumber ? renderer.center[1].toNumber() : 0
  const re = (px - jW / 2) / scale + jCenterX
  const im = (py - jH / 2) / scale + jCenterY
  if (juliaPinnedOrbit) {
    const jOrbitCanvas = document.getElementById('julia-orbit-canvas')
    const ow = jOrbitCanvas ? jOrbitCanvas.offsetWidth : jW
    const oh = jOrbitCanvas ? jOrbitCanvas.offsetHeight : jH
    const toPx = (r, i) => [
      (((r - jCenterX) * scale + jW / 2) / jW) * ow,
      (((i - jCenterY) * scale + jH / 2) / jH) * oh,
    ]
    const ax = px * ow / jW, ay = py * oh / jH
    const [bx, by] = renderer.requiredPrecision > 54
      ? orbitProjection(renderer, renderer.canvas, ow, oh).marker(juliaPinnedOrbit.point)
      : toPx(juliaPinnedOrbit.re, juliaPinnedOrbit.im)
    if (Math.sqrt((ax - bx) ** 2 + (ay - by) ** 2) < 8) {
      _clearPinnedJuliaOrbit()
      return
    }
  }
  juliaPinnedOrbit = { re, im, point: renderer.canvas2complex(px, py) }
  try {
    drawOrbitOnJuliaCanvasAtComplex(re, im, px, py)
  } catch (_) {}
}

function onMouseDown(evt) {
  if (evt.type === 'mousedown' && (evt.button !== 0 || isCanvasContextClick(evt))) return
  // Buddhabrot の操作は専用の pointer イベントで処理する。
  if (isMainCanvasInteractionBlockedByBuddhabrot()) return
  _orbitPinDragged = false
  updateMousePos(evt)
  dragStart = [lastX, lastY]
  canvasElement.classList.add('canvas-dragging')
}

function onMouseMove(evt) {
  if (realtimeBuddhaDrag?.canvas === canvasElement) return
  const [clientX, clientY] = _getClientCoordinatesFromEvent(evt)
  if (evt.type === 'mousemove') {
    mainOrbitHoverActive = true
    updateMousePos(evt)
  }
  const buddhaOnJuliaView = isBuddhabrotViewShownOnJulia()
  // 固定した軌道のマーカー付近では、解除できることが分かるようポインター表示にする
  if (orbitDrawEnabled && pinnedOrbit) {
    const [px_c, py_c] = toGraphicsCoordinates(clientX, clientY)
    const zoomVal = fractal.zoom.toNumber ? fractal.zoom.toNumber() : 1
    const fw = fractal.width,
      fh = fractal.height
    const scale = (zoomVal * fw) / 4
    const centerX = fractal.center[0].toNumber ? fractal.center[0].toNumber() : 0
    const centerY = fractal.center[1].toNumber ? fractal.center[1].toNumber() : 0
    const orbitCanvas = document.getElementById('orbit-canvas')
    const ow = orbitCanvas ? orbitCanvas.offsetWidth : fw
    const oh = orbitCanvas ? orbitCanvas.offsetHeight : fh
    const ax = (px_c / fw) * ow
    const ay = (py_c / fh) * oh
    let bx, by
    if (pinnedOrbit.reFxp && pinnedOrbit.imFxp) {
      try {
        ;[bx, by] = _fxpComplexToOrbitCss(pinnedOrbit.reFxp, pinnedOrbit.imFxp, ow, oh)
      } catch (_) {
        bx = (((pinnedOrbit.re - centerX) * scale + fw / 2) / fw) * ow
        by = (((pinnedOrbit.im - centerY) * scale + fh / 2) / fh) * oh
      }
    } else {
      bx = (((pinnedOrbit.re - centerX) * scale + fw / 2) / fw) * ow
      by = (((pinnedOrbit.im - centerY) * scale + fh / 2) / fh) * oh
    }
    canvasElement.style.cursor = Math.sqrt((ax - bx) ** 2 + (ay - by) ** 2) < 8 ? 'pointer' : ''
  } else {
    canvasElement.style.cursor = ''
  }
  // 軌道表示は早期 return より前に描く。
  // 固定済みのときはホバーによる再描画を行わず、その表示を保つ。
  if (evt.type === 'mousemove' && orbitDrawEnabled && !pinnedOrbit) {
    try {
      drawOrbitOnCanvas(clientX, clientY)
    } catch (_e) {}
  }
  // Buddhabrot 表示中、またはトグルがオンの間はパンとドラッグを止める
  if (isMainCanvasInteractionBlockedByBuddhabrot()) return
  updateMousePos(evt)
  if (evt.type === 'mousemove' && (evt.buttons & 1) === 0) {
    // 外からキャンバスへ入ったときの意図しないドラッグ開始を防ぐ
    if (gpuInteractiveRedrawPending) {
      flushGpuInteractiveRedraw()
    }
    dragStart = null
    return
  }

  if (dragStart) {
    const dx = lastX - dragStart[0]
    const dy = lastY - dragStart[1]
    if (dx === 0 && dy === 0) return
    if (!buddhaOnJuliaView) invalidateJuliaBuddhabrotView({ clearVisible: true })
    if (detailEnabled) _renderDetailIndicator()
    // stopBuddhaPreserveDisplay は runner 実行中だけ呼ぶ。
    // 停止後に呼ぶと density がキャンバスへ描かれ、パンのたびに
    // Buddhabrot がフラクタルの上へ一瞬重なって見える。
    try {
      if (!buddhaOnJuliaView && buddhaRunner?.running) {
        stopBuddhaPreserveDisplay()
      }
    } catch (e) {
      console.warn('Error stopping buddha preserve display in onMouseMove():', e?.message ? e.message : e)
    }
    // ユーザー操作で表示を動かしたときは、ずれた表示で Buddhabrot を
    // 誤って再表示しないよう、Buddha トグルをロックして無効化する。
    if (!buddhaOnJuliaView) {
      buddhaLockedByFractalChange = true
      buddhaPreservedDisplay = false
      selectNormalBuddhabrotSource({ keepPreviousImage: true })
    }
    // 表示を動かしたので保存済み画像を無効化する
    savedFractalImageData = null
    // ピクセル差分を高精度 FxP の複素差分として反映する

    // canvas2complex() と同じ scale = zoom * width / 4 を再計算する
    const w_fx = fxp.fromNumber(fractal.width, fractal.precision)
    const _scale_fx = fractal.zoom.multiply(w_fx).divide(fxp.fromNumber(4, fractal.precision))

    // 複素平面上の差分 = pixelDelta / scale
    // 非常に小さい差分も残せるよう BigInt 経路で反映する

    const deferDragRedraw = isMainRenderGpuPath()

    if (deferDragRedraw) {
      accumulateInteractivePan(dx, dy)
      trackPendingInteractivePanTransform(dx, dy)
      panCanvas(dx, dy)
      dragStart = [lastX, lastY]
      _orbitPinDragged = true
      scheduleGpuInteractiveRedraw()
      if (juliaState.active) redrawJulia({ waitForRunningJob: true })
    } else {
      applyPixelDeltaToCenter(dx, dy)

      panCanvas(dx, dy)
      dragStart = [lastX, lastY]
      _orbitPinDragged = true
      redraw(false, 0, { canvasInteractionAt: Date.now() })
    }
    _refreshPinnedOrbits()
    refreshCoordinateGrid()
  }
}

// 現在のキャンバス画像を指定点まわりで拡大縮小する
// 背景で再描画している間も、ユーザーにはすぐ見た目の変化を返せる
function scaleCanvas(factor, x, y) {
  if (pendingInteractivePinchView != null) {
    copyCanvasToTempCanvas()
    drawCanvasTransformKeepingPreviousFrame(factor, (1 - factor) * x, (1 - factor) * y)
    return
  }
  if (shouldUseClampedGpuPreview()) {
    copyCanvasToTempCanvas()
    drawClampedCanvasTransform(factor, (1 - factor) * x, (1 - factor) * y)
    return
  }
  // console.log(`Scaling canvas by ${factor} around (${x}, ${y})`)
  const tempCtx = tempCanvas.getContext('2d')
  tempCtx.drawImage(canvasElement, 0, 0)
  const ctx = canvasElement.getContext('2d')
  ctx.save()
  ctx.translate(x, y)
  ctx.scale(factor, factor)
  ctx.translate(-x, -y)
  ctx.imageSmoothingEnabled = true
  ctx.drawImage(canvasElement, 0, 0) //, -x, -y, canvasElement.width, canvasElement.height);
  ctx.restore()
}

function panCanvas(dx, dy) {
  if (pendingInteractivePinchView != null) {
    copyCanvasToTempCanvas()
    drawCanvasTransformKeepingPreviousFrame(1, dx, dy)
    return
  }
  if (shouldUseClampedGpuPreview()) {
    copyCanvasToTempCanvas()
    drawClampedCanvasTransform(1, dx, dy)
    return
  }
  const ctx = canvasElement.getContext('2d')
  ctx.save()
  ctx.translate(dx, dy)
  ctx.drawImage(canvasElement, 0, 0)
  ctx.restore()
}

function onMouseUp(evt) {
  updateMousePos(evt)
  canvasElement.classList.remove('canvas-dragging')
  dragStart = null
  flushGpuInteractiveRedraw()
}

function updateMousePos(evt) {
  // スクロール、CSS 変形、端末の画素比を考慮し、クライアント座標と表示矩形から位置を求める。
  const [clientX, clientY] = _getClientCoordinatesFromEvent(evt)
  ;[lastX, lastY] = toGraphicsCoordinates(clientX, clientY)
}

function toGraphicsCoordinates(x, y) {
  // x,y はビューポート基準の client 座標。CSS やレイアウト差分を吸収するため、
  // bounding client rect を使ってキャンバスのピクセル座標へ変換する。
  const rect = canvasElement.getBoundingClientRect()
  const relX = x - rect.left
  const relY = y - rect.top
  const cw = rect.width || canvasElement.offsetWidth || 1
  const ch = rect.height || canvasElement.offsetHeight || 1
  return [(relX / cw) * canvasElement.width, (relY / ch) * canvasElement.height]
}

// 任意のキャンバス要素に対して使える変換版
function toGraphicsCoordinatesOnCanvas(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect()
  const relX = clientX - rect.left
  const relY = clientY - rect.top
  const cw = rect.width || canvas.offsetWidth || 1
  const ch = rect.height || canvas.offsetHeight || 1
  return [(relX / cw) * canvas.width, (relY / ch) * canvas.height]
}

function computeDetailInfoForCoordinate(reFxp, imFxp, isJulia) {
  if (isJulia) {
    if (isJuliaCanvasInteractionBlockedByBuddhabrot()) return null
    if (!juliaState.active || !juliaState.renderer) return null
    const re = reFxp.toNumber ? reFxp.toNumber() : 0
    const im = imFxp.toNumber ? 0 - imFxp.toNumber() : 0
    const [cReal, cImag] = juliaState.renderer.juliaCAt(re, im)
    const iterFn = _getIterFn()
    const maxIter = juliaState.renderer.max_iter ?? fractal.max_iter
    const bailout = _getOrbitBailout(juliaState.renderer)
    const { orbit } = _computeOrbitPoints(re, im, cReal, cImag, iterFn, () => [], maxIter, bailout)
    const iter = orbit.length - 1
    const zFinal = orbit[orbit.length - 1] || [re, im]
    return { re, im, reFxp, imFxp, iter, zFinal, cut: iter >= MAX_ORBIT_POINTS }
  } else {
    const re = reFxp.toNumber ? reFxp.toNumber() : 0
    const im = imFxp.toNumber ? 0 - imFxp.toNumber() : 0
    // z0 入力は軌道描画と同じ方法で読む（ユーザーが編集可能な値）
    const [z0Real, z0Imag] = _getZ0Inputs(re, im)
    const cReal = re
    const cImag = im
    let orbit
    const bailout = _getOrbitBailout(fractal)
    const iterFn = _getIterFn()
    ;({ orbit } = _computeOrbitPoints(
      z0Real,
      z0Imag,
      cReal,
      cImag,
      iterFn,
      () => [],
      fractal.max_iter,
      bailout,
    ))
    const iter = Math.min(fractal.max_iter, orbit.length - 1)
    const zFinal = orbit[orbit.length - 1] || [z0Real, z0Imag]
    return { re, im, reFxp, imFxp, iter, zFinal, cut: iter >= MAX_ORBIT_POINTS }
  }
}

function computeDetailInfoAtPoint(px, py, isJulia) {
  if (isJulia) {
    if (isJuliaCanvasInteractionBlockedByBuddhabrot()) return null
    if (!juliaState.active || !juliaState.renderer) return null
    const [reFxp, imFxp] = juliaState.renderer.canvas2complex(px, py)
    return computeDetailInfoForCoordinate(reFxp, imFxp, true)
  }
  const view = _getMainOrbitRenderView()
  const [reFxp, imFxp] = _canvas2complexForView(px, py, view.center, view.zoom, fractal.precision)
  return computeDetailInfoForCoordinate(reFxp, imFxp, false)
}

function computeCenterDetails(isJulia) {
  if (isJulia) {
    if (!juliaState.active || !juliaState.renderer || isJuliaCanvasInteractionBlockedByBuddhabrot()) return null
    const p = juliaState.renderer.precision
    return computeDetailInfoForCoordinate(
      juliaState.renderer.center[0].withScale(p),
      juliaState.renderer.center[1].withScale(p),
      true,
    )
  }
  const view = _getMainOrbitRenderView()
  return computeDetailInfoForCoordinate(view.center[0].withScale(fractal.precision), view.center[1].withScale(fractal.precision), false)
}

function formatDetailInfo(info) {
  function joinReIm(reStr, imStr) {
    // imStr に含まれる場合もある符号を正規化する。
    let sign = '+'
    let norm = imStr
    if (imStr.startsWith('-')) {
      sign = '-'
      norm = imStr.substring(1)
    }
    return `${reStr} ${sign} ${norm}i`
  }

  const z = info.zFinal
  let zStr = ''
  if (z) {
    const zr = formatFloatWithCoordPrecision(z[0])
    const zi = formatFloatWithCoordPrecision(z[1])
    zStr = joinReIm(zr, zi)
  }

  return `${t('iter: {iterations}', { iterations: `${info.cut ? '≥ ' : ''}${info.iter}` })}\nz: ${zStr}`
}

function showDetailPopup(text, isJulia = false) {
  const popup = isJulia ? juliaDetailPopup : detailPopup
  if (!popup) return
  popup.textContent = text
  popup.hidden = false
}

function hideDetailPopup(isJulia = null) {
  if (isJulia !== true && detailPopup) {
    detailPopup.hidden = true
    detailPopup.textContent = ''
  }
  if (isJulia !== false && juliaDetailPopup) {
    juliaDetailPopup.hidden = true
    juliaDetailPopup.textContent = ''
  }
}

function _getDetailCrosshairCanvas(isJulia) {
  return document.getElementById(isJulia ? 'julia-detail-crosshair-canvas' : 'detail-crosshair-canvas')
}

function _getDetailOwnerCanvas(isJulia) {
  return isJulia ? juliaCanvasElement : canvasElement
}

function _clearDetailCrosshairCanvas(isJulia) {
  const canvas = _getDetailCrosshairCanvas(isJulia)
  if (!canvas) return
  const ctx = canvas.getContext('2d')
  ctx.clearRect(0, 0, canvas.width, canvas.height)
}

function _clearDetailCrosshairs() {
  _clearDetailCrosshairCanvas(false)
  _clearDetailCrosshairCanvas(true)
}

function _shouldShowJuliaDetail() {
  return Boolean(juliaState.active && juliaState.renderer && !isJuliaCanvasInteractionBlockedByBuddhabrot())
}

function _canShowDetailReliably(isJulia) {
  const renderer = isJulia ? juliaState.renderer : { zoom: _getMainOrbitRenderView().zoom }
  return _canDrawOrbitReliably(renderer)
}

function _setDetailCenterDotVisibility(showMain, showJulia) {
  if (detailCenterDot) {
    detailCenterDot.hidden = !detailEnabled || !showMain || juliaState.active
  }
  if (juliaDetailCenterDot) {
    juliaDetailCenterDot.hidden = !detailEnabled || !showJulia
  }
}

function _renderDetailIndicator() {
  _clearDetailCrosshairs()
  if (!detailEnabled) {
    _setDetailCenterDotVisibility(false, false)
    hideDetailPopup()
    return
  }

  const showMain = _canShowDetailReliably(false)
  const showJulia = showMain && _shouldShowJuliaDetail() && _canShowDetailReliably(true)
  _setDetailCenterDotVisibility(showMain, showJulia)

  if (showMain) {
    if (!_showComputedCenterDetailPopup(false)) hideDetailPopup(false)
  } else {
    hideDetailPopup(false)
  }

  if (showJulia) {
    if (!_showComputedCenterDetailPopup(true)) hideDetailPopup(true)
  } else {
    hideDetailPopup(true)
  }
}

function clearAllDetailIndicators() {
  _setDetailCenterDotVisibility(false, false)
  _renderDetailIndicator()
}

function _showComputedCenterDetailPopup(isJulia) {
  const info = computeCenterDetails(isJulia)
  if (!info) return false
  showDetailPopup(formatDetailInfo(info), isJulia)
  return true
}

function initDetailsFeature() {
  detailPopup = document.getElementById('detail-popup') || null
  juliaDetailPopup = document.getElementById('julia-detail-popup') || null
  detailCenterDot = document.getElementById('detail-center-dot') || null
  juliaDetailCenterDot = document.getElementById('julia-detail-center-dot') || null
  const detailToggle = document.getElementById('detail-toggle')
  if (detailToggle) {
    detailToggle.addEventListener('change', (e) => {
      detailEnabled = e.target.checked
      if (!detailEnabled) {
        clearAllDetailIndicators()
      } else {
        _renderDetailIndicator()
      }
    })
  }
  _renderDetailIndicator()
}

// ピクセル差分（整数）を高精度 FxP の複素平面差分へ変換する旧説明。
// 現在は pixelDeltaToFxP を廃止し、applyPixelDeltaToCenter を使う。

function _canvas2complexForView(x, y, center, zoom, precision = fractal.precision, renderer = fractal) {
  x = Math.round(x)
  y = Math.round(y)
  const w = fxp.fromNumber(renderer.width, precision)
  const h = fxp.fromNumber(renderer.height, precision)
  const zoomFx = zoom.withScale(precision)
  const scale = zoomFx.multiply(w).divide(fxp.fromNumber(4, precision))
  const centerRe = center[0].withScale(precision)
  const centerIm = center[1].withScale(precision)
  try {
    if (scale.bigInt <= 0n) {
      return [centerRe, centerIm]
    }
  } catch (_e) {}
  const r = fxp
    .fromNumber(x, precision)
    .subtract(w.divide(fxp.fromNumber(2, precision)))
    .divide(scale)
  const i = fxp
    .fromNumber(y, precision)
    .subtract(h.divide(fxp.fromNumber(2, precision)))
    .divide(scale)
  return [r.add(centerRe), i.add(centerIm)]
}

function _centerAfterPixelDelta(center, zoom, dx, dy, precision = fractal.precision) {
  precision = Math.max(zoom.scale, precision)
  // サブピクセル移動はまれで影響も小さいため、まず整数ピクセルへ丸める。
  // 必要なら将来は有理数演算へ拡張できる。
  const dxInt = BigInt(Math.round(dx))
  const dyInt = BigInt(Math.round(dy))

  // scale_fx は canvas2complex と同じ定義
  const w_fx = fxp.fromNumber(fractal.width, precision)
  const scale_fx = zoom.withScale(precision).multiply(w_fx).divide(fxp.fromNumber(4, precision))

  const denom = scale_fx.bigInt // scale_fx * 2^precision を表す整数
  // 1 ピクセル差分を表現できる中心座標スケールを決める。
  // denom が 2^(S+P) より大きいと 1 ピクセルが 1 未満の中心単位になるため、
  // denom のビット長から必要な S' を見積もる。
  const denomBitLen = scale_fx.bigInt === 0n ? 1 : scale_fx.bigInt.toString(2).length
  const marginBits = 4 // 小さな余裕を設ける。
  const minS = Math.max(center[0].scale, Math.max(0, denomBitLen - precision - marginBits))

  const S = minS // 差分計算に使う中心座標のスケール
  const P = precision
  const shift = BigInt(S + P)

  function computeDeltaBig(pxInt) {
    const sign = pxInt < 0n ? -1n : 1n
    const absPx = pxInt < 0n ? -pxInt : pxInt
    // 分子は absPx * 2^(S+P)
    const numerator = absPx << shift
    // 丸めは (numerator + denom/2) / denom
    const rounded = (numerator + denom / 2n) / denom
    return rounded * sign
  }

  const deltaBigRe = computeDeltaBig(dxInt)
  const deltaBigIm = computeDeltaBig(dyInt)

  // キャンバスを右へ動かすと実部は減るため、中心の BigInt 値は減算で更新する
  // scale を S へ広げた場合は、現在の中心座標も先に S へそろえてから差し引く
  let curRe = center[0]
  let curIm = center[1]
  if (curRe.scale !== S) {
    curRe = curRe.withScale(S)
    curIm = curIm.withScale(S)
  }

  const newCenterRe = curRe.bigInt - deltaBigRe
  const newCenterIm = curIm.bigInt - deltaBigIm

  return [new fxp.FxP(newCenterRe, S, BigInt(S)), new fxp.FxP(newCenterIm, S, BigInt(S))]
}

function _zoomViewAroundCanvasPoint(center, zoom, factor, x, y, precision = fractal.precision, renderer = fractal) {
  const unchanged = { center, zoom, appliedFactor: 1, zoomChanged: false }
  const newZoom = scaledCanvasZoom(zoom, factor, precision, renderer.width, renderer.height)
  if (!newZoom) return unchanged
  const p = newZoom.scale
  const zoomFx = zoom.withScale(p)
  if (zoomFx.bigInt === newZoom.bigInt) return unchanged
  const ptr = _canvas2complexForView(x, y, center, zoomFx, p, renderer)
  const appliedFactor = newZoom.divide(zoomFx).toNumber()
  const reciprocal = 1 / appliedFactor
  if (!(appliedFactor > 0 && Number.isFinite(appliedFactor) && Number.isFinite(reciprocal))) return unchanged
  const invFactor = fxp.fromNumber(reciprocal, p)
  const nextCenter = ptr.map((value, axis) => value.subtract(value.subtract(center[axis].withScale(p)).multiply(invFactor)))
  if (!canRepresentZoom(newZoom, renderer.width, renderer.height, nextCenter)) return unchanged
  return { center: nextCenter, zoom: newZoom, appliedFactor, zoomChanged: true }
}

// BigInt 演算でピクセル差分を fractal.center へ直接反映する。
// 中心座標の整数表現の変化量を計算することで、ズームに対して非常に小さい
// 差分も失われにくくする。
function applyPixelDeltaToCenter(dx, dy) {
  fractal.setCenter(_centerAfterPixelDelta(fractal.center, fractal.zoom, dx, dy, fractal.precision))
}

let devicePixelBoxSize = null
let resizeRafId = null
let pendingResizeEntries = null
let lastAppliedCanvasSizeKey = ''
let lastKnownViewportWidth = typeof window !== 'undefined' ? window.innerWidth : 0
let lastKnownViewportHeight = typeof window !== 'undefined' ? window.innerHeight : 0
let lastKnownDevicePixelRatio = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1
let lastKnownScrollX = typeof window !== 'undefined' ? window.scrollX || 0 : 0
let lastKnownScrollY = typeof window !== 'undefined' ? window.scrollY || 0 : 0
let lastViewportScrollAt = 0
let canvasPixelResizeObserver = null
let devicePixelRatioQuery = null
let devicePixelRatioQueryHandler = null
const SCROLL_RESIZE_SUPPRESSION_MS = 350

function noteViewportScroll() {
  lastKnownScrollX = window.scrollX || 0
  lastKnownScrollY = window.scrollY || 0
  lastViewportScrollAt = Date.now()
}

function didViewportScrollRecently() {
  const scrollX = window.scrollX || 0
  const scrollY = window.scrollY || 0
  if (scrollX !== lastKnownScrollX || scrollY !== lastKnownScrollY) {
    lastKnownScrollX = scrollX
    lastKnownScrollY = scrollY
    lastViewportScrollAt = Date.now()
    return true
  }
  return Date.now() - lastViewportScrollAt < SCROLL_RESIZE_SUPPRESSION_MS
}

function shouldIgnoreScrollOnlyResize(entries) {
  if (isFullscreenActive()) return false
  const currentWidth = window.innerWidth
  const currentHeight = window.innerHeight
  const currentDevicePixelRatio = getWindowDevicePixelRatio()
  const widthChanged = currentWidth !== lastKnownViewportWidth
  const heightChanged = currentHeight !== lastKnownViewportHeight
  const devicePixelRatioChanged = currentDevicePixelRatio !== lastKnownDevicePixelRatio
  const hasObservedCanvasResize = entries && entries.length > 0
  if ((heightChanged || hasObservedCanvasResize) && !widthChanged && !devicePixelRatioChanged && didViewportScrollRecently()) {
    lastKnownViewportHeight = currentHeight
    lastKnownDevicePixelRatio = currentDevicePixelRatio
    return true
  }
  lastKnownViewportWidth = currentWidth
  lastKnownViewportHeight = currentHeight
  lastKnownDevicePixelRatio = currentDevicePixelRatio
  return false
}

function getDisplayPixelCanvasSize(canvas = canvasElement) {
  try {
    const rect = canvas.getBoundingClientRect()
    const cssWidth = rect.width || canvas.offsetWidth || 1
    const cssHeight = rect.height || canvas.offsetHeight || 1
    return [Math.max(1, Math.round(cssWidth)), Math.max(1, Math.round(cssHeight))]
  } catch (_e) {
    return [Math.max(1, Math.round(canvas?.offsetWidth || 1)), Math.max(1, Math.round(canvas?.offsetHeight || 1))]
  }
}

function getWindowDevicePixelRatio() {
  const dpr = window.devicePixelRatio || 1
  return Number.isFinite(dpr) && dpr > 0 ? dpr : 1
}

function differsFromDisplayPixels(width, height, displayWidth, displayHeight) {
  return Math.round(width) !== Math.round(displayWidth) || Math.round(height) !== Math.round(displayHeight)
}

function getDevicePixelContentBoxCanvasSize(entry) {
  try {
    const size = Array.isArray(entry?.devicePixelContentBoxSize)
      ? entry.devicePixelContentBoxSize[0]
      : entry?.devicePixelContentBoxSize
    const rawWidth = Number(size?.inlineSize)
    const rawHeight = Number(size?.blockSize)
    if (!Number.isFinite(rawWidth) || !Number.isFinite(rawHeight) || rawWidth <= 0 || rawHeight <= 0) return null
    const width = Math.max(1, Math.round(rawWidth))
    const height = Math.max(1, Math.round(rawHeight))
    const [displayWidth, displayHeight] = getDisplayPixelCanvasSize(canvasElement)
    if (!differsFromDisplayPixels(width, height, displayWidth, displayHeight)) return null
    return [width, height]
  } catch (_e) {
    return null
  }
}

function getDevicePixelRatioCanvasSize(canvas = canvasElement) {
  try {
    const dpr = getWindowDevicePixelRatio()
    if (dpr <= 1) return null
    const [displayWidth, displayHeight] = getDisplayPixelCanvasSize(canvas)
    const width = Math.max(1, Math.round(displayWidth * dpr))
    const height = Math.max(1, Math.round(displayHeight * dpr))
    if (!differsFromDisplayPixels(width, height, displayWidth, displayHeight)) return null
    return [width, height]
  } catch (_e) {
    return null
  }
}

function updateFullResToggleAvailability() {
  if (typeof fullResToggle !== 'undefined' && fullResToggle !== null) {
    fullResToggle.disabled = devicePixelBoxSize == null
  }
}

function fullResUsesPhysicalPixels() {
  return fullResToggle?.checked && devicePixelBoxSize != null
}

function getCanvasBufferSizeForDisplaySize(displayWidth, displayHeight) {
  const width = Math.max(1, Math.round(displayWidth))
  const height = Math.max(1, Math.round(displayHeight))
  if (!fullResUsesPhysicalPixels()) return [width, height]
  const dpr = getWindowDevicePixelRatio()
  const physicalWidth = Math.max(1, Math.round(width * dpr))
  const physicalHeight = Math.max(1, Math.round(height * dpr))
  if (!differsFromDisplayPixels(physicalWidth, physicalHeight, width, height)) return [width, height]
  return [physicalWidth, physicalHeight]
}

function syncDevicePixelRatioWatcher() {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return
  if (devicePixelRatioQuery && devicePixelRatioQueryHandler) {
    if (typeof devicePixelRatioQuery.removeEventListener === 'function') {
      devicePixelRatioQuery.removeEventListener('change', devicePixelRatioQueryHandler)
    } else if (typeof devicePixelRatioQuery.removeListener === 'function') {
      devicePixelRatioQuery.removeListener(devicePixelRatioQueryHandler)
    }
  }

  const dpr = getWindowDevicePixelRatio()
  lastKnownDevicePixelRatio = dpr
  devicePixelRatioQuery = window.matchMedia(`(resolution: ${dpr}dppx)`)
  devicePixelRatioQueryHandler = () => {
    syncDevicePixelRatioWatcher()
    scheduleResize()
  }

  if (typeof devicePixelRatioQuery.addEventListener === 'function') {
    devicePixelRatioQuery.addEventListener('change', devicePixelRatioQueryHandler)
  } else if (typeof devicePixelRatioQuery.addListener === 'function') {
    devicePixelRatioQuery.addListener(devicePixelRatioQueryHandler)
  }
}

function observeCanvasPixelSize() {
  if (typeof ResizeObserver === 'undefined' || canvasPixelResizeObserver) return
  canvasPixelResizeObserver = new ResizeObserver((entries) => {
    scheduleResize(entries)
  })
  try {
    canvasPixelResizeObserver.observe(canvasElement, { box: 'device-pixel-content-box' })
    if (!EMBEDDED_MODE) canvasPixelResizeObserver.observe(juliaCanvasElement, { box: 'device-pixel-content-box' })
  } catch (_e) {
    canvasPixelResizeObserver.observe(canvasElement)
    if (!EMBEDDED_MODE) canvasPixelResizeObserver.observe(juliaCanvasElement)
  }
}

function setStyleIfChanged(element, property, value) {
  if (!element) return false
  if (element.style[property] === value) return false
  element.style[property] = value
  return true
}

function setCanvasBufferSizeIfChanged(canvas, width, height, preservePixels = false) {
  if (!canvas) return false
  if (canvas.width === width && canvas.height === height) return false
  // バッファのサイズ変更で画面が消えるため、再描画が届くまで元の画像を表示する。
  let previousFrame = null
  if (preservePixels && canvas.width > 0 && canvas.height > 0) {
    previousFrame = document.createElement('canvas')
    previousFrame.width = canvas.width
    previousFrame.height = canvas.height
    previousFrame.getContext('2d').drawImage(canvas, 0, 0)
  }
  let changed = false
  if (canvas.width !== width) {
    canvas.width = width
    changed = true
  }
  if (canvas.height !== height) {
    canvas.height = height
    changed = true
  }
  if (previousFrame) {
    canvas.getContext('2d').drawImage(previousFrame, 0, 0, width, height)
  }
  return changed
}

function scheduleResize(entries) {
  pendingResizeEntries = entries || null
  if (resizeRafId != null) return
  resizeRafId = requestAnimationFrame(() => {
    resizeRafId = null
    const queuedEntries = pendingResizeEntries
    pendingResizeEntries = null
    onResize(queuedEntries)
  })
}

function onResize(entries) {
  if (shouldIgnoreScrollOnlyResize(entries)) return false

  devicePixelBoxSize = null
  if (entries && entries.length > 0) {
    const entry = entries.find((item) => item.target === canvasElement)
    devicePixelBoxSize = getDevicePixelContentBoxCanvasSize(entry)
  }
  if (devicePixelBoxSize == null) {
    devicePixelBoxSize = getDevicePixelRatioCanvasSize()
  }
  lastKnownDevicePixelRatio = getWindowDevicePixelRatio()
  updateFullResToggleAvailability()
  // 設定欄の開閉などで解像度が変わっても、次の結果まで表示中の画像を残す。
  return resizeToCanvasSize({
    preservePixels: true,
    keepStoppedBuddha: buddhaPreservedDisplay && !buddhaActive && !buddhaRenderPending && BuddhabrotState.isViewEnabled(),
  })
}

function refreshDevicePixelBoxSize() {
  devicePixelBoxSize = getDevicePixelRatioCanvasSize()
  updateFullResToggleAvailability()
}

function updateCanvasResolutionUi(width, height, scale) {
  if (EMBEDDED_MODE) return
  const dimensions = `${width} × ${height} px`
  if (canvasResolutionOutput.value !== dimensions) canvasResolutionOutput.value = dimensions

  // 警告は論理解像度で判定し、Hi DPI の描画画素数は縮小後の負荷と推奨倍率の計算に使う。
  const displayPixels = Math.max(window.innerWidth * window.innerHeight, screen.width * screen.height)
  const pixels = width * height
  const fullHd = 1920 * 1080
  const lower = Array.from(canvasScaleSelect.options, (option) => Number(option.value)).filter((value) => value < scale)
  if (canvasSizeWarningDismissed || displayPixels <= fullHd || !lower.length || (scale < 100 && pixels <= fullHd)) {
    canvasSizeWarning.hidden = true
    return
  }
  // 720p相当を目安に、選べる範囲で一番大きい倍率を勧める。
  const recommended = lower.find((value) => pixels * (value / scale) ** 2 <= 1280 * 720) ?? lower.at(-1)
  const text = t('Rendering on a large display may be slow. Click to reduce the canvas to {scale}%.', { scale: recommended })
  if (canvasSizeReduce.textContent !== text) canvasSizeReduce.textContent = text
  canvasSizeReduce.value = String(recommended)
  canvasSizeWarning.hidden = false
}

function refitBuddhabrotDensity(preserveEmpty) {
  const runner = buddhaRunner
  if (!runner?.densityR?.length) return
  try {
    const pal = runner.palette || buildPaletteFromId(DOM.buddha.palette.value)
    // 描画済みの密度を新しい寸法に合わせる。サンプリングは開始しない。
    drawBuddhaDensityChannels(runner.densityR, runner.densityG, runner.densityB,
      runner.width, runner.height, pal, runner.brightness, runner.gamma, false, undefined, preserveEmpty)
  } catch (e) {
    console.warn('Error fitting Buddhabrot density after resize:', e?.message ? e.message : e)
  }
}

function resizeToCanvasSize({ preservePixels = false, keepStoppedBuddha = false, enteringJulia = false, leavingJulia = false } = {}) {
  const mandelbrotDiv = document.getElementById('mandelbrot')
  const scale = EMBEDDED_MODE ? 100 : Number(canvasScaleSelect.value)
  mandelbrotDiv.classList.toggle('canvas-reduced', scale < 100)
  if (mandelbrotDiv.style.getPropertyValue('--canvas-scale') !== String(scale / 100)) {
    mandelbrotDiv.style.setProperty('--canvas-scale', String(scale / 100))
    // 変更前の ResizeObserver の寸法で一度大きく描画してしまうのを防ぐ。
    refreshDevicePixelBoxSize()
  }
  // バッファ寸法を変えたら必ず再描画する。Buddhabrot 停止直後に Julia を連続で切り替える場合も同様。
  invalidateAnimation()
  // Julia モード
  if (juliaState?.active) {
    // ── Julia プレビュー表示: Julia はメイン表示、MB は設定内のプレビューサイズ ──
    if (!EMBEDDED_MODE) {
      const juliaWrap = document.querySelector('.julia-canvas-wrap')
      const [juliaBufferWidth, juliaBufferHeight] = getCanvasBufferSizeForDisplaySize(
        juliaWrap.clientWidth,
        juliaWrap.clientHeight,
      )
      const jCanvas = document.getElementById('julia-canvas')
      let juliaCanvasChanged = false
      if (jCanvas && juliaState.renderer) {
        juliaCanvasChanged = setCanvasBufferSizeIfChanged(jCanvas, juliaBufferWidth, juliaBufferHeight, preservePixels)
        if (juliaCanvasChanged) juliaState.renderer.resized()
        // 初回の Julia 画像が届くまで、縮小前の元画像を表示する。
        if (enteringJulia) {
          jCanvas.getContext('2d').drawImage(canvasElement, 0, 0, juliaBufferWidth, juliaBufferHeight)
        }
      }

      // 設定欄の余白を除いたプレビューの実寸に合わせる。
      const mbWrap = document.getElementById('mandelbrot-canvas-wrap')
      const [mbW, mbH] = getCanvasBufferSizeForDisplaySize(mbWrap.clientWidth, mbWrap.clientHeight)
      const mainCanvasChanged = setCanvasBufferSizeIfChanged(canvasElement, mbW, mbH, preservePixels)
      if (enteringJulia && mainCanvasChanged) {
        // Julia 側に残した画像を縮小して、設定欄のプレビューにも使う。
        canvasElement.getContext('2d').drawImage(jCanvas, 0, 0, mbW, mbH)
      }
      const mainRendererSizeChanged = fractal.width !== canvasElement.width || fractal.height !== canvasElement.height
      if (mainCanvasChanged || mainRendererSizeChanged) {
        resizeTmpCanvas()
        fractal.resized()
      }

      updateCanvasResolutionUi(juliaBufferWidth, juliaBufferHeight, scale)
      showZoomFactor()
      const canvasSizeChanged = mainCanvasChanged || mainRendererSizeChanged || juliaCanvasChanged
      if (preservePixels && juliaCanvasChanged && BuddhabrotState.targetKind === 'julia' &&
        (buddhaActive || keepStoppedBuddha)) refitBuddhabrotDensity(true)
      if (canvasSizeChanged && !keepStoppedBuddha) redraw()
      else if (keepStoppedBuddha && (mainCanvasChanged || mainRendererSizeChanged)) fractal.render()
      return canvasSizeChanged
    }

    // 設定欄のない埋め込み表示は従来どおり上下に並べる。
    const availViewH = window.innerHeight
    const availW = window.innerWidth
    const canvasGap = 8 // 2 枚のキャンバスの間隔
    const naturalW = 800
    const naturalH = 600
    const naturalAspect = naturalW / naturalH

    const maxH = Math.max(100, Math.floor((availViewH - canvasGap) / 2))
    const maxW = availW

    // 縦横とも収まるよう等比で縮小する
    const scaleH = maxH / naturalH
    const scaleW = maxW / naturalW
    const fit = Math.min(1, scaleH, scaleW)
    const canvasH = Math.max(1, Math.round(naturalH * fit))
    const canvasW = Math.max(1, Math.round(naturalH * fit * naturalAspect))

    // 両方のキャンバス枠へ明示サイズを設定する。
    // flex:none にして、flex レイアウトによる上書きを防ぐ。
    const mbWrap = document.getElementById('mandelbrot-canvas-wrap')
    if (mbWrap) {
      setStyleIfChanged(mbWrap, 'width', `${canvasW}px`)
      setStyleIfChanged(mbWrap, 'height', `${canvasH}px`)
      setStyleIfChanged(mbWrap, 'flex', '0 0 auto')
    }
    const juliaWrap = document.querySelector('.julia-canvas-wrap')
    if (juliaWrap) {
      setStyleIfChanged(juliaWrap, 'width', `${canvasW}px`)
      setStyleIfChanged(juliaWrap, 'height', `${canvasH}px`)
      setStyleIfChanged(juliaWrap, 'flex', '0 0 auto')
    }

    // Hi DPI: CSS表示サイズ(canvasW/canvasH)は変えず、バッファを物理ピクセルに拡大する
    const [bufW, bufH] = getCanvasBufferSizeForDisplaySize(canvasW, canvasH)

    // メインキャンバスの実ピクセルサイズを設定する
    const mainCanvasChanged = setCanvasBufferSizeIfChanged(canvasElement, bufW, bufH, preservePixels)
    if (mainCanvasChanged) resizeTmpCanvas()

    // Julia キャンバスの実ピクセルサイズを設定する
    const jCanvas = document.getElementById('julia-canvas')
    let juliaCanvasChanged = false
    if (jCanvas && juliaState.renderer) {
      juliaCanvasChanged = setCanvasBufferSizeIfChanged(jCanvas, bufW, bufH, preservePixels)
      if (juliaCanvasChanged) juliaState.renderer.resized()
    }

    if (mainCanvasChanged) fractal.resized()

    // Buddhabrot 表示中は、その結果を描き直して見た目を保つ
    if (buddhaActive && buddhaRunner) {
      try {
        const pal = buddhaRunner.palette || buildPaletteFromId(document.getElementById('buddha-palette')?.value)
        drawBuddhaDensityChannels(
          buddhaRunner.densityR,
          buddhaRunner.densityG,
          buddhaRunner.densityB,
          buddhaRunner.width,
          buddhaRunner.height,
          pal,
          buddhaRunner.brightness,
          buddhaRunner.gamma,
        )
      } catch (_e) {}
      // Julia Buddhabrot が管理するのは Julia キャンバスだけ。メインのサイズ変更でも画像が消えるので、Buddhabrot 表示中でもメインの通常描画を再開する。
      if (mainCanvasChanged) fractal.render()
      showZoomFactor()
      return mainCanvasChanged || juliaCanvasChanged
    }

    showZoomFactor()
    const canvasSizeChanged = mainCanvasChanged || juliaCanvasChanged
    if (canvasSizeChanged) redraw()
    return canvasSizeChanged
  }

  // ── 通常モード ──────────────────────────────────────────
  const mbWrap = document.getElementById('mandelbrot-canvas-wrap')
  const isWideLayout = !usesMobileSettingsDrawerLayout()
  if (mandelbrotDiv) {
    if (isFullscreenActive()) {
      // Chrome native fullscreen では 100dvh / window.innerHeight が遷移直後に
      // 実際の fullscreen 要素より小さくなることがある。親 #main の実寸を
      // 使い、下端に未描画の帯を残さない。
      const fullscreenRoot = document.getElementById('main')
      const fullscreenWidth = Math.max(1, Math.round(fullscreenRoot?.clientWidth || window.innerWidth || 1))
      const fullscreenHeight = Math.max(1, Math.round(fullscreenRoot?.clientHeight || window.innerHeight || 1))
      setStyleIfChanged(mandelbrotDiv, 'height', `${fullscreenHeight}px`)
      setStyleIfChanged(mandelbrotDiv, 'width', `${fullscreenWidth}px`)
      setStyleIfChanged(mandelbrotDiv, 'flex', '0 0 auto')
    } else if (isWideLayout) {
      setStyleIfChanged(mandelbrotDiv, 'height', '')
      setStyleIfChanged(mandelbrotDiv, 'width', '')
      setStyleIfChanged(mandelbrotDiv, 'flex', '')
    } else {
      const targetWidth = Math.max(1, Math.round(mandelbrotDiv.clientWidth || canvasElement.offsetWidth || 1))
      setStyleIfChanged(mandelbrotDiv, 'height', `${Math.round((targetWidth * 3) / 4)}px`)
      setStyleIfChanged(mandelbrotDiv, 'width', '')
      setStyleIfChanged(mandelbrotDiv, 'flex', '')
    }
  }
  if (EMBEDDED_MODE && mbWrap) {
    setStyleIfChanged(mbWrap, 'width', '100%')
    setStyleIfChanged(mbWrap, 'height', '100%')
    setStyleIfChanged(mbWrap, 'flex', '1 1 auto')
  }

  let [width, height] = getDisplayPixelCanvasSize()

  if (devicePixelBoxSize == null && fullResToggle?.checked) {
    refreshDevicePixelBoxSize()
  }

  if (fullResUsesPhysicalPixels()) {
    ;[width, height] = devicePixelBoxSize
  }

  updateCanvasResolutionUi(width, height, scale)

  const sizeKey = `${width}x${height}|julia:${juliaState?.active ? 1 : 0}|fs:${isFullscreenActive() ? 1 : 0}|hidpi:${fullResUsesPhysicalPixels() ? 1 : 0}`
  if (!leavingJulia && lastAppliedCanvasSizeKey === sizeKey && canvasElement.width === width && canvasElement.height === height) {
    showZoomFactor()
    return false
  }
  lastAppliedCanvasSizeKey = sizeKey

  const mainCanvasChanged = setCanvasBufferSizeIfChanged(canvasElement, width, height, preservePixels)

  if (mainCanvasChanged) resizeTmpCanvas()
  if (keepStoppedBuddha) {
    // 停止時の密度から元の縦横比で描き、開閉を繰り返しても再拡大でぼかさない。
    if (preservePixels && mainCanvasChanged) refitBuddhabrotDensity(true)
    showZoomFactor()
    return mainCanvasChanged
  }
  // Chrome native fullscreen は fullscreenchange の後にも canvas の表示矩形を
  // 変更する。その変更でバッファが消えるため、古い密度を拡大するだけでは
  // 下端に未描画の帯が残る。最終サイズへの変更なら Buddhabrot 自体を作り直す。
  if (buddhaActive && buddhaRunner) {
    if (mainCanvasChanged && isFullscreenActive()) {
      scheduleFullscreenBuddhabrotResizeRedraw()
      showZoomFactor()
      return mainCanvasChanged
    }

    // サイズが変わらない通常の resize 通知では、進行中の density を維持する。
    // runner 内部バッファのサイズは変えず、既存 density を描き直して
    // アスペクト比を保ったままキャンバスへ合わせる。
    refitBuddhabrotDensity(preservePixels)
    // UI 表示だけ更新し、重い再描画は起こさない
    showZoomFactor()
    return mainCanvasChanged
  }

  if (mainCanvasChanged) fractal.resized()
  showZoomFactor()
  if (leavingJulia) {
    // 設定欄のプレビューを引き伸ばさず、通常表示の完成まで直前の Julia 画像を保つ。
    canvasElement.getContext('2d').drawImage(juliaCanvasElement, 0, 0, width, height)
    redraw(fractal.supersampling > 0, 0, { finalFrameOnly: true })
  } else if (mainCanvasChanged) {
    redraw()
  }
  return mainCanvasChanged
}

const ELEMENTS_WITH_FS_CLASS = ['mandelbrot', 'palette-canvas', 'settings', 'footer', 'menu-toggle']
let appFullscreenFallbackActive = false
let fullscreenBuddhaRestartGeneration = 0
let fullscreenBuddhaResizeRedrawGeneration = 0
let fullscreenBuddhaResizeRedrawRafId = null

function isFullscreenActive() {
  return document.fullscreenElement != null || appFullscreenFallbackActive
}

function scheduleFullscreenBuddhabrotResizeRedraw() {
  if (!isFullscreenActive() || !buddhaActive || !buddhaRunner) return
  const generation = ++fullscreenBuddhaResizeRedrawGeneration
  if (fullscreenBuddhaResizeRedrawRafId != null) {
    cancelAnimationFrame(fullscreenBuddhaResizeRedrawRafId)
  }
  fullscreenBuddhaResizeRedrawRafId = requestAnimationFrame(() => {
    fullscreenBuddhaResizeRedrawRafId = null
    requestAnimationFrame(() => {
      if (generation !== fullscreenBuddhaResizeRedrawGeneration || !isFullscreenActive()) return
      startBuddhaRender({ captureFractalImage: false, preserveSourceRender: juliaState.active }).catch((e) => {
        if (generation === fullscreenBuddhaResizeRedrawGeneration) {
          buddhaRenderPending = false
          console.warn('Could not redraw Buddhabrot after fullscreen canvas resize:', e?.message ? e.message : e)
        }
      })
    })
  })
}

function usesMobileSettingsDrawerLayout() {
  if (EMBEDDED_MODE || isFullscreenActive()) return false
  return getComputedStyle(document.getElementById('main')).flexDirection === 'column'
}

function applyFullscreenState() {
  // Canvas のバッファサイズ変更は内容を消去する。Buddhabrot を表示・計算中の
  // fullscreen 切替では、サイズ確定後に新しい解像度で描き直す。
  const restartBuddhabrot = buddhaRenderPending || hasVisibleOrRunningBuddhabrot()
  const restartGeneration = ++fullscreenBuddhaRestartGeneration
  const active = isFullscreenActive()
  const main = document.getElementById('main')
  main?.classList.toggle('fullscreen-fallback', appFullscreenFallbackActive)
  const label = t(active ? 'Exit fullscreen' : 'Fullscreen')
  DOM.fullScreenButton.title = label
  DOM.fullScreenButton.setAttribute('aria-label', label)
  for (const element of ELEMENTS_WITH_FS_CLASS) {
    document.getElementById(element)?.classList.toggle('fullscreen', active)
  }

  if (juliaState?.active) {
    requestAnimationFrame(() => {
      resizeToCanvasSize()
      redrawJulia()
      _refreshActiveOrbitOverlays()
    })
  }

  // Fullscreen API の切替ではブラウザが resize を発火するが、アプリ内全画面では
  // 必ずしも発火しないため、共通で次フレームにキャンバスを同期する。
  requestAnimationFrame(() => scheduleResize())

  // 全画面の出入り時は古いサイズの runner を止める。レイアウト確定後に
  // startBuddhaRender() で再開するため、View を無効化したまま黒画面にはしない。
  try {
    if (restartBuddhabrot) {
      // startBuddhaRender() の runner 作成前 await から古いジョブが再開しないようにする。
      buddhaRenderRequestGeneration++
      buddhaRenderPending = false
      stopAndClearBuddha(true)
      savedFractalImageData = null

      // fullscreenchange と resize の両方が発生するので、次の描画フレームまで
      // 待ってから現在の canvas 寸法を確定し、最後の切替だけを再描画する。
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          if (restartGeneration !== fullscreenBuddhaRestartGeneration) return
          resizeToCanvasSize()
          startBuddhaRender({ captureFractalImage: false, preserveSourceRender: juliaState.active }).catch((e) => {
            if (restartGeneration === fullscreenBuddhaRestartGeneration) {
              buddhaRenderPending = false
              console.warn('Could not redraw Buddhabrot after fullscreen change:', e?.message ? e.message : e)
            }
          })
        })
      })
    }
  } catch (e) {
    console.warn('Error restarting Buddhabrot after fullscreen change:', e?.message ? e.message : e)
  }
}

function enterAppFullscreenFallback() {
  if (appFullscreenFallbackActive) return
  appFullscreenFallbackActive = true
  applyFullscreenState()
}

function exitAppFullscreenFallback() {
  if (!appFullscreenFallbackActive) return
  appFullscreenFallbackActive = false
  applyFullscreenState()
}

function toggleFullScreen() {
  if (appFullscreenFallbackActive) {
    exitAppFullscreenFallback()
    return
  }
  if (document.fullscreenElement) {
    try {
      const exit = document.exitFullscreen()
      exit?.catch((e) => console.warn('Error exiting fullscreen:', e?.message ? e.message : e))
    } catch (e) {
      console.warn('Error exiting fullscreen:', e?.message ? e.message : e)
    }
    return
  }

  const main = document.getElementById('main')
  if (!main?.requestFullscreen) {
    enterAppFullscreenFallback()
    return
  }

  try {
    const request = main.requestFullscreen()
    if (request?.catch) {
      request.catch((e) => {
        console.warn('Native fullscreen unavailable; using in-app fullscreen:', e?.message ? e.message : e)
        enterAppFullscreenFallback()
      })
    }
  } catch (e) {
    console.warn('Native fullscreen unavailable; using in-app fullscreen:', e?.message ? e.message : e)
    enterAppFullscreenFallback()
  }
}

function resizeTmpCanvas() {
  tempCanvas.width = canvasElement.width
  tempCanvas.height = canvasElement.height
}

// Bootstrap は backdrop を body 直下へ追加する。#main が fullscreen の最上位
// レイヤーになると、body 側 backdrop がモーダルより前面に残り、iOS では暗く
// 操作不能になるため、fullscreen 中は backdrop も #main の同一レイヤーへ置く。
function keepModalBackdropInFullscreenLayer() {
  const main = document.getElementById('main')
  const backdrop = document.querySelector('.modal-backdrop')
  if (!isFullscreenActive() || !main || !backdrop || backdrop.parentElement === main) return
  main.appendChild(backdrop)
}

function initFullscreenModalBackdrops() {
  for (const modal of document.querySelectorAll('.modal')) {
    modal.addEventListener('show.bs.modal', () => {
      requestAnimationFrame(keepModalBackdropInFullscreenLayer)
    })
    modal.addEventListener('shown.bs.modal', keepModalBackdropInFullscreenLayer)
  }
}

// 選択中のフラクタル種別に応じて GPU オプション表示を調整する
function updateGpuVisibility(_selectedType) {
  const parent = DOM.gpuToggle?.parentElement
  if (!parent) return
  // 現在は 'mandelbrot' と 'custom' の両方で GPU を使える
  parent.style.display = ''
}

// 指定されたフラクタル種別に対して、メイン GPU トグルの状態を整える。
// 現在はすべてのフラクタル種別で GPU を有効にできる。
function enforceMainGpuState(_selectedType) {
  const mainGpu = document.getElementById('gpu')
  if (!mainGpu) return
  // WebGPU が使えるなら、すべてのフラクタル種別で GPU を有効にする
  if (typeof navigator !== 'undefined' && 'gpu' in navigator) {
    mainGpu.disabled = false
  }
}

let lastTouchDistance = null
let lastTouchCenter = null

function initListeners() {
  initFullscreenModalBackdrops()
  initNativeCanvasSave(canvasElement)
  if (juliaCanvasElement) initNativeCanvasSave(juliaCanvasElement)
  addEventListener('fullscreenchange', (_event) => {
    applyFullscreenState()
  })

  // Julia モードではメインキャンバスサイズを JS で明示設定するため、
  // window / visualViewport 由来の変化を拾う。
  let _juliaResizeTimer = null
  window.addEventListener('resize', () => {
    clearTimeout(_juliaResizeTimer)
    _juliaResizeTimer = setTimeout(() => {
      const currentWidth = window.innerWidth
      const currentHeight = window.innerHeight
      const currentDevicePixelRatio = getWindowDevicePixelRatio()
      const widthChanged = currentWidth !== lastKnownViewportWidth
      const heightChanged = currentHeight !== lastKnownViewportHeight
      const devicePixelRatioChanged = currentDevicePixelRatio !== lastKnownDevicePixelRatio
      if (
        !isFullscreenActive() &&
        !widthChanged &&
        !devicePixelRatioChanged &&
        heightChanged &&
        didViewportScrollRecently()
      ) {
        lastKnownViewportHeight = currentHeight
        return
      }
      lastKnownViewportWidth = currentWidth
      lastKnownViewportHeight = currentHeight
      lastKnownDevicePixelRatio = currentDevicePixelRatio
      if (!widthChanged && !devicePixelRatioChanged && !juliaState?.active && !isFullscreenActive()) return
      scheduleResize()
    }, 60)
  })
  window.addEventListener('orientationchange', () => {
    scheduleResize()
  })
  window.visualViewport?.addEventListener('resize', () => {
    if (!juliaState?.active && !isFullscreenActive()) return
    if (!isFullscreenActive() && didViewportScrollRecently()) return
    scheduleResize()
  })
  window.addEventListener('scroll', noteViewportScroll, { passive: true })
  window.visualViewport?.addEventListener('scroll', noteViewportScroll, { passive: true })
  observeCanvasPixelSize()
  syncDevicePixelRatioWatcher()

  initRealtimeBuddhaDrag(canvasElement, 'main')
  if (juliaCanvasElement) initRealtimeBuddhaDrag(juliaCanvasElement, 'julia')
  window.addEventListener('blur', finishRealtimeBuddhaDrag)
  const clearDragCursors = (event) => {
    if (event.type !== 'blur' && realtimeBuddhaDrag?.pointers.size > 1) return
    canvasElement.classList.remove('canvas-dragging')
    juliaCanvasElement?.classList.remove('canvas-dragging')
  }
  window.addEventListener('pointerup', clearDragCursors, { capture: true })
  window.addEventListener('pointercancel', clearDragCursors, { capture: true })
  window.addEventListener('blur', clearDragCursors)

  addCanvasInteractionListener(canvasElement, 'mousedown', onMouseDown)
  addCanvasInteractionListener(canvasElement, 'mousemove', onMouseMove)
  addCanvasInteractionListener(canvasElement, 'mouseup', onMouseUp)
  canvasElement.addEventListener('mouseleave', () => {
    canvasElement.style.cursor = ''
    mainOrbitHoverActive = false
    if (orbitDrawEnabled) {
      if (pinnedOrbit) {
        try {
          drawOrbitOnCanvasAtComplex(
            pinnedOrbit.re,
            pinnedOrbit.im,
            null,
            null,
            pinnedOrbit.reFxp || null,
            pinnedOrbit.imFxp || null,
          )
        } catch (_) {}
      } else {
        clearOrbitCanvas()
      }
    }
  })
  addCanvasInteractionListener(canvasElement, 'click', (evt) => {
    if (Date.now() < suppressOrbitClickUntil) return
    if (!orbitDrawEnabled || _orbitPinDragged) return
    _togglePinnedOrbitAtClient(evt.clientX, evt.clientY)
  })

  addCanvasInteractionListener(canvasElement, 'wheel', handleScroll, {
    passive: false,
  })

  // Julia キャンバス用の独立スクロールズーム
  if (juliaCanvasElement) {
    addCanvasInteractionListener(juliaCanvasElement, 'wheel', handleJuliaScroll, {
      passive: false,
    })
    addCanvasInteractionListener(juliaCanvasElement, 'mousedown', onJuliaMouseDown)
    addCanvasInteractionListener(juliaCanvasElement, 'mousemove', onJuliaMouseMove)
    addCanvasInteractionListener(juliaCanvasElement, 'mouseup', onJuliaMouseUp)
    juliaCanvasElement.addEventListener('mouseleave', () => {
      if (juliaCanvasElement) juliaCanvasElement.style.cursor = ''
      juliaOrbitHoverActive = false
      onJuliaMouseUp()
      if (orbitDrawEnabled) {
        if (juliaPinnedOrbit) {
          try {
            drawOrbitOnJuliaCanvasAtComplex(juliaPinnedOrbit.re, juliaPinnedOrbit.im, null, null, juliaPinnedOrbit.point)
          } catch (_) {}
        } else {
          clearJuliaOrbitCanvas()
        }
      }
    })
    addCanvasInteractionListener(juliaCanvasElement, 'click', (evt) => {
      if (Date.now() < suppressJuliaOrbitClickUntil) return
      if (isJuliaCanvasInteractionBlockedByBuddhabrot()) return
      if (!orbitDrawEnabled || _juliaPinDragged || !juliaState.active) return
      _togglePinnedJuliaOrbitAtClient(evt.clientX, evt.clientY)
    })
    addCanvasInteractionListener(
      juliaCanvasElement,
      'touchstart',
      (evt) => {
        if (!juliaState.active || !juliaState.renderer) return
        if (isJuliaCanvasInteractionBlockedByBuddhabrot()) {
          if (evt.cancelable) evt.preventDefault()
          onJuliaMouseUp()
          juliaLastTouchDistance = null
          juliaLastTouchCenter = null
          juliaOrbitTouchTapCandidate = false
          return
        }
        if (evt.cancelable) evt.preventDefault()
        if (evt.touches.length === 1) {
          juliaOrbitTouchTapCandidate = true
          _juliaPinDragged = false
          juliaDragStart = _juliaCanvasCoordsFromClient(evt.touches[0].clientX, evt.touches[0].clientY)
          juliaLastTouchDistance = null
          juliaLastTouchCenter = null
        }
        if (evt.touches.length === 2) {
          juliaOrbitTouchTapCandidate = false
          juliaDragStart = null
          juliaLastTouchDistance = Math.hypot(
            evt.touches[0].pageX - evt.touches[1].pageX,
            evt.touches[0].pageY - evt.touches[1].pageY,
          )
          juliaLastTouchCenter = [
            (evt.touches[0].clientX + evt.touches[1].clientX) / 2,
            (evt.touches[0].clientY + evt.touches[1].clientY) / 2,
          ]
        }
      },
      { passive: false },
    )
    addCanvasInteractionListener(
      juliaCanvasElement,
      'touchmove',
      (evt) => {
        if (!juliaState.active || !juliaState.renderer) return
        if (isJuliaCanvasInteractionBlockedByBuddhabrot()) {
          if (evt.cancelable) evt.preventDefault()
          onJuliaMouseUp()
          juliaLastTouchDistance = null
          juliaLastTouchCenter = null
          juliaOrbitTouchTapCandidate = false
          return
        }
        if (evt.cancelable) evt.preventDefault()

        if (evt.touches.length === 1 && juliaDragStart) {
          const renderer = juliaState.renderer
          const [x, y] = _juliaCanvasCoordsFromClient(evt.touches[0].clientX, evt.touches[0].clientY)
          const dx = x - juliaDragStart[0]
          const dy = y - juliaDragStart[1]
          if (dx !== 0 || dy !== 0) invalidateJuliaBuddhabrotView()
          if (detailEnabled) _renderDetailIndicator()

          const p = renderer.precision
          const w_fx = fxp.fromNumber(renderer.width, p)
          const scale_fx = renderer.zoom.withScale(p).multiply(w_fx).divide(fxp.fromNumber(4, p))
          const dxFx = fxp.fromNumber(-dx, p).divide(scale_fx)
          const dyFx = fxp.fromNumber(-dy, p).divide(scale_fx)

          renderer.center = [renderer.center[0].withScale(p).add(dxFx), renderer.center[1].withScale(p).add(dyFx)]

          renderer.previewTransform(1, dx, dy, { drag: true })

          juliaDragStart = [x, y]
          _juliaPinDragged = true
          redrawJulia({ canvasInteractionAt: Date.now() })
          _refreshActiveOrbitOverlays()
          return
        }

        if (evt.touches.length === 2) {
          juliaOrbitTouchTapCandidate = false
          const newTouchDistance = Math.hypot(
            evt.touches[0].pageX - evt.touches[1].pageX,
            evt.touches[0].pageY - evt.touches[1].pageY,
          )
          const newTouchCenter = [
            (evt.touches[0].clientX + evt.touches[1].clientX) / 2,
            (evt.touches[0].clientY + evt.touches[1].clientY) / 2,
          ]
          if (!juliaLastTouchDistance || !juliaLastTouchCenter) {
            juliaLastTouchDistance = newTouchDistance
            juliaLastTouchCenter = newTouchCenter
            return
          }

          const factor = newTouchDistance / juliaLastTouchDistance
          const renderer = juliaState.renderer
          const p = renderer.precision
          const [lastCenterX, lastCenterY] = _juliaCanvasCoordsFromClient(juliaLastTouchCenter[0], juliaLastTouchCenter[1])
          const [newCenterX, newCenterY] = _juliaCanvasCoordsFromClient(newTouchCenter[0], newTouchCenter[1])
          const dx = newCenterX - lastCenterX
          const dy = newCenterY - lastCenterY
          const hasPan = dx !== 0 || dy !== 0
          const w_fx = fxp.fromNumber(renderer.width, p)
          const scale_fx = renderer.zoom.withScale(p).multiply(w_fx).divide(fxp.fromNumber(4, p))
          const dxFx = fxp.fromNumber(-dx, p).divide(scale_fx)
          const dyFx = fxp.fromNumber(-dy, p).divide(scale_fx)
          renderer.center = [renderer.center[0].withScale(p).add(dxFx), renderer.center[1].withScale(p).add(dyFx)]

          const view = _zoomViewAroundCanvasPoint(
            renderer.center, renderer.zoom, factor, newCenterX, newCenterY, p, renderer,
          )
          if (!view.zoomChanged && !hasPan) {
            juliaLastTouchDistance = newTouchDistance
            juliaLastTouchCenter = newTouchCenter
            return
          }
          invalidateJuliaBuddhabrotView()
          if (detailEnabled) _renderDetailIndicator()
          renderer.setZoom(view.zoom)
          renderer.center = view.center.map(value => value.withScale(renderer.precision))

          // 中心の平行移動を先に行い、次に新しいピンチ中心まわりで拡大する。
          const appliedFactor = view.appliedFactor
          renderer.previewTransform(appliedFactor,
            appliedFactor * dx + (1 - appliedFactor) * newCenterX,
            appliedFactor * dy + (1 - appliedFactor) * newCenterY)
          redrawJulia({ canvasInteractionAt: Date.now() })
          _refreshActiveOrbitOverlays()
          juliaLastTouchDistance = newTouchDistance
          juliaLastTouchCenter = newTouchCenter
        }
      },
      { passive: false },
    )
    addCanvasInteractionListener(juliaCanvasElement, 'touchend', (evt) => {
      if (isJuliaCanvasInteractionBlockedByBuddhabrot()) {
        onJuliaMouseUp()
        juliaLastTouchDistance = null
        juliaLastTouchCenter = null
        juliaOrbitTouchTapCandidate = false
        return
      }
      const touch = juliaOrbitTouchTapCandidate && evt.changedTouches?.length === 1 ? evt.changedTouches[0] : null
      onJuliaMouseUp()
      juliaLastTouchDistance = null
      juliaLastTouchCenter = null
      juliaOrbitTouchTapCandidate = false
      if (orbitDrawEnabled && touch && !_juliaPinDragged && juliaState.active) {
        suppressJuliaOrbitClickUntil = Date.now() + TOUCH_CLICK_SUPPRESS_MS
        _togglePinnedJuliaOrbitAtClient(touch.clientX, touch.clientY)
      }
      if (detailEnabled) _renderDetailIndicator()
    })
    addCanvasInteractionListener(juliaCanvasElement, 'touchcancel', () => {
      onJuliaMouseUp()
      juliaLastTouchDistance = null
      juliaLastTouchCenter = null
      juliaOrbitTouchTapCandidate = false
    })
  }

  addCanvasInteractionListener(
    canvasElement,
    'touchstart',
    (evt) => {
      if (evt.cancelable && evt.touches.length >= 1) evt.preventDefault()
      if (evt.touches.length === 1) {
        orbitTouchTapCandidate = true
        orbitTouchStart = [evt.touches[0].clientX, evt.touches[0].clientY]
        onMouseDown(evt)
      }
      if (evt.touches.length === 2) {
        orbitTouchTapCandidate = false
        orbitTouchStart = null
        lastTouchDistance = Math.hypot(
          evt.touches[0].pageX - evt.touches[1].pageX,
          evt.touches[0].pageY - evt.touches[1].pageY,
        )
        lastTouchCenter = [
          (evt.touches[0].clientX + evt.touches[1].clientX) / 2,
          (evt.touches[0].clientY + evt.touches[1].clientY) / 2,
        ]
      }
    },
    { passive: false },
  )
  addCanvasInteractionListener(
    canvasElement,
    'touchmove',
    (evt) => {
      if (evt.touches.length === 1) {
        if (evt.cancelable && document.fullscreenElement == null) evt.preventDefault()
        // タッチ中は hover 軌道を描かず、移動を検知した時点でタップ固定の候補から外す。
        // これにより、未固定の状態からパンを始めても開始点の軌道が残らない。
        const touch = evt.touches[0]
        if (
          orbitTouchTapCandidate &&
          orbitTouchStart &&
          (touch.clientX !== orbitTouchStart[0] || touch.clientY !== orbitTouchStart[1])
        ) {
          orbitTouchTapCandidate = false
        }
        onMouseMove(evt)
        if (document.fullscreenElement != null) {
          // 全画面の終了にも使われるため、全画面中は既定の動作を抑止しない。
        }
      }
      if (evt.touches.length === 2) {
        orbitTouchTapCandidate = false
        orbitTouchStart = null
        if (evt.cancelable && document.fullscreenElement == null) evt.preventDefault()
        // Buddhabrot 表示中、またはトグルがオンならピンチ操作を無視する
        if (isMainCanvasInteractionBlockedByBuddhabrot()) {
          // 次のジェスチャーが乱れないよう、基準距離と中心だけは更新する
          lastTouchDistance = Math.hypot(
            evt.touches[0].pageX - evt.touches[1].pageX,
            evt.touches[0].pageY - evt.touches[1].pageY,
          )
          lastTouchCenter = [
            (evt.touches[0].clientX + evt.touches[1].clientX) / 2,
            (evt.touches[0].clientY + evt.touches[1].clientY) / 2,
          ]
          return
        }
        const newTouchDistance = Math.hypot(
          evt.touches[0].pageX - evt.touches[1].pageX,
          evt.touches[0].pageY - evt.touches[1].pageY,
        )
        const newTouchCenter = [
          (evt.touches[0].pageX + evt.touches[1].pageX) / 2,
          (evt.touches[0].pageY + evt.touches[1].pageY) / 2,
        ]
        const factor = newTouchDistance / lastTouchDistance

        ;[lastX, lastY] = toGraphicsCoordinates(newTouchCenter[0], newTouchCenter[1])
        const [newX, newY] = toGraphicsCoordinates(lastTouchCenter[0], lastTouchCenter[1])

        // 2 本指の中心移動量に合わせてキャンバスをパンする
        const dx = lastX - newX
        const dy = lastY - newY

        // ピンチは GPU の対話描画経路では zoomWithFactor() を通らない。
        // View を OFF にした後でも、表示位置や倍率を変えた時点で復元対象を
        // 無効にしておかないと、Buddhabrot View が再び有効のまま残ってしまう。
        if (!isBuddhabrotViewShownOnJulia() && (dx !== 0 || dy !== 0 || factor !== 1)) {
          invalidateJuliaBuddhabrotView({ clearVisible: true })
          buddhaLockedByFractalChange = true
          buddhaPreservedDisplay = false
          selectNormalBuddhabrotSource({ keepPreviousImage: true })
          savedFractalImageData = null
        }

        const deferPinchRedraw = isMainRenderGpuPath()
        if (deferPinchRedraw) {
          if (detailEnabled) _renderDetailIndicator()
          const pendingView = ensurePendingInteractivePinchView()
          pendingView.center = _centerAfterPixelDelta(pendingView.center, pendingView.zoom, dx, dy, fractal.precision)
          const zoomedPendingView = _zoomViewAroundCanvasPoint(
            pendingView.center,
            pendingView.zoom,
            factor,
            lastX,
            lastY,
            fractal.precision,
          )
          if (!zoomedPendingView.zoomChanged) {
            lastTouchDistance = newTouchDistance
            lastTouchCenter = newTouchCenter
            return
          }
          pendingInteractivePinchView = {
            center: zoomedPendingView.center,
            zoom: zoomedPendingView.zoom,
          }
          trackPendingInteractivePanTransform(dx, dy)
          panCanvas(dx, dy)
          trackPendingInteractiveScaleTransform(zoomedPendingView.appliedFactor, lastX, lastY)
          scaleCanvas(zoomedPendingView.appliedFactor, lastX, lastY)
          scheduleGpuInteractiveRedraw()
          _refreshActiveOrbitOverlays()
        } else {
          applyPixelDeltaToCenter(dx, dy)
          panCanvas(dx, dy)
          zoomWithFactor(factor, 0, { gesture: true })
        }
        lastTouchDistance = newTouchDistance
        lastTouchCenter = newTouchCenter
      }
    },
    { passive: false },
  )
  addCanvasInteractionListener(canvasElement, 'touchend', (evt) => {
    const touch = orbitTouchTapCandidate && evt.changedTouches?.length === 1 ? evt.changedTouches[0] : null
    onMouseUp(evt)
    lastTouchDistance = null
    lastTouchCenter = null
    flushGpuInteractiveRedraw()
    orbitTouchTapCandidate = false
    orbitTouchStart = null
    if (orbitDrawEnabled && touch && !_orbitPinDragged) {
      suppressOrbitClickUntil = Date.now() + TOUCH_CLICK_SUPPRESS_MS
      _togglePinnedOrbitAtClient(touch.clientX, touch.clientY)
    }
    if (detailEnabled) _renderDetailIndicator()
    // evt.preventDefault()
  })
  addCanvasInteractionListener(canvasElement, 'touchcancel', () => {
    dragStart = null
    lastTouchDistance = null
    lastTouchCenter = null
    orbitTouchTapCandidate = false
    orbitTouchStart = null
    flushGpuInteractiveRedraw()
  })

  DOM.iterations.addEventListener('change', (event) => {
    // 「1e100」のような指数表記も受け付ける。
    const changed = setIterations(Number(event.target.value))
    if (changed && !BuddhabrotState.isViewEnabled()) {
      redraw()
      if (juliaState.active && !isJuliaCanvasInteractionBlockedByBuddhabrot()) syncJuliaRendererSettingsFromMain()
    }
  })
  // 詳細ポップアップ機能を初期化する（トグルとホバー追跡）
  initDetailsFeature()

  DOM.smoothToggle.addEventListener('change', (event) => {
    const previousBailout = _getOrbitBailout()
    fractal.smooth = event.target.checked
    if (juliaState.renderer) juliaState.renderer.smooth = event.target.checked
    if (_getOrbitBailout() !== previousBailout) _clearPinnedOrbits()
    redraw()
  })
  DOM.supersamplingToggle.addEventListener('change', (event) => {
    fractal.supersampling = parseInt(event.target.value, 10)
    // Stop 後も Buddhabrot の表示保持中は通常描画へ切り替えない。
    // ここで redraw(true) すると保持画像・runner を破棄し、停止中 GPU の
    // 非同期読み戻しと競合して縮小した古いフレームが重なる。
    if (!buddhaActive && !buddhaPreservedDisplay) redraw(true) // supersampling 切替時はキャッシュも更新する
  })
  // 不要な再描画を避けるため、最後に適用した反復式を覚えておく
  lastIterationFunctionValue = DOM.iterationFunctionInput ? DOM.iterationFunctionInput.value : ''

  DOM.fractalTypeSelect.addEventListener('change', (event) => {
    // プリセット選択なら、その値を先に反映する
    // （反復式、z0、fractalType、座標）
    const p = functionPresets[parseInt(event.target.value.split(':')[1], 10)]
    const selectedType = p?.fractalType ? p.fractalType : 'custom'

    const sel = event.target.selectedOptions
      ? event.target.selectedOptions[0]
      : event.target.options[event.target.selectedIndex]
    if (sel && sel.dataset && sel.dataset.presetIndex != null) {
      const idx = parseInt(sel.dataset.presetIndex, 10)
      const preset = functionPresets[idx]
      if (preset) {
        applyPresetFormula(preset, event.target.value, selectedType)
        if (preset.palette && paletteComponent.palette.id === 'mandelbrot') {
          paletteComponent.setPalette(palette.getPalette(preset.palette))
          fractal.initPallete(false)
        }

        // custom 以外のプリセット、またはプリセットで反復式を置き換えたときは、
        // 反復式エラー表示を消す。
        if (selectedType !== 'custom') {
          setIterationFunctionLabelError(false)
        }

        // z0 があれば反映し、なければ 0 を使う
        const z0RealInput = document.getElementById('z0-real')
        const z0ImagInput = document.getElementById('z0-imag')
        const z0RealValue = preset.z0Real !== undefined ? preset.z0Real : 0
        const z0ImagValue = preset.z0Imag !== undefined ? preset.z0Imag : 0

        if (z0RealInput) z0RealInput.value = String(z0RealValue)
        if (z0ImagInput) z0ImagInput.value = String(z0ImagValue)

        try {
          fractal.z0Real = z0RealValue
          fractal.z0Imag = z0ImagValue
        } catch (e) {
          console.warn('Could not apply preset z0 to fractal', e)
        }

        fractal.setCenter(getPresetCenter(preset))
      }
    }

    syncZ0Controls()
    // GPU オプションの見え方も更新する
    updateGpuVisibility(fractal.fractalType)

    // WebGPU が使えるなら、すべてのフラクタル種別で GPU トグルを有効にする
    try {
      const mainGpu = document.getElementById('gpu')
      if (mainGpu && typeof navigator !== 'undefined' && 'gpu' in navigator) {
        mainGpu.disabled = false
      }
    } catch (e) {
      console.warn('Error updating main GPU toggle on fractalType change:', e?.message ? e.message : e)
    }

    // フラクタル種別変更時は既定の表示へ戻す
    fractal.setZoom(getInitialFractalZoom(fractal.precision, p?.zoom))
    // 描画タスクには種別と反復式が含まれ、redraw() が前のジョブを取り消す。
    // ここで Worker を作り直す必要はないため、読み込み済みの Worker を使い回す。
    _clearPinnedOrbits()
    redraw(true) // フラクタル種別変更時はキャッシュも更新する
    lastIterationFunctionValue = DOM.iterationFunctionInput ? DOM.iterationFunctionInput.value : ''
    // ユーザーが明示的に種別を変えたので、Buddha トグルをロックし、
    // ユーザーが再開するまで再有効化されないようにする。
    try {
      buddhaLockedByFractalChange = true
      selectNormalBuddhabrotSource({ keepPreviousImage: true })
    } catch (e) {
      console.warn('Error locking buddha toggle on fractalType change:', e?.message ? e.message : e)
    }
    // custom 以外へ変わったら、以前の反復式エラー表示を消して UI を戻す
    if (selectedType !== 'custom') {
      setIterationFunctionLabelError(false)
    }
    // 現在の反復式を再検証し、有効ならエラー表示を消す。
    // 以前の検証結果や worker エラーが残っていても、現状が正しければ戻す。
    try {
      const currVal = DOM.iterationFunctionInput ? DOM.iterationFunctionInput.value : ''
      let validationError = null
      try {
        compileIterationFunction(currVal)
      } catch (err) {
        validationError = err
      }
      if (!validationError) {
        setIterationFunctionLabelError(false)
        try {
          fractal?.shownErrors?.clear()
        } catch (_e) {
          // 致命的ではないので無視する
        }
      }
    } catch (e) {
      console.warn('Error validating iteration function on fractalType change:', e)
    }
  })

  const applyIterationFunction = async (value) => {
    // 前後の空白を除いて同じ値なら何もしない
    try {
      const newNormalized = String(value ?? '').trim()
      const currNormalized = String(fractal.iterationFunction ?? '').trim()
      if (newNormalized === currNormalized) {
        // 連続発火を避けるため、記録値だけ同期して終える
        lastIterationFunctionValue = value
        return
      }
    } catch (_e) {
      // 正規化に失敗しても、そのまま検証処理へ進む
    }
    // blur/change の時点で即時フィードバックできるよう、
    // クライアント側で式を検証する。
    let validationError = null
    try {
      compileIterationFunction(value)
    } catch (e) {
      validationError = e
    }

    fractal.iterationFunction = value
    fractal.fractalType = 'custom'
    DOM.fractalTypeSelect.value = 'preset:-1'
    fractal.dataPresetIndex = 'preset:-1'

    // 反復式を変えたのでエラー履歴を消す
    fractal.shownErrors.clear()
    // クライアント側検証で失敗したら、すぐにエラー表示へする
    if (validationError) {
      setIterationFunctionLabelError(true)
      // worker エラー表示と揃えるため、shownErrors にも積む
      fractal.shownErrors.add(validationError.message || String(validationError))
    } else {
      setIterationFunctionLabelError(false)
    }

    // 以前は custom 関数で GPU を強制オフにしていたが、現在はトグル状態を変更しない。

    // redraw() が古いジョブを無効化するため、Worker は再生成せず使い回す。
    _clearPinnedOrbits()
    redraw(true) // 反復式変更時はキャッシュも更新する

    // 次回の focus/blur/change で変化判定できるよう、適用済み値を記録する
    lastIterationFunctionValue = value
  }
  DOM.iterationFunctionInput.addEventListener('keydown', (event) => {
    if (!event.ctrlKey || event.altKey || event.metaKey || event.shiftKey || event.isComposing ||
        (event.key !== 'ArrowUp' && event.key !== 'ArrowDown')) return
    const field = event.currentTarget
    const { selectionStart, selectionEnd, selectionDirection } = field
    const edit = stepIterationNumber(field.value, selectionStart, selectionEnd, event.key === 'ArrowUp' ? 1 : -1)
    if (!edit) return

    event.preventDefault()
    field.setRangeText(edit.text, edit.start, edit.end)
    // 桁上がりや符号の変化後も同じ数値でキーを連打できるようにする。
    const offset = (pos) => pos === edit.start ? pos : Math.max(edit.start, pos + edit.text.length - (edit.end - edit.start))
    field.setSelectionRange(offset(selectionStart), offset(selectionEnd), selectionDirection)
    field.dispatchEvent(new Event('input', { bubbles: true }))
    applyIterationFunction(field.value)
  })

  DOM.iterationFunctionInput.addEventListener('change', (event) => {
    const newVal = event.target.value
    if (newVal !== lastIterationFunctionValue) {
      applyIterationFunction(newVal)
      lastIterationFunctionValue = newVal
    }
  })

  DOM.iterationFunctionInput.addEventListener('blur', (event) => {
    const newVal = event.target.value
    if (newVal !== lastIterationFunctionValue) {
      applyIterationFunction(newVal)
      lastIterationFunctionValue = newVal
    }
  })

  document.getElementById('applyIterationFunction').addEventListener('click', () => {
    // ボタンを押しても入力欄のフォーカスが残る端末では、ここでキーボードを閉じる。
    DOM.iterationFunctionInput.blur()
    // 欄を離れたときに適用済みなら、同じ式を再描画しない。
    applyIterationFunction(DOM.iterationFunctionInput.value)
  })

  DOM.gpuToggle.addEventListener('change', (event) => {
    fractal.useGpu = event.target.checked
    clearPendingInteractiveRedrawState()
    fractal._updatePrecision()
    // GPU 描画中は CPU Worker が長時間アイドルになる。iOS ではその間に
    // module Worker が失効することがあるため、CPU へ戻す直前に作り直す。
    // これにより GPU の直前フレームや進捗表示が残り続けるのを防ぐ。
    if (!fractal.useGpu) fractal.restartWorkers()
    redraw()
  })
  DOM.fullScreenButton.addEventListener('click', (_event) => {
    toggleFullScreen()
  })
  canvasScaleSelect.addEventListener('change', () => {
    const changed = resizeToCanvasSize({
      preservePixels: true, keepStoppedBuddha: buddhaPreservedDisplay && !buddhaActive && !buddhaRenderPending,
    })
    if (changed) {
      _refreshActiveOrbitOverlays()
      if (detailEnabled) _renderDetailIndicator()
      // 全画面と Julia のリサイズは既存の再描画経路が担当する。
      if (!juliaState.active && !isFullscreenActive() && (buddhaActive || buddhaRenderPending)) {
        redrawBuddhaForExecutionSettingChange({ showIfHidden: buddhaRenderPending })
      }
    }
  })
  function focusAfterCanvasSizeWarning() {
    // 消えたボタンへフォーカスを残さず、設定パネルのスクロール位置も変えない。
    document.getElementById('menu-toggle').focus({ preventScroll: true })
  }
  canvasSizeReduce.addEventListener('click', () => {
    if (canvasSizeWarning.hidden) return
    canvasScaleSelect.value = canvasSizeReduce.value
    canvasScaleSelect.dispatchEvent(new Event('change', { bubbles: true }))
    if (canvasSizeWarning.hidden) focusAfterCanvasSizeWarning()
  })
  canvasSizeDismiss.addEventListener('click', () => {
    canvasSizeWarningDismissed = true
    canvasSizeWarning.hidden = true
    try {
      sessionStorage.setItem(canvasSizeDismissedKey, '1')
    } catch (_e) {
      // ストレージ制限下でも現在のページでは非表示を維持する。
    }
    focusAfterCanvasSizeWarning()
  })
  fullResToggle.addEventListener('change', (_event) => {
    const canvasSizeChanged = resizeToCanvasSize({ preservePixels: true })
    if (isBuddhabrotViewShownOnJulia()) {
      restoreOrRedrawFractalDisplayAfterClearingBuddha('main')
    } else if (!buddhaActive && !canvasSizeChanged) {
      redraw()
    }
  })

  // 各スライダーのリセットボタン
  try {
    const resetPaletteDensityBtn = document.getElementById('reset-palette-density')
    if (resetPaletteDensityBtn) {
      resetPaletteDensityBtn.addEventListener('click', () => {
        // スライダー input と同じ挙動にし、フラクタル全体の再計算は起こさない。
        resetControlToDefault('palette-density', UI_DEFAULTS.paletteDensity)
        try {
          paletteComponent.setDensity(UI_DEFAULTS.paletteDensity)
        } catch (e) {
          console.warn('Error setting palette density in reset handler:', e)
        }
        // パーマリンクだけ更新する
        updatePermalink()
      })
    }
  } catch (e) {
    console.warn('Error wiring reset-palette-density button:', e)
  }

  try {
    const resetPaletteRotateBtn = document.getElementById('reset-palette-rotate')
    if (resetPaletteRotateBtn) {
      resetPaletteRotateBtn.addEventListener('click', () => {
        // スライダー input 相当の軽い更新にして、重い再計算を避ける
        resetControlToDefault('palette-rotate', UI_DEFAULTS.paletteRotate)
        try {
          paletteComponent.setRotate(UI_DEFAULTS.paletteRotate)
        } catch (e) {
          console.warn('Error setting palette rotate in reset handler:', e)
        }
        // パーマリンクだけ更新する
        updatePermalink()
      })
    }
  } catch (e) {
    console.warn('Error wiring reset-palette-rotate button:', e)
  }

  // Buddhabrot の明るさとガンマのリセットボタン
  try {
    const resetBuddhaBrightness = document.getElementById('reset-buddha-brightness')
    if (resetBuddhaBrightness) {
      resetBuddhaBrightness.addEventListener('click', () => {
        applyDefaultAndRefresh('buddha-brightness', UI_DEFAULTS.buddhaBrightness, {
          onApply: (val) => {
            try {
              if (buddhaRunner) {
                buddhaRunner.brightness = parseFloat(val)
              }
              // 保持中の Buddhabrot 表示があれば、再マップと再描画を予約する
              const toggle = document.getElementById('buddha-toggle')
              const toggleChecked = toggle ? !!toggle.checked : false
              // 表示が有効なら、リセット値がすぐ反映されるよう更新する
              if (toggleChecked) {
                if (buddhaRunner) {
                  scheduleBuddhaRedraw()
                } else if (savedBuddhaImageData) {
                  remapSavedBuddhaImage(
                    parseFloat(val) || 1.0,
                    buddhaRunner
                      ? buddhaRunner.gamma
                      : parseFloat(document.getElementById('buddha-gamma')?.value) || UI_DEFAULTS.buddhaGamma,
                  )
                }
              }
            } catch (e) {
              console.warn('Error setting buddha brightness in onApply:', e)
            }
          },
        })
      })
    }
  } catch (e) {
    console.warn('Error wiring reset-buddha-brightness button:', e)
  }

  try {
    const resetBuddhaGamma = document.getElementById('reset-buddha-gamma')
    if (resetBuddhaGamma) {
      resetBuddhaGamma.addEventListener('click', () => {
        applyDefaultAndRefresh('buddha-gamma', UI_DEFAULTS.buddhaGamma, {
          onApply: (val) => {
            try {
              if (buddhaRunner) {
                buddhaRunner.gamma = parseFloat(val)
              }
              const toggle = document.getElementById('buddha-toggle')
              const toggleChecked = toggle ? !!toggle.checked : false
              if (toggleChecked) {
                if (buddhaRunner) {
                  scheduleBuddhaRedraw()
                } else if (savedBuddhaImageData) {
                  remapSavedBuddhaImage(
                    buddhaRunner
                      ? buddhaRunner.brightness
                      : parseFloat(document.getElementById('buddha-brightness')?.value) || UI_DEFAULTS.buddhaBrightness,
                    parseFloat(val) || 1.0,
                  )
                }
              }
            } catch (e) {
              console.warn('Error setting buddha gamma in onApply:', e)
            }
          },
        })
      })
    }
  } catch (e) {
    console.warn('Error wiring reset-buddha-gamma button:', e)
  }

  // 明るさとガンマの変更時に表示中の Buddhabrot を更新する
  try {
    const buddhaBrightnessEl = document.getElementById('buddha-brightness')
    if (buddhaBrightnessEl) {
      buddhaBrightnessEl.addEventListener('input', () => {
        const val = parseFloat(buddhaBrightnessEl.value)
        document.getElementById('buddha-brightness-value').textContent = buddhaBrightnessEl.value
        // Buddhabrot 表示中なら runner と表示を更新する
        if (buddhaRunner) {
          buddhaRunner.brightness = val
          // 連続入力をまとめるため再描画は予約で行う
          scheduleBuddhaRedraw()
        }
      })
    }
  } catch (e) {
    console.warn('Error wiring buddha-brightness input handler:', e)
  }

  try {
    const buddhaGammaEl = document.getElementById('buddha-gamma')
    if (buddhaGammaEl) {
      buddhaGammaEl.addEventListener('input', () => {
        try {
          const val = parseFloat(buddhaGammaEl.value)
          document.getElementById('buddha-gamma-value').textContent = buddhaGammaEl.value
          if (buddhaRunner) {
            buddhaRunner.gamma = val
            // 重い処理を即時実行せず、再描画を予約する
            scheduleBuddhaRedraw()
          }
        } catch (e) {
          console.warn('Error handling buddha-gamma input:', e)
        }
      })
    }
  } catch (e) {
    console.warn('Error wiring buddha-gamma input handler:', e)
  }

  // 同時に描画する座標数を、実行中の CPU / GPU の描画にも反映する。
  try {
    const pointBatchSizeEl = DOM.buddha.pointBatchSize
    const syncPointBatchSize = () => syncBuddhaPointBatchSize()
    if (pointBatchSizeEl) {
      pointBatchSizeEl.addEventListener('input', syncPointBatchSize)
      DOM.buddha.iterations?.addEventListener('input', syncPointBatchSize)
      DOM.buddha.iterations?.addEventListener('change', syncPointBatchSize)
      DOM.supersamplingToggle?.addEventListener('change', syncPointBatchSize)
      document.getElementById('reset-buddha-point-batch-size')?.addEventListener('click', () => {
        applyDefaultAndRefresh('buddha-point-batch-size', UI_DEFAULTS.buddhaPointBatchSize, {
          onApply: syncPointBatchSize,
        })
      })
      syncPointBatchSize()
    }
  } catch (e) {
    console.warn('Error wiring buddha-point-batch-size controls:', e)
  }

  // 減速を0にしても、次の段階描画に使う同時軌道数は保持する。
  try {
    const updateRenderSlowdown = () => {
      const delay = syncBuddhaRenderSlowdownUi()
      buddhaRunner?.setRenderSpeed?.(delay)
    }
    DOM.buddha.renderSpeed.addEventListener('input', updateRenderSlowdown)
    document.getElementById('reset-buddha-draw-speed').addEventListener('click', () => {
      applyDefaultAndRefresh('buddha-draw-speed', UI_DEFAULTS.buddhaRenderSpeed, {
        onApply: updateRenderSlowdown,
      })
    })
    syncBuddhaRenderSlowdownUi()
  } catch (e) {
    console.warn('Error wiring buddha render slowdown controls:', e)
  }

  document.getElementById('buddha-reset').addEventListener('click', () => {
    const panel = document.getElementById('panel-buddha')
    const defaults = Object.fromEntries(Object.entries(initialSettingsControls)
      .filter(([id]) => panel.contains(document.getElementById(id))))
    invalidateAnimation()
    if (buddhaRenderPending || hasVisibleOrRunningBuddhabrot()) {
      savedFractalImageData = null
      redraw(true)
    }
    customPaletteEditors.buddha.set()
    restoreSettingsValues(defaults)
    updateAnimationUi()
  })

  DOM.resetButton.addEventListener('click', (_event) => {
    reset()
  })

  DOM.buddha.fixedSamples?.addEventListener('change', () => {
    syncBuddhaFixedSamplesUi()
    fixedBuddhaSamples.clear()
    if (DOM.buddha.fixedSamples.checked && lastBuddhaRenderParams && BuddhabrotState.targetKind) {
      fixedBuddhaSamples.apply(lastBuddhaRenderParams, BuddhabrotState.targetKind)
    }
    if (!buddhaContinuousStopped) redrawBuddhaForExecutionSettingChange()
  })

  if (DOM.buddha.continuous) {
    DOM.buddha.continuous.checked = false
    syncBuddhaContinuousModeUi()
    DOM.buddha.continuous.addEventListener('change', () => {
      syncBuddhaContinuousModeUi()
      // ON は次回の描画方法を変えるだけ。有限描画へ戻すときは従来どおり再描画する。
      if (!DOM.buddha.continuous.checked) redrawBuddhaForExecutionSettingChange()
    })
  }

  // 描画に関わる操作を直ちに適用するのは Buddhabrot 表示中だけ。
  for (const control of [DOM.buddha.palette, DOM.buddha.mode,
    DOM.buddha.bandMode]) {
    control?.addEventListener('change', redrawBuddhaForRenderSettingChange)
  }

  DOM.buddha.samplingRange?.addEventListener('change', () => {
    syncBuddhaFixedSamplesUi()
    fixedBuddhaSamples.clear()
    redrawBuddhaForRenderSettingChange()
  })

  DOM.buddha.regenerateSeed?.addEventListener('click', () => {
    if (!DOM.buddha.fixedSamples?.checked || isBuddhaFixedSamplesLocked()) return
    fixedBuddhaSamples.reseed(getBuddhabrotTargetSnapshot().kind)
    redrawBuddhaForExecutionSettingChange({ showIfHidden: true })
  })

  // Buddhabrot 描画・停止ボタン
  DOM.buddha.render.addEventListener('click', async () => {
    if (buddhaRenderButtonIsStop) {
      if (!buddhaActive || !(buddhaRunner?.running || realtimeBuddhaDrag)) return
      const kind = BuddhabrotState.targetKind
      if (buddhaViewDisplay.presented || buddhaViewDisplay.selected || realtimeBuddhaDrag?.changed) {
        stopBuddhaPreserveDisplay()
        buddhaViewDisplay.phase = 'finishing'
        onBuddhabrotImagePresented(kind)
      } else {
        stopAndClearBuddha(false, { preserveCanvas: true })
        redrawBuddhabrotSourceView(kind)
      }
      buddhaContinuousStopped = !!DOM.buddha.continuous?.checked
      syncBuddhaFixedSamplesUi()
      return
    }
    const rendering = startBuddhaRender()
    const generation = buddhaRenderRequestGeneration
    try {
      await rendering
    } catch (e) {
      if (generation === buddhaRenderRequestGeneration) {
        buddhaRenderPending = false
        setBuddhabrotRenderButton(false)
        showBuddhabrotViewError()
      }
      console.warn('Error handling buddha-render button click:', e)
    }
  })

  // 画像保存ボタン
  try {
    const saveImageBtn = document.getElementById('save-image')
    if (saveImageBtn) {
      saveImageBtn.addEventListener('click', () => {
        saveCanvasAsPNG()
      })
    }
  } catch (e) {
    console.warn('Error wiring save-image button:', e)
  }

  // 座標適用ボタン
  try {
    const applyBtn = document.getElementById('applyCoords')
    if (applyBtn) {
      // 画面上のキーボードを使う端末では、反映した画像が見えるように閉じる。範囲外の値があれば、その欄へ戻る。
      const touch = matchMedia('(max-width: 959px), (pointer: coarse)')
      applyBtn.addEventListener('click', () => {
        const field = document.activeElement
        if (touch.matches && [DOM.coords.x, DOM.coords.y, DOM.coords.zoom].includes(field)) field.blur()
        applyCoordinates()
      })
    }
  } catch (e) {
    console.warn('Error wiring applyCoords button:', e)
  }

  // 座標リセットボタン
  try {
    const resetPositionBtn = document.getElementById('resetPosition')
    if (resetPositionBtn) {
      resetPositionBtn.addEventListener('click', () => {
        resetPosition()
      })
    }
  } catch (e) {
    console.warn('Error wiring resetPosition button:', e)
  }

  // z0 入力変更時は状態を更新して再描画する。
  // Mandelbrot で非 0 の z0 を入れた場合は、custom へ切り替えて値を反映する。
  try {
    const z0RealEl = document.getElementById('z0-real')
    const z0ImagEl = document.getElementById('z0-imag')
    DOM.z0Components.addEventListener('change', () => {
      syncZ0Controls()
      _clearPinnedMainOrbit()
      redraw(true)
    })
    const onZ0Change = (event) => {
      // 入力途中の空欄や符号だけの状態は描画せず、空欄の確定時は従来どおり 0 を使う。
      if (event.type === 'input' && !Number.isFinite(event.currentTarget.valueAsNumber)) return
      const r = parseFloat(z0RealEl ? z0RealEl.value : '0') || 0
      const i = parseFloat(z0ImagEl ? z0ImagEl.value : '0') || 0
      const switchToCustom = fractal.fractalType === 'mandelbrot' && (r !== 0 || i !== 0)
      // input で反映済みなら、長押しを終えて change が発火しても描画し直さない。
      if (!switchToCustom && r === fractal.z0Real && i === fractal.z0Imag) return
      if (switchToCustom) {
        fractal.fractalType = 'custom'
        DOM.fractalTypeSelect.value = 'preset:-1'
        fractal.dataPresetIndex = 'preset:-1'
        fractal.restartWorkers()
        _clearPinnedOrbits()
      } else {
        // Julia の初期値は Julia キャンバス上で選ぶため、メインの固定だけ解除する。
        _clearPinnedMainOrbit()
      }
      fractal.z0Real = r
      fractal.z0Imag = i
      syncZ0Controls()
      redraw(true)
    }
    for (const input of [z0RealEl, z0ImagEl]) {
      input?.addEventListener('input', onZ0Change)
      input?.addEventListener('change', onZ0Change)
    }
  } catch (e) {
    console.warn('Error wiring z0 inputs:', e)
  }

  // Escape radius 変更時は状態を更新し、smooth を切って再描画する
  try {
    const escapeRadiusEl = document.getElementById('escape-radius')
    if (escapeRadiusEl) {
      escapeRadiusEl.addEventListener('input', () => {
        const val = parseFloat(escapeRadiusEl.value)
        if (!Number.isNaN(val)) {
          const previousBailout = _getOrbitBailout()
          fractal.escapeRadius = Math.max(0, val)
          // escape radius 変更時は smooth coloring を無効化する
          fractal.smooth = false
          if (juliaState.renderer) juliaState.renderer.smooth = false
          const smoothEl = document.getElementById('smooth')
          if (smoothEl) smoothEl.checked = false
          if (_getOrbitBailout() !== previousBailout) _clearPinnedOrbits()
          redraw(true)
        }
      })
    }
  } catch (e) {
    console.warn('Error wiring escape-radius input:', e)
  }

  // ユーザーが入力したら反復式エラー表示を消す
  if (DOM.iterationFunctionInput) {
    DOM.iterationFunctionInput.addEventListener('input', () => {
      setIterationFunctionLabelError(false)
    })
  }

  initInputLimits()
  initAnimationControls()
  for (const { button } of miniCopyButtons) button.addEventListener('click', onMiniCopyClick)
  document.getElementById('mini-copy-range').addEventListener('input', updateMiniCopyPrediction)

  // Orbit 表示の操作
  try {
    const coordinateGridToggleEl = document.getElementById('coordinate-grid-toggle')
    if (coordinateGridToggleEl) {
      coordinateGridToggleEl.checked = false
      coordinateGridToggleEl.addEventListener('change', (e) => {
        coordinateGridEnabled = e.target.checked
        refreshCoordinateGrid()
      })
    }
    const orbitToggleEl = document.getElementById('orbit-toggle')
    if (orbitToggleEl) {
      orbitToggleEl.addEventListener('change', (e) => {
        orbitDrawEnabled = e.target.checked
        if (!orbitDrawEnabled) {
          pinnedOrbit = null
          juliaPinnedOrbit = null
          clearOrbitCanvas()
          clearJuliaOrbitCanvas()
        } else {
          _refreshActiveOrbitOverlays()
        }
      })
    }
    const orbitModeEl = document.getElementById('orbit-mode')
    if (orbitModeEl) {
      orbitModeEl.addEventListener('change', (e) => {
        orbitMode = e.target.value
        _refreshActiveOrbitOverlays()
      })
    }
    const orbitGradientToggleEl = document.getElementById('orbit-gradient-toggle')
    if (orbitGradientToggleEl) {
      orbitGradientToggleEl.addEventListener('change', (e) => {
        orbitGradientEnabled = e.target.checked
        _refreshActiveOrbitOverlays()
      })
    }
  } catch (e) {
    console.warn('Error wiring orbit controls:', e?.message ? e.message : e)
  }

  // ── Julia Set モード切替 ────────────────────────────────────────────────
  try {
    const juliaToggleEl = document.getElementById('julia-toggle')
    const juliaResetBtn = document.getElementById('julia-reset')
    document.getElementById('julia-components').addEventListener('change', () => {
      if (juliaState.active) redrawJulia()
    })
    if (juliaToggleEl) {
      juliaToggleEl.addEventListener('change', (e) => {
        const nextJuliaActive = e.target.checked
        const stoppedBuddhabrotRendering = stopRenderingForJuliaToggleDuringBuddhabrot()
        juliaState.active = nextJuliaActive
        if (buddhaViewDisplay.phase === 'normal-pending') {
          buddhaViewDisplay.kind = nextJuliaActive ? 'julia' : 'main'
        }
        document.getElementById('julia-components-wrap').hidden = !nextJuliaActive
        const mandelbrotDiv = document.getElementById('mandelbrot')
        const juliaSection = document.getElementById('julia-section')
        const crosshair = document.getElementById('julia-crosshair')

        if (juliaState.active) {
          // Julia モードを有効化する
          mandelbrotDiv?.classList.add('julia-mode')
          if (juliaSection) {
            juliaSection.removeAttribute('hidden')
            juliaSection.classList.add('visible')
          }
          if (crosshair) crosshair.removeAttribute('hidden')
          if (juliaResetBtn) juliaResetBtn.removeAttribute('hidden')
          // ↺ ボタンが高さを作るので、toggle wrapper の py-1 は外す
          juliaToggleEl.closest('.d-flex.align-items-center')?.classList.remove('py-1')

          if (!EMBEDDED_MODE) showJuliaPreview()
          // 空のキャンバスが表示される前に両方の表示領域を更新する。
          resizeToCanvasSize({ enteringJulia: true })
          if (stoppedBuddhabrotRendering) restoreOrRedrawFractalDisplayAfterClearingBuddha('main')
          redrawJulia()
          _refreshActiveOrbitOverlays()
        } else {
          // Julia モードを解除する
          mandelbrotDiv?.classList.remove('julia-mode')
          if (juliaSection) {
            juliaSection.setAttribute('hidden', '')
            juliaSection.classList.remove('visible')
            juliaSection.style.width = ''
            juliaSection.style.height = ''
            juliaSection.style.flex = ''
          }
          if (crosshair) crosshair.setAttribute('hidden', '')
          if (juliaResetBtn) juliaResetBtn.setAttribute('hidden', '')
          // ↺ ボタンがないので、toggle wrapper の py-1 を戻す
          juliaToggleEl.closest('.d-flex.align-items-center')?.classList.add('py-1')

          if (!EMBEDDED_MODE) hideJuliaPreview()
          // 明示的な inline size を消し、CSS 管理へ戻す
          if (mandelbrotDiv) {
            mandelbrotDiv.style.width = ''
            mandelbrotDiv.style.height = ''
            mandelbrotDiv.style.flex = ''
          }
          const mbWrap = document.getElementById('mandelbrot-canvas-wrap')
          if (mbWrap) {
            mbWrap.style.width = ''
            mbWrap.style.height = ''
            mbWrap.style.flex = ''
          }
          const juliaWrap = document.querySelector('.julia-canvas-wrap')
          if (juliaWrap) {
            juliaWrap.style.width = ''
            juliaWrap.style.height = ''
            juliaWrap.style.flex = ''
          }
          // プレビューの物理解像度を破棄し、次の画面更新より前に通常サイズへ戻す。
          devicePixelBoxSize = null
          resizeToCanvasSize({ leavingJulia: !EMBEDDED_MODE, preservePixels: EMBEDDED_MODE })
          _refreshActiveOrbitOverlays()
        }
        if (detailEnabled) _renderDetailIndicator()
      })
    }
    // Julia リセットボタン
    if (juliaResetBtn) {
      juliaResetBtn.addEventListener('click', () => {
        if (!juliaState.renderer) return
        invalidateJuliaBuddhabrotView({ clearVisible: true })
        const p = juliaState.renderer.precision
        juliaState.renderer.setZoom(fxp.fromNumber(1, p))
        juliaState.renderer.center = [fxp.fromNumber(0, p), fxp.fromNumber(0, p)]
        redrawJulia()
      })
    }
  } catch (e) {
    console.warn('Error wiring julia-toggle handler:', e)
  }
}

let initialSettingsControls = null
let applyingSettings = false
let lastIterationFunctionValue = ''

function captureSettingsControls() {
  const controls = readSettingsControls(document)
  // Continuous では Samples が進捗を示すため、有限描画で指定した上限を保存する。
  if (DOM.buddha.continuous?.checked && buddhaFiniteSampleValue !== null) {
    controls['buddha-iterations'] = buddhaFiniteSampleValue
  }
  // 自動で決めた再生時間は、開いたときの深さと画面から決め直す。
  const duration = document.getElementById('anim-duration')
  if (!document.getElementById('anim-duration-fixed').checked) controls['anim-duration'] = duration.defaultValue
  return controls
}

function restoreSettingsValues(controls) {
  fixedBuddhaSamples.clear()
  // Continuous を有効にする前に Samples を復元し、有限描画の上限を保つ。
  if (DOM.buddha.continuous.checked) {
    DOM.buddha.continuous.checked = false
    syncBuddhaContinuousModeUi()
  }
  const changed = writeSettingsControls(document, controls)
  // 手動かどうかを記録していない頃のリンクでは、既定値と違う再生時間を手動の値として扱う。
  const duration = document.getElementById('anim-duration')
  if (controls['anim-duration'] !== undefined && duration.value !== duration.defaultValue) {
    document.getElementById('anim-duration-fixed').checked = true
  }
  syncBuddhaPalettePanel()
  syncBuddhaContinuousModeUi()
  // 以前のスライダー上限でバッチサイズが切り詰められている場合がある。
  syncBuddhaPointBatchSize()
  if (controls['buddha-point-batch-size'] !== undefined) {
    DOM.buddha.pointBatchSize.value = controls['buddha-point-batch-size']
    syncBuddhaPointBatchSize()
  }
  syncBuddhaRenderSlowdownUi()
  for (const id of ['buddha-brightness', 'buddha-gamma']) {
    const output = document.getElementById(`${id}-value`)
    if (output) output.textContent = document.getElementById(id).value
  }
  return changed
}

function applySettingsControls(controls) {
  if (!controls) return
  const changed = restoreSettingsValues(controls)
  syncZ0Controls()
  fractal.useGpu = DOM.gpuToggle.checked
  fractal.supersampling = Number(DOM.supersamplingToggle.value)
  for (const id of ['orbit-toggle', 'orbit-mode', 'orbit-gradient-toggle',
    'coordinate-grid-toggle', 'detail-toggle', 'julia-toggle']) {
    if (changed.includes(id)) document.getElementById(id).dispatchEvent(new Event('change'))
  }
  resizeToCanvasSize()
  updateAnimationUi()
}

function reset() {
  fixedBuddhaSamples.clear()
  if (DOM.buddha.fixedSamples) DOM.buddha.fixedSamples.checked = false
  syncBuddhaFixedSamplesUi()
  applyingSettings = true
  try {
    invalidateAnimation()
    animationReturnView = null
    clearPendingInteractiveRedrawState()
    stopAndClearBuddha()
    buddhaActive = false
    buddhaLockedByFractalChange = false
    _clearPinnedOrbits()
    // 選択中の Fractal Type を保つ。プリセットは式と初期値を戻し、手入力のカスタム式は選択と内容を維持する。
    const selectedPresetValue = DOM.fractalTypeSelect.value
    const selectedPresetIndex = Number.parseInt(selectedPresetValue.split(':')[1], 10)
    const selectedPreset = functionPresets[selectedPresetIndex]
    if (selectedPreset) {
      applyPresetFormula(selectedPreset, selectedPresetValue, selectedPreset.fractalType || 'custom')
    }
    setIterationFunctionLabelError(false)
    lastIterationFunctionValue = fractal.iterationFunction
    fractal.max_iter = DEFAULT_ITERATIONS
    DOM.iterations.value = DEFAULT_ITERATIONS
    fractal.smooth = DOM.smoothToggle.checked = true
    fractal.escapeRadius = 4
    DOM.escapeRadius.value = '4'
    const initialZ0Real = selectedPreset?.z0Real ?? 0
    const initialZ0Imag = selectedPreset?.z0Imag ?? 0
    fractal.z0Real = initialZ0Real
    fractal.z0Imag = initialZ0Imag
    DOM.z0Real.value = String(initialZ0Real)
    DOM.z0Imag.value = String(initialZ0Imag)
    fractal.setZoom(getInitialFractalZoom(fractal.precision, selectedPreset?.zoom))
    fractal.setCenter(getPresetCenter(selectedPreset))
    paletteComponent.setDensity(1)
    paletteComponent.setRotate(0)
    const custom = palette.CUSTOM_ORBIT_TRAP_PALETTE
    // Reset All ではアップロード画像も消去する。パネル単独のリセットとは独立して扱う。
    custom.trapSpec = {}
    custom.resetTrapSpec()
    for (const editor of Object.values(customPaletteEditors)) editor.set()
    paletteComponent.restorePalette({ id: selectedPreset?.palette })
    _applyOrbitTrapSpecToUI(custom.trapSpec)
    document.getElementById('ot-bitmap-file').value = ''
    const preview = document.getElementById('ot-bitmap-preview')
    preview.getContext('2d').clearRect(0, 0, preview.width, preview.height)
    preview.classList.add('d-none')
    enforceMainGpuState(fractal.fractalType)
    applySettingsControls(initialSettingsControls)
    if (juliaState.renderer) {
      juliaState.renderer.setZoom(fxp.fromNumber(1, juliaState.renderer.precision))
      juliaState.renderer.center = [fxp.fromNumber(0, juliaState.renderer.precision),
        fxp.fromNumber(0, juliaState.renderer.precision)]
    }
    savedFractalImageData = null
    fractal.initPallete(false)
    updateCoordinateInputs()
  } finally {
    applyingSettings = false
  }
  redraw(true)
  _refreshActiveOrbitOverlays()
  updatePermalink()
}

/**
 * 位置だけを初期値へ戻す（center と zoom）
 */
function resetPosition() {
  // 現在のフラクタル種別に応じた初期中心座標を求める
  const fractalTypeSelect = document.getElementById('fractalType')
  const val = fractalTypeSelect?.value || ''
  const presetIndex = parseInt(val.split(':')[1], 10)
  const preset = functionPresets[presetIndex]
  fractal.setZoom(getInitialFractalZoom(fractal.precision, preset?.zoom))
  fractal.setCenter(getPresetCenter(preset))

  // 保存済み画像は現在の状態と合わないため破棄する
  savedFractalImageData = null

  // Julia キャンバスの位置とズームも初期値へ戻す
  if (juliaState.renderer) {
    juliaState.renderer.setZoom(fxp.fromNumber(1, juliaState.renderer.precision))
    juliaState.renderer.center = [
      fxp.fromNumber(0, juliaState.renderer.precision),
      fxp.fromNumber(0, juliaState.renderer.precision),
    ]
  }

  // Buddhabrot を停止し、表示中の画像を残したまま描き直す。
  redraw(true)
  _refreshActiveOrbitOverlays()
}

const PERMALINK_UPDATE_MIN_INTERVAL_MS = 250
const PERMALINK_SECURITY_ERROR_BACKOFF_MS = 10000
let pendingPermalinkHref = null
let pendingPermalinkTimer = null
let lastPermalinkHref = ''
let lastPermalinkUpdateAt = 0
let permalinkBackoffUntil = 0

const languageLinks = Array.from(document.querySelectorAll('a[data-language-link]'))
function updateLanguageLinks(sourceHref) {
  if (!languageLinks.length) return
  const params = readLinkParams(new URL(sourceHref, window.location.href))
  for (const link of languageLinks) {
    const target = new URL(link.href)
    writeLinkParams(target, params)
    if (link.href !== target.href) link.href = target.href
  }
}

// # の後だけが違うリンクを開いても、ブラウザーはページを読み直さない。
window.addEventListener('hashchange', () => {
  if (new URLSearchParams(window.location.hash.slice(1)).has('params')) window.location.reload()
})

updateLanguageLinks(window.location.href)
for (const link of languageLinks) {
  for (const type of ['click', 'auxclick', 'contextmenu']) {
    link.addEventListener(type, () => updateLanguageLinks(pendingPermalinkHref ?? window.location.href))
  }
}

function _schedulePendingPermalinkUpdate(delay) {
  if (pendingPermalinkTimer != null) {
    clearTimeout(pendingPermalinkTimer)
  }
  pendingPermalinkTimer = setTimeout(() => {
    pendingPermalinkTimer = null
    _flushPendingPermalinkUpdate()
  }, Math.max(0, delay))
}

function _flushPendingPermalinkUpdate() {
  if (!pendingPermalinkHref) return

  const now = Date.now()
  if (now < permalinkBackoffUntil) {
    _schedulePendingPermalinkUpdate(permalinkBackoffUntil - now)
    return
  }

  const href = pendingPermalinkHref
  if (href === lastPermalinkHref) {
    pendingPermalinkHref = null
    return
  }

  const wait = PERMALINK_UPDATE_MIN_INTERVAL_MS - (now - lastPermalinkUpdateAt)
  if (wait > 0) {
    _schedulePendingPermalinkUpdate(wait)
    return
  }

  try {
    window.history.replaceState({}, '', href)
    lastPermalinkHref = href
    lastPermalinkUpdateAt = Date.now()
    updateLanguageLinks(href)
    if (pendingPermalinkHref === href) {
      pendingPermalinkHref = null
    }
  } catch (error) {
    const message = error?.message ? error.message : String(error)
    if (error?.name === 'SecurityError') {
      permalinkBackoffUntil = Date.now() + PERMALINK_SECURITY_ERROR_BACKOFF_MS
    }
    console.warn('Error updating permalink:', message)
    _schedulePendingPermalinkUpdate(
      Math.max(
        PERMALINK_UPDATE_MIN_INTERVAL_MS,
        permalinkBackoffUntil > 0 ? permalinkBackoffUntil - Date.now() : 0,
      ),
    )
  }
}

function updatePermalink() {
  if (applyingSettings) return
  // 読み戻せない桁数の座標は、数 MB の URL になるだけなので書き込まない。
  if (fractal.precision > MAX_LINK_SCALE) return
  const url = new URL(window.location)
  url.searchParams.delete('orbitTrapBitmapUrl')
  const params = {
    center: fractal.center,
    zoom: fractal.zoom,
    max_iter: fractal.max_iter,
    smooth: fractal.smooth,
    fractalType: selectedFractalType(),
    fractalLabel: fractal.label,
    fractalDataPresetIndex: fractal.dataPresetIndex,
    iterationFunction: fractal.iterationFunction,
    // パーマリンク作成時は UI の初期 z0 も含める
    z0: [
      document.getElementById('z0-real') ? parseFloat(document.getElementById('z0-real').value) : 0.0,
      document.getElementById('z0-imag') ? parseFloat(document.getElementById('z0-imag').value) : 0.0,
    ],
    palette: {
      id: paletteComponent.palette.id,
      normal: paletteComponent.normal.id,
      trap: paletteComponent.trap.id,
      ...waveSettings(),
      edits: paletteEdits(),
      density: paletteComponent.density,
      rotate: paletteComponent.rotate,
    },
    escapeRadius: fractal.escapeRadius,
    controls: captureSettingsControls(),
    juliaView: juliaState.renderer ? {
      center: juliaState.renderer.center, zoom: juliaState.renderer.zoom,
    } : null,
    buddhaView: buddhaViewDisplay.selected,
    customColors: Object.fromEntries(Object.entries(customPaletteEditors).map(([id, editor]) => [id, editor.read()])),
  }

  // 別のパレットを選択中でもカスタム設定を保つ。
  const custom = palette.CUSTOM_ORBIT_TRAP_PALETTE
  // 選択画像はローカルに保持する。URL が巨大になるため、Permalink のコピーや共有には含めない。
  const spec = { ...custom.trapSpec }
  delete spec.bitmapData
  delete spec.bitmapWidth
  delete spec.bitmapHeight
  delete spec.bitmapVersion
  if (spec.threshold === Infinity) spec.threshold = 0
  params.orbitTrap = { trapSpec: spec, colorPattern: custom._colorPatternId, patternSettings: custom.patternSettings }

  writeLinkParams(url, encodeSettings(params))
  pendingPermalinkHref = url.toString()
  _flushPendingPermalinkUpdate()
}

function initUI() {
  const applyFractalColors = () => {
    paletteComponent.notifyListeners()
    updatePermalink()
  }
  customPaletteEditors = {
    orbitTrap: createOrbitTrapColorEditor(applyFractalColors),
    buddha: createPaletteColorEditor(
      'buddha-custom-colors', DEFAULT_BUDDHA_COLORS,
      ['Low Density', 'Color 2', 'Color 3', 'High Density'],
      setCustomBuddhaColors, redrawBuddhaForRenderSettingChange,
      'buddha-colors-reset', 'change',
    ),
  }
  paletteComponent.init()
  populateBuddhaPaletteSelect()
  try {
    // WebGPU が使えない環境では、Buddhabrot 側も GPU オプションを無効にする
    if (DOM.gpuToggle) {
      if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
        DOM.gpuToggle.checked = false
        DOM.gpuToggle.disabled = true
      }
    }
    // Buddhabrot 専用 GPU トグルにも同じ自動判定を反映する
    const bgpu = document.getElementById('buddha-gpu')
    if (bgpu) {
      if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
        bgpu.checked = false
        bgpu.disabled = true
        bgpu.parentElement?.setAttribute('title', t('WebGPU not supported'))
      } else {
        // WebGPU 対応ブラウザなら、既存の GPU 挙動に合わせて既定でオンにする
        bgpu.checked = true
      }
    }

    // 初期表示時に fractalType が mandelbrot / custom 以外なら、
    // メイン GPU トグルはオフかつ無効にする。
    const mainGpu = document.getElementById('gpu')
    if (mainGpu && fractal?.fractalType && fractal.fractalType !== 'mandelbrot' && fractal.fractalType !== 'custom') {
      mainGpu.checked = false
      mainGpu.disabled = true
    }
  } catch (e) {
    console.warn('Error initializing GPU state:', e?.message ? e.message : e)
  }
}

// 元画像の操作と重ね合わせを保つため、キャンバスを枠ごと設定欄へ移す。
function showJuliaPreview() {
  // 通常描画で指定した全画面・モバイル用の寸法を解除する。
  const view = document.getElementById('mandelbrot')
  view.style.width = ''
  view.style.height = ''
  view.style.flex = ''
  const mbWrap = document.getElementById('mandelbrot-canvas-wrap')
  const previewCol = document.getElementById('julia-mb-preview-col')
  const previewWrap = document.getElementById('julia-mb-preview-wrap')
  if (mbWrap) {
    mbWrap.style.width = ''
    mbWrap.style.height = ''
    mbWrap.style.flex = ''
  }
  if (mbWrap && previewCol && mbWrap.parentElement !== previewCol) {
    previewCol.appendChild(mbWrap)
  }
  if (previewWrap) {
    previewWrap.removeAttribute('hidden')
    // PC ではプレビューが「探索」の先頭にあるため、その項目ごと見える位置へ移動する。
    scrollToSettingsSection(previewWrap.closest('section') ?? previewWrap)
  }
  syncBuddhabrotViewUi()
}

function hideJuliaPreview() {
  const mbWrap = document.getElementById('mandelbrot-canvas-wrap')
  const mandelbrotDiv = document.getElementById('mandelbrot')
  const juliaSection = document.getElementById('julia-section')
  const previewWrap = document.getElementById('julia-mb-preview-wrap')

  if (mbWrap && mandelbrotDiv && mbWrap.parentElement !== mandelbrotDiv) {
    // 元の DOM 順へ戻すため julia-section の前へ挿入する
    if (juliaSection && juliaSection.parentElement === mandelbrotDiv) {
      mandelbrotDiv.insertBefore(mbWrap, juliaSection)
    } else {
      mandelbrotDiv.appendChild(mbWrap)
    }
  }
  // プレビュー用に付けた inline style を消す
  if (mbWrap) {
    mbWrap.style.width = ''
    mbWrap.style.height = ''
    mbWrap.style.flex = ''
  }
  if (previewWrap) previewWrap.setAttribute('hidden', '')
  syncBuddhabrotViewUi()
}

function drawDetailsForExport(ctx, popup, rect) {
  const bounds = popup.getBoundingClientRect()
  const style = getComputedStyle(popup)
  const x = bounds.left - rect.left
  const y = bounds.top - rect.top
  ctx.beginPath()
  ctx.roundRect(x, y, bounds.width, bounds.height, parseFloat(style.borderTopLeftRadius))
  ctx.fillStyle = style.backgroundColor
  ctx.fill()

  ctx.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`
  ctx.fillStyle = style.color
  ctx.textBaseline = 'middle'
  const textX = x + parseFloat(style.paddingLeft)
  const lineHeight = parseFloat(style.lineHeight)
  let textY = y + parseFloat(style.paddingTop) + lineHeight / 2

  // 狭いキャンバスでも、実際のポップアップと同じ位置で折り返す。
  const text = popup.firstChild
  if (!text) return
  const range = document.createRange()
  let line = ''
  let lineTop
  for (let i = 0; i < text.length; i++) {
    range.setStart(text, i)
    range.setEnd(text, i + 1)
    const character = text.data[i]
    const top = range.getBoundingClientRect().top
    if (character === '\n' || (line && top !== lineTop)) {
      ctx.fillText(line, textX, textY)
      textY += lineHeight
      line = ''
    }
    if (character !== '\n') line += character
    lineTop = top
  }
  ctx.fillText(line, textX, textY)
}

function captureCanvasForExport(canvas) {
  const rect = canvas.getBoundingClientRect()
  if (!rect.width || !rect.height || !canvas.width || !canvas.height) return canvas

  const isJulia = canvas === juliaCanvasElement
  const output = document.createElement('canvas')
  output.width = canvas.width
  output.height = canvas.height
  const ctx = output.getContext('2d')
  ctx.drawImage(canvas, 0, 0)

  // 表示時の位置と重なり順を使い、元の描画バッファの解像度で保存する。
  const scaleX = canvas.width / rect.width
  const scaleY = canvas.height / rect.height
  ctx.scale(scaleX, scaleY)
  const prefix = isJulia ? 'julia-' : ''
  const orbit = document.getElementById(`${prefix}orbit-canvas`)
  for (const overlay of [_getCoordinateGridCanvas(isJulia), orbit, _getDetailCrosshairCanvas(isJulia)]) {
    if (!overlay?.width || !overlay.height) continue
    const bounds = overlay.getBoundingClientRect()
    if (!bounds.width || !bounds.height || getComputedStyle(overlay).visibility !== 'visible') continue
    ctx.drawImage(overlay, bounds.left - rect.left, bounds.top - rect.top, bounds.width, bounds.height)
  }

  const dot = isJulia ? juliaDetailCenterDot : detailCenterDot
  if (dot && !dot.hidden && dot.getClientRects().length) {
    const bounds = dot.getBoundingClientRect()
    const style = getComputedStyle(dot, '::before')
    ctx.save()
    ctx.shadowBlur = 3 * scaleX
    ctx.shadowColor = 'rgba(0, 0, 0, 0.9)'
    ctx.fillStyle = style.backgroundColor
    ctx.beginPath()
    ctx.arc(
      bounds.left - rect.left + bounds.width / 2,
      bounds.top - rect.top + bounds.height / 2,
      parseFloat(style.width) / 2,
      0,
      2 * Math.PI,
    )
    ctx.fill()
    ctx.restore()
  }

  const popup = isJulia ? juliaDetailPopup : detailPopup
  if (popup && !popup.hidden && popup.getClientRects().length) drawDetailsForExport(ctx, popup, rect)
  return output
}

function downloadUrl(url, filename) {
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob)
  downloadUrl(url, filename)
  // 大きな動画でもブラウザーが読み終えるよう、解放まで間を空ける。
  setTimeout(() => URL.revokeObjectURL(url), 60_000)
}

function downloadCanvasAsPNG(canvas, filename, onDownloadStarted) {
  function download(url) {
    downloadUrl(url, filename)
    onDownloadStarted()
  }

  try {
    if (canvas.toBlob) {
      canvas.toBlob((blob) => {
        if (!blob) return
        const url = URL.createObjectURL(blob)
        download(url)
        setTimeout(() => URL.revokeObjectURL(url), 1000)
      }, 'image/png')
    } else {
      download(canvas.toDataURL('image/png'))
    }
  } catch (e) {
    console.warn('Error saving canvas as PNG:', e)
  }
}

function saveCanvasAsPNG() {
  const timestamp = Date.now()
  let downloadStarted = false
  function onDownloadStarted() {
    // 1 回の保存で Mandelbrot と Julia の両方が出力されても、案内と計測は 1 回だけ行う。
    if (downloadStarted) return
    downloadStarted = true
    trackSiteEvent('image_download_start')
    const prompt = document.getElementById('image-save-support')
    if (prompt.dataset.shown) return
    prompt.hidden = false
    prompt.dataset.shown = 'true'
    trackSiteEvent('donation_prompt_shown', { placement: 'image_save' })
  }

  downloadCanvasAsPNG(captureCanvasForExport(canvasElement), `fractal_${timestamp}.png`, onDownloadStarted)
  if (juliaState.active && juliaCanvasElement) {
    const image = captureCanvasForExport(juliaCanvasElement)
    setTimeout(() => downloadCanvasAsPNG(image, `julia_${timestamp}.png`, onDownloadStarted), 200)
  }
}

function initSupport() {
  const modal = document.getElementById('support-modal')
  let placement = 'header'
  modal.addEventListener('show.bs.modal', (event) => {
    placement = event.relatedTarget?.dataset.tipPlacement ?? 'header'
  })
  modal.addEventListener('shown.bs.modal', () => {
    trackSiteEvent('donation_prompt_open', { placement })
  })
  modal.querySelector('.support-tip-link').addEventListener('click', () => {
    trackSiteEvent('donation_checkout_click', { placement })
  })
  document.getElementById('dismiss-image-save-support').addEventListener('click', () => {
    document.getElementById('image-save-support').hidden = true
    document.getElementById('save-image').focus()
  })
}

function isCanvasContextClick(event) {
  return event.button === 2 || (event.button === 0 && event.ctrlKey && navigator.platform.startsWith('Mac'))
}

function addCanvasInteractionListener(canvas, type, listener, options) {
  canvas.parentElement.addEventListener(type, (event) => {
    if (event.target === canvas || event.target.classList?.contains('canvas-save-image')) listener(event)
  }, options)
}

function initNativeCanvasSave(canvas) {
  let image
  let clickX
  let clickY
  const wrapper = canvas.parentElement

  function releaseImage() {
    image?.classList.remove('active')
  }

  // ブラウザーが「画像をコピー」の実行時にも座標から画像を取得できるよう、
  // 次にページ上で操作が再開されるまで合成画像を残す。
  wrapper.addEventListener('pointermove', (event) => {
    if (event.clientX !== clickX || event.clientY !== clickY) releaseImage()
  })
  wrapper.addEventListener('click', releaseImage)
  wrapper.addEventListener('wheel', releaseImage, { passive: true })

  addCanvasInteractionListener(canvas, 'mousedown', (event) => {
    if (!isCanvasContextClick(event)) return
    // contextmenu の対象になる前に、ホバー軌道を含めた PNG を用意する。
    const snapshot = captureCanvasForExport(canvas)
    clickX = event.clientX
    clickY = event.clientY
    image?.remove()
    image = new Image()
    image.className = 'canvas-save-image active'
    image.alt = ''
    image.draggable = false
    image.src = snapshot.toDataURL('image/png')
    canvas.after(image)
  })
}

// 読み込み時に URL のパーマリンクを確認する
async function init() {
  // 初期化がブラウザー履歴を更新する前に、受け取ったリンクを保持する。
  const params = readLinkParams(new URL(window.location))
  applyingSettings = true
  initUI()
  scrollToSettingsSection = initSettingsNavigation()
  // resizeTmpCanvas()
  onResize()
  fractal.initPallete()
  // パラメータ復元より先にリスナーを初期化する
  initListeners()
  initialSettingsControls = captureSettingsControls()
  // 画面だけを更新する操作も含め、すべての設定変更を記録する。
  document.addEventListener('click', (event) => {
    if (event.target.closest?.('button:not(.settings-jumps button)')) setTimeout(updatePermalink, 0)
  })
  for (const type of ['input', 'change']) document.addEventListener(type, (event) => {
    if (event.target.matches?.('input, select') && !event.target.readOnly &&
      !event.target.closest('#canvas-view') && event.target.id !== 'buddha-toggle') updatePermalink()
  })

  let restoredParams
  if (params) {
    restoredParams = initFromParams(params)
  } else {
    // HTML のフォールバック option は無効な "custom" なので、クエリなしでは
    // 既定値を明示的に適用する。これにより、先頭 option を選択状態として保持する
    // iOS Safari でも custom ではなく Mandelbrot が表示される。
    const normalizedFractalParams = normalizeFractalTypeParams()
    fractal.fractalType = normalizedFractalParams.fractalType
    fractal.iterationFunction = normalizedFractalParams.iterationFunction
    fractal.dataPresetIndex = normalizedFractalParams.fractalDataPresetIndex
    DOM.fractalTypeSelect.value = normalizedFractalParams.fractalDataPresetIndex

    syncZ0Controls()
  }
  applyingSettings = false
  showIterations()
  DOM.smoothToggle.checked = fractal.smooth
  DOM.iterationFunctionInput.value = fractal.iterationFunction
  // 起動時点の fractalType に合わせて GPU 表示を整える
  updateGpuVisibility(fractal.fractalType)
  // 現在の fractalType に応じてメイン GPU トグル状態を整える
  enforceMainGpuState(fractal.fractalType)
  fractal.useGpu = DOM.gpuToggle.checked
  fractal.supersampling = Number(DOM.supersamplingToggle.value)
  syncBuddhabrotViewUi()
  await redraw()
  // redraw() は Worker/GPU の処理を予約して戻る。初期描画が完了する前の画像を View OFF 用に保存しない。
  if (restoredParams?.buddhaView) {
    // Julia Buddhabrot は Julia 画像だけを置き換える。予約済みのメイン描画は完了まで続ける。
    await startBuddhaRender({ captureFractalImage: false, preserveSourceRender: juliaState.active })
  } else {
    const prepareBuddhabrot = () => {
      if (buddhaRenderPending || buddhaRunner) return
      if (DOM.buddha.gpu?.checked && supportsGpuIterationFunction(getBuddhabrotTargetSnapshot().iterationFunction)) {
        import('./buddhabrotWebGPU.mjs').then(({ prepareBuddhabrotGpu }) => {
          if (!buddhaRenderPending && !buddhaRunner && DOM.buddha.gpu?.checked) prepareBuddhabrotGpu()
        }).catch(() => {
          // モジュール読み込みの失敗と CPU への切り替えは描画要求側で扱う。
        })
      } else {
        void prepareBuddhabrotWorkers(DEFAULT_WORKER_COUNT)
      }
    }
    // 初回のフラクタル描画を予約してから選択中の描画処理を準備する。
    if (window.requestIdleCallback) window.requestIdleCallback(prepareBuddhabrot, { timeout: 200 })
    else window.setTimeout(prepareBuddhabrot, 100)
  }
}

function restorePermalinkTrapSpec(custom, source) {
  // リンクから復元するのは描画設定だけ。ピクセルデータはローカルのファイル選択で設定する。
  const spec = {}
  if (Object.values(TRAP_MODE).includes(source?.mode)) spec.mode = source.mode
  if (Object.values(TRAP_SHAPE).includes(source?.shape)) spec.shape = source.shape
  for (const key of ['size', 'angle', 'tx', 'ty', 'threshold', 'startIter', 'captureStep']) {
    if (Number.isFinite(source?.[key])) spec[key] = source[key]
  }
  const color = _normalizeOrbitTrapColorCode(source?.bitmapBackgroundColor)
  if (color) spec.bitmapBackgroundColor = color
  if (spec.threshold === 0) spec.threshold = Infinity
  custom.updateTrapSpec(spec)
}

// 参照に沿って進める GPU 描画は、反復の上限によらず決まった手順の数で終わる。その描画で開くリンクだけ、長い反復を保つ。
// CPU 描画は、参照を閉じられない画角で一反復ずつの計算に戻り、終わる保証がないので含めない。
function linkIterationLimit({ zoom, fractalType, iterationFunction, controls, palette: colors }) {
  if (!navigator.gpu || controls?.gpu === false || bitLength(BigInt(zoom.bigInt)) - zoom.scale <= MIN_LONG_LINK_ZOOM) return 0
  if (colors?.trap && colors.id === colors.trap) return 0
  const formula = fractalType === 'mandelbrot' ? 'z^2 + c' : iterationFunction
  try {
    return typeof formula === 'string' ? iterationLimit(formula, deltaProgram(formula)) : 0
  } catch {
    return 0
  }
}

// params は共有リンクの文字列。
function initFromParams(params) {
  try {
    const p = decodePermalinkSettings(params, linkIterationLimit)
    const normalizedFractalParams = normalizeFractalTypeParams(p)
    compileIterationFunction(normalizedFractalParams.iterationFunction)
    applyingSettings = true
    fractal.label = typeof p.fractalLabel === 'string' && p.fractalLabel ? p.fractalLabel : functionPresets[0].label
    fractal.max_iter = p.max_iter
    if (typeof p.smooth === 'boolean') fractal.smooth = p.smooth
    fractal.fractalType = normalizedFractalParams.fractalType
    fractal.iterationFunction = normalizedFractalParams.iterationFunction
    fractal.dataPresetIndex = normalizedFractalParams.fractalDataPresetIndex
    DOM.fractalTypeSelect.value = normalizedFractalParams.fractalDataPresetIndex
    DOM.iterationFunctionInput.value = normalizedFractalParams.iterationFunction

    updateGpuVisibility(normalizedFractalParams.fractalType)
    // パラメータ復元時もメイン GPU トグル状態を整える
    enforceMainGpuState(normalizedFractalParams.fractalType)

    const zr = Number.isFinite(p.z0?.[0]) ? p.z0[0] : 0
    const zi = Number.isFinite(p.z0?.[1]) ? p.z0[1] : 0
    const elr = document.getElementById('z0-real')
    const eli = document.getElementById('z0-imag')
    if (elr) elr.value = String(zr)
    if (eli) eli.value = String(zi)
    fractal.z0Real = zr
    fractal.z0Imag = zi

    // 復元する式は検証済みなので、前の入力に対するエラーを消す。
    setIterationFunctionLabelError(false)
    fractal.shownErrors.clear()

    for (const [id, editor] of Object.entries(customPaletteEditors)) editor.set(p.customColors?.[id])
    palette.CUSTOM_ORBIT_TRAP_PALETTE.restorePatternSettings(p.orbitTrap?.patternSettings)
    paletteComponent._syncOrbitTrapCycleInputs()
    const legacyColors = p.palette?.id === 'mandelbrot_custom' && p.customColors?.mandelbrot
    paletteComponent.restorePalette(legacyColors ? { ...p.palette, edits: { mandelbrot: legacyColors } } : p.palette)
    if (p.palette) {
      for (const [key, setValue] of [
        ['density', (value) => paletteComponent.setDensity(value)],
        ['rotate', (value) => paletteComponent.setRotate(value)],
      ]) {
        const value = p.palette[key]
        if ((typeof value === 'number' || typeof value === 'string') && Number.isFinite(Number(value))) setValue(value)
      }

      // custom OrbitTrap パレットなら追加情報も復元する
      if (p.palette.id === 'orbit_trap_custom') {
        const custom = paletteComponent.palette
        // カラーパターン
        if (p.palette.colorPattern && typeof custom.setColorPattern === 'function') {
          custom.setColorPattern(p.palette.colorPattern)
        }
        // トラップの設定
        restorePermalinkTrapSpec(custom, p.palette.trapSpec)
        _applyOrbitTrapSpecToUI(custom.trapSpec)
      }
    }

    if (p.escapeRadius != null && Number.isFinite(Number(p.escapeRadius))) {
      fractal.escapeRadius = Math.max(0, Number(p.escapeRadius))
      const escapeRadiusEl = document.getElementById('escape-radius')
      if (escapeRadiusEl) escapeRadiusEl.value = String(fractal.escapeRadius)
    }

    // 旧プリセットのリンクでは、保存されていた別の編集用トラップで上書きしない。
    const savedPalette = palette.getPalette(p.palette?.id)
    if (p.orbitTrap && (!savedPalette.trapSpec || savedPalette === palette.CUSTOM_ORBIT_TRAP_PALETTE)) {
      const custom = palette.CUSTOM_ORBIT_TRAP_PALETTE
      restorePermalinkTrapSpec(custom, p.orbitTrap.trapSpec)
      if (p.orbitTrap.colorPattern) custom.setColorPattern(p.orbitTrap.colorPattern)
      _applyOrbitTrapSpecToUI(custom.trapSpec)
    }
    DOM.z0Components.value = 'both'
    if (p.controls) applySettingsControls({ 'julia-components': 'both', 'canvas-scale': '100', ...p.controls })
    else {
      document.getElementById('julia-components').value = 'both'
      syncZ0Controls()
    }
    // 復元後の式と配色に対応する精度で座標を読み込む。
    fractal.setZoom(applyEmbeddedInitialZoomCorrection(fxp.fromJSON(p.zoom)))
    fractal.setCenter(p.center.map(fxp.fromJSON))
    if (p.juliaView && juliaState.renderer) {
      juliaState.renderer.setZoom(fxp.fromJSON(p.juliaView.zoom))
      juliaState.renderer.center = p.juliaView.center.map(fxp.fromJSON)
    }
    showIterations()
    DOM.smoothToggle.checked = fractal.smooth
    return p
  } catch (e) {
    console.warn('Error restoring settings from params:', e?.message ? e.message : e)
  } finally {
    applyingSettings = false
  }
}

// 自動テストや外部利用向けに、主要レンダラークラスを公開する
export { JuliaRenderer, Mandelbrot }

initSupport()
if (document.readyState === 'complete') init()
else window.addEventListener('load', init, { once: true })

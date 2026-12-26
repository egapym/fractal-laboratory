// フラクタルとパレットのモデルに含まれない設定。Jump To、ファイル選択、再生などの一時的な操作は含めない。
export const SETTING_CONTROL_IDS = [
  'gpu', 'fullres', 'canvas-scale', 'supersampling',
  'orbit-toggle', 'orbit-mode', 'orbit-gradient-toggle', 'coordinate-grid-toggle', 'detail-toggle',
  'z0-components', 'julia-toggle', 'julia-components', 'buddha-gpu', 'buddha-iterations', 'buddha-palette', 'buddhaMode',
  'buddha-bandmode', 'buddha-sampling-range', 'buddha-brightness', 'buddha-gamma',
  'buddha-draw-speed', 'buddha-point-batch-size', 'buddha-continuous', 'buddha-fixed-samples',
  'anim-speed', 'anim-fps', 'anim-auto-adjust', 'anim-min-iterations',
]

const MAX_LINK_LENGTH = 256 * 1024
const MAX_LINK_ITERATIONS = 100_000
const MAX_LINK_SAMPLES = 10_000_000
const MAX_AUTO_SAMPLE_ITERATIONS = 10_000_000_000

// 倍率 10^12000 程度までの座標。倍率は小数点以下と同じ桁数の整数部を持つので、文字数はその二倍になる。
export const MAX_LINK_SCALE = 40_000
const MAX_LINK_DIGITS = 25_000

function isFixedPoint(value) {
  return Number.isInteger(value?.scale) && value.scale >= 0 && value.scale <= MAX_LINK_SCALE &&
    typeof value.bigInt === 'string' && value.bigInt.length <= MAX_LINK_DIGITS && /^-?\d+$/.test(value.bigInt)
}

function isView(value) {
  return isFixedPoint(value?.zoom) && /[1-9]/.test(value.zoom.bigInt) && !value.zoom.bigInt.startsWith('-') &&
    Array.isArray(value.center) && value.center.length === 2 && value.center.every(isFixedPoint)
}

function boundedInteger(value, fallback, max) {
  if (typeof value !== 'number' && typeof value !== 'string') return fallback
  const number = Number(value)
  return Number.isFinite(number) && number >= 1 ? Math.min(max, Math.floor(number)) : fallback
}

/**
 * 共有リンクの設定を読む。
 * @param {string} encoded
 * @param {(settings: object) => number} [longest] 手順に上限のある描画で扱える画角に限り、長い反復の上限を返す
 */
export function decodePermalinkSettings(encoded, longest) {
  if (typeof encoded !== 'string' || encoded.length > MAX_LINK_LENGTH) throw new Error('Permalink is too long')
  const settings = decodeSettings(encoded)
  if (!isView(settings)) throw new Error('Invalid permalink coordinates')
  const controls = { ...settings.controls }
  const maxIter = boundedInteger(settings.max_iter, 1000, Math.max(MAX_LINK_ITERATIONS, longest?.(settings) ?? 0))
  const samples = boundedInteger(controls['buddha-iterations'], 3_000_000, MAX_LINK_SAMPLES)
  if (controls['buddha-iterations'] !== undefined) controls['buddha-iterations'] = String(samples)

  // 共有リンクから無期限の描画や過大な描画を自動開始しない。
  const ss = Number(controls.supersampling)
  const sampleScale = [2, 4, 8].includes(ss) ? ss * ss : 1
  const buddhaView = settings.buddhaView === true && controls['buddha-continuous'] !== true &&
    samples * maxIter * sampleScale <= MAX_AUTO_SAMPLE_ITERATIONS
  return { ...settings, max_iter: maxIter, controls, buddhaView, juliaView: isView(settings.juliaView) ? settings.juliaView : null }
}

export function readSettingsControls(document) {
  return Object.fromEntries(SETTING_CONTROL_IDS.flatMap((id) => {
    const el = document.getElementById(id)
    return el ? [[id, el.type === 'checkbox' ? el.checked : el.value]] : []
  }))
}

export function writeSettingsControls(document, values) {
  const changed = []
  for (const id of SETTING_CONTROL_IDS) {
    const el = document.getElementById(id)
    const value = values?.[id]
    if (!el || value === undefined) continue
    const key = el.type === 'checkbox' ? 'checked' : 'value'
    if (key === 'checked' ? typeof value !== 'boolean' : typeof value !== 'string') continue
    if (el.tagName === 'SELECT' && !Array.from(el.options).some((opt) => opt.value === value)) continue
    if (key === 'checked' && value && el.disabled && (id === 'gpu' || id === 'buddha-gpu')) continue
    if (el[key] !== value) changed.push(id)
    el[key] = value
  }
  return changed
}

export function encodeSettings(params) {
  const bytes = new TextEncoder().encode(JSON.stringify(params))
  return encodeBytes(bytes)
}

function encodeBytes(bytes) {
  let binary = ''
  for (let i = 0; i < bytes.length; i += 8192) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 8192))
  }
  return btoa(binary)
}

export function decodeSettings(encoded) {
  const binary = atob(encoded)
  // 旧 Permalink では Latin-1 の btoa(JSON.stringify(...)) を使っていた。
  try {
    return JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(
      Uint8Array.from(binary, (char) => char.charCodeAt(0)),
    ))
  } catch {
    return JSON.parse(binary)
  }
}

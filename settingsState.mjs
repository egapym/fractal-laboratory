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

// 倍率 10^57000 程度までの座標。二進で並べると、Julia の座標を含めても MAX_LINK_LENGTH に収まる。
// 倍率は小数点以下と同じ桁数の整数部を持つので、文字数はその二倍になる。
export const MAX_LINK_SCALE = 190_000
const MAX_LINK_DIGITS = 115_000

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

// これより長い座標は、十進の文字列にせず二進のまま並べる。
const LONG_DIGITS = 1000
// 二進の座標を含む符号の印。以前の符号は必ず「{」の Base64（e）で始まる。
const PACKED = '_'

// 整数を「符号・位置・長さ・末尾の 0 のビット数」とバイト列に分ける。
function packInteger(text, parts, offset) {
  const negative = text.startsWith('-')
  let hex = BigInt(negative ? text.slice(1) : text).toString(16)
  // 10 の冪のように末尾に 0 が続く値は、その分を数だけで表す。
  const zeros = hex.length - hex.replace(/0+$/, '').length
  hex = hex.slice(0, hex.length - zeros)
  if (hex.length % 2) hex = '0' + hex
  const bytes = Uint8Array.from({ length: hex.length / 2 }, (_, i) => parseInt(hex.slice(2 * i, 2 * i + 2), 16))
  parts.push(bytes)
  return `${negative ? '-' : ''}@${offset}:${bytes.length}:${4 * zeros}`
}

function unpackInteger(text, bytes) {
  const match = /^(-?)@(\d{1,7}):(\d{1,6}):(\d{1,6})$/.exec(text)
  if (!match) return text
  const [offset, length, zeros] = match.slice(2).map(Number)
  if (!length || offset + length > bytes.length || zeros > 2 * MAX_LINK_SCALE) throw new Error('Invalid permalink coordinates')
  const hex = Array.from(bytes.subarray(offset, offset + length), (v) => v.toString(16).padStart(2, '0')).join('')
  return match[1] + (BigInt('0x' + hex) << BigInt(zeros))
}

/** 設定を文字列にする。長い座標がなければ、以前と同じ JSON の Base64 になる。 */
export function encodeSettings(params) {
  const parts = []
  let size = 0
  const json = JSON.stringify(params, (key, value) => {
    if (key !== 'bigInt' || typeof value !== 'string' || value.length <= LONG_DIGITS || !/^-?\d+$/.test(value)) return value
    const packed = packInteger(value, parts, size)
    size += parts.at(-1).length
    return packed
  })
  const text = new TextEncoder().encode(json)
  if (!size) return encodeBytes(text)
  const bytes = new Uint8Array(text.length + 1 + size)
  bytes.set(text)
  // JSON は 0 のバイトを含まないので、座標との区切りに使える。
  let at = text.length + 1
  for (const part of parts) {
    bytes.set(part, at)
    at += part.length
  }
  // URL の中で別の文字に置き換えられない Base64 にする。
  return PACKED + encodeBytes(bytes).replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/, '')
}

function encodeBytes(bytes) {
  let binary = ''
  for (let i = 0; i < bytes.length; i += 8192) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 8192))
  }
  return btoa(binary)
}

export function decodeSettings(encoded) {
  if (encoded.startsWith(PACKED)) {
    const binary = atob(encoded.slice(1).replaceAll('-', '+').replaceAll('_', '/'))
    const bytes = Uint8Array.from(binary, (char) => char.charCodeAt(0)), end = bytes.indexOf(0)
    if (end < 0) throw new Error('Invalid permalink')
    const numbers = bytes.subarray(end + 1)
    return JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes.subarray(0, end)),
      (key, value) => (key === 'bigInt' && typeof value === 'string' ? unpackInteger(value, numbers) : value))
  }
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

// サーバーは長い URL を受け付けない（Node の既定では 16 KB）。これより長い設定は、サーバーへ送られない # の後へ置く。
const MAX_QUERY_LENGTH = 6000

/** 共有リンクの URL から設定の文字列を読む。なければ null。 */
export function readLinkParams(url) {
  return new URLSearchParams(url.hash.slice(1)).get('params') ?? url.searchParams.get('params')
}

/** 設定の文字列を URL に入れる。null なら取り除く。 */
export function writeLinkParams(url, encoded) {
  const long = encoded?.length > MAX_QUERY_LENGTH
  if (encoded && !long) url.searchParams.set('params', encoded)
  else url.searchParams.delete('params')
  if (long) url.hash = 'params=' + encodeURIComponent(encoded)
  else if (new URLSearchParams(url.hash.slice(1)).has('params')) url.hash = ''
}

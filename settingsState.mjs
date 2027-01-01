import { bitLength } from './decimalText.mjs'

// フラクタルとパレットのモデルに含まれない設定。ファイル選択、再生などの一時的な操作は含めない。
export const SETTING_CONTROL_IDS = [
  'gpu', 'fullres', 'canvas-scale', 'supersampling',
  'orbit-toggle', 'orbit-mode', 'orbit-gradient-toggle', 'coordinate-grid-toggle', 'detail-toggle',
  'z0-components', 'julia-toggle', 'julia-components', 'buddha-gpu', 'buddha-iterations', 'buddha-palette', 'buddhaMode',
  'buddha-bandmode', 'buddha-sampling-range', 'buddha-brightness', 'buddha-gamma',
  'buddha-draw-speed', 'buddha-point-batch-size', 'buddha-continuous', 'buddha-fixed-samples',
  'anim-duration', 'anim-duration-fixed', 'anim-fps', 'anim-auto-adjust', 'anim-min-iterations',
  'mini-copy-min-zoom', 'mini-copy-max-zoom',
]

const MAX_LINK_LENGTH = 256 * 1024
const MAX_LINK_ITERATIONS = 100_000
const MAX_LINK_SAMPLES = 10_000_000

// 倍率 10^57000 程度までの座標。二進で並べると、Julia の座標を含めても MAX_LINK_LENGTH に収まる。
// 倍率は小数点以下と同じ桁数の整数部を持つので、十進に戻した文字数の上限はその二倍に合わせる。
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

/** 共有リンクの設定を読む。引数は checkSettings と同じ。 */
export function decodePermalinkSettings(encoded, longest) {
  if (typeof encoded !== 'string' || encoded.length > MAX_LINK_LENGTH) throw new Error('Permalink is too long')
  return checkSettings(decodeSettings(encoded), longest)
}

/**
 * 保存された設定の座標を確かめ、描画量を上限に収める。
 * @param {object} settings
 * @param {(settings: object) => number} [longest] 手順に上限のある描画で扱える画角に限り、長い反復の上限を返す
 */
export function checkSettings(settings, longest) {
  if (!isView(settings)) throw new Error('Invalid permalink coordinates')
  const controls = { ...settings.controls }
  const maxIter = boundedInteger(settings.max_iter, 1000, Math.max(MAX_LINK_ITERATIONS, longest?.(settings) ?? 0))
  const samples = boundedInteger(controls['buddha-iterations'], 3_000_000, MAX_LINK_SAMPLES)
  if (controls['buddha-iterations'] !== undefined) controls['buddha-iterations'] = String(samples)

  // 無期限に続く Continuous は共有リンクから自動開始しない。有限の描画は、上の上限に収めて Supersampling などによらず復元する。
  const buddhaView = settings.buddhaView === true && controls['buddha-continuous'] !== true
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

// リンクに書く設定の番号（並び順）と既定値。既定値と同じ設定は書かず、違う設定だけを番号と値で書く。
// 公開済みのリンクの意味が変わるため、並びと値は変えない。設定を増やすときは末尾に足す。
const WAVE = { amplitude: 1, median: 0.5, phase: 0, cycles: 1 }
export const LINK_FIELDS = [
  ['max_iter', 1000],
  ['smooth', true],
  ['fractalType', 'mandelbrot'],
  ['fractalLabel', 'Mandelbrot'],
  ['fractalDataPresetIndex', 'preset:0'],
  ['iterationFunction', 'z^2 + c'],
  ['z0', [0, 0]],
  ['escapeRadius', 4],
  ['buddhaView', false],
  ['palette.id', 'mandelbrot'],
  ['palette.normal', 'mandelbrot'],
  ['palette.trap', 'orbit_trap_custom'],
  ['palette.waves', [WAVE, WAVE, WAVE]],
  ['palette.waveBase', 'mandelbrot'],
  ['palette.waveBaseEdits', null],
  ['palette.edits', {}],
  ['palette.density', '1'],
  ['palette.rotate', '0'],
  ['controls.gpu', true],
  ['controls.fullres', false],
  ['controls.canvas-scale', '100'],
  ['controls.supersampling', '0'],
  ['controls.orbit-toggle', false],
  ['controls.orbit-mode', 'lines+dots'],
  ['controls.orbit-gradient-toggle', false],
  ['controls.coordinate-grid-toggle', false],
  ['controls.detail-toggle', false],
  ['controls.z0-components', 'both'],
  ['controls.julia-toggle', false],
  ['controls.julia-components', 'both'],
  ['controls.buddha-gpu', true],
  ['controls.buddha-iterations', '3000000'],
  ['controls.buddha-palette', 'Preset-01'],
  ['controls.buddhaMode', 'buddha'],
  ['controls.buddha-bandmode', 'perTrajectory'],
  ['controls.buddha-sampling-range', 'current'],
  ['controls.buddha-brightness', '1'],
  ['controls.buddha-gamma', '1.5'],
  ['controls.buddha-draw-speed', '0'],
  ['controls.buddha-point-batch-size', '64'],
  ['controls.buddha-continuous', false],
  ['controls.buddha-fixed-samples', false],
  // 以前の拡大の速さ。番号を保つために残し、読んだ値は使わない。
  ['controls.anim-speed', '0.15'],
  ['controls.anim-fps', '30'],
  ['controls.anim-auto-adjust', true],
  ['controls.anim-min-iterations', ''],
  ['customColors.orbitTrap.cosine_rgb', ['#002580', '#ffda80']],
  ['customColors.orbitTrap.hsl_capture', ['#ff0000']],
  ['customColors.orbitTrap.tia_triangle', ['#000000', '#33cc33', '#ffffff']],
  ['customColors.orbitTrap.inside', ['#000000']],
  ['customColors.buddha', ['#004370', '#00b3a7', '#ccc500', '#e63a0f']],
  ['orbitTrap.trapSpec.mode', 'distance_closest'],
  ['orbitTrap.trapSpec.shape', 'ring'],
  ['orbitTrap.trapSpec.tx', 0],
  ['orbitTrap.trapSpec.ty', 0],
  ['orbitTrap.trapSpec.size', 0.5],
  ['orbitTrap.trapSpec.angle', 0],
  ['orbitTrap.trapSpec.bitmapBackgroundColor', '#002580'],
  ['orbitTrap.trapSpec.threshold', 0.5],
  ['orbitTrap.trapSpec.startIter', 0],
  ['orbitTrap.trapSpec.captureStep', 1],
  ['orbitTrap.colorPattern', 'cosine_rgb'],
  ['orbitTrap.patternSettings', { cosine_rgb: { cycles: 3 }, tia_triangle: { cycles: 4 } }],
  // 廃止した設定。公開済みのリンクの番号がずれないように残す。
  ['controls.mini-copy-zoom', 'any'],
  ['controls.mini-copy-min-zoom', '1e5'],
  ['controls.mini-copy-max-zoom', '1e100'],
  // 自動で決めた再生時間は書かない。15 秒以外が書かれたリンクは、手動で決めたものとして読む。
  ['controls.anim-duration', '15'],
  ['controls.anim-duration-fixed', false],
]
const LINK_INDEX = new Map(LINK_FIELDS.map(([path], index) => [path, index]))

// 既定値と違う設定を [番号, 値, 番号, 値, …] に並べる。表にない設定は、番号の代わりに「.」で区切った名前を書く。
function changedFields(settings, prefix = '') {
  return Object.entries(settings).flatMap(([key, value]) => {
    const path = prefix + key, index = LINK_INDEX.get(path)
    if (value === undefined) return []
    if (index !== undefined) return JSON.stringify(value) === JSON.stringify(LINK_FIELDS[index][1]) ? [] : [index, value]
    return value && typeof value === 'object' && !Array.isArray(value) ? changedFields(value, path + '.') : [path, value]
  })
}

function setField(settings, path, value) {
  const keys = path.split('.'), last = keys.pop()
  let target = settings
  for (const key of keys) {
    // リンクの名前で Object.prototype などを書き換えられないよう、自身のプロパティだけをたどる。
    if (!Object.hasOwn(target, key)) target[key] = {}
    target = target[key]
  }
  target[last] = value
}

// 倍率の有効桁数（二進）。浅い画角の倍率はそのまま残り、深い画角でも画面の端のずれは 1e-19 画素程度にとどまる。
const ZOOM_BITS = 80
// 形式の印。別の形式の文字列を設定として読まないためにリンクの先頭へ付ける。
const LINK_FORMAT = '1'

// 0 以上の整数を、7 bit ずつ下位から並べる。
function writeCount(bytes, value) {
  for (; value > 127; value = Math.floor(value / 128)) bytes.push(value % 128 + 128)
  bytes.push(value)
}

function readCount(input) {
  let value = 0
  for (let unit = 1; unit <= 128 ** 3; unit *= 128) {
    const byte = input.bytes[input.at++]
    if (byte === undefined) break
    value += byte % 128 * unit
    if (byte < 128) return value
  }
  throw new Error('Invalid permalink')
}

// 整数を「バイト数と符号・末尾の 0 のビット数・残りのバイト列」で書く。深い画角の倍率は、末尾がほとんど 0 になる。
function writeInteger(bytes, value) {
  const hex = (value < 0n ? -value : value).toString(16), digits = hex.replace(/0+$/, '')
  if (!digits) return writeCount(bytes, 0)
  const low = parseInt(digits.at(-1), 16), odd = 31 - Math.clz32(low & -low)
  let rest = (BigInt('0x' + digits) >> BigInt(odd)).toString(16)
  if (rest.length % 2) rest = '0' + rest
  writeCount(bytes, rest.length + (value < 0n ? 1 : 0))
  writeCount(bytes, 4 * (hex.length - digits.length) + odd)
  for (let i = 0; i < rest.length; i += 2) bytes.push(parseInt(rest.slice(i, i + 2), 16))
}

function readInteger(input) {
  const size = readCount(input), length = size >> 1
  if (!length) return 0n
  const zeros = readCount(input), end = input.at + length
  if (end > input.bytes.length || zeros > 2 * MAX_LINK_SCALE) throw new Error('Invalid permalink coordinates')
  const hex = Array.from(input.bytes.subarray(input.at, end), (byte) => byte.toString(16).padStart(2, '0')).join('')
  input.at = end
  const value = BigInt('0x' + hex) << BigInt(zeros)
  return size % 2 ? -value : value
}

// 有効桁数だけを残す。倍率の表示は下の桁を切り捨てるので、1e100 が 9.9e99 と表示されないよう切り上げる。
function roundZoom(value) {
  const extra = bitLength(value) - ZOOM_BITS
  return extra > 0 ? -(-value >> BigInt(extra)) << BigInt(extra) : value
}

// 倍率と中心は同じ小数桁数を持つので、桁数は一度だけ書く。違うときは、値を変えずに多い方へそろえる。
function writeView(bytes, { zoom, center }) {
  const values = [zoom, ...center], scale = Math.max(...values.map((value) => value.scale))
  const [scaledZoom, ...scaledCenter] = values.map((value) => BigInt(value.bigInt) << BigInt(scale - value.scale))
  writeCount(bytes, scale)
  for (const value of [roundZoom(scaledZoom), ...scaledCenter]) writeInteger(bytes, value)
}

function readView(input) {
  const scale = readCount(input), read = () => ({ bigInt: String(readInteger(input)), scale })
  const zoom = read()
  return { center: [read(), read()], zoom }
}

/**
 * 設定を、URL の中で別の文字に置き換えられない文字列にする。
 * 座標は二進のまま並べ、ほかの設定は LINK_FIELDS と違うものだけを書く。長さは、倍率の桁数に比例する中心座標でほぼ決まる。
 */
export function encodeSettings({ center, zoom, juliaView, ...settings }) {
  const bytes = []
  writeView(bytes, { center, zoom })
  bytes.push(juliaView ? 1 : 0)
  if (juliaView) writeView(bytes, juliaView)
  const fields = new TextEncoder().encode(JSON.stringify(changedFields(settings)).slice(1, -1))
  return LINK_FORMAT + encodeBytes(Uint8Array.from([...bytes, ...fields]))
}

function encodeBytes(bytes) {
  let binary = ''
  for (let i = 0; i < bytes.length; i += 8192) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 8192))
  }
  return btoa(binary).replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/, '')
}

/** 文字列を設定に戻す。書かれていない設定は LINK_FIELDS の既定値になる。 */
export function decodeSettings(encoded) {
  if (!encoded.startsWith(LINK_FORMAT)) throw new Error('Unsupported permalink format')
  const binary = atob(encoded.slice(1).replaceAll('-', '+').replaceAll('_', '/'))
  const input = { bytes: Uint8Array.from(binary, (char) => char.charCodeAt(0)), at: 0 }
  const view = readView(input)
  const juliaView = readCount(input) ? readView(input) : null
  const fields = JSON.parse('[' + new TextDecoder('utf-8', { fatal: true }).decode(input.bytes.subarray(input.at)) + ']')
  const settings = {}
  for (const [path, value] of LINK_FIELDS) setField(settings, path, structuredClone(value))
  for (let i = 0; i < fields.length; i += 2) {
    const path = typeof fields[i] === 'string' ? fields[i] : LINK_FIELDS[fields[i]]?.[0]
    if (!path || i + 1 === fields.length) throw new Error('Invalid permalink')
    setField(settings, path, fields[i + 1])
  }
  return { ...settings, ...view, juliaView }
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

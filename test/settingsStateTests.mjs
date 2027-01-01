import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { SETTING_CONTROL_IDS, LINK_FIELDS, readSettingsControls, writeSettingsControls,
  encodeSettings, decodeSettings, decodePermalinkSettings } from '../settingsState.mjs'

const zero = { bigInt: '0', scale: 60 }
const view = { zoom: { bigInt: '1152921504606846976', scale: 60 }, center: [zero, zero] }

// 既定の設定は座標だけのリンクになり、省いた設定は既定値で戻る。並びと既定値が変わると、公開済みのリンクの意味が変わる。
const defaults = decodeSettings(encodeSettings(view))
assert.equal(encodeSettings(defaults), encodeSettings(view))
assert.ok(encodeSettings(view).length < 24)
assert.deepEqual(decodeSettings('1QAJAAQM_AQABQAJAAQAA').center, [{ bigInt: '-9223372036854775808', scale: 64 }, { bigInt: '0', scale: 64 }])
assert.equal(createHash('sha256').update(JSON.stringify(LINK_FIELDS.slice(0, 63))).digest('hex'),
  'a6b4a6c81d3af6e41121e4bfe12ca9762673e22123d0905a6b3bc01333fdcbb1', 'Published link fields must keep their order and defaults; append new ones')
for (const id of SETTING_CONTROL_IDS) assert.ok(LINK_FIELDS.some(([path]) => path === 'controls.' + id), `Append controls.${id} to LINK_FIELDS`)

// すべての設定を既定値から変えても、表にない設定と日本語も含めて同じ値に戻る。
const everyField = structuredClone({ ...defaults, juliaView: { zoom: view.zoom, center: [zero, { bigInt: '-3', scale: 60 }] }, note: '日本語 🌀' })
LINK_FIELDS.forEach(([path], index) => {
  const keys = path.split('.'), last = keys.pop()
  keys.reduce((target, key) => target[key], everyField)[last] = ['値', index]
})
assert.deepEqual(decodeSettings(encodeSettings(everyField)), everyField)

// 以前の形式と壊れたリンクは読まない。リンクの名前で組み込みのオブジェクトを書き換えない。
assert.throws(() => decodeSettings(btoa(JSON.stringify(view))), /Unsupported permalink format/)
const link = encodeSettings({ ...view, max_iter: 500 })
// 座標の途中で切れたリンクは、ずれた位置を表示せずに誤りにする。
for (let length = 1; length < encodeSettings(view).length; length++) assert.throws(() => decodeSettings(link.slice(0, length)), `${length} characters`)
const append = (fields) => '1' + Buffer.concat([Buffer.from(encodeSettings(view).slice(1), 'base64url'), Buffer.from(fields)]).toString('base64url')
assert.equal(decodeSettings(append('0,500')).max_iter, 500)
// 拡大の速さを設定していた頃のリンクは、再生時間の既定値で開く。
const speedLink = decodeSettings(append(`${LINK_FIELDS.findIndex(([path]) => path === 'controls.anim-speed')},"2"`))
assert.equal(speedLink.controls['anim-duration'], '15')
assert.ok(!SETTING_CONTROL_IDS.includes('anim-speed'))
assert.equal(speedLink.controls['anim-duration-fixed'], false)
for (const fields of ['0', '9999,1', '-1,1', 'null,1', '{']) assert.throws(() => decodeSettings(append(fields)), fields)
decodeSettings(append('"__proto__.polluted",1,"constructor.prototype.polluted",1'))
assert.equal({}.polluted, undefined)
const restore = (settings) => decodePermalinkSettings(encodeSettings({ ...view, ...settings }))
assert.equal(restore({ max_iter: 1000, buddhaView: true }).buddhaView, true)
assert.equal(restore({ max_iter: 1000, buddhaView: true, controls: { 'buddha-continuous': true } }).buddhaView, false)
const oversized = restore({ max_iter: 1e14, buddhaView: true, controls: { 'buddha-iterations': '999999999' } })
assert.equal(oversized.max_iter, 100_000)
assert.equal(oversized.controls['buddha-iterations'], '10000000')
assert.equal(oversized.buddhaView, true)
// 画面で描ける有限の Buddhabrot は、反復回数・標本数・Supersampling を増やしたリンクでも復元する。
for (const settings of [{ max_iter: 5000 }, { controls: { 'buddha-iterations': '10000000' }, max_iter: 1001 },
  ...['2', '4', '8', '16'].map((supersampling) => ({ controls: { supersampling } }))]) {
  assert.equal(restore({ ...settings, buddhaView: true }).buddhaView, true, JSON.stringify(settings))
}
// 無効なスライダーの値は保存し、表示選択はラジオごとではなく確定した buddhaView を使う。
const inactiveBuddhaSettings = restore({ buddhaView: false, controls: {
  'buddha-draw-speed': '0', 'buddha-point-batch-size': '37',
} })
assert.equal(inactiveBuddhaSettings.controls['buddha-point-batch-size'], '37')
assert.equal(inactiveBuddhaSettings.buddhaView, false)
assert.ok(!SETTING_CONTROL_IDS.some(id => id.startsWith('canvas-view-')))
assert.throws(() => restore({ zoom: { ...view.zoom, scale: 2 ** 30 } }), /Invalid permalink/)
assert.throws(() => decodePermalinkSettings('A'.repeat(256 * 1024 + 1)), /Permalink is too long/)
const controls = new Map(SETTING_CONTROL_IDS.map((id) => [id, { value: '1', type: 'number' }]))
controls.set('gpu', { type: 'checkbox', checked: false, disabled: true })
controls.set('orbit-mode', { tagName: 'SELECT', type: 'select-one', value: 'lines', options: [{ value: 'lines' }, { value: 'dots' }] })
const document = { getElementById: (id) => controls.get(id) }
const initial = readSettingsControls(document)
writeSettingsControls(document, { gpu: true, 'orbit-mode': 'dots', 'buddha-iterations': '900', unknown: 'x' })
assert.equal(controls.get('gpu').checked, false, 'Unsupported GPU stays off')
assert.equal(controls.get('orbit-mode').value, 'dots')
writeSettingsControls(document, { 'orbit-mode': 'invalid', 'buddha-iterations': null })
assert.equal(controls.get('orbit-mode').value, 'dots')
assert.equal(controls.get('buddha-iterations').value, '900')
writeSettingsControls(document, initial)
assert.deepEqual(readSettingsControls(document), initial, 'All controls return to their captured defaults')

// HTML のすべての設定を調べ、追加時に保存やリセットの対応漏れを検出する。
const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8')
const modelControls = new Set(['fractalType', 'iterationFunction', 'max-iterations', 'smooth',
  'z0-real', 'z0-imag', 'escape-radius', 'palette-density',
  'palette-density-input', 'palette-rotate-input', 'trap-enabled', 'trap-preset', 'palette-rotate', 'coordX', 'coordY', 'coordZoom',
  'buddha-toggle', 'canvas-view-normal', 'canvas-view-buddhabrot', 'ot-bitmap-file', 'anim-seek'])
for (const match of html.matchAll(/<(input|select)\b[^>]*\bid="([^"]+)"[^>]*>/gs)) {
  const id = match[2]
  assert.ok(SETTING_CONTROL_IDS.includes(id) || modelControls.has(id) || id.startsWith('ot-'), `Unaccounted control: ${id}`)
}
const appSource = readFileSync(new URL('../index.js', import.meta.url), 'utf8')
assert.match(appSource, /delete spec\.bitmapData[\s\S]*delete spec\.bitmapWidth[\s\S]*delete spec\.bitmapHeight/,
  'Permalinks must omit uploaded bitmap data')
assert.match(appSource, /restorePermalinkTrapSpec\(custom, p\.palette\.trapSpec\)/)
assert.match(appSource, /restorePermalinkTrapSpec\(custom, p\.orbitTrap\.trapSpec\)/)
const trapRestoreSource = appSource.slice(appSource.indexOf('function restorePermalinkTrapSpec('), appSource.indexOf('function initFromParams('))
assert.doesNotMatch(trapRestoreSource, /bitmapData|bitmapWidth|bitmapHeight|\.\.\.source/,
  'Legacy permalink bitmap data and unspecified keys must be ignored')
assert.doesNotMatch(appSource, /encodeBytes\(spec\.bitmapData\)|decodeBytes\(spec\.bitmapData\)/,
  'Bitmap bytes must not be encoded into or decoded from permalinks')
assert.match(appSource, /const selectedPresetValue = DOM\.fractalTypeSelect\.value[\s\S]*const selectedPreset = functionPresets\[selectedPresetIndex\]/,
  'Reset All must derive its defaults from the selected Fractal Type')
const resetSource = appSource.slice(appSource.indexOf('function reset() {'), appSource.indexOf('function resetPosition() {'))
assert.doesNotMatch(resetSource, /normalizeFractalTypeParams\(/,
  'Reset All must not replace the selected Fractal Type with the global default')
console.log('PASS: all settings controls audited, reset preserves Fractal Type, compact links, and bitmap exclusion')

// 色の編集値は旧リンクと同じ並びを保つ。周期の上限（4 番目）を保存したリンクも、上限を無視して読む。
globalThis.document = { documentElement: { lang: 'en' } }
const { paletteEdits, restoreEdits } = await import('../paletteEditor.mjs')
delete globalThis.document
const id = 'orbit_period_custom'
const readPalette = (values) => restoreEdits(restore({ palette: { id, edits: { [id]: values } } }).palette)
for (const saved of [[], [64], [512], ['64'], [null]]) {
  const restored = readPalette([0.42, 0.6, true, ...saved])
  assert.deepEqual(restored.periodStyle, { saturation: 0.42, lightness: 0.6 })
  assert.equal(restored.showPeriodLabels, true)
  assert.deepEqual(paletteEdits()[id], [0.42, 0.6, true])
}
assert.equal(restoreEdits({ id: 'orbit_period_labels_custom', edits: { orbit_period_labels_custom: [0.45, 0.6] } }).showPeriodLabels, true)
restoreEdits()
assert.ok(!Object.hasOwn(paletteEdits(), id))

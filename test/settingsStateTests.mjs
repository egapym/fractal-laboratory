import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { SETTING_CONTROL_IDS, readSettingsControls, writeSettingsControls,
  encodeSettings, decodeSettings, decodePermalinkSettings } from '../settingsState.mjs'

const settings = { label: '日本語 🌀', controls: { gpu: false }, orbitTrap: { threshold: 0 } }
assert.deepEqual(decodeSettings(encodeSettings(settings)), settings)
assert.deepEqual(decodeSettings(btoa(JSON.stringify({ label: 'Lava é' }))), { label: 'Lava é' })
const zero = { bigInt: '0', scale: 60 }
const view = { zoom: { bigInt: '1152921504606846976', scale: 60 }, center: [zero, zero] }
const restore = (settings) => decodePermalinkSettings(encodeSettings({ ...view, ...settings }))
assert.equal(restore({ max_iter: 1000, buddhaView: true }).buddhaView, true)
assert.equal(restore({ max_iter: 1000, buddhaView: true, controls: { 'buddha-continuous': true } }).buddhaView, false)
const oversized = restore({ max_iter: 1e14, buddhaView: true, controls: { 'buddha-iterations': '999999999' } })
assert.equal(oversized.max_iter, 100_000)
assert.equal(oversized.controls['buddha-iterations'], '10000000')
assert.equal(oversized.buddhaView, false)
// 無効なスライダーの値は保存し、表示選択はラジオごとではなく確定した buddhaView を使う。
const inactiveBuddhaSettings = restore({ buddhaView: false, controls: {
  'buddha-draw-speed': '0', 'buddha-point-batch-size': '37',
} })
assert.equal(inactiveBuddhaSettings.controls['buddha-point-batch-size'], '37')
assert.equal(inactiveBuddhaSettings.buddhaView, false)
assert.ok(!SETTING_CONTROL_IDS.some(id => id.startsWith('canvas-view-')))
assert.throws(() => restore({ zoom: { ...view.zoom, scale: 2 ** 30 } }), /Invalid permalink coordinates/)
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
  'palette-density-input', 'palette-rotate-input', 'trap-enabled', 'palette-rotate', 'coordX', 'coordY', 'coordZoom',
  'buddha-toggle', 'canvas-view-normal', 'canvas-view-buddhabrot', 'jump-to', 'ot-bitmap-file'])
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
console.log('PASS: all settings controls audited, reset preserves Fractal Type, legacy links, and bitmap exclusion')

// 色の編集値は旧リンクと同じ並びを保ち、欠落・不正な上限を既定値へ戻す。
globalThis.document = { documentElement: { lang: 'en' } }
const { paletteEdits, restoreEdits } = await import('../paletteEditor.mjs')
delete globalThis.document
const id = 'orbit_period_custom'
const readPalette = (values) => restoreEdits(restore({ palette: { id, edits: { [id]: values } } }).palette)
assert.deepEqual(readPalette([0.42, 0.6, true, 64]).periodStyle, { saturation: 0.42, lightness: 0.6, maxPeriod: 64 })
assert.deepEqual(paletteEdits()[id], [0.42, 0.6, true, 64])
assert.equal(readPalette([0.42, 0.6, true, 253]).periodStyle.maxPeriod, 253, 'Keep an explicitly saved old maximum')
assert.deepEqual(paletteEdits()[id], [0.42, 0.6, true, 253])
assert.equal(readPalette([0.42, 0.6, true, 512]).periodStyle.maxPeriod, 512)
for (const invalid of [undefined, 0, 513, 64.5, '64', null]) {
  const restored = readPalette([0.42, 0.6, true, invalid])
  assert.equal(restored.periodStyle.maxPeriod, 64)
  assert.equal(restored.showPeriodLabels, true)
}
assert.equal(restoreEdits({ id: 'orbit_period_labels_custom', edits: { orbit_period_labels_custom: [0.45, 0.6] } }).showPeriodLabels, true)
restoreEdits()
assert.ok(!Object.hasOwn(paletteEdits(), id))

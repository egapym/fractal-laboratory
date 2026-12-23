import {
  CUSTOM_ORBIT_TRAP_PALETTE, defaultWaves, editableCopy, getPalette, initPallet, MAX_ORBIT_PERIOD, PALETTES, PRESETS,
  parseCondition, readWaves, RGB_WAVES, WavePalette, WAVE_FIELDS,
} from './palette.js'
import { translate as t } from './site-i18n.mjs'

const el = (id) => document.getElementById(id)

function swatch(parent, name, apply, showName = true) {
  const button = document.createElement('button')
  button.type = 'button'
  button.setAttribute('aria-label', name)
  button.addEventListener('click', apply)
  const canvas = document.createElement('canvas')
  canvas.width = 120
  canvas.height = 30
  button.append(canvas)
  if (showName) button.append(name)
  parent.append(button)
  return canvas.getContext('2d')
}

function drawCurves(item, channel) {
  const canvas = el('rgb-curves')
  const ctx = canvas.getContext('2d')
  const { width, height } = canvas
  ctx.fillStyle = '#121c30'
  ctx.fillRect(0, 0, width, height)
  const colors = ['#ff6e75', '#65e58d', '#68afff']
  const values = Array.from({ length: width }, (_, x) => item.getColor(100 * x / width, 0))
  colors.forEach((color, i) => {
    ctx.strokeStyle = color
    ctx.lineWidth = 3
    ctx.globalAlpha = channel === -1 || channel === i ? 1 : 0.32
    ctx.beginPath()
    for (let x = 0; x < width; x++) ctx.lineTo(x, 6 + (1 - values[x][i] / 255) * (height - 38))
    ctx.stroke()
  })
  ctx.globalAlpha = 1
  values.forEach((color, x) => {
    ctx.fillStyle = `rgb(${color})`
    ctx.fillRect(x, height - 24, 1, 24)
  })
}

// 同じ項目定義を入力欄、共有リンクの検証、初期値への復元に使う。
function fieldsFor(item) {
  const fields = []
  const color = (name, obj, key) => fields.push({ name, obj, key, type: 'color' })
  const number = (name, obj, key, min = 0, max = 1, step = 0.01) =>
    fields.push({ name, obj, key, type: 'number', min, max, step })
  const adjustment = (name, obj, key, min = 0, max = 1, step = 0.01) =>
    fields.push({ name, obj, key, type: 'number', min, max, step, adjustment: true })
  if (item.colorsOrbitPeriod) {
    adjustment('Saturation', item.periodStyle, 'saturation')
    adjustment('Lightness', item.periodStyle, 'lightness')
    fields.push({ name: 'Show labels', obj: item, key: 'showPeriodLabels', type: 'checkbox' })
    // 旧リンクの彩度・明度・ラベルをそのまま読めるよう、末尾に追加する。
    adjustment('Maximum period', item.periodStyle, 'maxPeriod', 1, MAX_ORBIT_PERIOD, 1)
    return fields
  }
  if (item.convergence) {
    adjustment('Saturation', item, 'saturation')
    return fields
  }
  if (item.condition) {
    fields.push({ name: 'Condition', obj: item, key: 'condition', type: 'text' })
    color('True', item, 'color1')
    color('False', item, 'color2')
  }
  if (item.colors) item.colors.forEach((_, i) => color(t('Color') + ' ' + (i + 1), item.colors, i))
  if (item.color) color('Outside', item, 'color')
  if (item.wavelengths) ['Red', 'Green', 'Blue'].forEach((name, i) => number(name, item.wavelengths, i, 1, 1000, 1))
  if (item.id === 'gray_scale') {
    number('Minimum', item, 'min', 0, 255, 1)
    number('Maximum', item, 'max', 0, 255, 1)
  }
  color('Inside Set', item, 'inSetColor')
  return fields
}

function fieldValue({ obj, key, type }) {
  const value = obj[key]
  return type === 'color' ? '#' + value.map((n) => n.toString(16).padStart(2, '0')).join('') : value
}

function writeField(item, field, value) {
  const { obj, key, type, min, max, step } = field
  if (type === 'color') {
    if (typeof value !== 'string' || !/^#[a-f0-9]{6}$/i.test(value)) return false
    obj[key] = [1, 3, 5].map((offset) => Number.parseInt(value.slice(offset, offset + 2), 16))
    if (item.colors) item.interpolationFunctions = null
  } else if (type === 'checkbox') {
    if (typeof value !== 'boolean') return false
    obj[key] = value
  } else if (type === 'text') {
    const matches = parseCondition(value)
    if (!matches) return false
    item.matches = matches
    obj[key] = value
  } else {
    if (!Number.isFinite(value) || value < min || value > max || (step === 1 && !Number.isInteger(value))) return false
    obj[key] = value
  }
  return true
}

const custom = PALETTES.filter((item) => item.custom)
const defaults = new Map(custom.map((item) => [item, fieldsFor(item).map(fieldValue)]))

export function paletteEdits() {
  const edits = {}
  for (const item of custom) {
    const values = fieldsFor(item).map(fieldValue)
    if (item.condition && item.presetId === 'grid') values.push('grid')
    if (values.some((value, i) => value !== defaults.get(item)[i])) edits[item.id] = values
  }
  return edits
}

function restoreFields(item, values, fallback = defaults.get(item)) {
  fieldsFor(item).forEach((field, i) => {
    if (!Array.isArray(values) || !writeField(item, field, values[i])) {
      if (fallback) writeField(item, field, fallback[i])
    }
  })
}

// 旧リンクで直接変更されていたプリセットは複製し、読み取り専用の元データを保護する。
function waveBase(id, values) {
  const preset = PRESETS.find((item) => item.supportsSmooth && item.id === id)
  if (!preset || !Array.isArray(values)) return preset
  const base = Object.assign(Object.create(Object.getPrototypeOf(preset)), preset)
  if (preset.colors) base.colors = preset.colors.slice()
  if (preset.wavelengths) base.wavelengths = preset.wavelengths.slice()
  restoreFields(base, values)
  return base
}

export function waveSettings() {
  const base = RGB_WAVES.base
  return {
    waves: RGB_WAVES.waves,
    waveBase: base?.id ?? null,
    waveBaseEdits: base && !PRESETS.includes(base) ? fieldsFor(base).map(fieldValue) : undefined,
  }
}

export function restoreEdits(data) {
  const edits = data?.edits
  const active = getPalette(data?.id ?? 'mandelbrot')
  const sourceId = active.trapSpec ? data?.normal : data?.id
  // 統合前に両方の配色を保存したリンクは、選択中だった方を優先する。
  const legacyLabels = sourceId === 'orbit_period_labels_custom' ||
    (sourceId === 'orbit_period_labels' && Array.isArray(edits?.orbit_period_labels))
  const legacyPattern = ['stripe_custom', 'grid_custom'].includes(sourceId) ||
    (['stripe', 'grid'].includes(sourceId) && Array.isArray(edits?.[sourceId]))
  const source = legacyPattern ? getPalette('pattern_custom') :
    getPalette(legacyLabels ? 'orbit_period_custom' : sourceId ?? 'mandelbrot')
  const legacyId = source.supportsSmooth && !source.custom && Array.isArray(edits?.[source.id]) ? source.id : null
  const waves = readWaves(data?.waves)
  const base = legacyId ? waveBase(legacyId, edits[legacyId]) :
    waves ? waveBase(data.waveBase, data.waveBaseEdits) : getPalette('mandelbrot')
  Object.assign(RGB_WAVES, new WavePalette(base))
  if (waves && !legacyId) RGB_WAVES.waves = waves
  for (const item of custom) {
    if (item === RGB_WAVES && legacyId) continue
    if (item.condition) {
      // Grid は符号、Stripe は反復回数で集合内部を判定するため、編集元も復元する。
      const key = legacyPattern ? sourceId :
        ['pattern_custom', 'stripe_custom', 'grid_custom', 'stripe', 'grid'].find((id) => Array.isArray(edits?.[id]))
      const saved = key && edits?.[key]
      const grid = key === 'grid_custom' || key === 'grid' || (key === 'pattern_custom' && saved[4] === 'grid')
      const preset = getPalette(grid ? 'grid' : 'stripe')
      item.presetId = preset.id
      restoreFields(item, saved, fieldsFor(preset).map(fieldValue))
      continue
    }
    const values = edits?.[item.id] ?? edits?.[item.presetId]
    if (item.colorsOrbitPeriod && legacyLabels) {
      restoreFields(item, edits?.[sourceId])
      item.showPeriodLabels = true
    } else if (item.colorsOrbitPeriod && !values && sourceId !== item.id && Array.isArray(edits?.orbit_period_labels_custom)) {
      restoreFields(item, edits.orbit_period_labels_custom)
      item.showPeriodLabels = true
    } else {
      restoreFields(item, values)
    }
  }
  if (legacyId) return RGB_WAVES
  if (!source.custom && Array.isArray(edits?.[source.id])) return getPalette(source.id + '_custom')
  return source
}

function showAdjustment(container, item, field, changed) {
  const id = 'palette-' + field.key
  const label = document.createElement('label')
  label.id = id + '-label'
  label.htmlFor = id + '-range'
  label.textContent = t(field.name)
  const number = document.createElement('input')
  const bounds = { min: field.min, max: field.max, step: field.step, value: fieldValue(field) }
  Object.assign(number, bounds, { id, type: 'number', className: 'form-control form-control-sm', required: true })
  const range = document.createElement('input')
  Object.assign(range, bounds, { id: label.htmlFor, type: 'range', className: 'form-range' })
  number.setAttribute('aria-labelledby', label.id)
  container.append(label, range)
  const isPeriodLimit = field.key === 'maxPeriod'
  const error = document.createElement('div')
  error.id = id + '-error'
  error.className = 'invalid-feedback'
  error.textContent = isPeriodLimit
    ? t('Enter a whole number from {min} to {max}. The last valid value is still in use.', bounds)
    : t('Invalid value. The previous setting is still active.')
  container.append(number, error)
  const markInvalid = (invalid) => {
    number.classList.toggle('is-invalid', invalid)
    number.setAttribute('aria-invalid', String(invalid))
    if (invalid) number.setAttribute('aria-describedby', error.id)
    else number.removeAttribute('aria-describedby')
  }
  number.addEventListener('input', () => {
    // 上限を打ち替える途中の空欄は、入力欄から離れるまでエラーにしない。
    if (isPeriodLimit && number.value === '' && !number.validity.badInput) {
      markInvalid(false)
      return
    }
    const valid = number.validity.valid && writeField(item, field, number.valueAsNumber)
    markInvalid(!valid)
    if (!valid) return
    range.value = number.value
    changed()
  })
  if (isPeriodLimit) number.addEventListener('blur', () => {
    if (number.validity.valueMissing) markInvalid(true)
  })
  range.addEventListener('input', () => {
    if (!writeField(item, field, range.valueAsNumber)) return
    number.value = range.value
    markInvalid(false)
    changed()
  })
}

function showFields(item, changed) {
  const container = el('palette-fields')
  const fields = fieldsFor(item)
  container.replaceChildren()
  container.classList.toggle('color-adjustments', fields.some((field) => field.adjustment))
  el('wave-fields').hidden = !item.waves
  for (const field of fields) {
    if (field.adjustment) {
      showAdjustment(container, item, field, changed)
      continue
    }
    const label = document.createElement('label')
    label.textContent = t(field.name)
    const input = document.createElement('input')
    input.type = field.type
    if (field.type === 'checkbox') {
      label.className = 'form-check form-switch m-0'
      input.className = 'form-check-input'
      input.setAttribute('role', 'switch')
      input.checked = fieldValue(field)
      input.addEventListener('change', () => {
        writeField(item, field, input.checked)
        changed()
      })
      label.prepend(input)
      container.append(label)
      continue
    }
    input.value = fieldValue(field)
    input.className = 'form-control form-control-sm'
    label.append(input)
    if (input.type === 'color') input.classList.add('form-control-color', 'w-100', 'p-1')
    if (input.type === 'number') {
      Object.assign(input, { min: field.min, max: field.max, step: field.step })
    }
    if (input.type === 'text') {
      label.className = 'condition'
      input.maxLength = 160
      input.spellcheck = false
      const hint = document.createElement('div')
      hint.className = 'form-text'
      hint.textContent = t('n = iterations, s = 1 for matching signs or 2 for opposite signs. Example: n % 6 < 3 && s == 1')
      label.append(hint)
      input.addEventListener('keydown', (event) => {
        if (event.key === 'Enter') input.blur()
      })
    }
    const error = document.createElement('div')
    error.className = 'invalid-feedback'
    error.textContent = t('Invalid value. The previous setting is still active.')
    input.after(error)
    input.addEventListener(input.type === 'text' ? 'change' : 'input', () => {
      const value = input.type === 'number' ? input.valueAsNumber : input.value
      const valid = input.validity.valid && writeField(item, field, value)
      input.classList.toggle('is-invalid', !valid)
      input.setAttribute('aria-invalid', String(!valid))
      if (valid) changed()
    })
    container.append(label)
  }
}

export function initPaletteEditor(select) {
  const previews = new Map()
  const trap = CUSTOM_ORBIT_TRAP_PALETTE
  const patterns = new Map()
  const channels = [...el('rgb-channels').children]
  const controls = []
  let channel = -1
  let editing
  let draft
  el('custom-heading').textContent = t('Custom')

  const previewOnly = PRESETS.slice(0, PRESETS.findIndex((item) => item.id === 'gray_scale') + 1)
  for (const item of PALETTES) {
    if (item === trap) continue
    if (item.trapSpec) {
      const button = document.createElement('button')
      button.type = 'button'
      button.className = 'btn btn-sm btn-outline-secondary'
      button.textContent = t(item.name).replace(/^Orbit trap |^軌道トラップ：/, '').replace('(HSL)', 'HSL')
      button.addEventListener('click', () => select(item))
      el('trap-presets').append(button)
      continue
    }
    const showLabel = !previewOnly.includes(item)
    const group = el(item.custom ? 'custom-swatches' : showLabel ? 'palette-labeled' : 'palette-previews')
    const ctx = swatch(group, t(item.name), () => select(item), showLabel)
    if (item.custom) ctx.canvas.parentElement.setAttribute('aria-label', t('Custom') + ' ' + t(item.name))
    ctx.canvas.parentElement.dataset.palette = item.id
    previews.set(item, ctx)
    drawSwatch(item)
  }

  for (const [id, name] of [['cosine_rgb', 'Cosine RGB'], ['hsl_capture', 'HSL Capture'], ['tia_triangle', 'TIA Triangle']]) {
    const ctx = swatch(el('trap-swatches'), t(name), () => {
      trap.setColorPattern(id)
      select(trap)
    })
    ctx.canvas.parentElement.title = t(name)
    patterns.set(id, ctx)
  }

  function drawSwatch(item) {
    const ctx = previews.get(item)
    item.renderPreview(ctx, ctx.canvas.width, ctx.canvas.height, initPallet(item, 0, 0, null, 100), 0)
  }

  function syncTrap() {
    for (const [id, ctx] of patterns) {
      const active = trap._colorPatternId === id
      ctx.canvas.parentElement.setAttribute('aria-pressed', String(active))
      const fn = trap.colorFunction(id)
      for (let x = 0; x < ctx.canvas.width; x++) {
        const v = x / ctx.canvas.width
        ctx.fillStyle = 'rgb(' + fn(id === 'hsl_capture' ? 1 + v * 12 : v).join(',') + ')'
        ctx.fillRect(x, 0, 1, ctx.canvas.height)
      }
    }
  }

  function showName(item) {
    const name = t(item.name)
    el('editing-name').textContent = item === RGB_WAVES && item.base ? name + ' · ' + t(item.base.name) :
      item.custom ? t('Custom') + ' · ' + name : name
  }

  function sync(item, usingTrap) {
    if (item.custom && !usingTrap) el('palette-editor').open = true
    for (const [entry, ctx] of previews) {
      ctx.canvas.parentElement.setAttribute('aria-pressed', String(!usingTrap && entry === item))
    }
    syncTrap()
    drawSwatch(item)
    if (editing === item) return
    editing = item
    showName(item)
    draft = item.custom ? item : editableCopy(item)
    showFields(draft, commit)
    if (draft.waves) refresh()
  }

  function commit() {
    // 入力欄を作り直さず、スライダーのドラッグと数値入力を継続できるようにする。
    const target = getPalette(draft.id)
    if (target !== draft) Object.assign(target, draft)
    editing = target
    showName(target)
    select(target)
  }

  function refresh(skip = null) {
    channels.forEach((button, i) => button.setAttribute('aria-pressed', String(i === channel + 1)))
    for (const [key, range, number] of controls) {
      const value = draft.waves[Math.max(channel, 0)][key]
      if (skip !== range) range.value = value
      if (skip !== number) number.value = value
    }
    drawCurves(draft, channel)
  }

  function apply(waves, skip = null) {
    draft.waves = waves
    refresh(skip)
    commit()
  }

  channels.forEach((button, i) => button.addEventListener('click', () => {
    channel = i - 1
    refresh()
  }))

  for (const [key, name, min, max, step] of WAVE_FIELDS) {
    const label = document.createElement('label')
    label.textContent = t(name)
    label.htmlFor = 'rgb-' + key
    const range = document.createElement('input')
    const number = document.createElement('input')
    Object.assign(range, { id: label.htmlFor, type: 'range', className: 'form-range' })
    Object.assign(number, { id: label.htmlFor + '-number', type: 'number', className: 'form-control form-control-sm' })
    for (const input of [range, number]) {
      Object.assign(input, { min, max, step })
      input.setAttribute('aria-label', label.textContent)
      input.addEventListener('input', () => {
        if (!input.validity.valid || !Number.isFinite(input.valueAsNumber)) return
        const value = input.valueAsNumber
        const waves = draft.waves
        const delta = value - waves[0].phase
        // 全色の位相を動かすときは各チャンネルの位相差を維持する。
        for (const [i, wave] of waves.entries()) {
          if (channel !== -1 && channel !== i) continue
          wave[key] = key === 'phase' && channel === -1 && i !== 0 ? (wave.phase + delta + 360) % 360 : value
        }
        apply(waves, input)
      })
      input.addEventListener('change', () => refresh())
    }
    el('rgb-controls').append(label, range, number)
    controls.push([key, range, number])
  }

  el('rgb-random').onclick = () => {
    draft.base = null
    apply(defaultWaves().map(() => ({
      amplitude: (50 + Math.floor(Math.random() * 100)) / 100,
      median: (25 + Math.floor(Math.random() * 51)) / 100,
      phase: Math.floor(Math.random() * 360),
      cycles: 1 + Math.floor(Math.random() * 4),
    })))
  }

  return {
    sync,
    syncTrap,
    restore(data) {
      const restored = restoreEdits(data)
      channel = -1
      editing = null
      for (const item of previews.keys()) drawSwatch(item)
      return restored
    },
  }
}

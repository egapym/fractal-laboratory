import { decodeSettings } from '../settingsState.mjs'

const result = document.getElementById('result')
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
const check = (condition, message) => { if (!condition) throw new Error(message) }
async function waitFor(test, message) {
  const deadline = performance.now() + 20000
  while (!test()) {
    if (performance.now() > deadline) throw new Error(message)
    await delay(30)
  }
}

const frame = document.createElement('iframe')
frame.style.cssText = 'width:1921px;height:1080px;border:0'
const dismissKey = 'fractal-laboratory:canvas-size-warning-dismissed'
const previousDismissal = sessionStorage.getItem(dismissKey)
try {
  sessionStorage.removeItem(dismissKey)
  const ja = new URLSearchParams(location.search).has('ja')
  frame.src = ja ? '../ja/' : '../'
  document.body.append(frame)
  await waitFor(() => frame.contentDocument?.getElementById('canvas-resolution')?.value, 'App did not initialize')
  const win = frame.contentWindow
  const doc = frame.contentDocument
  const byId = (id) => doc.getElementById(id)
  const area = byId('mandelbrot')
  const select = byId('canvas-scale')
  const warning = byId('canvas-size-warning')
  const reduce = byId('canvas-size-reduce')
  const mb = byId('mandelbrot-canvas')
  const julia = byId('julia-canvas')
  const near = (a, b, tolerance = 1) => Math.abs(a - b) <= tolerance
  const change = (el) => el.dispatchEvent(new win.Event('change', { bubbles: true }))
  const choose = (percentage) => { select.value = String(percentage); change(select) }
  const visibleFullscreenArea = () => {
    const { left, top, right, bottom } = byId('main').getBoundingClientRect()
    const settings = byId('settings')
    if (settings.classList.contains('hidden')) return { left, top, width: right - left, height: bottom - top }
    const panel = settings.getBoundingClientRect()
    return near(panel.left, left) ? { left, top, width: right - left, height: panel.top - top }
      : { left, top, width: panel.left - left, height: bottom - top }
  }
  const checkCanvas = (canvas, percentage, a = area.getBoundingClientRect()) => {
    const r = canvas.getBoundingClientRect()
    const density = byId('fullres').checked && !byId('fullres').disabled ? win.devicePixelRatio : 1
    return near(r.width, a.width * percentage / 100) && near(r.height, a.height * percentage / 100) &&
      near(r.left + r.width / 2, a.left + a.width / 2) && near(r.top + r.height / 2, a.top + a.height / 2) &&
      near(canvas.width, r.width * density, 2) && near(canvas.height, r.height * density, 2) &&
      byId('canvas-resolution').value === `${canvas.width} × ${canvas.height} px`
  }
  check(select.value === '100' && checkCanvas(mb, 100), '100% must preserve the original buffer and layout')
  check(!warning.hidden && (ja ? /クリック/ : /click/i).test(warning.textContent), 'Above-Full-HD warning missing')
  // テストを開くモニターに依存せず、ディスプレイとビューポートの境界を確認する。
  function setScreen(width, height) {
    for (const [name, value] of Object.entries({ width, height })) {
      Object.defineProperty(win.screen, name, { configurable: true, value })
    }
  }
  setScreen(1920, 1080)
  frame.style.width = '1920px'
  await waitFor(() => win.innerWidth === 1920 && warning.hidden && checkCanvas(mb, 100), 'Exactly Full HD must not warn')
  setScreen(1174, 936)
  frame.style.width = '1174px'
  frame.style.height = '936px'
  await waitFor(() => win.innerWidth === 1174 && checkCanvas(mb, 100), 'MacBook viewport resize not applied')
  if (!byId('fullres').disabled) {
    byId('fullres').click()
    await waitFor(() => checkCanvas(mb, 100) && mb.width * mb.height > 1920 * 1080, 'Retina buffer did not exceed Full HD')
    check(warning.hidden, 'MacBook-sized logical display must not warn at Retina DPR')
    byId('fullres').click()
  }
  check(warning.hidden, 'MacBook-sized display must not warn')
  setScreen(1921, 1080)
  frame.style.width = '1921px'
  frame.style.height = '1080px'
  await waitFor(() => !warning.hidden && checkCanvas(mb, 100), 'Strictly above Full HD should warn')
  const recommended = Number(reduce.value)
  reduce.click()
  await waitFor(() => +select.value === recommended && checkCanvas(mb, recommended) && warning.hidden, 'Warning did not apply its recommendation')
  const center = ['coordX', 'coordY', 'coordZoom'].map((id) => byId(id).value)
  for (const percentage of [25, 75, 50]) {
    choose(percentage)
    await waitFor(() => checkCanvas(mb, percentage), 'Buffer or centering incorrect at ' + percentage)
    check(center.every((v, i) => v === byId(['coordX', 'coordY', 'coordZoom'][i]).value), 'Scale changed the camera')
  }
  const overlay = byId('coordinate-grid-canvas')
  byId('coordinate-grid-toggle').click()
  const assertOverlay = (overlay, canvas) => {
    const r = canvas.getBoundingClientRect()
    const o = overlay.getBoundingClientRect()
    check(near(o.left, r.left) && near(o.top, r.top) && near(o.width, r.width) && near(o.height, r.height), 'Overlay does not align')
  }
  assertOverlay(overlay, mb)
  const savedScale = () => decodeSettings(new URL(win.location.href).searchParams.get('params')).controls['canvas-scale']
  await waitFor(() => savedScale() === '50', 'Permalink omitted scale')
  if (!byId('fullres').disabled) {
    byId('fullres').click()
    await waitFor(() => checkCanvas(mb, 50), 'Hi DPI changed the display size or used the wrong buffer')
    byId('fullres').click()
  }
  byId('julia-toggle').click()
  await waitFor(() => checkCanvas(julia, 50), 'Julia was not centered and scaled')
  check(byId('julia-mb-preview-col').contains(mb), 'Julia source preview was lost')
  const previewWidth = mb.width
  choose(25)
  await waitFor(() => checkCanvas(julia, 25), 'Julia scale not updated')
  check(mb.width === previewWidth, 'Resolution change resized the separate settings preview')
  assertOverlay(byId('julia-coordinate-grid-canvas'), julia)
  byId('julia-toggle').click()
  await waitFor(() => checkCanvas(mb, 25), 'Main scale not restored after leaving Julia')
  // 全画面では右側・下側の設定パネルを除いた領域に縮小キャンバスを配置する。
  byId('main').requestFullscreen = undefined
  for (const width of [1921, 500]) {
    frame.style.width = width + 'px'
    await waitFor(() => win.innerWidth === width && checkCanvas(mb, 25), 'App did not resize before fullscreen')
    const fullscreen = () => byId('main').classList.contains('fullscreen-fallback')
    byId('fullscreen').click()
    await waitFor(() => fullscreen() && checkCanvas(mb, 25, visibleFullscreenArea()), 'Fullscreen canvas is not centered beside settings at width ' + width)
    assertOverlay(overlay, mb)
    byId('menu-toggle').click()
    await waitFor(() => checkCanvas(mb, 25, visibleFullscreenArea()), 'Fullscreen canvas did not recenter after hiding settings')
    byId('menu-toggle').click()
    await waitFor(() => checkCanvas(mb, 25, visibleFullscreenArea()), 'Fullscreen canvas did not recenter after showing settings')
    choose(100)
    await waitFor(() => checkCanvas(mb, 100), '100% should still cover the fullscreen area')
    choose(25)
    await waitFor(() => checkCanvas(mb, 25, visibleFullscreenArea()), '25% should restore fullscreen centering')
    if (width === 1921) {
      byId('julia-toggle').click()
      await waitFor(() => checkCanvas(julia, 25, visibleFullscreenArea()), 'Fullscreen Julia is not centered beside settings')
      assertOverlay(byId('julia-coordinate-grid-canvas'), julia)
      byId('julia-toggle').click()
      await waitFor(() => checkCanvas(mb, 25, visibleFullscreenArea()), 'Main canvas did not recenter after Julia')
    }
    byId('fullscreen').click()
    await waitFor(() => !fullscreen() && checkCanvas(mb, 25), 'Fullscreen exit did not restore geometry')
  }
  frame.style.width = '1921px'
  await waitFor(() => savedScale() === '25', 'Latest scale was not saved')
  const saved = win.location.href
  frame.src = saved
  await waitFor(() => frame.contentDocument !== doc && frame.contentDocument?.getElementById('canvas-scale')?.value === '25', 'Reload did not restore saved scale')
  const reloaded = frame.contentDocument
  reloaded.getElementById('reset').click()
  await waitFor(() => reloaded.getElementById('canvas-scale').value === '100' && !reloaded.getElementById('canvas-size-warning').hidden, 'Reset did not restore 100%')
  // 解像度が長くても、設定パネルの幅にかかわらず倍率欄やその矢印と重ならない。
  for (const width of [1920, 348, 320]) {
    frame.style.width = width + 'px'
    await waitFor(() => frame.contentWindow.innerWidth === width, 'Viewport did not resize')
    const scale = reloaded.getElementById('canvas-scale')
    const output = reloaded.getElementById('canvas-resolution')
    scale.scrollIntoView({ block: 'center' })
    const oldValue = output.value
    output.value = '3840 × 2160 px'
    const textRange = reloaded.createRange()
    textRange.selectNodeContents(output)
    const text = textRange.getBoundingClientRect()
    const field = scale.getBoundingClientRect()
    const label = scale.labels[0].getBoundingClientRect()
    const panel = reloaded.getElementById('settings').getBoundingClientRect()
    check(label.width > 0 && field.width > 0 && text.width > 0 &&
      label.bottom <= field.top && field.bottom < text.top &&
      text.left >= panel.left && text.right <= panel.right && field.right <= panel.right,
      'Canvas size label, select or dimensions overlap or overflow at width ' + width)
    output.value = oldValue
  }
  frame.style.width = '1921px'
  const reloadedWarning = reloaded.getElementById('canvas-size-warning')
  await waitFor(() => frame.contentWindow.innerWidth === 1921 && !reloadedWarning.hidden, 'Warning missing before dismissal')
  const dismiss = reloaded.getElementById('canvas-size-dismiss')
  check(dismiss.type === 'button' && (ja ? /閉じる/ : /Dismiss/).test(dismiss.getAttribute('aria-label')), 'Dismiss button missing its accessible name')
  const reloadedCanvas = reloaded.getElementById('mandelbrot-canvas')
  const dimensions = [reloadedCanvas.width, reloadedCanvas.height]
  dismiss.click()
  check(reloadedWarning.hidden && reloaded.getElementById('canvas-scale').value === '100' &&
    reloadedCanvas.width === dimensions[0] && reloadedCanvas.height === dimensions[1],
    'Dismiss must only hide the warning')
  frame.style.width = '1922px'
  await waitFor(() => reloadedCanvas.width !== dimensions[0], 'Canvas did not resize after dismissal')
  check(reloadedWarning.hidden, 'Warning reappeared after a resize')
  frame.src = ja ? '../ja/' : '../'
  await waitFor(() => frame.contentDocument !== reloaded &&
    frame.contentDocument?.getElementById('canvas-resolution')?.value, 'App failed to reload after dismissal')
  check(frame.contentDocument.getElementById('canvas-size-warning').hidden, 'Warning reappeared in the same tab')
  result.textContent = 'PASS: strict Full HD boundary, Retina MacBook, dismiss, percentages, buffers, centered overlays, Hi DPI, Julia, fullscreen, settings and size controls'
} catch (error) {
  result.textContent = 'FAIL: ' + (error.stack || error)
  throw error
} finally {
  if (previousDismissal === null) sessionStorage.removeItem(dismissKey)
  else sessionStorage.setItem(dismissKey, previousDismissal)
  frame.remove()
}

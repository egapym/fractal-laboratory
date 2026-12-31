// 切り替えと GPU コールバックを実行し、以前は移動前の通常描画用オフスクリーンを再表示していた同期フレームも検証する。
import { decodeSettings, encodeSettings } from '../settingsState.mjs'

const result = document.getElementById('result')
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
async function waitFor(check, message) {
  const deadline = performance.now() + 15000
  while (!check()) {
    if (performance.now() > deadline) throw new Error(message)
    await delay(25)
  }
}
function toggle(doc, id, checked) {
  if (id === 'buddha-toggle') {
    const view = doc.getElementById(checked ? 'canvas-view-buddhabrot' : 'canvas-view-normal')
    if (view.disabled) throw new Error('The requested canvas view is unavailable')
    view.click()
    if (!view.checked) throw new Error('The native radio did not select the requested view')
    return
  }
  const input = doc.getElementById(id)
  input.checked = checked
  input.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }))
}
function hasColoredPixels(canvas) {
  const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data
  for (let i = 0; i < pixels.length; i += 4) {
    if (pixels[i + 3] && (pixels[i] !== pixels[i + 1] || pixels[i + 1] !== pixels[i + 2])) return true
  }
  return false
}
// 連続ズームは、拡大済みの表示を重ねて加工せず、ズーム元の画像を 1 回だけ拡大した表示と一致させる。
async function checkZoomKeepsSourceImage(doc, canvas, gpu, passed) {
  const win = doc.defaultView
  const view = doc.getElementById('buddha-toggle')
  const read = (source) => source.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data
  const difference = (a, b) => a.reduce((sum, value, i) => sum + Math.abs(value - b[i]), 0) / a.length
  const rect = canvas.getBoundingClientRect()
  // ホイールイベントの座標は整数に切り捨てられる。
  const x = Math.floor(rect.x + rect.width * 0.6)
  const y = Math.floor(rect.y + rect.height * 0.4)
  const wheel = (deltaY, count) => {
    for (let i = 0; i < count; i++) {
      canvas.dispatchEvent(new win.WheelEvent('wheel', { bubbles: true, cancelable: true, clientX: x, clientY: y, deltaY }))
    }
  }
  const complete = () => waitFor(() => view.checked && !view.disabled, 'Buddhabrot did not complete')
  doc.getElementById('buddha-render').click()
  await complete()
  await delay(250)

  // 入力欄の倍率は丸められるため、向きの判定だけに使う。1 刻みは deltaY 40 あたり 1.2、倍率は 1.03 のべき乗。
  const step = 1.03 ** (60 * 8 / 40 * 1.2)
  for (const deltaY of [-8, 8]) {
    const before = Number(doc.getElementById('coordZoom').value)
    const base = doc.createElement('canvas')
    base.width = canvas.width
    base.height = canvas.height
    base.getContext('2d').drawImage(canvas, 0, 0)
    wheel(deltaY, 60)
    const shown = read(canvas)
    await delay(400)
    await complete()
    await delay(250)
    const after = Number(doc.getElementById('coordZoom').value)
    if (after === before) throw new Error('Wheel zoom did not change the zoom')
    const factor = after > before ? step : 1 / step
    const expected = doc.createElement('canvas')
    expected.width = canvas.width
    expected.height = canvas.height
    const ctx = expected.getContext('2d')
    ctx.fillStyle = 'black'
    ctx.fillRect(0, 0, expected.width, expected.height)
    ctx.setTransform(factor, 0, 0, factor,
      (1 - factor) * (x - rect.left) * canvas.width / rect.width, (1 - factor) * (y - rect.top) * canvas.height / rect.height)
    ctx.drawImage(base, 0, 0)
    const error = difference(shown, read(expected))
    if (error > 0.5) throw new Error(`Zoom x${factor.toFixed(3)} did not scale the source image: mean difference ${error.toFixed(3)}`)
    passed.push(`PASS: GPU ${gpu ? 'ON' : 'OFF'}, zoom x${factor.toFixed(3)} scales the source image once (mean difference ${error.toFixed(3)})`)
  }

  if (!gpu) {
    // 次の画像が届く前に操作を区切って元の倍率へ戻しても、元の画像を外周まで復元する。
    doc.getElementById('buddha-render').click()
    await complete()
    await delay(250)
    const original = read(canvas)
    const postMessage = win.Worker.prototype.postMessage
    win.Worker.prototype.postMessage = function (data, ...rest) {
      if (data?.cmd !== 'start') postMessage.call(this, data, ...rest)
    }
    try {
      for (const deltaY of [-8, 8]) {
        wheel(deltaY, 60)
        await delay(400)
      }
      const error = difference(original, read(canvas))
      if (error > 0.5) throw new Error(`Zooming in and back did not restore the source image: mean difference ${error.toFixed(3)}`)
      passed.push(`PASS: GPU OFF, separate zoom gestures reuse the source image (mean difference ${error.toFixed(3)})`)
    } finally {
      win.Worker.prototype.postMessage = postMessage
    }
    wheel(-8, 1)
    await delay(400)
    await complete()
  }
}
// 設定だけでは現在の画像を保ち、明示的な Render で次の描画を開始する。
async function checkContinuousStart(doc, canvas) {
  const get = (id) => doc.getElementById(id)
  const render = get('buddha-render')
  const view = get('buddha-toggle')
  const samples = get('buddha-iterations')
  const status = get('buddha-view-announcement')
  const idle = render.textContent.trim()
  const finiteLimit = samples.value
  const settledBuddha = () => view.checked && !view.disabled && render.textContent.trim() === idle
  const changes = []
  const observer = new doc.defaultView.MutationObserver(() => changes.push([render.textContent.trim(), status.textContent]))
  observer.observe(render, { childList: true })
  observer.observe(status, { childList: true })
  const enable = async (showing) => {
    const before = canvas.toDataURL()
    changes.length = 0
    get('buddha-continuous').click()
    await delay(600)
    if (changes.length || view.checked !== showing || render.textContent.trim() !== idle || canvas.toDataURL() !== before ||
        !samples.readOnly || samples.value !== '0' || !get('render-indicator').hidden) {
      throw new Error(`Continuous ON started drawing with ${showing ? 'a finished Buddhabrot' : 'the normal image'} visible`)
    }
  }
  try {
    await enable(false)
    get('buddha-continuous').click()
    if (samples.readOnly || samples.value !== finiteLimit || view.checked) throw new Error('Continuous OFF lost the finite limit')
    render.click()
    await waitFor(settledBuddha, 'Finite setup render did not finish')
    await enable(true)
    render.click()
    await waitFor(() => render.textContent.trim() !== idle && Number(samples.value) > 0,
      'Render did not start Continuous sampling')
    render.click()
    await waitFor(settledBuddha, 'Stop did not preserve the displayed Buddhabrot')
    get('buddha-continuous').click()
    if (samples.readOnly || samples.value !== finiteLimit) throw new Error('Continuous OFF did not restore the finite limit')
    await waitFor(settledBuddha, 'Continuous OFF did not finish the finite redraw')
    toggle(doc, 'buddha-toggle', false)
    await waitFor(() => !view.checked && get('canvas-view-normal').checked && hasColoredPixels(canvas),
      'Switching to the normal image after Continuous failed')
  } finally {
    observer.disconnect()
  }
}

try {
  const passed = []
  const params = new URLSearchParams(location.search)
  // 各描画モードが新しいページから始まるよう ?gpu=false は別に実行する。
  const gpuModes = [params.get('gpu') !== 'false']
  for (const gpu of gpuModes) {
    const frame = document.createElement('iframe')
    frame.style.cssText = `width:${params.get('width') || 1000}px;height:800px;border:0;display:block`
    frame.src = '../index.html'
    const loaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }))
    document.body.append(frame)
    await loaded
    const doc = frame.contentDocument
    const win = doc.defaultView
    const canvas = doc.getElementById('mandelbrot-canvas')
    await waitFor(() => canvas.width > 1 && doc.getElementById('renderTimeValue').textContent.includes('ms'), 'Initial render missing')
    toggle(doc, 'gpu', gpu)
    toggle(doc, 'buddha-gpu', gpu)
    doc.getElementById('buddha-iterations').value = '8192'
    await delay(500)
    if (gpu && !await win.navigator.gpu?.requestAdapter()) throw new Error('GPU adapter unavailable')
    // 新しい Permalink では通常描画の Worker/GPU が完了する前に Buddhabrot が始まる。View を閉じた際は、透明の可能性がある未完成の初期画像を復元せずフラクタルを描く。
    const settings = decodeSettings(new URL(win.location.href).searchParams.get('params'))
    for (const [julia, continuous] of params.has('navigationOnly') ? [] : [[false, false], [true, false], [false, true]]) {
      const linkedFrame = document.createElement('iframe')
      linkedFrame.style.cssText = frame.style.cssText
      const url = new URL('../index.html', location.href)
      url.searchParams.set('params', encodeSettings({
        ...settings,
        buddhaView: true,
        controls: {
          ...settings.controls, 'julia-toggle': julia,
          gpu, 'buddha-gpu': gpu, 'buddha-iterations': '8192', 'buddha-continuous': continuous,
        },
      }))
      linkedFrame.src = url.href
      const linkedLoaded = new Promise((resolve) => linkedFrame.addEventListener('load', resolve, { once: true }))
      document.body.append(linkedFrame)
      await linkedLoaded
      const linkedDoc = linkedFrame.contentDocument
      const view = linkedDoc.getElementById('buddha-toggle')
      if (continuous) {
        await waitFor(() => linkedDoc.getElementById('renderTimeValue').textContent.includes('ms'), 'Continuous link did not draw the ordinary view')
        await delay(600)
        const samples = linkedDoc.getElementById('buddha-iterations')
        if (!linkedDoc.getElementById('buddha-continuous').checked || !samples.readOnly || samples.value !== '0' ||
            !linkedDoc.getElementById('canvas-view-normal').checked || view.checked) {
          throw new Error('Restoring Continuous settings started a sampling job')
        }
        passed.push(`PASS: GPU ${gpu ? 'ON' : 'OFF'}, Continuous permalink restores settings only`)
        linkedFrame.remove()
        continue
      }
      const targetCanvas = linkedDoc.getElementById(julia ? 'julia-canvas' : 'mandelbrot-canvas')
      await waitFor(() => view.checked && !view.disabled, 'Permalink Buddhabrot did not complete')
      if (!linkedDoc.getElementById('buddha-render').offsetHeight) {
        throw new Error('Buddhabrot controls hidden after opening permalink')
      }
      if (julia) {
        await waitFor(() => hasColoredPixels(linkedDoc.getElementById('mandelbrot-canvas')),
          'Julia permalink left source canvas blank while Buddhabrot was shown')
      }
      for (let cycle = 0; cycle < 2; cycle++) {
        toggle(linkedDoc, 'buddha-toggle', false)
        await waitFor(() => !view.checked && hasColoredPixels(targetCanvas), `Permalink View OFF left ${julia ? 'Julia' : 'main'} canvas blank`)
        if (cycle === 0) {
          const render = linkedDoc.getElementById('buddha-render')
          const idleLabel = render.textContent
          const buttons = []
          const observer = new linkedDoc.defaultView.MutationObserver(() => buttons.push(render.textContent))
          observer.observe(render, { childList: true })
          try {
            toggle(linkedDoc, 'buddha-toggle', true)
            await waitFor(() => view.checked && hasColoredPixels(targetCanvas) &&
              linkedDoc.getElementById('canvas-view-buddhabrot').checked, 'View ON did not restore Buddhabrot')
            if (buttons.some(label => label !== idleLabel)) throw new Error('Switching View started a new sampling job')
          } finally { observer.disconnect() }
        }
      }
      if (julia) {
        toggle(linkedDoc, 'buddha-toggle', true)
        await waitFor(() => linkedDoc.getElementById('canvas-view-buddhabrot').checked, 'Julia Buddhabrot was not selected')
        toggle(linkedDoc, 'julia-toggle', false)
        await waitFor(() => linkedDoc.getElementById('canvas-view-normal').checked &&
          linkedDoc.getElementById('canvas-view-target').hidden &&
          !linkedDoc.getElementById('buddha-view-announcement').textContent.startsWith('Switching') &&
          hasColoredPixels(linkedDoc.getElementById('mandelbrot-canvas')),
        'Leaving Julia left the canvas view switcher in a pending state')
      }
      passed.push(`PASS: GPU ${gpu ? 'ON' : 'OFF'}, ${julia ? 'Julia' : 'main'} permalink: View OFF restores colored fractal`)
      result.textContent = passed.join('\n')
      linkedFrame.remove()
    }
    if (!params.has('navigationOnly')) {
      await checkContinuousStart(doc, canvas)
      passed.push(`PASS: GPU ${gpu ? 'ON' : 'OFF'}, Continuous ON preserves the current image; Render starts, Stop and OFF work`)
      result.textContent = passed.join('\n')
    }
    await checkZoomKeepsSourceImage(doc, canvas, gpu, passed)
    result.textContent = passed.join('\n')
    let draws = 0
    let cachedDraws = 0
    const prototype = win.CanvasRenderingContext2D.prototype
    const original = prototype.drawImage
    prototype.drawImage = function (...args) {
      if (this.canvas === canvas) {
        draws++
        if (new Error().stack.includes('Offscreen.render')) cachedDraws++
      }
      return original.apply(this, args)
    }
    // 有限 CPU Worker の開始を数える。ボタンと進捗を経由しない旧プレビューも検出する。
    const postMessage = win.Worker.prototype.postMessage
    let sampleJobs = 0
    win.Worker.prototype.postMessage = function(data, ...rest) {
      if (data?.cmd === 'start' && data.samples > 0 && Number.isFinite(data.samples)) sampleJobs++
      return postMessage.call(this, data, ...rest)
    }
    for (const gesture of ['zoom', 'pan']) {
      sampleJobs = 0
      doc.getElementById('buddha-render').click()
      const view = doc.getElementById('buddha-toggle')
      await waitFor(() => view.checked && !view.disabled, 'Buddhabrot did not complete')
      await delay(250)
      const expectedSampleJobs = sampleJobs
      sampleJobs = 0
      const rect = canvas.getBoundingClientRect()
      const x = rect.x + rect.width * 0.6
      const y = rect.y + rect.height / 2
      const previousZoom = doc.getElementById('coordZoom').value
      const previousX = doc.getElementById('coordX').value
      if (gesture === 'zoom') {
        canvas.dispatchEvent(new win.WheelEvent('wheel', {
          bubbles: true, cancelable: true, clientX: x, clientY: y, deltaY: 100,
        }))
      } else {
        // 合成ポインターイベントではネイティブのキャプチャを取得できない。
        canvas.setPointerCapture = () => {}
        const pointer = (type, dx, buttons) => canvas.dispatchEvent(new win.PointerEvent(type, {
          bubbles: true, cancelable: true, pointerId: 1, button: 0, buttons,
          clientX: x + dx, clientY: y + dx / 2,
        }))
        pointer('pointerdown', 0, 1)
        pointer('pointermove', 40, 1)
        if (!gpu) {
          // ポインターを止めたまま開始した描画は、同じ座標で離しても始め直さない。
          await waitFor(() => sampleJobs > 0, 'An idle held pointer did not render')
        }
        pointer('pointerup', 40, 0)
      }
      await delay(600)
      await waitFor(() => view.checked && !view.disabled, 'Navigation did not complete')
      if (!gpu && (expectedSampleJobs <= 0 || sampleJobs !== expectedSampleJobs)) {
        throw new Error(`${gesture}: expected one group of ${expectedSampleJobs} sampling jobs; got ${sampleJobs}`)
      }
      if (gesture === 'zoom' ? doc.getElementById('coordZoom').value === previousZoom : doc.getElementById('coordX').value === previousX) {
        throw new Error(`${gesture} did not change coordinates`)
      }
      draws = 0
      cachedDraws = 0
      toggle(doc, 'buddha-toggle', false)
      const switchingPixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data
      if (!switchingPixels.some((value, index) => index % 4 === 3 && value > 0)) {
        throw new Error(`View OFF exposed a transparent white frame after ${gesture}`)
      }
      if (cachedDraws !== 0) throw new Error(`Stale ordinary frame was drawn synchronously after ${gesture}: ${cachedDraws} draws`)
      // 停止時の Buddhabrot 密度は同期反映される。通常描画を待つ際は、それ以降のフレームだけを数える。
      draws = 0
      await waitFor(() => draws > 0, 'Ordinary renderer did not present a fresh frame')
      await delay(500)
      const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data
      let colored = 0
      for (let i = 0; i < pixels.length; i += 4) {
        if (pixels[i] !== pixels[i + 1] || pixels[i + 1] !== pixels[i + 2]) colored++
      }
      if (!colored) throw new Error('Restored fractal has no colored pixels')
      passed.push(`PASS: GPU ${gpu ? 'ON' : 'OFF'}, ${gesture}: no stale frame; fresh colored fractal rendered`)
      result.textContent = passed.join('\n')

      // View を閉じると描画コールバックが無効になり、通常の移動で表示保持フラグも消える。次の Render で描画処理を作り直すこと。
      const sourceRect = canvas.getBoundingClientRect()
      const sourceX = sourceRect.x + sourceRect.width / 2
      const sourceY = sourceRect.y + sourceRect.height / 2
      const beforeNavigation = gesture === 'zoom'
        ? doc.getElementById('coordZoom').value : doc.getElementById('coordX').value
      if (gesture === 'zoom') {
        canvas.dispatchEvent(new win.WheelEvent('wheel', {
          bubbles: true, cancelable: true, clientX: sourceX, clientY: sourceY, deltaY: 100,
        }))
      } else {
        canvas.setPointerCapture = () => {}
        for (const [type, dx, buttons] of [['mousedown', 0, 1], ['mousemove', 40, 1], ['mouseup', 40, 0]]) {
          canvas.dispatchEvent(new win.MouseEvent(type, {
            bubbles: true, cancelable: true, button: 0, buttons,
            clientX: sourceX + dx, clientY: sourceY + dx / 2,
          }))
        }
      }
      await delay(600)
      const afterNavigation = gesture === 'zoom'
        ? doc.getElementById('coordZoom').value : doc.getElementById('coordX').value
      if (afterNavigation === beforeNavigation) throw new Error(`Ordinary ${gesture} did not change coordinates`)
      doc.getElementById('buddha-render').click()
      await waitFor(() => view.checked && !view.disabled && hasColoredPixels(canvas),
        `First Buddhabrot render after View OFF and ${gesture} did not present and complete`)
      if (!doc.getElementById('render-indicator').hidden) {
        throw new Error(`Buddhabrot progress remained visible after ${gesture} and Render`)
      }
      passed.push(`PASS: GPU ${gpu ? 'ON' : 'OFF'}, View OFF then ${gesture}: first Render completes with colored pixels`)
      result.textContent = passed.join('\n')
    }
    prototype.drawImage = original
    frame.remove()
  }
  result.textContent += '\nPASS: all View restoration checks'
} catch (error) {
  result.textContent += `\nFAIL: ${error.stack || error}`
  console.error(error)
}

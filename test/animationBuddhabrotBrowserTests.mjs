const result = document.getElementById('result')
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
const assert = (condition, message) => { if (!condition) throw new Error(message) }
async function waitFor(check, message) {
  const deadline = Date.now() + 30000
  while (!check()) {
    if (Date.now() > deadline) throw new Error(message)
    await delay(25)
  }
}
function change(doc, id, value) {
  const input = doc.getElementById(id)
  if (typeof value === 'boolean') input.checked = value
  else input.value = value
  input.dispatchEvent(new doc.defaultView.Event('input', { bubbles: true }))
  input.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }))
}
function pixels(doc) {
  const canvas = doc.getElementById('mandelbrot-canvas')
  return canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data
}

function assertPlaybackLock(doc) {
  for (const id of ['anim-auto-adjust', 'gpu']) {
    const toggle = doc.getElementById(id)
    assert(toggle.disabled, `${id} was enabled during playback`)
    const checked = toggle.checked
    toggle.click()
    assert(toggle.checked === checked, `${id} changed during playback`)
  }
  assert(!doc.getElementById('anim-play').disabled, 'Stop was disabled during playback')
}

function assertPlaybackUnlock(doc, gpuWasDisabled) {
  assert(!doc.getElementById('anim-duration').disabled, 'Animation duration stayed disabled after playback')
  assert(doc.getElementById('gpu').disabled === gpuWasDisabled, 'GPU toggle did not return to its original availability')
}
async function editExposure(doc, phase) {
  // アニメーション操作の有効化と独立に、小さなテスト画像の編集可能な密度を通常描画が再構築し終わるまで待つ。
  await delay(500)
  for (const [id, value] of [['buddha-brightness', '0.3'], ['buddha-gamma', '3']]) {
    const input = doc.getElementById(id)
    assert(!input.disabled, `${id} disabled after ${phase}`)
    const original = input.value
    const before = pixels(doc)
    change(doc, id, value)
    await waitFor(() => pixels(doc).some((v, i) => v !== before[i]), `${id} did not update pixels after ${phase}`)
    change(doc, id, original)
    await waitFor(() => pixels(doc).every((v, i) => v === before[i]), `${id} reset did not restore density colors after ${phase}`)
  }
}

async function switchView(doc, phase) {
  await delay(500)
  assert(!doc.getElementById('anim-play').disabled, `Rebuilt density discarded prepared replay after ${phase}`)
  const canvas = doc.getElementById('mandelbrot-canvas')
  const toggle = doc.getElementById('buddha-toggle')
  const held = pixels(doc)
  const prototype = doc.defaultView.CanvasRenderingContext2D.prototype
  const originalDraw = prototype.drawImage
  let normalDraws = 0
  prototype.drawImage = function (...args) {
    if (this.canvas === canvas) normalDraws++
    return originalDraw.apply(this, args)
  }
  try {
    assert(!toggle.disabled, `View disabled after ${phase}`)
    toggle.checked = false
    toggle.dispatchEvent(new doc.defaultView.Event('input', { bubbles: true }))
    // チェックボックス操作や保存画像の待機では change の前に後始末の UI 更新が入る。その順序を明示的に再現する。
    await Promise.resolve()
    toggle.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }))
    // 停止時の同期的な密度反映を除き、その後に通常フレームが届くことを確認する。
    normalDraws = 0
    const switching = pixels(doc)
    assert(switching.some((v, i) => i % 4 === 3 && v > 0), `View OFF exposed a blank/white canvas after ${phase}`)
    await waitFor(() => normalDraws > 0, `View OFF did not render the ordinary fractal after ${phase}`)
    await delay(200)
    const ordinary = pixels(doc)
    assert(ordinary.some((v, i) => i % 4 !== 3 && v > 0), 'View OFF left a blank canvas')
    assert(ordinary.some((v, i) => v !== held[i]), `View OFF retained Buddhabrot after ${phase}`)
    await waitFor(() => !toggle.disabled, 'View remained disabled after cleanup')
    change(doc, 'buddha-toggle', true)
    await waitFor(() => toggle.checked && !toggle.disabled, `View ON failed after ${phase}`)
    const restored = pixels(doc)
    assert(held.every((v, i) => restored[i] === v), `View ON did not restore the held frame after ${phase}`)
  } finally { prototype.drawImage = originalDraw }
}

async function navigate(doc, gesture, phase) {
  assert(!doc.getElementById('buddha-toggle').disabled, `View toggle disabled after ${phase}`)
  const canvas = doc.getElementById('mandelbrot-canvas')
  const win = doc.defaultView
  const rect = canvas.getBoundingClientRect()
  const x = rect.x + rect.width * 0.6, y = rect.y + rect.height / 2
  const coordinate = doc.getElementById(gesture === 'wheel' ? 'coordZoom' : 'coordX')
  const before = coordinate.value
  if (gesture === 'wheel') {
    canvas.dispatchEvent(new win.WheelEvent('wheel', {
      bubbles: true, cancelable: true, clientX: x, clientY: y, deltaY: 100,
    }))
  } else {
    // 合成ポインターイベントではネイティブのポインターキャプチャを取得できない。
    const capture = canvas.setPointerCapture
    canvas.setPointerCapture = () => {}
    try {
      for (const [type, dx, buttons] of [['pointerdown', 0, 1], ['pointermove', 40, 1], ['pointerup', 40, 0]]) {
        canvas.dispatchEvent(new win.PointerEvent(type, {
          bubbles: true, cancelable: true, pointerId: 1, button: 0, buttons,
          clientX: x + dx, clientY: y + dx / 2,
        }))
      }
    } finally { canvas.setPointerCapture = capture }
  }
  await waitFor(() => coordinate.value !== before, `${gesture} blocked after ${phase}`)
  await delay(350)
  await waitFor(() => doc.getElementById('buddha-toggle').checked && !doc.getElementById('buddha-toggle').disabled,
    `Buddhabrot navigation did not finish after ${phase}`)
  await waitFor(() => !doc.getElementById('anim-prepare').disabled, `Navigation did not invalidate animation after ${phase}`)
  assert(pixels(doc).some((v, i) => i % 4 !== 3 && v > 0), `Navigation left a blank canvas after ${phase}`)
}

// Continuous が ON でも、Prepare は固定シードの有限描画と同じ画像を作る。再生後に始まる Continuous 描画とは分けて最終フレームを比べる。
async function checkContinuousPrepare(doc, baseline) {
  const canvas = doc.getElementById('mandelbrot-canvas')
  const play = doc.getElementById('anim-play')
  const prototype = doc.defaultView.CanvasRenderingContext2D.prototype
  const originalRead = prototype.getImageData
  let last = null
  prototype.getImageData = function (...args) {
    const image = originalRead.apply(this, args)
    if (this.canvas === canvas && play.textContent === 'Pause') last = image.data
    return image
  }
  try {
    change(doc, 'buddha-continuous', true)
    doc.getElementById('anim-prepare').click()
    await waitFor(() => !play.disabled && play.textContent === 'Play', 'Prepare with Continuous ON failed')
    play.click()
    await waitFor(() => play.textContent === 'Pause', 'Playback with Continuous ON did not start')
    await waitFor(() => play.textContent === 'Play', 'Playback with Continuous ON did not finish')
  } finally { prototype.getImageData = originalRead }
  assert(last?.length === baseline.length && baseline.every((v, i) => v === last[i]),
    'Continuous ON changed the samples of prepared frames')
  // 準備済みフレームの破棄が描画より遅く終わっても、描画後の表示切り替えを無効へ戻さない。
  const handle = doc.defaultView.FileSystemDirectoryHandle.prototype
  const removeEntry = handle.removeEntry
  let removals = 0
  handle.removeEntry = async function (...args) {
    await delay(1000)
    removals++
    return removeEntry.apply(this, args)
  }
  try {
    change(doc, 'buddha-continuous', false)
    await waitFor(() => pixels(doc).every((v, i) => v === baseline[i]), 'Turning Continuous OFF did not restore the finite render')
    assert(removals === 0, 'The render did not finish before the prepared frames were discarded')
    assert(doc.getElementById('canvas-view-normal').disabled, 'View switching was available while prepared frames were being discarded')
    await waitFor(() => removals > 0 && !doc.getElementById('anim-prepare').disabled, 'Prepared frames were not discarded')
  } finally { handle.removeEntry = removeEntry }
  for (const id of ['buddha-toggle', 'canvas-view-normal', 'canvas-view-buddhabrot']) {
    assert(!doc.getElementById(id).disabled, `${id} stayed disabled after the prepared frames were discarded`)
  }
}

try {
  for (const gpu of [new URLSearchParams(location.search).get('gpu') === 'true']) {
    result.textContent = `Checking ${gpu ? 'GPU' : 'CPU'}…`
    const frame = document.createElement('iframe')
    frame.style.cssText = 'width:500px;height:500px'
    frame.src = '../index.html'
    const loaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }))
    document.body.append(frame)
    await loaded
    const doc = frame.contentDocument
    await waitFor(() => doc.getElementById('renderTimeValue').textContent.includes('ms'), 'Initial render missing')
    const z0Components = new URLSearchParams(location.search).get('z0Components')
    if (z0Components) change(doc, 'z0-components', z0Components)
    change(doc, 'max-iterations', '64')
    change(doc, 'buddha-iterations', '4096')
    change(doc, 'buddha-gpu', gpu)
    doc.getElementById('buddha-render').click()
    await waitFor(() => doc.getElementById('buddha-toggle').checked && !doc.getElementById('buddha-toggle').disabled,
      'Buddhabrot render missing')
    change(doc, 'buddha-fixed-samples', true)
    await waitFor(() => !doc.getElementById('buddha-toggle').disabled, 'Fixed Samples render missing')
    // 固定シードで終点画像が完全一致すれば、同じ Buddhabrot カーネル、取得矩形、パレット、色帯、露出が使われたと確認できる。
    const baseline = pixels(doc)
    assert(doc.getElementById('anim-duration').offsetHeight > 0, 'Animation panel is hidden')
    change(doc, 'anim-fps', '15')
    change(doc, 'anim-duration', '10')
    await checkContinuousPrepare(doc, baseline)
    doc.getElementById('anim-prepare').click()
    await waitFor(() => !doc.getElementById('anim-play').disabled && doc.getElementById('anim-play').textContent === 'Play',
      `Prepare failed: ${doc.getElementById('anim-status').textContent}`)
    const gpuWasDisabled = doc.getElementById('gpu').disabled
    doc.getElementById('anim-play').click()
    await waitFor(() => doc.getElementById('anim-play').textContent === 'Pause', 'Playback did not start')
    assertPlaybackLock(doc)
    await waitFor(() => doc.getElementById('anim-play').textContent === 'Play', 'Playback did not finish')
    assertPlaybackUnlock(doc, gpuWasDisabled)
    const actual = pixels(doc)
    assert(baseline.every((v, i) => v === actual[i]), `${gpu}: Buddhabrot endpoint pixels changed`)
    assert(actual.some((v, i) => i % 4 !== 3 && v > 0), 'Blank animation')
    assert(doc.getElementById('buddha-toggle').checked, 'Playback lost Buddhabrot View')
    await switchView(doc, 'completion')
    await editExposure(doc, 'completion')
    await navigate(doc, 'wheel', 'completion')
    await navigate(doc, 'drag', 'completion')
    doc.getElementById('anim-prepare').click()
    await waitFor(() => !doc.getElementById('anim-play').disabled && doc.getElementById('anim-play').textContent === 'Play',
      'Could not prepare again after completed animation navigation')
    doc.getElementById('anim-play').click()
    await waitFor(() => doc.getElementById('anim-play').textContent === 'Pause', 'Replay did not start')
    await waitFor(() => doc.getElementById('buddha-toggle').checked, 'Replay did not present a Buddhabrot frame')
    assertPlaybackLock(doc)
    doc.getElementById('anim-play').click()
    await waitFor(() => doc.getElementById('anim-play').textContent === 'Play', 'Stop failed')
    await waitFor(() => !doc.getElementById('anim-duration').disabled, 'Toggles did not unlock after Stop')
    assertPlaybackUnlock(doc, gpuWasDisabled)
    await switchView(doc, 'playback Stop')
    await editExposure(doc, 'playback Stop')
    await navigate(doc, 'wheel', 'playback Stop')
    await navigate(doc, 'drag', 'playback Stop')
    change(doc, 'buddha-gamma', '2')
    await waitFor(() => doc.getElementById('anim-prepare').disabled === false, 'Settings did not invalidate animation')
    doc.getElementById('anim-prepare').click()
    await waitFor(() => doc.getElementById('anim-play').textContent === 'Stop', 'Second prepare did not start')
    doc.getElementById('anim-play').click()
    await waitFor(() => doc.getElementById('anim-play').textContent === 'Play', 'Preparation Stop failed')
    await navigate(doc, 'wheel', 'preparation Stop')
    await navigate(doc, 'drag', 'preparation Stop')
    frame.remove()
  }
  result.textContent = `PASS: ${new URLSearchParams(location.search).get('gpu') === 'true' ? 'GPU' : 'CPU'} Buddhabrot animation, fixed-seed endpoint pixel parity, replay, playback Stop, setting invalidation, preparation Stop, Brightness/Gamma, View OFF/ON and wheel/drag after completion and Stop`
  document.documentElement.dataset.result = 'passed'
} catch (error) {
  result.textContent = error.stack
  document.documentElement.dataset.result = 'failed'
}

const result = document.getElementById('result')
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
const assert = (condition, message) => { if (!condition) throw new Error(message) }
async function waitFor(check, message) {
  const deadline = performance.now() + 30000
  while (!check()) {
    if (performance.now() > deadline) throw new Error(message)
    await delay(25)
  }
}

async function check(buddhabrot) {
  const frame = document.createElement('iframe')
  frame.style.cssText = 'width:900px;height:600px;border:0'
  frame.src = '../index.html'
  const loaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }))
  document.body.append(frame)
  await loaded
  const doc = frame.contentDocument
  const win = frame.contentWindow
  const get = (id) => doc.getElementById(id)
  const change = (id, value) => {
    const input = get(id)
    if (typeof value === 'boolean') input.checked = value
    else input.value = value
    for (const type of ['input', 'change']) input.dispatchEvent(new win.Event(type, { bubbles: true }))
  }
  const canvas = get('mandelbrot-canvas')
  const pixels = () => canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data
  const view = () => ['coordX', 'coordY', 'coordZoom'].map((id) => get(id).value).join()
  // 座標の反映直後は入力した表記が残るため、表記ではなく値を比べる。
  const atTarget = () => {
    const [x, y, zoom] = view().split(',').map(Number)
    return Math.abs(x + 0.7436438870371587) < 1e-12 && Math.abs(y - 0.1318259043091895) < 1e-12 && Math.abs(zoom / 300 - 1) < 1e-9
  }
  const rendered = () => get('renderTimeValue').style.visibility === 'visible' && get('renderTimeValue').textContent.endsWith('ms')
  const visible = () => get('anim-return').getClientRects().length > 0
  const playing = () => get('anim-play').textContent === 'Pause'
  const ready = () => get('anim-play').textContent === 'Play' && !get('anim-play').disabled
  const assertMenuLocked = (phase) => {
    const toggle = get('menu-toggle')
    assert(toggle.disabled, `Settings toggle was enabled during ${phase}`)
    toggle.click()
    assert(!get('settings').classList.contains('hidden'), `Settings closed during ${phase}`)
  }
  const prepare = async () => {
    get('anim-prepare').click()
    assertMenuLocked('preparation')
    await waitFor(ready, `Prepare failed: ${get('anim-status').textContent}`)
  }
  const stopPartway = async () => {
    const before = view()
    get('anim-play').click()
    await waitFor(() => playing() && view() !== before, 'Playback did not start')
    assert(!visible(), 'Return was available during playback')
    assertMenuLocked('playback')
    await delay(200)
    get('anim-play').click()
    await waitFor(ready, 'Stop failed')
    assert(!get('menu-toggle').disabled, 'Settings toggle stayed disabled after Stop')
    assert(!atTarget(), 'Playback reached the destination before Stop')
  }
  const wheel = async () => {
    const before = view()
    const rect = canvas.getBoundingClientRect()
    canvas.dispatchEvent(new win.WheelEvent('wheel', {
      bubbles: true, cancelable: true, deltaY: 100,
      clientX: rect.x + rect.width * 0.6, clientY: rect.y + rect.height / 2,
    }))
    await waitFor(() => view() !== before && get('anim-play').disabled, 'Navigation did not discard the animation')
    await delay(500)
  }

  await waitFor(rendered, 'Initial render missing')
  change('max-iterations', '64')
  change('anim-duration', '10')
  get('coordX').value = '-0.7436438870371587'
  get('coordY').value = '0.1318259043091895'
  get('coordZoom').value = '300'
  get('applyCoords').click()
  await delay(100)
  await waitFor(rendered, 'Destination render missing')
  if (buddhabrot) {
    change('buddha-iterations', '4096')
    get('buddha-render').click()
    await waitFor(() => get('buddha-toggle').checked && !get('buddha-toggle').disabled, 'Buddhabrot render missing')
    await delay(300)
  }
  assert(atTarget(), 'Destination was not applied')
  assert(!visible(), 'Return was available before playback')
  await prepare()
  assert(!visible(), 'Return was available before the prepared animation was played')

  // フレームが残っていれば即座に戻り、終点まで再生した画像と一致して、再び再生できる。
  await stopPartway()
  assert(visible(), 'Return is missing after Stop')
  const stopped = pixels()
  get('anim-return').click()
  await waitFor(() => atTarget() && ready(), `Return did not restore the view: ${view()}`)
  assert(!visible() && doc.activeElement === get('anim-play'), 'Return stayed visible or lost keyboard focus')
  assert(pixels().some((v, i) => v !== stopped[i]), 'Return did not update the canvas')
  if (!buddhabrot) {
    const returned = pixels()
    get('anim-play').click()
    await waitFor(playing, 'Replay did not start')
    await waitFor(ready, 'Replay did not finish')
    assert(atTarget() && !visible(), 'Completed playback offered Return')
    assert(!get('menu-toggle').disabled, 'Settings toggle stayed disabled after playback')
    const completed = pixels()
    assert(returned.every((v, i) => v === completed[i]), 'Return differs from the end of playback')
  }

  // 停止位置から移動してフレームを破棄した後も戻れる。
  await stopPartway()
  await wheel()
  assert(visible(), 'Return disappeared after navigation')
  get('anim-return').click()
  await waitFor(() => atTarget(), 'Return after navigation did not restore the view')
  assert(!visible(), 'Return stayed visible after redrawing')
  await waitFor(() => !get('anim-prepare').disabled, 'Prepare stayed disabled')
  assert(get('buddha-toggle').checked === buddhabrot, 'Return changed the displayed image kind')
  if (buddhabrot) await waitFor(() => !get('buddha-toggle').disabled, 'Buddhabrot was not rendered again')
  else await waitFor(rendered, 'Return did not redraw the fractal')
  assert(pixels().some((v, i) => i % 4 !== 3 && v > 0), 'Return left a blank canvas')

  // 式が変わると、以前の座標は案内しない。
  if (!buddhabrot) {
    await wheel()
    assert(visible(), 'Return disappeared after moving again')
    change('fractalType', 'preset:1')
    await waitFor(() => !visible(), 'Return remained after changing the formula')
  }
  frame.remove()
}

// 最初のフレームの中心を調べる。プリセットは選択時と同じ中心、手入力の式は原点から始まる。
async function checkStart() {
  const frame = document.createElement('iframe')
  frame.style.cssText = 'width:900px;height:600px;border:0'
  frame.src = '../index.html'
  const loaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }))
  document.body.append(frame)
  await loaded
  const doc = frame.contentDocument
  const win = frame.contentWindow
  const get = (id) => doc.getElementById(id)
  const change = (id, value) => {
    get(id).value = value
    for (const type of ['input', 'change']) get(id).dispatchEvent(new win.Event(type, { bubbles: true }))
  }
  const rendered = () => get('renderTimeValue').style.visibility === 'visible' && get('renderTimeValue').textContent.endsWith('ms')
  const center = () => ['coordX', 'coordY'].map((id) => Number(get(id).value))
  const near = (a, b) => a.every((v, i) => Math.abs(v - b[i]) < 1e-9)
  const target = [-1.25, 0.125]
  await waitFor(rendered, 'Initial render missing')
  change('max-iterations', '64')
  change('anim-duration', '10')
  for (const [name, select, start] of [
    ['Mandelbrot', () => change('fractalType', 'preset:0'), [-0.5, 0]],
    ['Burning Ship', () => change('fractalType', 'preset:1'), [-0.5, 0.5]],
    ['Tricorn', () => change('fractalType', 'preset:2'), [0, 0]],
    // 直前のプリセットの中心が残らないよう、中心が原点でないプリセットから手入力へ切り替える。
    ['custom', () => { change('fractalType', 'preset:1'); change('iterationFunction', 'z^2 + c + 0.01') }, [0, 0]],
  ]) {
    select()
    if (name === 'custom') assert(get('fractalType').value === 'preset:-1', 'Typed formula is not custom')
    get('coordX').value = String(target[0])
    get('coordY').value = String(target[1])
    get('coordZoom').value = '3'
    get('applyCoords').click()
    await delay(100)
    await waitFor(rendered, `${name} render missing`)
    get('anim-prepare').click()
    await waitFor(() => !get('anim-play').disabled && get('anim-play').textContent === 'Play',
      `${name} Prepare failed: ${get('anim-status').textContent}`)
    // 座標欄はフレームの表示ごとに更新される。再生前の終点から最初に変わった値が開始位置になる。
    const seen = []
    const observe = () => { if (!near(center(), target) && !seen.length) seen.push(center()) }
    const timer = setInterval(observe, 2)
    get('anim-play').click()
    await waitFor(() => seen.length, `${name} playback did not start`)
    clearInterval(timer)
    assert(near(seen[0], start), `${name} started at ${seen[0]} instead of ${start}`)
    await waitFor(() => get('anim-play').textContent === 'Play' && !get('anim-play').disabled, `${name} playback did not finish`)
    assert(near(center(), target), `${name} did not reach the destination`)
  }
  frame.remove()
}

try {
  result.textContent = 'Running… start position'
  await checkStart()
  for (const buddhabrot of [false, true]) {
    result.textContent = `Running… ${buddhabrot ? 'Buddhabrot' : 'fractal'}`
    await check(buddhabrot)
  }
  result.textContent = 'PASS: start position by fractal type, return to the view before playback, with and without prepared frames'
  document.documentElement.dataset.result = 'passed'
} catch (error) {
  result.textContent = `FAIL: ${error.stack}`
  document.documentElement.dataset.result = 'failed'
}

// 小さな相似形への移動を、実際のアプリの操作で確かめる。
const result = document.getElementById('result')
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
const assert = (condition, message) => {
  if (!condition) throw new Error(message)
}
async function waitFor(check, message) {
  const deadline = performance.now() + 30000
  while (!check()) {
    if (performance.now() > deadline) throw new Error(message())
    await delay(25)
  }
}

async function open(path) {
  const frame = document.createElement('iframe')
  frame.style.cssText = 'width:1000px;height:640px;border:0'
  frame.src = path
  const loaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }))
  document.body.append(frame)
  await loaded
  const doc = frame.contentDocument,
    win = frame.contentWindow,
    get = (id) => doc.getElementById(id)
  const canvas = get('mandelbrot-canvas')
  const app = {
    frame,
    get,
    change(id, value) {
      const input = get(id)
      input.value = value
      for (const type of ['input', 'change']) input.dispatchEvent(new win.Event(type, { bubbles: true }))
    },
    status: () => get('mini-copy-status').textContent,
    view: () => ['coordX', 'coordY', 'coordZoom', 'max-iterations'].map((id) => get(id).value).join(),
    zoom: () => Number(get('coordZoom').value),
    shown: (id) => get(id).getClientRects().length > 0,
    // 画面の中心が集合の内側（黒）で、まわりに外側の色がある。相似形が中央に描かれたときだけ成り立つ。
    copyAtCenter() {
      const { width, height } = canvas,
        context = canvas.getContext('2d')
      const dark = (x, y) => {
        const [r, g, b] = context.getImageData(Math.floor(x * width), Math.floor(y * height), 1, 1).data
        return r + g + b < 12
      }
      const edge = Array.from({ length: 40 }, (_, i) => dark((i + 0.5) / 40, 0.02))
      return dark(0.5, 0.5) && edge.filter(Boolean).length < 30
    },
    rendered: () =>
      get('renderTimeValue').style.visibility === 'visible' && get('renderTimeValue').textContent.endsWith('ms'),
  }
  await waitFor(app.rendered, () => 'Initial render missing')
  return app
}

async function move(app, id, name) {
  const before = app.view()
  app.get(id).click()
  await waitFor(
    () => app.view() !== before && !app.shown('mini-copy-cancel'),
    () => `${name}: did not move (${app.status()})`,
  )
  await waitFor(
    () => app.rendered() && app.copyAtCenter(),
    () => `${name}: no copy at the center (${app.status()})`,
  )
}

async function check() {
  const app = await open('../index.html'),
    notes = []
  assert(!app.shown('mini-copy-cancel'), 'Unused buttons are visible')

  // 最も近い相似形へ移動し、続けて押しても動かない。
  const stays = async () => {
    const view = app.view()
    app.get('mini-copy-nearby').click()
    await waitFor(
      () => /already shown/.test(app.status()),
      () => 'Nearby did not stay: ' + app.status(),
    )
    await delay(300)
    assert(app.view() === view, 'Nearby moved away from the copy being shown')
  }
  for (const [x, y, zoom] of [[], ['-1.75', '0.001', '4'], ['-0.7436438870371587', '0.1318259042053119', '1e12']]) {
    if (zoom) {
      for (const [id, value] of Object.entries({ coordX: x, coordY: y, coordZoom: zoom })) app.change(id, value)
      app.get('applyCoords').click()
      await waitFor(app.rendered, () => 'Coordinates were not applied')
      await delay(100)
    }
    await move(app, 'mini-copy-nearby', 'Nearby from ' + (x ?? 'home'))
    notes.push(app.get('coordZoom').value.replace(/(\.\d)\d+/, '$1'))
    await stays()
    await stays()
  }

  const options = [...app.get('mini-copy-zoom').options].map(({ value }) => value)
  assert(options.join() === 'current,any' && app.get('mini-copy-zoom').value === 'any', 'Zoom choices: ' + options)
  // ランダムな移動は、いまの最大反復回数の中で選び、その値を変えない。
  for (const iterations of ['200', '1000', '5000']) {
    app.change('max-iterations', iterations)
    await delay(300)
    await move(app, 'mini-copy-random', 'Any within ' + iterations)
    assert(app.zoom() > 500, 'Random did not zoom in')
    assert(app.get('max-iterations').value === iterations, 'Random changed Max iterations')
    await stays()
  }
  // 現在のズーム率では、場所だけが変わる。
  app.change('mini-copy-zoom', 'current')
  for (const zoom of ['1e5', '1e30', '1e200']) {
    app.change('coordZoom', zoom)
    app.get('applyCoords').click()
    await waitFor(app.rendered, () => 'Coordinates were not applied')
    await delay(100)
    const place = app.get('coordX').value
    await move(app, 'mini-copy-random', 'Current zoom ' + zoom)
    assert(Math.abs(app.zoom() / Number(zoom) - 1) < 1e-9, `Current zoom ${zoom} became ${app.zoom()}`)
    assert(app.get('coordX').value !== place, 'Current zoom stayed at the same place')
  }

  // 反復回数の中で描けない倍率では、理由を示して動かない。
  app.change('max-iterations', '100')
  await delay(300)
  const deep = app.view()
  app.get('mini-copy-random').click()
  await waitFor(
    () => /Raise Max iterations/.test(app.status()),
    () => 'Too few iterations were not reported: ' + app.status(),
  )
  assert(app.view() === deep, 'A failed search moved the view')
  app.change('max-iterations', '1000')

  // 虚部の向きを取り違えると外れる、上下非対称な式。
  app.change('fractalType', 'preset:1')
  await delay(300)
  await move(app, 'mini-copy-nearby', 'Burning Ship')

  // 探している間に取り消すと、画角は変わらない。
  await delay(300)
  const still = app.view()
  app.get('mini-copy-random').click()
  assert(app.shown('mini-copy-cancel'), 'Cancel is hidden during the search')
  app.get('mini-copy-cancel').click()
  await waitFor(
    () => !app.shown('mini-copy-cancel'),
    () => 'Cancel did not finish',
  )
  await delay(500)
  assert(app.view() === still && app.status() === '', 'A cancelled search moved the view')

  // 臨界点から始まらない設定では、理由を示して動かない。
  app.change('z0-real', '0.3')
  await delay(300)
  const fixed = app.view()
  app.get('mini-copy-nearby').click()
  await waitFor(
    () => /cannot be searched/.test(app.status()),
    () => 'Unsupported z0 was not reported: ' + app.status(),
  )
  assert(app.view() === fixed, 'An unsupported search moved the view')
  app.frame.remove()

  const japanese = await open('/ja/')
  await move(japanese, 'mini-copy-nearby', 'Japanese page')
  assert(
    /^[^A-Za-z]*倍の相似形へ移動/.test(japanese.status().replace(/e\+?\d+/, '')),
    'Untranslated status: ' + japanese.status(),
  )
  assert(!/核|nucle/i.test(japanese.get('panel-explore').textContent), 'Internal wording is visible')
  japanese.frame.remove()
  return notes.join(', ')
}

try {
  result.textContent =
    'PASS: mini copies nearby (' + (await check()) + '), random within Max iterations, cancel, unsupported and Japanese'
} catch (error) {
  result.textContent = 'FAIL: ' + error.message
  console.error(error)
}

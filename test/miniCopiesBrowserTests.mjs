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
    // 探索中は、押したボタンがキャンセルに切り替わる。
    cancels: (id) => get(id).classList.contains('btn-outline-danger'),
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
    () => app.view() !== before && !app.cancels(id),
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
  const labels = ['mini-copy-nearby', 'mini-copy-random'].map((id) => app.get(id).textContent)
  assert(labels.join() === 'Go Nearby,Go Random' && !app.get('mini-copy-cancel'), 'Unexpected buttons: ' + labels)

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

  // 相似形を見ている画面をドラッグでずらしても、核が画面の中にある間は、同じ相似形へ戻る。深い画角は、別の探索で調べる。
  const canvas = app.get('mandelbrot-canvas'),
    place = () => app.view().split(',').slice(0, 2)
  // 倍率によって座標の桁数が変わるので、共通する桁だけを、末尾の丸めを除いて比べる。
  const agree = (a, b) => a.every((v, i) => {
    const digits = Math.min(v.length, b[i].length) - 3
    return digits > 8 && v.slice(0, digits) === b[i].slice(0, digits)
  })
  const drag = async (dx, dy) => {
    const { left, top, width, height } = canvas.getBoundingClientRect(),
      from = [left + width / 2, top + height / 2],
      before = app.view()
    const MouseEvent = app.frame.contentWindow.MouseEvent
    for (const [type, by, buttons] of [['mousedown', 0, 1], ['mousemove', 0.5, 1], ['mousemove', 1, 1], ['mouseup', 1, 0]])
      canvas.dispatchEvent(new MouseEvent(type, {
        bubbles: true, cancelable: true, view: app.frame.contentWindow, button: 0, buttons,
        clientX: from[0] + by * dx * width, clientY: from[1] + by * dy * height,
      }))
    await waitFor(() => app.view() !== before && app.rendered(), () => 'The drag did not move the view')
  }
  for (const depth of ['1e8', '1e2000']) {
    for (const id of ['mini-copy-min-zoom', 'mini-copy-max-zoom']) app.change(id, depth)
    await move(app, 'mini-copy-random', 'Before dragging at ' + depth)
    const home = place()
    for (const [dx, dy] of [[0.25, 0], [-0.25, 0], [0, 0.3], [0, -0.3], [-0.4, 0.35]]) {
      await drag(dx, dy)
      await move(app, 'mini-copy-nearby', `After dragging by ${dx}, ${dy} at ${depth}`)
      assert(agree(place(), home), `Nearby did not return at ${depth} after ${dx}, ${dy}: ${app.status()}`)
    }
  }
  for (const [id, value] of [['mini-copy-min-zoom', '1e5'], ['mini-copy-max-zoom', '1e100']]) app.change(id, value)

  // ランダムな移動は、設定した深さの範囲だけから選ぶ。最大反復回数は、移動先に必要な回数へ上げも下げもする。
  const range = ['mini-copy-min-zoom', 'mini-copy-max-zoom'],
    depths = (from = app) => range.map((id) => from.get(id).value).join()
  assert(depths() === '1e5,1e100' && app.get('mini-copy-range').offsetHeight > 0, 'Default depths: ' + depths())
  app.change('max-iterations', '100')
  await delay(300)
  for (const values of [['1e1', '1e2'], ['1e5', '1e100'], ['1e5', '1e8'], ['1e50', '1e50'], ['1e150', '1e160'], ['1e280', '1e300']]) {
    for (const [i, id] of range.entries()) app.change(id, values[i])
    await move(app, 'mini-copy-random', 'Any in ' + values)
    const [least, most] = values.map(Number)
    assert(app.zoom() >= least && app.zoom() <= most * (1 + 1e-9), `Random moved to ${app.zoom()}, outside ${values}`)
    await stays()
  }
  const iterations = () => Number(app.get('max-iterations').value)
  assert(iterations() > 1000, 'Random did not raise Max iterations: ' + iterations())
  for (const [i, id] of range.entries()) app.change(id, ['1e5', '1e8'][i])
  for (const id of ['mini-copy-random', 'mini-copy-nearby']) {
    for (const [name, value] of Object.entries({ coordX: '-1.75', coordY: '0.001', coordZoom: '4' })) app.change(name, value)
    app.get('applyCoords').click()
    app.change('max-iterations', '90000')
    await delay(500)
    await move(app, id, 'Lower iterations with ' + id)
    assert(iterations() < 10000 && app.status().includes('set to ' + iterations()), `${id} kept ${iterations()}: ${app.status()}`)
  }
  // 読めない値や上限を超える値では、理由を示して動かない。
  for (const id of range) {
    const valid = app.get(id).value
    for (const text of ['', 'abc', '0', '1e5050441']) {
      const view = app.view()
      app.change(id, text)
      app.get('mini-copy-random').click()
      assert(/valid depth/.test(app.status()) && !app.cancels('mini-copy-random'), `${id}: "${text}" was searched`)
      assert(!!app.get(id + '-limit-error') === (text === '1e5050441'), `${id}: limit error for "${text}"`)
      await delay(200)
      assert(app.view() === view, `${id}: "${text}" moved the view`)
    }
    app.change(id, valid)
  }
  const ordered = app.view()
  for (const [i, id] of range.entries()) app.change(id, ['1e30', '1e20'][i])
  app.get('mini-copy-random').click()
  assert(/no greater than/.test(app.status()) && !app.cancels('mini-copy-random') && app.view() === ordered, 'A reversed range was searched')
  // 深さの範囲は共有リンクで保たれ、全体のリセットで既定値に戻る。
  app.change(range[0], '1e10')
  await delay(1000)
  const linked = await open(app.frame.contentWindow.location.href)
  assert(depths(linked) === '1e10,1e20', 'The link lost the depths: ' + depths(linked))
  linked.get('reset').click()
  await waitFor(
    () => depths(linked) === '1e5,1e100',
    () => 'Reset kept the depths: ' + depths(linked),
  )
  linked.frame.remove()
  // 必要な反復回数の目安は、範囲と式に合わせて変わり、読めない範囲や対象外の設定では消える。
  const predicted = () => app.get('mini-copy-prediction').textContent,
    numbers = () => (predicted().match(/[\d,]+/g) ?? []).map((text) => Number(text.replaceAll(',', '')))
  const predict = async (values, check, message) => {
    for (const [i, id] of range.entries()) app.change(id, values[i])
    await waitFor(check, () => message + ': ' + predicted())
  }
  await predict(['1e5', '1e100'], () => numbers().at(-1) > 3000 && numbers().at(-1) < 100000, 'No prediction for the default range')
  await predict(['1e5', '1e5050440'], () => numbers().at(-1) > 2e8, 'No prediction at the zoom limit')
  await predict(['1e300', '1e300'], () => numbers()[0] > 5000 && numbers().at(-1) < 1e6, 'No prediction for one zoom level')
  await predict(['abc', '1e300'], () => predicted() === '', 'A prediction for an unreadable range')
  await predict(['1e5', '1e100'], () => predicted() !== '', 'The prediction did not return')
  app.change('fractalType', 'preset:3')
  await waitFor(() => predicted() === '', () => 'A prediction for an unsupported formula: ' + predicted())
  await delay(1500)
  assert(predicted() === '', 'A prediction for an unsupported formula: ' + predicted())
  app.change('fractalType', 'preset:0')
  await waitFor(() => predicted() !== '', () => 'The prediction did not return with the formula')

  app.change('max-iterations', '1000')
  await delay(300)

  // 虚部の向きを取り違えると外れる、上下非対称な式。
  app.change('fractalType', 'preset:1')
  await delay(300)
  await move(app, 'mini-copy-nearby', 'Burning Ship')
  for (const [i, id] of range.entries()) app.change(id, ['1e300', '1e300'][i])
  for (let i = 0; i < 3; i++) {
    await move(app, 'mini-copy-random', 'Deep Burning Ship')
    await stays()
  }
  for (const [i, id] of range.entries()) app.change(id, ['1e5', '1e100'][i])

  // 探している間に取り消すと、画角は変わらない。
  await delay(300)
  const still = app.view()
  for (const [i, id] of ['mini-copy-nearby', 'mini-copy-random'].entries()) {
    const button = app.get(id), other = app.get(id === 'mini-copy-random' ? 'mini-copy-nearby' : 'mini-copy-random')
    const width = button.offsetWidth
    button.click()
    assert(app.cancels(id) && button.textContent === 'Cancel' && !app.cancels(other.id) && button.offsetWidth === width,
      'The button did not become Cancel: ' + id)
    // ダブルクリックの2回目では取り消さない。
    button.dispatchEvent(new app.frame.contentWindow.MouseEvent('click', { bubbles: true, detail: 2 }))
    assert(app.cancels(id), 'A double click cancelled the search: ' + id)
    button.click()
    await waitFor(
      () => !app.cancels(id),
      () => 'Cancel did not finish: ' + id,
    )
    await delay(500)
    assert(app.view() === still && app.status() === '' && button.textContent === labels[i], 'A cancelled search moved the view: ' + id)
  }
  // もう一方のボタンを押すと、探索がそちらへ切り替わる。
  app.get('mini-copy-random').click()
  app.get('mini-copy-nearby').click()
  assert(app.cancels('mini-copy-nearby') && !app.cancels('mini-copy-random'), 'The search did not switch')
  app.get('mini-copy-nearby').click()
  await waitFor(
    () => !app.cancels('mini-copy-nearby'),
    () => 'Cancel did not finish after switching',
  )
  assert(app.view() === still, 'A switched search moved the view')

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
    'PASS: mini copies nearby (' + (await check()) + '), random within the depth range, cancel, unsupported and Japanese'
} catch (error) {
  result.textContent = 'FAIL: ' + error.message
  console.error(error)
}

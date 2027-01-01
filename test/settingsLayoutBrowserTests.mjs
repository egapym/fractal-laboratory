import { maxZoom } from '../inputLimits.mjs'

const result = document.getElementById('result')
const assert = (condition, message) => {
  if (!condition) throw new Error(message)
}

async function waitFor(check, message) {
  const deadline = performance.now() + 15000
  while (!check()) {
    if (performance.now() > deadline) throw new Error(message)
    await new Promise((resolve) => setTimeout(resolve, 25))
  }
}

// 上限を超える値は設定へ渡らず、欄の下に理由が出る。確定すると、数値欄は直前の有効な値へ戻る。
async function checkInputLimits(url, message) {
  const frame = document.createElement('iframe')
  frame.style.cssText = 'width:1280px;height:900px;border:0'
  frame.src = url
  const loaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }))
  document.body.append(frame)
  try {
    await loaded
    const doc = frame.contentDocument, get = (id) => doc.getElementById(id), { Event } = frame.contentWindow
    await waitFor(() => get('renderTimeValue').textContent.includes('ms'), 'Initial render missing')
    const errorOf = (id) => get(id + '-limit-error')?.textContent
    const send = (id, type) => get(id).dispatchEvent(new Event(type, { bubbles: true }))
    const enter = (id, value) => {
      send(id, 'focusin')
      get(id).value = value
      send(id, 'input')
    }
    for (const [id, good, bad, limit] of [
      ['max-iterations', '2000', '1e301', '1e300'], ['escape-radius', '5', '1e20', '1.8e19'], ['z0-real', '0.25', '-1e39', '3.4e38'],
      ['palette-density-input', '3', '1041', '1040'], ['palette-rotate-input', '30', '181', '180'],
      ['buddha-iterations', '100000', '1e18', '140737488355328'], ['ot-size', '0.7', '1e20', '1.8e19'],
      ['ot-start-iter', '3', '16777217', '16777216'], ['ot-cosine-rgb-cycles', '5', '65', '64'],
      ['anim-min-iterations', '500', '1e17', '9007199254740991'],
    ]) {
      enter(id, good)
      send(id, 'change')
      const accepted = get(id).value
      assert(!errorOf(id) && Number(accepted) === Number(good), `${id}: rejected ${good}`)
      enter(id, bad)
      const error = get(id + '-limit-error')?.getBoundingClientRect(), field = get(id).getBoundingClientRect()
      assert(!error?.height || error.top >= field.bottom - 0.5, `${id}: the error overlaps the field`)
      assert(errorOf(id)?.includes(limit) && get(id).classList.contains('is-invalid'), `${id}: no error for ${bad}`)
      send(id, 'change')
      assert(get(id).value === accepted && errorOf(id), `${id}: ${get(id).value} after rejecting ${bad}`)
      enter(id, good)
      assert(!errorOf(id) && !get(id).classList.contains('is-invalid'), `${id}: the error remains after a valid value`)
      send(id, 'change')
    }
    enter('max-iterations', '1e301')
    send('max-iterations', 'change')
    get('reset-palette-rotate').click()
    assert(!errorOf('max-iterations'), 'The error remains after a reset')
    // 直前に変えた設定の描画と URL の更新が落ち着いてから、前後を比べる。
    const state = () => get('mandelbrot-canvas').toDataURL() + frame.contentWindow.location.href
    const settled = async () => {
      for (let i = 0, before = state(), same = 0; i < 40 && same < 3; i++) {
        await new Promise((resolve) => setTimeout(resolve, 300))
        const now = state()
        same = now === before ? same + 1 : 0
        before = now
      }
      return state()
    }
    const before = await settled()
    enter('coordZoom', '1e5050444')
    send('coordZoom', 'change')
    get('applyCoords').click()
    assert(errorOf('coordZoom') === message(maxZoom(get('mandelbrot-canvas').width)) && get('coordZoom').value === '1e5050444', 'coordZoom: ' + errorOf('coordZoom'))
    assert(await settled() === before, 'A rejected zoom changed the view')
    enter('coordZoom', '20')
    get('applyCoords').click()
    await waitFor(() => state() !== before, 'A valid zoom was not applied')
    assert(!errorOf('coordZoom'), 'coordZoom: the error remains after applying')
  } finally {
    frame.remove()
  }
}

async function checkSettings(width, height, url) {
  const frame = document.createElement('iframe')
  frame.style.cssText = `width:${width}px;height:${height}px;border:0`
  frame.src = url
  const loaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }))
  document.body.append(frame)
  try {
    await loaded
    const doc = frame.contentDocument
    const get = (id) => doc.getElementById(id)
    const chooseDuration = () => {
      get('anim-duration').value = '42'
      get('anim-duration').dispatchEvent(new Event('input', { bubbles: true }))
    }
    await waitFor(() => get('renderTimeValue').textContent.includes('ms'), 'Initial render missing')
    const mobile = width < 960
    const navigation = doc.querySelector('.settings-jumps')
    const visibleJumps = () => [...navigation.querySelectorAll('button')].filter((button) => button.offsetHeight)
    const jumps = visibleJumps()
    const style = frame.contentWindow.getComputedStyle
    const [upper, lower] = mobile ? ['coordZoom', 'applyCoords'] : ['applyIterationFunction', 'resetPosition']
    const actionSpacing = get(lower).getBoundingClientRect().top - get(upper).getBoundingClientRect().bottom
    const toolbarStyle = style(doc.querySelector('.settings-toolbar'))
    assert(Math.abs(parseFloat(toolbarStyle.paddingTop) - actionSpacing) < 0.1 &&
      Math.abs(parseFloat(toolbarStyle.paddingBottom) - actionSpacing) < 0.1, 'Uneven toolbar spacing')
    function checkShortcutSpacing() {
      const shortcuts = visibleJumps()
      for (const button of shortcuts) {
        const { paddingTop, paddingBottom, lineHeight } = style(button)
        const rootFont = parseFloat(style(doc.documentElement).fontSize)
        assert(paddingTop === '4px' && paddingBottom === '4px' &&
          Math.abs(parseFloat(lineHeight) - rootFont * 1.05) < 0.1, 'Shortcut sizing changed')
      }
      const rows = new Map()
      for (const button of shortcuts) {
        const bounds = button.getBoundingClientRect()
        if (!rows.has(bounds.top)) rows.set(bounds.top, [])
        rows.get(bounds.top).push(bounds)
      }
      const counts = [...rows.values()].map((row) => row.length)
      const expected = mobile ? (get('julia-toggle').checked ? [4, 4] : [3, 4]) : [5]
      assert(counts.join() === expected.join(), 'Unexpected number of shortcuts per row')
      for (const row of rows.values()) {
        const width = navigation.clientWidth / row.length
        assert(row.every((bounds) => Math.abs(bounds.width - width) < 1),
          'Each row must divide the full width evenly')
      }
    }
    checkShortcutSpacing()
    if (doc.documentElement.lang === 'ja') {
      assert([...get('fractalType').options].some((option) => option.textContent === '星雲のドラゴン（ブッダブロ）'),
        'Missing Japanese preset name')
    }
    const scroll = doc.querySelector('.settings-scroll')
    const canvas = get('mandelbrot-canvas')
    const image = canvas.toDataURL()
    const rect = (id) => get(id).getBoundingClientRect()
    const actionHeight = rect('resetPosition').height
    const actionButtons = [...doc.querySelectorAll(
      '#settings button.btn:not(#save-image, #buddha-regenerate-seed, .slider-reset)',
    )].filter((button) => button.offsetHeight)
    assert(actionButtons.length >= 5 &&
      actionButtons.every((button) => Math.abs(button.getBoundingClientRect().height - actionHeight) < 0.1),
    'Settings action buttons should match the height of Reset Coordinates')
    assert(Math.abs(rect('reset').height - rect('buddha-render').height) < 0.1,
      'Reset All Settings should match the height of Render Buddhabrot')
    assert(['anim-reset', 'buddha-reset', 'ot-reset', 'reset-buddha-gamma', 'buddha-regenerate-seed']
      .every((id) => rect(id).height > 0 && rect(id).height < actionHeight),
    'Reset and seed controls should retain their compact height')
    assert(!scroll.querySelector('hr') && style(navigation).borderTopWidth === '0px' &&
      style(navigation).borderBottomWidth === '0px' &&
      style(doc.querySelector('.settings-status')).borderTopWidth === '0px',
      'Settings separators should not appear in navigation or status')
    const resetPanel = get('reset').parentElement
    const resetBorder = style(resetPanel)
    const normalBorder = style(get('animation-panel'))
    assert(resetBorder.borderTopWidth === normalBorder.borderTopWidth &&
      resetBorder.borderTopStyle === normalBorder.borderTopStyle &&
      resetBorder.borderTopColor === normalBorder.borderTopColor,
    'Reset All Settings should share the section divider style')
    const sectionDividers = [...scroll.querySelectorAll(':scope > section + section')]
    assert(sectionDividers.length === (mobile ? 5 : 4) &&
      sectionDividers.every((section) => style(section).borderTopWidth === '1px' &&
        style(section).borderTopColor === normalBorder.borderTopColor),
      'Settings section dividers should match')
    const subheadings = [...scroll.querySelectorAll(':scope > section > h2:not(:first-of-type), #buddhabrot-controls > h2')]
    assert(subheadings.length === 4 &&
      subheadings.every((heading) => style(heading).borderTopWidth === '0px'),
      'Settings subheadings should not have dividers')
    const same = (a, b) => Math.abs(a - b) < 0.1
    const sectionInset = rect('fractalType').left
    for (const id of ['iterationFunction', 'max-iterations', 'canvas-scale', 'anim-duration', 'buddha-render', 'reset']) {
      assert(same(rect(id).left, sectionInset), 'Settings content does not share its left edge: ' + id)
    }
    if (!mobile) await checkCanvasNavigation()
    else for (const [a, b] of [['coordX', 'coordY'], ['coordY', 'coordZoom']]) {
      assert(same(rect(a).left, rect(b).left) && same(rect(b).top - rect(a).bottom, actionSpacing),
        'Coordinate field alignment or spacing changed: ' + b)
    }
    // Enter で反映する。スマートフォンではキーボードを閉じ、範囲外の値のときと PC では入力欄に留まる。
    async function checkEnter() {
      const zoom = get('coordZoom'), initial = zoom.value
      const enter = (value) => {
        zoom.focus()
        zoom.value = value
        zoom.dispatchEvent(new frame.contentWindow.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }))
      }
      enter('1e5050444')
      assert(doc.activeElement === zoom && get('coordZoom-limit-error') && canvas.toDataURL() === image,
        'An invalid zoom should keep the focus and the image')
      enter('3')
      assert((doc.activeElement === zoom) === !mobile, 'Wrong focus after applying with Enter')
      await waitFor(() => canvas.toDataURL() !== image, 'Enter did not apply the coordinates')
      await waitFor(() => !get('settings').classList.contains('editing'), 'Keyboard layout remained after applying')
      get('resetPosition').click()
      await waitFor(() => zoom.value === initial && canvas.toDataURL() === image, 'Reset did not restore the view')
    }
    // PC の座標入力はキャンバス左下に収まり、他の表示や画像の操作を妨げない。
    async function checkCanvasNavigation() {
      const panel = get('panel-navigate'), toggle = get('navigate-toggle')
      const area = rect('mandelbrot')
      const bounds = rect('panel-navigate')
      assert(panel.parentElement === get('mandelbrot') && bounds.left >= area.left && bounds.right <= area.right &&
        same(area.bottom - bounds.bottom, bounds.left - area.left), 'Coordinates are not at the lower left of the canvas')
      assert(same(rect('coordX').top, rect('coordZoom').top) && same(rect('coordX').top, rect('applyCoords').top) &&
        rect('coordX').width > 100, 'Coordinate fields should share one row')
      const place = rect('navigate-toggle')
      toggle.click()
      assert(toggle.getAttribute('aria-expanded') === 'false' && !rect('coordX').width &&
        same(rect('navigate-toggle').left, place.left) && same(rect('navigate-toggle').top, place.top),
        'Collapsing should hide the fields and keep the toggle in place')
      toggle.click()
      assert(toggle.getAttribute('aria-expanded') === 'true' && rect('coordX').width > 0, 'Coordinates did not reopen')
      get('detail-toggle').click()
      await waitFor(() => rect('detail-popup').height > 0 && rect('panel-navigate').bottom <= rect('detail-popup').top,
        'Coordinates overlap the details')
      get('detail-toggle').click()
      await waitFor(() => same(rect('panel-navigate').bottom, bounds.bottom), 'Coordinates did not return after hiding details')
      await checkEnter()
      canvas.classList.add('canvas-dragging')
      assert(style(panel).pointerEvents === 'none', 'Coordinates interrupt canvas dragging')
      canvas.classList.remove('canvas-dragging')
    }
    const assertPair = (a, b) => {
      const first = rect(a)
      const second = rect(b)
      assert(first.width > 0 && second.width > 0 && same(first.width, second.width) &&
        same(first.bottom, second.bottom) && same(second.left - first.right, actionSpacing),
        'Uneven field pair: ' + a + ' / ' + b)
    }
    assertPair('buddha-iterations', 'buddha-palette')
    assertPair('buddhaMode', 'buddha-bandmode')
    const common = ['fractalType', 'julia-toggle', 'resetPosition', 'save-image']
    const header = doc.querySelector('.settings-toolbar')
    assert(rect('iterationFunction').top >= rect('fractalType').bottom &&
      rect('iterationFunction').bottom <= rect('max-iterations').top, 'Formula is not under Fractal Type')
    assert(!get('anim-enable') && rect('animation-panel').height > 0, 'Animation settings unavailable')
    assert(!get('palette-dropdown') && !doc.querySelector('[data-palette="mandelbrot_custom"]'), 'Old palettes')
    assert(!doc.querySelector('#settings details') && rect('palette-fields').height > 0 &&
      rect('palette-editor-reset').height > 0, 'Palette editor should be visible without expanding it')
    const swatches = get('palette-swatches').querySelectorAll('button')
    assert(swatches[0].dataset.palette === 'mandelbrot' && swatches[8].dataset.palette === 'gray_scale',
      'Unexpected palette range')
    for (const [index, button] of swatches.entries()) {
      const preview = button.querySelector('canvas').getBoundingClientRect()
      const label = button.getAttribute('aria-label')
      assert(!button.hasAttribute('title') && label &&
        button.textContent === (index < 9 ? '' : label), 'Wrong label on ' + button.dataset.palette)
      if (index < 9) {
        assert(button.offsetHeight === swatches[0].offsetHeight &&
          button.offsetLeft === swatches[index % 3].offsetLeft &&
          button.offsetTop === swatches[index - index % 3].offsetTop, 'Uneven preview grid')
      }
      assert(preview.height >= 24 && preview.width > 0 && button.scrollWidth <= button.clientWidth,
        'Palette preview overflow: ' + button.dataset.palette)
    }
    const customSwatches = [...get('custom-swatches').querySelectorAll('button')]
    assert(customSwatches.length && customSwatches.every((button) =>
      !button.hasAttribute('title') && button.getAttribute('aria-label') && button.textContent),
    'Missing custom palette name or unexpected tooltip')
    assert(get('palette-density').hasAttribute('title'), 'Missing density help')
    assert(get('trap-swatches').children.length === 3, 'Missing trap colors')
    assert(rect('max-iterations').bottom < rect('escape-radius').top && rect('escape-radius').bottom < rect('orbit-toggle').top &&
      get('panel-explore').contains(get('max-iterations')) && get('panel-explore').contains(get('z0-real')) &&
      rect('reset').top > rect('panel-trap').bottom, 'Formula or reset misplaced')
    assert(doc.documentElement.scrollWidth <= width && doc.documentElement.scrollHeight <= height, 'Page overflow')
    const viewport = getComputedStyle(scroll).overflowY === 'auto' ? scroll : scroll.parentElement
    assert(viewport.clientWidth === viewport.scrollWidth && viewport.scrollHeight > viewport.clientHeight, 'Panel overflow')
    for (const [index, id] of ['orbit-toggle', 'orbit-mode', 'orbit-gradient-toggle'].entries()) {
      const guide = rect(id)
      const quality = rect(['gpu', 'fullres', 'supersampling'][index])
      assert(Math.abs(guide.left - quality.left) < 1, 'Misaligned column: ' + id)
      const mode = rect('orbit-mode')
      assert(Math.abs(guide.top + guide.height / 2 - mode.top - mode.height / 2) < 1, 'Misaligned row: ' + id)
    }
    const targets = [...scroll.querySelectorAll(':scope > section')].map((section) => section.id)
    if (mobile) targets.unshift('quick-formula')
    assert(jumps.length === targets.length && jumps.every((button, index) =>
      button.getAttribute('aria-controls') === targets[index]), 'Shortcut order differs from sections')
    assert(get('panel-buddha').nextElementSibling === get('panel-trap'), 'Trap must follow Buddhabrot')
    const iterations = rect('max-iterations')
    const real = rect('z0-real')
    const imaginary = rect('z0-imag')
    const juliaToggle = rect('julia-toggle')
    assert(iterations.right <= real.left && real.right <= imaginary.left &&
      Math.abs(iterations.top - real.top) < 1 && Math.abs(real.top - imaginary.top) < 1,
      'Max iterations and z0 must share a row')
    for (const id of ['z0-real', 'z0-imag']) {
      const label = doc.querySelector(`label[for="${id}"]`).getBoundingClientRect()
      assert(same(label.left, rect(id).left) && label.bottom <= rect(id).top, 'Misaligned z0 label: ' + id)
    }
    assert(header.contains(get('julia-toggle')) && rect('fractalType').right <= juliaToggle.left &&
      juliaToggle.right <= rect('save-image').left, 'Julia must sit between the preset and Save Image')
    function checkFullscreenPlacement() {
      const button = rect('fullscreen')
      const menu = rect('menu-toggle')
      const headerBottom = doc.querySelector('.site-header').getBoundingClientRect().bottom
      const compactGap = parseFloat(style(doc.documentElement).fontSize) * 0.25
      const settings = get('settings')
      const rightEdge = settings.classList.contains('hidden') ? rect('mandelbrot').right :
        rect('settings').left + parseFloat(style(settings).borderLeftWidth)
      assert(mobile ? !button.width : button.width > 0 && button.right === menu.right &&
        Math.abs(menu.right - rightEdge) < 0.1 &&
        Math.abs(menu.top - headerBottom - compactGap) < 0.1 &&
        Math.abs(button.top - menu.bottom - compactGap) < 0.1, 'Wrong canvas controls placement')
    }
    checkFullscreenPlacement()
    if (mobile) {
      // キーボード表示中の段階的な高さ変更と入力欄の移動を再現する。
      frame.contentWindow.focus()
      await waitFor(() => doc.hasFocus(), 'Focus the browser tab before simulating keyboard input')
      const initialHeight = canvas.height
      const initialDisplayHeight = rect('mandelbrot-canvas').height
      const initialTop = rect('settings').top
      for (const [id, h] of [['max-iterations', 580], ['max-iterations', 420], ['iterationFunction', 420]]) {
        get(id).focus()
        await waitFor(() => doc.activeElement === get(id) && get('settings').classList.contains('editing'),
          'Focused input did not activate keyboard layout: ' + id)
        frame.style.height = h + 'px'
        await waitFor(() => {
          const panel = viewport.getBoundingClientRect()
          const field = rect(id)
          return field.top >= Math.max(0, panel.top) && field.bottom <= Math.min(h, panel.bottom)
        }, 'Focused field outside panel: ' + id)
        assert(canvas.height === initialHeight && Math.abs(rect('mandelbrot-canvas').height - initialDisplayHeight) < 0.1,
          'Keyboard resized canvas: ' + canvas.height + ' / ' + rect('mandelbrot-canvas').height +
            ' vs ' + initialHeight + ' / ' + initialDisplayHeight)
      }
      // 収納がフォーカス解除から350msを超えても、途中でバッファを消去しない。
      const changes = []
      const observer = new MutationObserver((records) => changes.push(...records))
      observer.observe(canvas, { attributes: true, attributeFilter: ['width', 'height'] })
      doc.activeElement.blur()
      for (const h of [460, 510, 570, 620, height]) {
        frame.style.height = h + 'px'
        await new Promise((resolve) => setTimeout(resolve, 120))
      }
      await waitFor(() => rect('settings').top === initialTop && !get('settings').classList.contains('editing'),
        'Settings did not return after blur')
      observer.disconnect()
      assert(changes.length === 0, 'Keyboard dismissal resized canvas buffer')
      assert(canvas.toDataURL() === image, 'Keyboard changed canvas pixels')
      await checkEnter()
      viewport.scrollTop = 0
    }
    const reset = rect('resetPosition')
    const applyFormula = rect('applyIterationFunction')
    assert(applyFormula.top >= rect('iterationFunction').bottom && reset.top >= applyFormula.bottom &&
      (mobile || reset.bottom <= navigation.getBoundingClientRect().top) &&
      Math.abs(reset.left - rect('iterationFunction').left) < 1 &&
      Math.abs(reset.right - rect('iterationFunction').right) < 1,
      'Coordinate reset should span the formula width below Apply Formula')
    function checkJump(jump) {
      const tops = common.map((id) => rect(id).top)
      jump.click()
      const panel = get(jump.getAttribute('aria-controls'))
      assert(visibleJumps().filter((item) => item.hasAttribute('aria-current')).length === 1 &&
        jump.getAttribute('aria-current') === 'location', 'Wrong active shortcut: ' + panel.id)
      const offset = panel.getBoundingClientRect().top - navigation.getBoundingClientRect().bottom
      const end = doc.querySelector('.settings-status').getBoundingClientRect().top
      assert(doc.activeElement === panel && offset >= -1 && (offset <= 1 || panel.getBoundingClientRect().bottom <= end + 1),
        'Section shortcut failed: ' + panel.id)
      assert(common.every((id, i) => (mobile && !header.contains(get(id))) || rect(id).top === tops[i]),
        'Fixed settings moved')
      assert([...scroll.children].every((section) => section.offsetHeight > 0 && !section.inert), 'Hidden section')
    }
    jumps.forEach(checkJump)
    assert(canvas.toDataURL() === image, 'Scrolling changed the fractal')
    assert(!doc.querySelector('#animation-panel h2 button, #panel-buddha h2 button'),
      'Settings headings should not be interactive')
    assert(rect('buddha-render').height > 0 && rect('anim-duration').height > 0,
      'Buddhabrot and Animation controls should be visible without expanding a section')
    chooseDuration()
    get('anim-reset').click()
    assert(get('anim-duration').value === get('anim-duration').defaultValue && rect('anim-duration').height > 0,
      'Reset should restore animation duration without hiding controls')
    viewport.scrollTop = viewport.scrollHeight
    assert(rect('z0-real').bottom < viewport.getBoundingClientRect().top, 'Max iterations and z0 should scroll with Explore')
    const spacing = reset.top - applyFormula.bottom
    const apply = rect('applyCoords')
    const resetAll = rect('reset')
    const resetPanelRect = resetPanel.getBoundingClientRect()
    const trapRect = rect('panel-trap')
    assert(same(resetPanelRect.top, trapRect.bottom) && same(resetPanelRect.left, trapRect.left) &&
      same(resetPanelRect.right, trapRect.right), 'Reset All Settings divider is not aligned')
    const gaps = [
      doc.querySelector('.settings-common').getBoundingClientRect().bottom - rect('resetPosition').bottom,
      ...(mobile ? [apply.top - rect('coordZoom').bottom] : []),
    ]
    assert(spacing >= 6 && gaps.every((gap) => Math.abs(gap - spacing) < 0.1), 'Uneven button spacing')
    // 区切り線の上下は、入力欄どうしの間隔より広くそろえる。
    const sectionSpacing = mobile ? rect('animation-panel').top - apply.bottom : parseFloat(style(get('animation-panel')).paddingTop)
    const sectionGaps = [
      resetAll.top - resetPanelRect.top - parseFloat(resetBorder.borderTopWidth),
      resetPanelRect.bottom - resetAll.bottom,
      ...[...scroll.querySelectorAll(':scope > section')].flatMap((section) =>
        [parseFloat(style(section).paddingTop), parseFloat(style(section).paddingBottom)]),
    ]
    assert(sectionSpacing >= 16 && sectionGaps.every((gap) => Math.abs(gap - sectionSpacing) < 0.1), 'Uneven section spacing')
    // スクロール位置の丸めによる端数を許容する。
    assert(Math.abs(viewport.getBoundingClientRect().bottom - resetAll.bottom - sectionSpacing) < 1, 'Missing bottom spacing')

    // 式を書き換えただけでは描き直さず、ボタンで反映する。
    const formula = get('iterationFunction')
    const initialType = get('fractalType').value
    formula.value = 'z^3 + c'
    formula.dispatchEvent(new Event('input', { bubbles: true }))
    assert(canvas.toDataURL() === image, 'Editing the formula redrew before applying')
    get('applyIterationFunction').click()
    await waitFor(() => canvas.toDataURL() !== image && get('fractalType').value === 'preset:-1', 'Apply Formula did not redraw')
    get('fractalType').value = initialType
    get('fractalType').dispatchEvent(new Event('change', { bubbles: true }))
    await waitFor(() => canvas.toDataURL() === image && formula.value === 'z^2 + c', 'Preset did not restore the formula')
    const initialZoom = get('coordZoom').value
    get('coordZoom').value = '2'
    get('applyCoords').click()
    await waitFor(() => canvas.toDataURL() !== image, 'Zoom did not change')
    get('resetPosition').click()
    await waitFor(() => get('coordZoom').value === initialZoom && canvas.toDataURL() === image,
      'Navigate reset did not restore the initial view')
    assert(get('palette-canvas').width > 0, 'Empty palette preview')

    const choose = (id) => doc.querySelector('[data-palette="' + id + '"]').click()
    const selected = () => doc.querySelector('[data-palette][aria-pressed="true"]')?.dataset.palette
    const edit = (input, value, event = 'input') => {
      input.value = value
      input.dispatchEvent(new Event(event, { bubbles: true }))
    }
    choose('mandelbrot')
    choose('rgb_waves')
    assert(canvas.toDataURL() === image, 'RGB waves should start with Mandelbrot colors')
    for (const button of swatches) {
      const id = button.dataset.palette
      choose(id)
      if (!get('wave-fields').hidden) {
        assert(get('rgb-phase').value === '0', 'Preset was overwritten')
        edit(get('rgb-phase'), '40')
        assert(selected() === 'rgb_waves', 'Missing RGB transition for ' + id)
        continue
      }
      const input = get('palette-fields').querySelector('input')
      const initial = input.value
      const value = input.type === 'text' ? 'n % 7 < 3' : '0.4'
      edit(input, value, input.type === 'text' ? 'change' : 'input')
      const customId = ['stripe', 'grid'].includes(id) ? 'pattern_custom' :
        id === 'orbit_period_labels' ? 'orbit_period_custom' : id + '_custom'
      assert(selected() === customId, 'Missing custom palette for ' + id)
      choose(id)
      assert(get('palette-fields').querySelector('input').value === initial, 'Preset changed for ' + id)
      choose(customId)
      assert(get('palette-fields').querySelector('input').value === value, 'Edit lost for ' + id)
    }
    assert(get('custom-swatches').querySelectorAll('[data-palette="pattern_custom"]').length === 1 &&
      !doc.querySelector('[data-palette="grid_custom"], [data-palette="stripe_custom"]'), 'Expected one pattern palette')
    assert(get('custom-swatches').querySelectorAll('[data-palette^="orbit_period"]').length === 1,
      'Expected one custom Orbit Period palette')
    const labels = () => get('palette-fields').querySelector('[role="switch"]')
    choose('orbit_period_custom')
    assert(labels().checked, 'Label preset did not retain its labels')
    labels().click()
    assert(!labels().checked && get('palette-fields').querySelector('input').value === '0.4', 'Toggle changed colors')
    choose('orbit_period_labels')
    assert(labels().checked, 'Label preset changed')
    choose('orbit_period')
    assert(!labels().checked, 'Ordinary preset changed')
    labels().click()
    assert(selected() === 'orbit_period_custom' && labels().checked, 'Toggle did not activate custom palette')
    const paletteFields = get('palette-fields')
    for (const key of ['saturation', 'lightness']) {
      const range = get('palette-' + key + '-range')
      const number = get('palette-' + key)
      assert(range.type === 'range' && range.min === '0' && range.max === '1' && range.step === '0.01' &&
        range.labels.length === 1 && number.getAttribute('aria-labelledby') === range.labels[0].id,
      'Palette adjustments should use labeled sliders with precise numeric input')
      edit(range, '0.62')
      assert(number.value === '0.62', 'Slider did not update numeric input')
      edit(number, '0.39')
      assert(range.value === '0.39', 'Numeric input did not update slider')
      assert(rect(range.id).left >= rect(paletteFields.id).left && rect(number.id).right <= rect(paletteFields.id).right,
        'Palette adjustment overflowed')
    }
    assert(!get('palette-maxPeriod') && paletteFields.querySelectorAll('input[type=range]').length === 2,
      'Orbit Period detects every period without a limit setting')
    choose('orbit_period_labels')
    assert(get('palette-lightness').value === '0.55', 'Period preset changed')
    choose('orbit_period_custom')
    assert(get('palette-lightness').value === '0.39', 'Custom period color was not retained')
    const beforeEditorReset = ['coordX', 'coordY', 'coordZoom', 'iterationFunction', 'max-iterations',
      'palette-density', 'palette-rotate', 'buddha-brightness'].map((id) => get(id).value)
    get('palette-editor-reset').click()
    assert(selected() === 'orbit_period_custom' &&
      get('palette-saturation').value === '0.78' && get('palette-lightness').value === '0.55' && !labels().checked,
    'Palette editor should reset the custom period settings without changing the palette selection')
    for (const [i, id] of ['coordX', 'coordY', 'coordZoom', 'iterationFunction', 'max-iterations',
      'palette-density', 'palette-rotate', 'buddha-brightness'].entries()) {
      assert(get(id).value === beforeEditorReset[i], 'Palette reset changed ' + id)
    }
    choose('rgb_waves')
    assert(get('rgb-phase').value === '0', 'Palette reset did not restore the shared RGB waves')
    choose('mandelbrot')
    assert(get('rgb-phase').value === '0', 'Mandelbrot was edited')
    edit(get('rgb-phase'), '90')
    await waitFor(() => canvas.toDataURL() !== image, 'Palette did not change')
    const waveImage = canvas.toDataURL()
    get('rgb-random').click()
    await waitFor(() => canvas.toDataURL() !== waveImage, 'Random had no effect')
    doc.querySelector('[aria-controls="panel-trap"]').click()
    const switchTop = rect('trap-enabled').top
    get('trap-enabled').click()
    assert(Math.abs(rect('trap-enabled').top - switchTop) <= 1, 'Trap switch moved')
    assert(get('orbit-trap-panel').offsetHeight > 0, 'Custom trap hidden')
    assertPair('ot-mode', 'ot-shape')
    const initialShape = get('ot-shape').value
    edit(get('ot-shape'), 'triangle', 'change')
    assertPair('ot-size', 'ot-angle')
    edit(get('ot-shape'), initialShape, 'change')
    const presets = get('trap-preset')
    assert(presets.selectedOptions[0].value === '' && [...presets.options].slice(1).map((option) => option.value).join() ===
      'orbit_trap_ring,orbit_trap_cross,orbit_trap_tia', 'Unexpected Orbit Trap styles')
    for (const [id, trapMode, pattern] of [
      ['orbit_trap_ring', 'distance_closest', 0], ['orbit_trap_cross', 'capture_first', 1], ['orbit_trap_tia', 'tia', 2],
    ]) {
      const before = canvas.toDataURL()
      edit(presets, id, 'change')
      assert(presets.value === id && get('ot-mode').value === trapMode &&
        get('trap-swatches').children[pattern].getAttribute('aria-pressed') === 'true', 'Style not applied: ' + id)
      await waitFor(() => canvas.toDataURL() !== before, 'Style did not redraw: ' + id)
      edit(get('ot-mode'), 'distance_average', 'change')
      assert(presets.value === '', 'Edited style should be shown as custom: ' + id)
      edit(get('ot-mode'), trapMode, 'change')
      assert(presets.value === id, 'Style was not recognized again: ' + id)
    }
    get('ot-reset').click()
    assert(presets.value === '' && get('ot-mode').value === 'distance_closest', 'Trap reset kept the style')
    const editableColor = get('ot-cosine-colors').querySelector('input')
    const originalColor = editableColor.value
    const cycles = get('ot-cosine-rgb-cycles')
    const originalCycles = cycles.value
    edit(editableColor, '#ffaa11', 'change')
    edit(cycles, '5', 'change')
    edit(get('ot-bitmap-bg-color'), '#332211')
    get('trap-editor-reset').click()
    assert(editableColor.value === originalColor && cycles.value === originalCycles &&
      get('ot-bitmap-bg-color').value === '#002580' && get('ot-shape').value === initialShape &&
      get('trap-enabled').checked, 'Trap palette-only reset affected unrelated settings')
    const trapEditor = rect('trap-editor')
    assert(trapEditor.height > 0 && get('trap-editor').scrollWidth === get('trap-editor').clientWidth,
      'Trap editor overflowed')
    const mode = get('ot-mode').value
    edit(get('ot-mode'), 'distance_farthest', 'change')
    get('ot-reset').click()
    assert(get('ot-mode').value === mode && get('trap-enabled').checked, 'Trap reset failed')
    get('trap-enabled').click()
    assert(!get('wave-fields').hidden && !get('orbit-trap-panel').offsetHeight, 'Palette not restored')
    get('reset').click()
    await waitFor(() => canvas.toDataURL() === image, 'Reset did not restore initial colors')

    // 描画ボタンが同じ位置で停止に切り替わり、停止後は元に戻る。
    navigation.querySelector('[aria-controls="panel-buddha"]').click()
    const buddhaButton = get('buddha-render')
    const renderLabel = buddhaButton.textContent.trim()
    const isStop = () => buddhaButton.textContent.trim() === (doc.documentElement.lang === 'ja' ? '停止' : 'Stop')
    const viewGroup = get('canvas-view')
    const viewOptions = Array.from(viewGroup.querySelectorAll('label'))
    assert(viewGroup.closest('#panel-buddha') && !get('mandelbrot').querySelector('#canvas-view') &&
      rect('buddha-render').bottom <= rect('canvas-view-label').top &&
      viewOptions.length === 2 && viewOptions.every((label) =>
        label.scrollWidth <= label.clientWidth &&
        Math.abs(label.getBoundingClientRect().height - rect('buddha-render').height) < 0.1),
    'Image choices must be visible in Buddhabrot settings without clipping')
    const buttonRect = rect('buddha-render')
    get('buddha-continuous').click()
    buddhaButton.click()
    await waitFor(() => isStop() && get('buddha-toggle').checked, 'Render did not start')
    const stopRect = rect('buddha-render')
    assert(Math.abs(stopRect.top - buttonRect.top) <= 1 &&
      stopRect.width === buttonRect.width && stopRect.height === buttonRect.height,
      'Render button moved when it changed to Stop')
    assert(!doc.querySelector('.settings-status button'), 'A Buddhabrot stop button remains in the status area')
    const liveStatus = get('buddha-view-announcement')
    assert(!get('settings').contains(liveStatus) && liveStatus.getAttribute('role') === 'status',
      'Drawing announcements must remain available with settings hidden')
    await waitFor(() => /preview|途中画像/.test(liveStatus.textContent), 'Missing continuous preview before Stop')
    assert(get('canvas-view-normal').checked, 'A temporary preview changed the selected view')
    buddhaButton.click()
    await waitFor(() => buddhaButton.textContent.trim() === renderLabel && !get('buddha-toggle').disabled, 'Stop failed')
    assert(get('canvas-view-buddhabrot').checked, 'Stopping a visible preview cleared the image')
    chooseDuration()
    get('buddhaMode').value = 'antibuddha'
    get('buddha-reset').click()
    assert(!get('buddha-toggle').checked && !get('buddha-continuous').checked &&
      get('buddhaMode').value === 'buddha' && !get('buddha-iterations').readOnly &&
      get('buddha-iterations').value === get('buddha-iterations').defaultValue &&
      get('anim-duration').value === '42', 'Buddhabrot reset failed')
    await waitFor(() => canvas.toDataURL() === image, 'Fractal not restored after Buddhabrot reset')
    get('buddha-continuous').click()
    buddhaButton.click()
    await waitFor(() => isStop() && get('buddha-toggle').checked, 'Restart failed')
    get('buddha-reset').click()
    await waitFor(() => buddhaButton.textContent.trim() === renderLabel && !get('buddha-toggle').checked && canvas.toDataURL() === image,
      'Reset during continuous rendering failed')
    jumps.at(-1).click()
    get('julia-toggle').click()
    await waitFor(() => rect('julia-canvas').height > 0, 'Missing Julia canvas')
    assert(rect('buddha-render').height > 0, 'Julia toggle hid Buddhabrot controls')
    const source = rect('mandelbrot-canvas')
    const julia = rect('julia-canvas')
    const area = rect('mandelbrot')
    assert(get('julia-mb-preview-col').contains(canvas) && (mobile ? source.width > 0 : Math.abs(source.width - rect('panel-explore').width) < 1) &&
      Math.abs(source.height - source.width * 0.75) < 1, 'Incorrect Fractal View size')
    if (!mobile) {
      assert(source.top >= navigation.getBoundingClientRect().bottom && source.top < viewport.getBoundingClientRect().bottom,
        'Fractal View was not scrolled into view after Julia activation')
      await waitFor(() => navigation.querySelector('[aria-current]').getAttribute('aria-controls') === 'panel-explore',
        'Explore was not marked as current after Julia activation')
    } else {
      assert(source.top >= navigation.getBoundingClientRect().bottom && source.bottom <= viewport.getBoundingClientRect().bottom,
        'Fractal View requires scrolling after Julia activation')
      const shortcuts = visibleJumps()
      checkShortcutSpacing()
      assert(shortcuts.length === 8 && shortcuts[0].getAttribute('aria-controls') === 'julia-mb-preview-wrap',
        'Missing Fractal View shortcut')
      shortcuts.forEach(checkJump)
      checkJump(shortcuts[0])
    }
    assert(Math.abs(julia.width - area.width) < 1 && Math.abs(julia.height - area.height) < 1,
      'Julia must fill the main view')

    const toggle = get('menu-toggle')
    const juliaCanvas = get('julia-canvas')
    const settingsStyle = frame.contentWindow.getComputedStyle(get('settings'))
    const initialWidth = juliaCanvas.width
    const initialHeight = juliaCanvas.height
    assert(rect('menu-toggle').width > 0, 'Settings toggle missing outside fullscreen')
    toggle.click()
    await waitFor(() => juliaCanvas.width > initialWidth || juliaCanvas.height > initialHeight,
      'Julia buffer did not expand')
    checkFullscreenPlacement()
    assert(toggle.getAttribute('aria-expanded') === 'false' && settingsStyle.visibility === 'hidden' &&
      rect('menu-toggle').width > 0, 'Settings did not collapse or toggle disappeared')
    toggle.click()
    await waitFor(() => juliaCanvas.width === initialWidth && juliaCanvas.height === initialHeight,
      'Julia buffer did not return to its original size')
    assert(toggle.getAttribute('aria-expanded') === 'true' && settingsStyle.visibility === 'visible',
      'Settings did not reopen')
  } finally {
    frame.remove()
  }
}

try {
  await checkInputLimits('../', (limit) => `Enter a value no greater than ${limit}.`)
  await checkInputLimits('../ja/', (limit) => `${limit} 以下の値を入力してください。`)
  await checkSettings(1280, 1200, '../')
  await checkSettings(390, 844, '../ja/')
  result.textContent = 'PASS: shared settings, scrolling, alignment, Julia and Stop'
} catch (error) {
  result.textContent = 'FAIL: ' + error.stack
  throw error
}

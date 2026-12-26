const result = document.getElementById('result')

async function waitFor(check, message) {
  const deadline = performance.now() + 15000
  while (!check()) {
    if (performance.now() > deadline) throw new Error(message)
    await new Promise((resolve) => setTimeout(resolve, 25))
  }
}

try {
  const gpu = new URLSearchParams(location.search).get('gpu') === 'true'
  const frame = document.createElement('iframe')
  frame.style.cssText = 'width:1000px;height:700px;border:0'
  frame.src = '../index.html'
  const loaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }))
  document.body.append(frame)
  await loaded

  const doc = frame.contentDocument
  const win = frame.contentWindow
  const canvas = doc.getElementById('mandelbrot-canvas')
  const renderTime = doc.getElementById('renderTimeValue')
  const rendered = () => renderTime.style.visibility === 'visible' && renderTime.textContent.endsWith('ms')
  const change = (control) => control.dispatchEvent(new win.Event('change', { bubbles: true }))
  const gpuToggle = doc.getElementById('gpu')
  await waitFor(rendered, 'Initial rendering did not finish')
  if (gpu && (gpuToggle.disabled || !win.GPUQueue)) throw new Error('WebGPU unavailable')
  if (gpuToggle.checked !== gpu) {
    gpuToggle.checked = gpu
    change(gpuToggle)
    await waitFor(rendered, 'Rendering after switching GPU mode did not finish')
  }

  let gpuSubmissions = 0
  if (gpu) {
    const submit = win.GPUQueue.prototype.submit
    win.GPUQueue.prototype.submit = function (...args) {
      gpuSubmissions++
      return submit.apply(this, args)
    }
  }

  const settings = [
    ['supersampling', '2'],
    ['fractalType', 'preset:1'],
    ['iterationFunction', 'conj(z)^2 + c'],
  ]
  const actions = settings.map(([id, value]) => [id, () => {
    const control = doc.getElementById(id)
    control.value = value
    change(control)
  }])
  // 数値ボタンの長押し中と同じく、change を発火させず input だけを連続して送る。
  const z0Steps = [['z0-real', '0.3'], ['z0-real', '0.4'], ['z0-imag', '-0.1'], ['z0-imag', '-0.2']]
  const z0Actions = z0Steps.map(([id, value]) => [id + ' input ' + value, () => {
    const control = doc.getElementById(id)
    control.value = value
    control.dispatchEvent(new win.Event('input', { bubbles: true }))
  }])
  actions.unshift(...z0Actions)
  for (const value of ['both', 'none', 'imag', 'real']) {
    actions.unshift(['z0 ' + value, () => {
      const select = doc.getElementById('z0-components')
      select.value = value
      change(select)
      if (doc.getElementById('z0-real').disabled !== ['imag', 'none'].includes(value) ||
        doc.getElementById('z0-imag').disabled !== ['real', 'none'].includes(value)) {
        throw new Error('Unexpected z0 input state: ' + value)
      }
    }])
  }
  actions.push(
    ['Apply Coordinates', () => {
      doc.getElementById('coordX').value = '-0.7'
      doc.getElementById('coordY').value = '0.2'
      doc.getElementById('coordZoom').value = '2'
      doc.getElementById('applyCoords').click()
    }],
    ['Reset Coordinates', () => doc.getElementById('resetPosition').click()],
  )

  const passed = []
  const replacedEarly = []
  // Julia の初回表示と解除の両方で、再描画が届く前のフレームを検査する。
  const hasColor = (target) => {
    const row = target.getContext('2d').getImageData(0, 0, target.width, 1).data
    return row.some((value, index) => index % 4 !== 3 && value > 0)
  }
  async function checkSettingsResize(target, label, rapid = false) {
    const toggle = doc.getElementById('menu-toggle')
    const originalWidth = target.width
    const beginHidden = toggle.getAttribute('aria-expanded') === 'false'
    let resized = false
    let blank = false
    const check = () => {
      resized ||= target.width !== originalWidth
      blank ||= !hasColor(target)
    }
    const observer = new win.MutationObserver(check)
    observer.observe(target, { attributes: true, attributeFilter: ['width', 'height'] })
    try {
      for (let i = 0; i < 12; i++) {
        if (i === 0 || (rapid && [2, 4, 6, 8].includes(i))) toggle.click()
        await new Promise((resolve) => win.requestAnimationFrame(resolve))
        check()
      }
      await waitFor(() => resized && target.width === Math.round(target.getBoundingClientRect().width),
        label + ': backing buffer did not follow the layout')
      if (blank || !hasColor(target) ||
        (toggle.getAttribute('aria-expanded') === 'false') === beginHidden) {
        throw new Error(label + ': settings switch exposed an empty canvas or did not complete')
      }
    } finally {
      observer.disconnect()
    }
  }

  // 実際の設定開閉で、幅の変更直後とブラウザーが描画する各フレームを検査する。
  await checkSettingsResize(canvas, 'Hide Settings')
  await checkSettingsResize(canvas, 'Show Settings', true)
  await waitFor(rendered, 'Main render did not finish after settings toggles')
  passed.push(`PASS: Settings close and rapid reopening retain the canvas (${gpu ? 'WebGPU' : 'CPU'})`)
  const original = canvas.toDataURL()
  const originalWidth = canvas.width
  const juliaToggle = doc.getElementById('julia-toggle')
  const julia = doc.getElementById('julia-canvas')
  juliaToggle.click()
  await new Promise((resolve) => win.requestAnimationFrame(resolve))
  if (!hasColor(canvas) || !hasColor(julia)) throw new Error('Julia ON: blank preview or main view')
  await waitFor(() => canvas.width < originalWidth && rendered(), 'Julia preview did not finish')
  await waitFor(() => hasColor(julia) && julia.toDataURL() !== original, 'Julia image did not replace the preview')
  passed.push(`PASS: Julia ON (${gpu ? 'WebGPU' : 'CPU'})`)
  await checkSettingsResize(julia, 'Hide Settings with Julia')
  await checkSettingsResize(julia, 'Show Settings with Julia')
  await waitFor(() => hasColor(julia) && rendered(), 'Julia did not finish after settings toggles')
  passed.push(`PASS: Settings close and reopen retain the Julia canvas (${gpu ? 'WebGPU' : 'CPU'})`)
  // 縦横比の異なるプレビューの拡大や低解像度の途中画像が挟まらないことを確認する。
  const juliaImage = julia.toDataURL()
  juliaToggle.click()
  const deadline = performance.now() + 15000
  while (true) {
    const image = canvas.toDataURL()
    if (canvas.width !== originalWidth || (image !== juliaImage && image !== original)) {
      throw new Error('Julia OFF: unexpected intermediate image')
    }
    if (rendered() && image === original) break
    if (performance.now() > deadline) throw new Error('Julia OFF: original image not restored')
    await new Promise((resolve) => win.requestAnimationFrame(resolve))
  }
  passed.push(`PASS: Julia OFF (${gpu ? 'WebGPU' : 'CPU'})`)

  for (const [label, apply] of actions) {
    const previous = canvas.toDataURL()
    const submissionsBefore = gpuSubmissions
    apply()
    // Worker や GPU の結果が届く前に、描画済みの画像が残っていることを画素単位で確認する。
    const retained = canvas.toDataURL() === previous
    if (!retained) replacedEarly.push(label)
    await waitFor(() => rendered() && canvas.toDataURL() !== previous, `${label}: new rendering did not finish`)
    if (gpu && gpuSubmissions === submissionsBefore) throw new Error(`${label}: no WebGPU work was submitted`)
    if (retained) passed.push(`PASS: ${label} (${gpu ? 'WebGPU' : 'CPU'})`)
  }
  if (gpu) {
    // 軽い実画面でホイール・パンを行い、描画完了と表示を別に観測する。
    const scale = doc.getElementById('canvas-scale')
    scale.value = '25'
    change(scale)
    const maxIter = doc.getElementById('max-iterations')
    maxIter.value = '48'
    change(maxIter)
    await waitFor(rendered, 'Small canvas rendering did not finish')

    const progress = doc.getElementById('render-progress')
    const progressCanvas = doc.getElementById('render-indicator')
    const context = canvas.getContext('2d')
    const draw = context.drawImage
    const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
    const oldTime = '9999ms'
    let previousSubmissions, drawnAt, revealedAt, timeChanges
    const notices = []
    const progressVisibility = []
    const observer = new win.MutationObserver((records) => {
      if (records.some((record) => record.target === progress || record.target === progressCanvas)) {
        progressVisibility.push({
          at: win.performance.now(),
          text: progress.textContent !== '',
          canvas: !progressCanvas.hidden,
        })
      }
      for (const record of records) {
        for (const node of record.addedNodes) {
          if (record.target === progress && node.textContent) notices.push(node.textContent)
          if (record.target === renderTime && node.textContent !== oldTime) {
            timeChanges++
            revealedAt ||= win.performance.now()
          }
        }
      }
    })
    const observe = () => {
      observer.disconnect()
      renderTime.textContent = oldTime
      previousSubmissions = gpuSubmissions
      drawnAt = revealedAt = timeChanges = 0
      notices.length = 0
      progressVisibility.length = 0
      observer.observe(progress, { childList: true })
      observer.observe(progressCanvas, { attributes: true, attributeFilter: ['hidden'] })
      observer.observe(renderTime, { childList: true })
    }
    context.drawImage = function (...args) {
      draw.apply(this, args)
      if (gpuSubmissions > previousSubmissions) drawnAt = win.performance.now()
    }
    const completed = () => drawnAt && revealedAt && rendered() && renderTime.textContent !== oldTime
    const point = () => {
      const bounds = canvas.getBoundingClientRect()
      return { clientX: bounds.left + bounds.width / 2, clientY: bounds.top + bounds.height / 2 }
    }
    const wheel = () => canvas.dispatchEvent(new win.WheelEvent('wheel', {
      bubbles: true, cancelable: true, deltaY: -60, ...point(),
    }))
    const pan = () => {
      const origin = point()
      const move = { ...origin, clientX: origin.clientX + 12 }
      for (const [type, pos, buttons] of [
        ['mousedown', origin, 1], ['mousemove', move, 1], ['mouseup', move, 0],
      ]) canvas.dispatchEvent(new win.MouseEvent(type, { bubbles: true, button: 0, buttons, ...pos }))
    }
    const setZoom = async (zoom) => {
      observer.disconnect()
      renderTime.textContent = oldTime
      doc.getElementById('coordX').value = '0.1'
      doc.getElementById('coordY').value = '0.2'
      doc.getElementById('coordZoom').value = zoom
      doc.getElementById('applyCoords').click()
      await waitFor(() => rendered() && renderTime.textContent !== oldTime, 'Manual coordinate rendering did not finish')
    }
    async function checkQuiet(label, action) {
      observe()
      const requested = win.performance.now()
      action()
      await waitFor(() => drawnAt, label + ': drawing did not start')
      if (renderTime.textContent !== oldTime || !rendered() || progress.textContent || !progressCanvas.hidden)
        throw new Error(label + ': previous Render time was not kept through drawing')
      await waitFor(completed, label + ': new Render time was not shown')
      if (notices.length || progressVisibility.some(({ canvas }) => canvas) ||
          revealedAt - requested < 375 || revealedAt - drawnAt < 5 ||
          Math.abs(parseInt(renderTime.textContent, 10) - (drawnAt - requested)) > 35)
        throw new Error(label + ': premature progress or incorrect elapsed time')
      passed.push('PASS: ' + label)
    }

    try {
      await checkQuiet('One shallow wheel draw, delayed status', wheel)
      const submissions = gpuSubmissions
      await pause(250)
      if (submissions !== gpuSubmissions) throw new Error('Duplicate custom wheel render')

      observe()
      wheel()
      await pause(55)
      if (renderTime.textContent !== oldTime || !rendered()) throw new Error('First wheel flashed its status')
      const lastInput = win.performance.now()
      wheel()
      await waitFor(completed, 'Rapid wheel result was not shown')
      if (notices.length || progressVisibility.some(({ canvas }) => canvas) ||
          timeChanges !== 1 || revealedAt - lastInput < 375)
        throw new Error('Rapid wheel exposed transient status')
      passed.push('PASS: Consecutive shallow wheel draws keep the earlier status until quiet')

      // 深い倍率でも、操作が落ち着くまで表示を待つ。
      await setZoom('1000000000000')
      await checkQuiet('Deep drag delays only its status', pan)

      // 間隔の空いたホイール操作でも、途中の時間は表示せず最後に1回だけ表示する。
      await setZoom('2')
      observe()
      for (let i = 0; i < 4; i++) {
        if (i) await pause(280)
        wheel()
      }
      await waitFor(completed, 'Spaced wheel result was not shown')
      await pause(450)
      if (timeChanges !== 1) throw new Error(`Spaced wheel input showed ${timeChanges} render times`)
      passed.push('PASS: Spaced wheel input shows one render time')

      // 操作時刻を持たない設定変更が続くときも、最後に1回だけ表示する。
      await pause(450)
      observe()
      for (let i = 0; i < 5; i++) {
        maxIter.value = String(50 + i)
        change(maxIter)
        await pause(150)
      }
      await waitFor(completed, 'Rapid setting result was not shown')
      await pause(450)
      if (timeChanges > 2) throw new Error(`Rapid setting changes showed ${timeChanges} render times`)
      passed.push('PASS: Rapid setting changes hold intermediate render times')
      maxIter.value = '48'
      change(maxIter)
      await waitFor(rendered, 'Setting was not restored')

      await setZoom('2')
      observe()
      wheel()
      await waitFor(() => drawnAt, 'Wheel being replaced did not draw')
      if (revealedAt) throw new Error('Wheel published before it could be replaced')
      await setZoom('3')
      const manualTime = renderTime.textContent
      await pause(475)
      if (renderTime.textContent !== manualTime || !rendered()) throw new Error('Old wheel status replaced a manual result')
      passed.push('PASS: A later manual render cancels the pending wheel status')

      await setZoom('2')
      observe()
      const originalMap = win.GPUBuffer.prototype.mapAsync
      let release
      const hold = new Promise((resolve) => { release = resolve })
      win.GPUBuffer.prototype.mapAsync = async function (...args) {
        const value = await originalMap.apply(this, args)
        await hold
        return value
      }
      try {
        const requested = win.performance.now()
        wheel()
        await waitFor(() => progressVisibility.some(({ text, canvas }) => text || canvas), 'Pending draw did not show progress')
        const first = progressVisibility.find(({ text, canvas }) => text || canvas)
        if (!first.text || !first.canvas || first.at - requested < 475 || progressCanvas.hasAttribute('aria-valuenow') ||
            progressCanvas.getAttribute('role') !== 'progressbar' || progress.textContent !== progressCanvas.textContent.trim())
          throw new Error('Single-pass GPU did not reveal matching indeterminate progress after 500 ms')
        release()
        await waitFor(completed, 'Slow shallow wheel did not finish')
        if (progress.textContent || !progressCanvas.hidden) throw new Error('Progress remained after finishing')
        passed.push('PASS: Slow shallow draw shows matching indeterminate progress after 500 ms')
      } finally {
        release()
        win.GPUBuffer.prototype.mapAsync = originalMap
      }

      await setZoom('2')
      observe()
      let reading = false
      const superseded = new Promise((resolve) => { release = resolve })
      win.GPUBuffer.prototype.mapAsync = async function (...args) {
        reading = true
        const value = await originalMap.apply(this, args)
        await superseded
        return value
      }
      try {
        wheel()
        await waitFor(() => reading, 'Superseded wheel did not begin GPU readback')
        win.GPUBuffer.prototype.mapAsync = originalMap
        const manualResult = setZoom('3')
        // 新しい描画を要求した後で、GPU の処理待ちを解除する。
        release()
        await manualResult
        const newerTime = renderTime.textContent
        observer.observe(progress, { childList: true })
        observer.observe(progressCanvas, { attributes: true, attributeFilter: ['hidden'] })
        const observationStart = progressVisibility.length
        await pause(550)
        if (progressVisibility.slice(observationStart).some(({ text, canvas }) => text || canvas) ||
            renderTime.textContent !== newerTime || !rendered())
          throw new Error('A superseded wheel showed progress after a manual result')
        passed.push('PASS: A superseded delayed progress indicator and percent do not reappear')
      } finally {
        release()
        win.GPUBuffer.prototype.mapAsync = originalMap
      }

      // 50 ms を超える描画でも、操作が続く間に取り消され続けず、完成した画像を順に表示する。
      await setZoom('2')
      win.GPUBuffer.prototype.mapAsync = async function (...args) {
        const value = await originalMap.apply(this, args)
        await pause(100)
        return value
      }
      const activeContextDraw = context.drawImage
      let shown = 0
      context.drawImage = function (source, ...args) {
        // 操作中の仮表示はキャンバス全体の写しを使い、計算結果は Offscreen の画像から描く。
        if (args.length === 4 && source !== canvas) shown++
        return activeContextDraw.call(this, source, ...args)
      }
      try {
        for (let i = 0; i < 40; i++) {
          wheel()
          await pause(16)
        }
        if (shown < 3) throw new Error(`Slow draws were starved during continuous wheel input (${shown})`)
        passed.push('PASS: Slow draws finish while wheel input continues')
      } finally {
        win.GPUBuffer.prototype.mapAsync = originalMap
        context.drawImage = activeContextDraw
      }
      await setZoom('2')
    } finally {
      observer.disconnect()
      context.drawImage = draw
    }
  }
  if (!gpu) {
    // CPU のマウスアップは GPU の予約だけを整理し、CPU の描画時間を取り消してはいけない。
    const scale = doc.getElementById('canvas-scale')
    scale.value = '25'
    change(scale)
    const maxIter = doc.getElementById('max-iterations')
    maxIter.value = '48'
    change(maxIter)
    await waitFor(rendered, 'CPU small canvas rendering did not finish')
    const oldTime = '9999ms'
    const progress = doc.getElementById('render-progress')
    renderTime.textContent = oldTime
    const bounds = canvas.getBoundingClientRect()
    const x = bounds.left + bounds.width / 2, y = bounds.top + bounds.height / 2
    const requested = win.performance.now()
    for (const [type, dx, buttons] of [['mousedown', 0, 1], ['mousemove', 12, 1], ['mouseup', 12, 0]]) {
      canvas.dispatchEvent(new win.MouseEvent(type, {
        bubbles: true, button: 0, buttons, clientX: x + dx, clientY: y,
      }))
    }
    if (!rendered() || renderTime.textContent !== oldTime || progress.textContent)
      throw new Error('CPU drag flashed its status')
    await waitFor(() => rendered() && renderTime.textContent !== oldTime, 'Mouseup canceled the CPU drag status')
    if (win.performance.now() - requested < 175) throw new Error('CPU drag was unexpectedly immediate')
    passed.push('PASS: CPU drag publishes its latest time after mouseup')
  }
  // 旧0.1倍の境界を越えた連続ズームと、その逆方向で同じ倍率に戻ることを確認する。
  const zoomInput = doc.getElementById('coordZoom')
  doc.getElementById('resetPosition').click()
  await waitFor(() => rendered() && Number(zoomInput.value) === 1, 'Reset did not restore the starting zoom')
  const scale = doc.getElementById('canvas-scale')
  const backingWidth = canvas.width
  const scaleOption = scale.value
  const wheelBounds = canvas.getBoundingClientRect()
  const turnWheel = (deltaY) => {
    for (let i = 0; i < 6; i++) canvas.dispatchEvent(new win.WheelEvent('wheel', {
      bubbles: true, cancelable: true, deltaY,
      clientX: wheelBounds.left + wheelBounds.width * 0.63,
      clientY: wheelBounds.top + wheelBounds.height * 0.43,
    }))
  }
  renderTime.textContent = '9999ms'
  turnWheel(1600)
  await waitFor(() => Number(zoomInput.value) > 0 && Number(zoomInput.value) < 0.001 &&
    rendered() && renderTime.textContent !== '9999ms', 'Wheel did not finish rendering below the former zoom-out limit')
  if (canvas.width !== backingWidth || scale.value !== scaleOption) throw new Error('Zoom out changed the canvas resolution')
  renderTime.textContent = '9999ms'
  turnWheel(-1600)
  await waitFor(() => Number(zoomInput.value) >= 0.99 && Number(zoomInput.value) <= 1.01 &&
    rendered() && renderTime.textContent !== '9999ms', 'Reverse wheel did not restore the starting zoom')
  passed.push(`PASS: Rapid wheel zoom passes the old 0.1 limit and reverses (${gpu ? 'WebGPU' : 'CPU'})`)
  if (gpu) {
    // 広すぎてGPU用座標に収まらない場合でも、倍率を変えずに標準式をCPUで描く。
    const fractalType = doc.getElementById('fractalType')
    fractalType.value = 'preset:0'
    change(fractalType)
    await waitFor(rendered, 'Switching to standard Mandelbrot did not finish')
    const backend = doc.getElementById('render-backend')
    doc.getElementById('coordX').value = '0'
    doc.getElementById('coordY').value = '0'
    zoomInput.value = '1e-64'
    renderTime.textContent = '9999ms'
    doc.getElementById('applyCoords').click()
    await waitFor(() => rendered() && renderTime.textContent !== '9999ms' &&
      Number(zoomInput.value) > 0 && Number(zoomInput.value) < 1e-63 && backend.textContent.trim() === 'CPU',
    'Wide view did not finish at the requested zoom on CPU')
    if (!gpuToggle.checked) throw new Error('Wide view changed the GPU preference')
    passed.push('PASS: Extremely wide view keeps its zoom and finishes on CPU without disabling WebGPU')
  }
  if (replacedEarly.length) throw new Error(`The previous canvas image was replaced before a render result: ${replacedEarly.join(', ')}`)
  result.textContent = passed.join('\n')
} catch (error) {
  result.textContent = `FAIL: ${error.stack || error}`
  throw error
}

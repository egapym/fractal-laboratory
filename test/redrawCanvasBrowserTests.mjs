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
    // カスタム式は操作中も最終品質。ホイール停止時の再描画と、配色前の計測終了を検出する。
    const bounds = canvas.getBoundingClientRect()
    const context = canvas.getContext('2d')
    const draw = context.drawImage
    const before = gpuSubmissions
    const start = win.performance.now()
    canvas.dispatchEvent(new win.WheelEvent('wheel', { bubbles: true, cancelable: true, deltaY: -80,
      clientX: bounds.left + bounds.width / 2, clientY: bounds.top + bounds.height / 2 }))
    let finishedEarly = false
    let drawnAt = 0
    context.drawImage = function (...args) {
      finishedEarly ||= rendered()
      draw.apply(this, args)
      drawnAt = win.performance.now()
    }
    try {
      await waitFor(() => drawnAt && rendered() && gpuSubmissions > before, 'Custom wheel zoom did not finish')
      const submissions = gpuSubmissions
      await new Promise(resolve => setTimeout(resolve, 250))
      if (submissions !== gpuSubmissions) throw new Error('Duplicate custom wheel render')
      if (finishedEarly || Math.abs(parseInt(renderTime.textContent, 10) - (drawnAt - start)) > 25) {
        throw new Error('Render time does not include the canvas update')
      }
      passed.push('PASS: Custom wheel zoom and Render time (WebGPU)')
    } finally {
      context.drawImage = draw
    }
  }
  if (replacedEarly.length) throw new Error(`The previous canvas image was replaced before a render result: ${replacedEarly.join(', ')}`)
  result.textContent = passed.join('\n')
} catch (error) {
  result.textContent = `FAIL: ${error.stack || error}`
  throw error
}

// 実際の操作部品、サイズ変更の監視、描画処理を通す統合回帰テスト。
const result = document.getElementById('result')
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
async function waitFor(check, message) {
  const deadline = performance.now() + 15000
  while (!check()) {
    if (performance.now() > deadline) throw new Error(message)
    await delay(25)
  }
}
function setToggle(doc, id, checked) {
  const toggle = doc.getElementById(id)
  toggle.checked = checked
  toggle.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }))
}
function hasRenderedPixels(doc, id) {
  const canvas = doc.getElementById(id)
  const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data
  let opaque = 0
  let colored = 0
  for (let i = 0; i < pixels.length; i += 4) {
    if (pixels[i + 3] === 255) opaque++
    if (pixels[i] !== pixels[i + 1] || pixels[i + 1] !== pixels[i + 2]) colored++
  }
  return opaque === canvas.width * canvas.height && colored > 0
}

// 描画結果を待たず、操作イベントの同期処理だけでJuliaの表示が追従することを確認する。
async function checkJuliaNavigationPreview(doc, gpu, passed) {
  const win = doc.defaultView
  const canvas = doc.getElementById('julia-canvas')
  const ctx = canvas.getContext('2d')
  for (const [id, value] of [['fractalType', 'preset:0'], ['canvas-scale', '50'], ['max-iterations', '96'], ['supersampling', '0']]) {
    const control = doc.getElementById(id)
    control.value = value
    control.dispatchEvent(new win.Event('change', { bubbles: true }))
  }
  doc.querySelector('[data-palette="mandelbrot"]').click()
  doc.getElementById('resetPosition').click()
  await waitFor(() => hasRenderedPixels(doc, 'julia-canvas'), 'Julia preview source missing')
  await delay(650)
  for (const mode of ['normal', 'TIA']) {
    if (mode === 'TIA') {
      const previous = canvas.toDataURL()
      const preset = doc.getElementById('trap-preset')
      preset.value = 'orbit_trap_tia'
      preset.dispatchEvent(new win.Event('change', { bubbles: true }))
      await waitFor(() => hasRenderedPixels(doc, 'julia-canvas') && canvas.toDataURL() !== previous, 'TIA source image missing')
      await delay(650)
    }
    const rect = canvas.getBoundingClientRect()
    const x = rect.left + rect.width * 0.47, y = rect.top + rect.height * 0.43
    const wheel = (deltaY, ctrlKey = false, clientX = x, clientY = y) => canvas.dispatchEvent(new win.WheelEvent('wheel', {
      bubbles: true, cancelable: true, clientX, clientY, deltaY, ctrlKey,
    }))
    const touch = (type, points) => canvas.dispatchEvent(new win.TouchEvent(type, {
      bubbles: true, cancelable: true,
      touches: points.map(([clientX, clientY], identifier) => new win.Touch({
        identifier, target: canvas, clientX, clientY, pageX: clientX, pageY: clientY,
      })),
    }))
    let dispatching = false, actualDraws = 0, lastDrawAt = 0, mapStarted = false, release, lastShift
    let lastTransform, shiftedFrame, shiftedTransform, inspectWheel = false
    const pixels = () => new Uint32Array(ctx.getImageData(0, 0, canvas.width, canvas.height).data.buffer)
    const originalDraw = ctx.drawImage, originalMap = win.GPUBuffer?.prototype.mapAsync
    const hold = new Promise(resolve => { release = resolve })
    ctx.drawImage = function (...args) {
      if (dispatching && args.length === 3) {
        const m = ctx.getTransform()
        if (m.a === 1 && m.d === 1 && (m.e || m.f)) lastShift = [m.e, m.f]
        lastTransform = [m.a, m.e, m.f]
        if (inspectWheel && args[0] === canvas) shiftedTransform = lastTransform
      }
      originalDraw.apply(this, args)
      if (dispatching && inspectWheel && args[0] === canvas) shiftedFrame = pixels()
      if (!dispatching) {
        actualDraws++
        lastDrawAt = performance.now()
      }
    }
    if (gpu && originalMap) {
      win.GPUBuffer.prototype.mapAsync = async function (...args) {
        mapStarted = true
        const value = await originalMap.apply(this, args)
        await hold
        return value
      }
    }
    const checkImmediate = (name, action) => {
      const before = canvas.toDataURL(), smoothing = ctx.imageSmoothingEnabled
      dispatching = true
      try { action() } finally { dispatching = false }
      if (canvas.toDataURL() === before || !hasRenderedPixels(doc, 'julia-canvas'))
        throw new Error(mode + ': ' + name + ' did not update the existing image immediately')
      if (ctx.imageSmoothingEnabled !== smoothing)
        throw new Error(mode + ': preview changed final drawing interpolation')
    }
    try {
      // 未計算帯はGPUなら基準フレームの端色を延伸し、CPUなら直前表示を保持。
      // 同じフレーム内の連続・逆方向ドラッグで、単に初期画像を塗り戻していないことを調べる。
      const base = pixels()
      const mouse = (type, clientX, clientY, buttons) => canvas.dispatchEvent(new win.MouseEvent(type, {
        bubbles: true, cancelable: true, button: 0, buttons, clientX, clientY,
      }))
      let cx = x, cy = y
      mouse('mousedown', cx, cy, 1)
      for (const [dx, dy] of [[16, 0], [8, 0], [-5, 12], [-23, -18]]) {
        const before = pixels()
        cx += dx * rect.width / canvas.width
        cy += dy * rect.height / canvas.height
        lastShift = null
        checkImmediate('drag', () => mouse('mousemove', cx, cy, 1))
        if (!lastShift) throw new Error(mode + ': drag transform missing')
        const [tx, ty] = lastShift, after = pixels()
        let checked = 0
        for (let yy = 0; yy < canvas.height; yy++) for (let xx = 0; xx < canvas.width; xx++) {
          // 小数座標の補間境界1画素は除外し、完全に露出した領域を全件照合する。
          const sx = xx - tx, sy = yy - ty
          if (sx >= -1 && sx < canvas.width && sy >= -1 && sy < canvas.height) continue
          if (Math.abs(sx - Math.floor(sx) - 0.5) < 0.01 || Math.abs(sy - Math.floor(sy) - 0.5) < 0.01) continue
          const i = yy * canvas.width + xx
          const edge = Math.max(0, Math.min(canvas.height - 1, Math.round(sy))) * canvas.width +
            Math.max(0, Math.min(canvas.width - 1, Math.round(sx)))
          if (after[i] !== (gpu ? base[edge] : before[i]))
            throw new Error(mode + ': drag exposed area did not retain edge/previous pixels')
          checked++
        }
        if (!checked) throw new Error(mode + ': drag exposed area missing')
      }
      mouse('mouseup', cx, cy, 0)
      checkImmediate('first trackpad wheel', () => wheel(-0.4))
      // 縮小→拡大→別の中心で縮小しても、操作開始時の画像に巻き戻さない。
      // メインCanvasの深いズーム同様、未計算帯は直前表示の変形を引き継ぐ。
      let movedUnknown = 0, retainedOuter = 0
      const outside = (xx, yy, [scale, tx, ty]) =>
        xx + 1 < tx || xx > tx + scale * canvas.width + 1 ||
        yy + 1 < ty || yy > ty + scale * canvas.height + 1
      for (const [delta, ctrl, px, py] of [
        [160, false, 0.47, 0.43], [160, false, 0.47, 0.43], [-100, false, 0.47, 0.43],
        [80, false, 0.39, 0.57], [1.5, true, 0.55, 0.35], [-240, false, 0.55, 0.35],
        [400, false, 0.5, 0.5], [-120, false, 0.5, 0.5],
      ]) {
        const before = pixels(), previous = lastTransform
        shiftedFrame = shiftedTransform = null
        inspectWheel = true
        try {
          checkImmediate('wheel exposed area', () => wheel(delta, ctrl,
            rect.left + rect.width * px, rect.top + rect.height * py))
        } finally { inspectWheel = false }
        if (!shiftedFrame || !shiftedTransform) throw new Error(mode + ': previous wheel frame was not transformed')
        const [factor, tx, ty] = shiftedTransform
        const composed = [factor * previous[0], factor * previous[1] + tx, factor * previous[2] + ty]
        if (composed.some((v, i) => Math.abs(v - lastTransform[i]) > 0.001))
          throw new Error(mode + ': wheel frame and cumulative transform disagree')
        const after = pixels()
        for (let yy = 0; yy < canvas.height; yy++) for (let xx = 0; xx < canvas.width; xx++) {
          if (!outside(xx, yy, lastTransform)) continue
          const i = yy * canvas.width + xx
          if (after[i] !== shiftedFrame[i]) throw new Error(mode + ': wheel exposed area was overwritten')
          if (outside(xx, yy, shiftedTransform)) {
            if (after[i] !== before[i]) throw new Error(mode + ': wheel outer area did not retain previous pixels')
            retainedOuter++
          } else if (after[i] !== before[i]) movedUnknown++
        }
      }
      if (!movedUnknown || !retainedOuter) throw new Error(mode + ': wheel exposed area coverage missing')
      if (gpu && originalMap) await waitFor(() => mapStarted, 'Julia GPU did not begin readback')
      // 同期イベントの間にはGPU/Workerの新しい画像を描けないため、追従はプレビューだけで確認できる。
      for (let i = 0; i < 5; i++) checkImmediate('small wheel', () => wheel(-0.4))
      checkImmediate('reverse wheel', () => wheel(20))
      checkImmediate('ctrl wheel pinch', () => wheel(-1.5, true))
      touch('touchstart', [[x - 25, y], [x + 25, y]])
      checkImmediate('two-finger pinch and pan', () => touch('touchmove', [[x - 30, y + 4], [x + 38, y + 4]]))
      touch('touchend', [])
      if (gpu && originalMap && actualDraws)
        throw new Error(mode + ': superseded GPU output was presented while readback was held')
      release()
      if (originalMap) win.GPUBuffer.prototype.mapAsync = originalMap
      await waitFor(() => actualDraws > 0 && hasRenderedPixels(doc, 'julia-canvas') &&
        performance.now() - lastDrawAt > 250 && doc.getElementById('julia-render-indicator').hidden,
      mode + ': final Julia rendering did not settle')
      const final = canvas.toDataURL()
      await delay(250)
      if (canvas.toDataURL() !== final) throw new Error(mode + ': old rendering overwrote the final Julia image')
      passed.push('PASS: Julia ' + mode + ' ' + (gpu ? 'WebGPU' : 'CPU') +
        ' drag/wheel exposed pixels, immediate wheel, reverse, pinch, held readback and final image')
    } finally {
      release()
      if (originalMap) win.GPUBuffer.prototype.mapAsync = originalMap
      ctx.drawImage = originalDraw
    }
  }
}

try {
  const passed = []
  const params = new URLSearchParams(location.search)
  const gpuModes = params.has('gpu') ? [params.get('gpu') === 'true'] : [false, true]
  const widths = params.has('width') ? [Number(params.get('width'))] : [1500, 500]
  for (const gpu of gpuModes) {
    for (const width of widths) {
      const frame = document.createElement('iframe')
      frame.style.cssText = `width:${width}px;height:900px;border:0;display:block`
      frame.src = '../index.html'
      const loaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }))
      document.body.append(frame)
      try {
        await loaded
        const doc = frame.contentDocument
        await waitFor(() => doc.getElementById('mandelbrot-canvas').width > 1, 'App did not initialize')
        setToggle(doc, 'gpu', gpu)
        setToggle(doc, 'buddha-gpu', gpu)
        setToggle(doc, 'julia-toggle', true)
        await waitFor(() => hasRenderedPixels(doc, 'mandelbrot-canvas') && hasRenderedPixels(doc, 'julia-canvas'), 'Initial Julia render missing')
        await delay(750)
        if (params.get('case') === 'preview') {
          await checkJuliaNavigationPreview(doc, gpu, passed)
          continue
        }
        const components = doc.getElementById('julia-components')
        const juliaImage = () => doc.getElementById('julia-canvas').toDataURL()
        if (components.value !== 'both' || !components.offsetWidth) throw new Error('Missing Julia component selector')
        const original = juliaImage()
        for (const value of ['real', 'imag', 'both']) {
          const previous = juliaImage()
          components.value = value
          components.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }))
          await waitFor(() => doc.getElementById('julia-render-indicator').hidden &&
            hasRenderedPixels(doc, 'julia-canvas') && juliaImage() !== previous &&
            (value !== 'both' || juliaImage() === original), 'Julia component change failed: ' + value)
        }
        passed.push(`PASS: ${width}px, Julia component selection and restoration`)
        if (params.has('fullscreenOnly')) {
          // 自動テスト用 iframe 内でユーザー操作を必要とせず、共通の全画面レイアウト処理を検証する。
          const main = doc.getElementById('main')
          main.requestFullscreen = undefined
          for (const buddhabrot of [false, true]) {
            if (buddhabrot) {
              doc.getElementById('buddha-iterations').value = '512'
              doc.getElementById('buddha-render').click()
              await waitFor(() => doc.getElementById('buddha-toggle').checked &&
                !doc.getElementById('buddha-toggle').disabled, 'Julia Buddhabrot did not complete')
            }
            doc.getElementById('fullscreen').click()
            await waitFor(() => main.classList.contains('fullscreen-fallback') &&
              hasRenderedPixels(doc, 'mandelbrot-canvas'), 'Fullscreen source render missing')
            await delay(250)
            doc.getElementById('fullscreen').click()
            await delay(250)
            await waitFor(() => !main.classList.contains('fullscreen-fallback') &&
              hasRenderedPixels(doc, 'mandelbrot-canvas'),
            `Blank source canvas after leaving Julia fullscreen (Buddhabrot=${buddhabrot})`)
            await waitFor(() => hasRenderedPixels(doc, 'julia-canvas'),
              `Blank Julia canvas after leaving fullscreen (Buddhabrot=${buddhabrot})`)
            if (buddhabrot && !doc.getElementById('buddha-toggle').checked) {
              throw new Error('Fullscreen exit cleared Julia Buddhabrot')
            }
            passed.push(`PASS: ${width}px, GPU ${gpu ? 'ON (fallback allowed)' : 'OFF'}, fullscreen exit, ${buddhabrot ? 'Buddhabrot' : 'ordinary Julia'}`)
          }
          continue
        }
        if (!gpu) {
          const postedTasks = []
          const workerPrototype = doc.defaultView.Worker.prototype
          const postMessage = workerPrototype.postMessage
          workerPrototype.postMessage = function (message, ...args) {
            if (message.type === 'batch') postedTasks.push(...message.tasks.map((task) => ({ ...message.shared, ...task })))
            return postMessage.call(this, message, ...args)
          }
          try {
            const supersampling = doc.getElementById('supersampling')
            supersampling.value = '2'
            supersampling.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }))
            await waitFor(() => postedTasks.some(task => task.fractalType.startsWith('julia') && task.supersampling === 2), 'Julia did not use selected supersampling')
            if (postedTasks.some(task => !task.fractalType.startsWith('julia') && task.supersampling > 0)) {
              throw new Error('Julia ON: main canvas used supersampling')
            }
            postedTasks.length = 0
            setToggle(doc, 'julia-toggle', false)
            // キャンバスの寸法が同じ場合や、以前は元の未サンプリング画像を復元していた経路でも、品質を明示的に再設定することを確認する。
            await waitFor(
              () => postedTasks.some(task => !task.fractalType.startsWith('julia') && task.resetCaches) &&
                postedTasks.some(task => !task.fractalType.startsWith('julia') && task.supersampling === 2),
              'Julia OFF did not recompute main canvas with selected supersampling',
            )
            if (supersampling.value !== '2') throw new Error('Julia toggle changed selected quality')
            supersampling.value = '0'
            supersampling.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }))
            setToggle(doc, 'julia-toggle', true)
            await waitFor(() => hasRenderedPixels(doc, 'mandelbrot-canvas') && hasRenderedPixels(doc, 'julia-canvas'), 'Julia render missing after quality test')
            passed.push(`PASS: ${width}px, Julia-only supersampling and explicit main quality refresh after OFF`)
          } finally {
            workerPrototype.postMessage = postMessage
          }
        }
        if (params.has('qualityOnly')) continue
        // 別々のフレームで以前の500msの抑止不具合を検証し、同じフレームでの変更では最新レイアウトに作用する切り替えコールバックを検証する。
        for (const interval of [75, 0]) {
          // 進捗アイコンは直前の描画から500ms以内は出ないため、描画ボタンの切り替えで開始を検出する。
          const renderButton = doc.getElementById('buddha-render')
          const isStop = () => renderButton.textContent === 'Stop'
          if (isStop()) throw new Error('Previous Buddhabrot render still active')
          const started = new Promise((resolve, reject) => {
            const observer = new MutationObserver(() => {
              if (!isStop()) return
              clearTimeout(timeout)
              observer.disconnect()
              resolve()
            })
            const timeout = setTimeout(() => {
              observer.disconnect()
              reject(new Error('Buddhabrot did not start'))
            }, 15000)
            observer.observe(renderButton, { childList: true })
          })
          renderButton.click()
          await started
          setToggle(doc, 'julia-toggle', false)
          if (interval) await delay(interval)
          setToggle(doc, 'julia-toggle', true)
          await delay(750)
          await waitFor(() => hasRenderedPixels(doc, 'mandelbrot-canvas') && hasRenderedPixels(doc, 'julia-canvas'), 'Blank view after rapid OFF → ON')
          const viewToggle = doc.getElementById('buddha-toggle')
          if (viewToggle.checked || !viewToggle.disabled) throw new Error('Buddhabrot view was not cleared')
        }
        // メイン表示を移動すると Buddhabrot を表示したまま Julia の c が更新される。
        doc.getElementById('buddha-iterations').value = '512'
        const canvas = doc.getElementById('mandelbrot-canvas')
        const win = doc.defaultView
        const mouse = (type, x, y, buttons = 0) => canvas.dispatchEvent(new win.MouseEvent(type, {
          bubbles: true, clientX: x, clientY: y, buttons,
        }))
        const touch = (type, points) => canvas.dispatchEvent(new win.TouchEvent(type, {
          bubbles: true, cancelable: true,
          touches: points.map(([clientX, clientY], identifier) => new win.Touch({
            identifier, target: canvas, clientX, clientY, pageX: clientX, pageY: clientY,
          })),
        }))
        for (const gesture of ['wheel', 'drag', 'touch pan', 'pinch']) {
          doc.getElementById('buddha-render').click()
          const viewToggle = doc.getElementById('buddha-toggle')
          await waitFor(() => viewToggle.checked && !viewToggle.disabled, 'Julia Buddhabrot did not complete')
          const rect = canvas.getBoundingClientRect()
          const x = rect.x + rect.width * 0.6
          const y = rect.y + rect.height / 2
          const juliaCanvas = doc.getElementById('julia-canvas')
          const previousImage = juliaCanvas.toDataURL()
          mouse('mousemove', x, y)
          if (!viewToggle.checked || viewToggle.disabled) throw new Error('Hover cleared Buddhabrot')
          if (gesture === 'wheel') {
            canvas.dispatchEvent(new win.WheelEvent('wheel', { bubbles: true, cancelable: true, clientX: x, clientY: y, deltaY: -100 }))
          } else if (gesture === 'drag') {
            mouse('mousedown', x, y, 1)
            mouse('mousemove', x + 20, y + 10, 1)
            mouse('mouseup', x + 20, y + 10)
          } else if (gesture === 'touch pan') {
            touch('touchstart', [[x, y]])
            touch('touchmove', [[x + 20, y + 10]])
            touch('touchend', [])
          } else {
            touch('touchstart', [[x - 20, y], [x + 20, y]])
            touch('touchmove', [[x - 30, y], [x + 30, y]])
            touch('touchend', [])
          }
          if (!viewToggle.checked) throw new Error(`${gesture}: Buddhabrot View was turned OFF`)
          await delay(750)
          await waitFor(() => viewToggle.checked && !viewToggle.disabled && juliaCanvas.toDataURL() !== previousImage, `${gesture}: Julia Buddhabrot was not updated`)
          await waitFor(() => hasRenderedPixels(doc, 'mandelbrot-canvas'), `${gesture}: source fractal render missing`)
          if (!viewToggle.checked) throw new Error(`${gesture}: Buddhabrot View was not preserved`)
        }
        // 従来の150msのデバウンスより短い間隔で移動を続ける。メイン描画を再開し続けても、マウスを離す前に Julia が繰り返し更新されること。
        {
          // 全サンプル数を指定しても、ドラッグ中は途中の密度が表示されること。
          doc.getElementById('buddha-iterations').value = '3000000'
          const rect = canvas.getBoundingClientRect()
          const x = rect.x + rect.width / 2
          const y = rect.y + rect.height / 2
          const juliaCanvas = doc.getElementById('julia-canvas')
          let previousImage = juliaCanvas.toDataURL()
          let updatesDuringDrag = 0
          mouse('mousedown', x, y, 1)
          try {
            for (let step = 1; step <= 20; step++) {
              mouse('mousemove', x + step * 2, y + step, 1)
              await delay(60)
              const image = juliaCanvas.toDataURL()
              if (image !== previousImage) updatesDuringDrag++
              previousImage = image
            }
          } finally {
            mouse('mouseup', x + 40, y + 20)
          }
          if (updatesDuringDrag < 2) throw new Error(`Continuous drag: only ${updatesDuringDrag} Julia updates before mouseup`)
          passed.push(`PASS: ${width}px, GPU ${gpu ? 'ON' : 'OFF'}, ${updatesDuringDrag} updates during sustained drag`)
        }
        setToggle(doc, 'julia-toggle', false)
        await delay(750)
        await waitFor(() => hasRenderedPixels(doc, 'mandelbrot-canvas'), 'Main view missing after Julia OFF')
        passed.push(`PASS: ${width}px, GPU ${gpu ? 'ON (fallback allowed)' : 'OFF'}, rapid toggles, source gestures, and final OFF`)
        result.textContent = passed.join('\n') + '\nRunning…'
      } finally {
        frame.remove()
      }
    }
  }
  result.textContent = passed.join('\n')
} catch (error) {
  result.textContent = `FAIL: ${error.stack || error}`
  throw error
}

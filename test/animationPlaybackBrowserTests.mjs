// 再生操作と動画の保存を、実際の画面で確かめる。
import { decodeSettings, readLinkParams } from '../settingsState.mjs'

const result = document.getElementById('result')
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
const assert = (condition, message) => { if (!condition) throw new Error(message) }
async function waitFor(check, message) {
  const deadline = performance.now() + 30000
  while (!check()) {
    if (performance.now() > deadline) throw new Error(typeof message === 'function' ? message() : message)
    await delay(10)
  }
}

// H.264 は色の解像度が半分になり、画素ごとに色が変わる模様は一致しない。8×8 画素の平均で、位置と色のずれを調べる。
function psnr(a, b, width, height) {
  let sum = 0, count = 0
  for (let top = 0; top + 8 <= height; top += 8) {
    for (let left = 0; left + 8 <= width; left += 8) {
      for (let channel = 0; channel < 3; channel++) {
        let difference = 0
        for (let y = top; y < top + 8; y++) {
          for (let x = left; x < left + 8; x++) difference += a[(y * width + x) * 4 + channel] - b[(y * width + x) * 4 + channel]
        }
        sum += (difference / 64) ** 2
        count++
      }
    }
  }
  return 10 * Math.log10(255 ** 2 / (sum / count))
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
  const fire = (id, ...types) => { for (const type of types) get(id).dispatchEvent(new win.Event(type, { bubbles: true })) }
  const change = (id, value) => {
    get(id).value = value
    fire(id, 'input', 'change')
  }
  const canvas = get('mandelbrot-canvas')
  const pixels = () => canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data
  const rendered = () => get('renderTimeValue').style.visibility === 'visible' && get('renderTimeValue').textContent.endsWith('ms')
  const label = () => get('anim-play').textContent
  const position = () => Number(get('anim-seek').value)
  const paused = () => label() === 'Play' && !get('anim-play').disabled && !get('anim-duration').disabled
  const drag = (value) => {
    get('anim-seek').value = value
    fire('anim-seek', 'input')
  }

  await waitFor(rendered, 'Initial render missing')
  assert(get('anim-duration').value === '15' && get('anim-duration-value').value === '0:15 (auto)', `Duration reads ${get('anim-duration-value').value}`)
  // 深い終点では再生時間が自動で延び、倍率が number の範囲を超えても速さの目安を表示できる。
  get('coordX').value = '-2'
  get('coordY').value = '0'
  get('coordZoom').value = '1e10000'
  get('applyCoords').click()
  await waitFor(() => /^9,001 frames\. The zoom changes by up to ×\d\.\de7\d per second\.$/.test(get('anim-estimate').textContent),
    () => `Unexpected estimate at 1e10000: ${get('anim-estimate').textContent}`)
  assert(get('anim-duration').value === '300' && get('anim-duration-value').value === '5:00 (auto)', `Deep duration reads ${get('anim-duration-value').value}`)
  const linked = () => decodeSettings(readLinkParams(new URL(win.location.href))).controls
  await waitFor(() => win.location.href.includes('params='), 'Permalink missing')
  assert(linked()['anim-duration'] === '15' && !linked()['anim-duration-fixed'], 'An automatic duration was saved in the link')
  // 手動で決めた値は深さを変えても保ち、既定値と同じ 15 秒でもリンクに残す。リセットで自動に戻る。
  change('anim-duration', '15')
  assert(get('anim-duration-value').value === '0:15', 'A chosen duration is still marked as automatic')
  await waitFor(() => linked()['anim-duration-fixed'] === true, 'A chosen 15 s duration was not saved in the link')
  get('anim-reset').click()
  assert(get('anim-duration-value').value === '5:00 (auto)', 'Reset did not return to the automatic duration')
  change('anim-duration', '10')
  change('anim-fps', '15')
  change('max-iterations', '64')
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
  assert(/^151 frames\. The zoom changes by up to ×[\d.]+ per second\.$/.test(get('anim-estimate').textContent),
    `Unexpected estimate: ${get('anim-estimate').textContent}`)
  assert(!get('anim-player').getClientRects().length && !get('anim-save').getClientRects().length, 'Player was shown before preparation')
  get('anim-prepare').click()
  await waitFor(() => paused(), () => `Prepare failed: ${get('anim-status').textContent}`)
  const last = Number(get('anim-seek').max)
  assert(last === 150 && position() === 0 && get('anim-player').getClientRects().length > 0, 'Player is missing after preparation')

  // 一時停止した位置から再開する。
  get('anim-play').click()
  assert(label() === 'Pause', 'Play did not change to Pause')
  await waitFor(() => position() > 10, 'Playback did not advance')
  get('anim-play').click()
  await waitFor(paused, 'Pause failed')
  const held = position()
  assert(held > 10 && held < last, `Paused at ${held}`)
  assert(/^Paused/.test(get('anim-status').textContent), 'Paused state was not explained')
  await delay(150)
  assert(position() === held, 'Position moved while paused')
  const seen = []
  const observer = setInterval(() => seen.push(position()), 2)
  get('anim-play').click()
  await waitFor(() => position() > held + 2, 'Playback did not resume')
  clearInterval(observer)
  assert(Math.min(...seen) >= held, `Resumed from ${Math.min(...seen)} instead of ${held}`)

  // 再生中に位置を動かすと、離すまで止まり、その位置から続く。
  drag(5)
  await delay(200)
  assert(position() === 5 && label() === 'Pause', 'Dragging during playback did not hold the position')
  fire('anim-seek', 'change')
  await waitFor(() => position() > 8, 'Playback did not continue after dragging')
  assert(position() < last, 'Dragging skipped to the end')
  get('anim-play').click()
  await waitFor(paused, 'Second pause failed')

  // 止めたまま動かすと、その位置の画像と座標になる。同じ位置へ戻れば同じ画像になる。
  const seek = async (index) => {
    const zoom = get('coordZoom').value
    drag(index)
    await waitFor(() => get('coordZoom').value !== zoom, `Seeking to ${index} did not update the view`)
    assert(label() === 'Play', 'Seeking while paused started playback')
    // Buddhabrot は離した後に密度を描き直すため、離す前のフレームを読む。
    const image = pixels()
    fire('anim-seek', 'change')
    await waitFor(paused, 'Seeking did not finish')
    assert(position() === index, `Seek ended at ${position()} instead of ${index}`)
    return image
  }
  const points = [last - 2, Math.floor(last * 0.7), last - 12]
  const images = []
  for (const index of points) images.push(await seek(index))
  const again = await seek(points[0])
  assert(again.every((v, i) => v === images[0][i]), 'Returning to a position showed a different image')
  assert(images[0].some((v, i) => v !== images[1][i]), 'Seeking did not change the image')

  // 保存の中止ではファイルを作らず、フレームを残す。
  const downloads = []
  win.HTMLAnchorElement.prototype.click = function () { downloads.push({ name: this.download, url: this.href }) }
  get('anim-save').click()
  assert(label() === 'Stop' && get('anim-seek').disabled, 'Saving did not lock the player')
  get('anim-play').click()
  await waitFor(paused, 'Saving did not stop')
  assert(!downloads.length && !get('anim-save').disabled, 'Stopped saving produced a file or lost the frames')
  get('anim-save').click()
  await waitFor(() => downloads.length || paused(), 'Saving did not finish')
  assert(downloads.length === 1 && /^fractal-animation-\d+\.mp4$/.test(downloads[0].name), `Saving failed: ${get('anim-status').textContent}`)

  // 保存した動画を読み直し、長さ・大きさ・各位置の画像を準備したフレームと比べる。
  const blob = await (await win.fetch(downloads[0].url)).blob()
  assert(blob.type === 'video/mp4', 'Saved file is not MP4')
  const video = document.createElement('video')
  video.muted = true
  video.src = URL.createObjectURL(blob)
  await new Promise((resolve, reject) => {
    video.onloadeddata = resolve
    video.onerror = () => reject(new Error(`Saved video cannot be played: ${video.error.message}`))
  })
  const fps = Number(get('anim-fps').value)
  assert(Math.abs(video.duration - (last + 1) / fps) < 0.01, `Video lasts ${video.duration} s for ${last + 1} frames`)
  assert(video.videoWidth === canvas.width - canvas.width % 2 && video.videoHeight === canvas.height - canvas.height % 2,
    `Video is ${video.videoWidth}×${video.videoHeight}`)
  const screen = new OffscreenCanvas(canvas.width, canvas.height).getContext('2d', { willReadFrequently: true })
  const quality = []
  for (const [k, index] of points.entries()) {
    video.currentTime = (index + 0.5) / fps
    await new Promise((resolve) => { video.onseeked = resolve })
    screen.drawImage(video, 0, 0, canvas.width, canvas.height)
    const decoded = screen.getImageData(0, 0, canvas.width, canvas.height).data
    const scores = images.map((image) => psnr(image, decoded, canvas.width, canvas.height))
    assert(scores[k] === Math.max(...scores), `Video frame ${index} matches another position: ${scores}`)
    assert(scores[k] > 30, `Video frame ${index} differs from the prepared frame: ${scores[k].toFixed(1)} dB`)
    quality.push(scores[k].toFixed(1))
  }
  URL.revokeObjectURL(video.src)
  frame.remove()
  return `${buddhabrot ? 'Buddhabrot' : 'fractal'} ${video.videoWidth}×${video.videoHeight}, ${last + 1} frames, ${Math.round(blob.size / 1024)} KiB, ${quality.join('/')} dB`
}

try {
  const summaries = []
  for (const buddhabrot of [false, true]) {
    result.textContent = `Running… ${buddhabrot ? 'Buddhabrot' : 'fractal'}`
    summaries.push(await check(buddhabrot))
  }
  result.textContent = `PASS: pause, resume, seek and MP4 export (${summaries.join('; ')})`
  document.documentElement.dataset.result = 'passed'
} catch (error) {
  result.textContent = `FAIL: ${error.stack}`
  document.documentElement.dataset.result = 'failed'
}

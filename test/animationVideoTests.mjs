import assert from 'node:assert/strict'
import test from 'node:test'
import { mp4Header, videoBitrate, videoConfigs, videoSize } from '../animationVideo.mjs'

const CONTAINERS = new Set(['moov', 'trak', 'edts', 'mdia', 'minf', 'dinf', 'stbl'])

// 箱を {type, start, body} の一覧にする。入れ子も含める。
function boxes(bytes, start = 0, end = bytes.length) {
  const view = new DataView(bytes.buffer, bytes.byteOffset)
  const found = []
  for (let at = start; at < end;) {
    let size = view.getUint32(at), header = 8
    const type = String.fromCharCode(...bytes.subarray(at + 4, at + 8))
    if (size === 1) [size, header] = [Number(view.getBigUint64(at + 8)), 16]
    found.push({ type, at, size, body: at + header })
    if (CONTAINERS.has(type)) found.push(...boxes(bytes, at + header, at + size))
    at += size
  }
  return found
}

test('video sizes are even, keep the aspect ratio and stay within H.264 level 5.2', () => {
  assert.deepEqual(videoSize(1280, 720), { width: 1280, height: 720 })
  assert.deepEqual(videoSize(861, 703), { width: 860, height: 702 })
  for (const [width, height] of [[5120, 2880], [4097, 300], [300, 9000], [5700, 5700], [4096, 2304]]) {
    const size = videoSize(width, height)
    assert.ok(size.width % 2 === 0 && size.height % 2 === 0)
    assert.ok(Math.max(size.width, size.height) <= 4096)
    assert.ok(Math.ceil(size.width / 16) * Math.ceil(size.height / 16) <= 36864)
    assert.ok(Math.abs(size.width / size.height / (width / height) - 1) < 0.02, `${width}×${height}`)
  }
  assert.deepEqual(videoSize(4096, 2304), { width: 4096, height: 2304 })
})

test('codec levels cover the frame size and rate, from High to Baseline', () => {
  const codecs = (...args) => videoConfigs(...args).map(({ codec }) => codec)
  assert.deepEqual(codecs(1280, 720, 30), ['avc1.64001f', 'avc1.4d001f', 'avc1.42e01f'])
  assert.equal(codecs(1920, 1080, 30)[0], 'avc1.640028')
  assert.equal(codecs(1920, 1080, 60)[0], 'avc1.64002a')
  assert.equal(codecs(3840, 2160, 60)[0], 'avc1.640034')
  assert.ok(videoBitrate(1280, 720, 60) < 2 * videoBitrate(1280, 720, 30))
})

test('the MP4 header places the sample table before the data and points at the first sample', () => {
  const description = Uint8Array.of(1, 100, 0, 31, 255, 225, 0, 0, 1, 0, 0)
  const samples = Array.from({ length: 5 }, (_, index) => ({ size: 100 + index, key: index % 3 === 0, index }))
  const bytes = mp4Header({ width: 640, height: 360, fps: 30, description, samples })
  const found = boxes(bytes.subarray(0, bytes.length - 16))
  const get = (type) => found.find((box) => box.type === type)
  const view = new DataView(bytes.buffer)
  assert.deepEqual(found.filter(({ at }, i) => i === 0 || at === found[0].size).map(({ type }) => type), ['ftyp', 'moov'])
  // 映像データの大きさには、見出しの 16 バイトも含む。
  const data = bytes.length - 16
  assert.equal(String.fromCharCode(...bytes.subarray(data + 4, data + 8)), 'mdat')
  assert.equal(Number(view.getBigUint64(data + 8)), 16 + 510)
  assert.equal(Number(view.getBigUint64(get('co64').body + 8)), bytes.length)
  assert.equal(view.getUint32(get('mdhd').body + 12), 30000)
  assert.equal(view.getUint32(get('mdhd').body + 16), 5000)
  assert.deepEqual([0, 4, 8].map((k) => view.getUint32(get('stss').body + 4 + k)), [2, 1, 4])
  assert.deepEqual(samples.map((_, i) => view.getUint32(get('stsz').body + 12 + i * 4)), [100, 101, 102, 103, 104])
  assert.equal(get('ctts'), undefined)
})

test('reordered samples get composition offsets that keep the display order', () => {
  // 復号順 0, 2, 1, 4, 3 は、前後のフレームを参照する符号化で現れる。
  const samples = [0, 2, 1, 4, 3].map((index, i) => ({ size: 10, key: i === 0, index }))
  const bytes = mp4Header({ width: 64, height: 64, fps: 25, description: Uint8Array.of(1), samples })
  const found = boxes(bytes.subarray(0, bytes.length - 16))
  const view = new DataView(bytes.buffer)
  const at = found.find(({ type }) => type === 'ctts').body
  const offsets = samples.map((_, i) => view.getUint32(at + 12 + i * 8))
  assert.deepEqual(offsets.map((offset, i) => offset / 1000 + i), samples.map(({ index }) => index + 1))
  // ずらした分は編集リストで戻す。
  assert.equal(view.getUint32(found.find(({ type }) => type === 'elst').body + 12), 1000)
})

test('long videos do not overflow the argument limit', () => {
  const samples = Array.from({ length: 100000 }, (_, index) => ({ size: 1, key: true, index: index ^ 1 }))
  assert.ok(mp4Header({ width: 64, height: 64, fps: 60, description: Uint8Array.of(1), samples }).length > 1e6)
})

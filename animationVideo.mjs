// 準備済みのフレームを H.264 の MP4 にする。WebCodecs で符号化し、MP4 の箱だけをここで組み立てる。
import { checkSignal } from './animation.mjs'

// H.264 のレベルごとの上限 [レベル番号, 1 フレームのマクロブロック数, 1 秒のマクロブロック数]。
// 5.2 までに収めると、スマートフォンやテレビのハードウェアでも再生しやすい。
const LEVELS = [
  [30, 1620, 40500], [31, 3600, 108000], [32, 5120, 216000], [40, 8192, 245760],
  [42, 8704, 522240], [50, 22080, 589824], [51, 36864, 983040], [52, 36864, 2073600],
]
const MAX_SIDE = 4096
// High、Main、Constrained Baseline の順に圧縮率が高い。
const PROFILES = ['6400', '4d00', '42e0']
const KEY_FRAME_SECONDS = 2
// 一度に符号化へ渡しておく枚数。復号した画像を持ちすぎないようにする。
const QUEUE_LIMIT = 4
const BLOB_CHUNKS = 256

const macroblocks = (width, height) => Math.ceil(width / 16) * Math.ceil(height / 16)
const even = (value) => Math.max(2, Math.floor(value / 2) * 2)

/** 動画の大きさ。H.264 で扱える偶数にそろえ、多くの機器で再生できる大きさまで縮める。 */
export function videoSize(width, height) {
  const largest = LEVELS.at(-1)[1]
  let scale = Math.min(1, MAX_SIDE / Math.max(width, height), Math.sqrt((largest * 256) / (width * height)))
  for (;;) {
    const size = { width: even(width * scale), height: even(height * scale) }
    if (macroblocks(size.width, size.height) <= largest) return size
    scale *= 0.995
  }
}

// 30 fps で 1 画素に使う 1 秒あたりのビット数。3 では細かい模様の周りがブロック状に崩れ、16 では容量が倍になっても見た目がほとんど変わらない。
const BITS_PER_PIXEL_SECOND = 8
/** 目標のビットレート。フレーム間の変化は fps が高いほど小さいので、fps に比例させず平方根で増やす。 */
export function videoBitrate(width, height, fps) {
  return Math.round(width * height * BITS_PER_PIXEL_SECOND * Math.sqrt(fps / 30))
}

/** 圧縮率の高い順に並べた、符号化の設定の候補。 */
export function videoConfigs(width, height, fps) {
  const blocks = macroblocks(width, height)
  const [level] = LEVELS.find(([, size, rate]) => blocks <= size && blocks * fps <= rate) ?? LEVELS.at(-1)
  return PROFILES.map((profile) => ({
    codec: `avc1.${profile}${level.toString(16).padStart(2, '0')}`,
    width, height, framerate: fps,
    bitrate: videoBitrate(width, height, fps), bitrateMode: 'variable',
    latencyMode: 'quality', avc: { format: 'avc' },
  }))
}

const text = (value) => Uint8Array.from(value, (char) => char.charCodeAt(0))
const u8 = (...values) => Uint8Array.from(values)
const u16 = (...values) => Uint8Array.from(values.flatMap((v) => [(v >> 8) & 255, v & 255]))
const u32List = (values) => {
  const view = new DataView(new ArrayBuffer(values.length * 4))
  values.forEach((v, i) => { view.setUint32(i * 4, v) })
  return new Uint8Array(view.buffer)
}
const u32 = (...values) => u32List(values)
const u64 = (value) => u32(Math.floor(value / 2 ** 32), value % 2 ** 32)

function join(parts) {
  const bytes = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0))
  let at = 0
  for (const part of parts) {
    bytes.set(part, at)
    at += part.length
  }
  return bytes
}

const box = (type, ...parts) => {
  const body = join(parts)
  return join([u32(body.length + 8), text(type), body])
}
const fullBox = (type, version, flags, ...parts) => box(type, u32(version * 2 ** 24 + flags), ...parts)
const MATRIX = u32(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)

// 色の番号は ISO/IEC 23091-2 による。
const PRIMARIES = { bt709: 1, bt470bg: 5, smpte170m: 6, bt2020: 9, smpte432: 12 }
const TRANSFERS = { bt709: 1, smpte170m: 6, linear: 8, 'iec61966-2-1': 13, pq: 16, hlg: 18 }
const MATRICES = { rgb: 0, bt709: 1, bt470bg: 5, smpte170m: 6, 'bt2020-ncl': 9 }

function colorBox(space) {
  const primaries = PRIMARIES[space?.primaries], transfer = TRANSFERS[space?.transfer], matrix = MATRICES[space?.matrix]
  if ([primaries, transfer, matrix].includes(undefined)) return new Uint8Array()
  return box('colr', text('nclx'), u16(primaries, transfer, matrix), u8(space.fullRange ? 128 : 0))
}

/**
 * 映像だけの MP4 の、映像データより前に置く部分を作る。再生に必要な情報が先頭にあるので、読み込みの途中から再生できる。
 * @param {{width: number, height: number, fps: number, description: Uint8Array, colorSpace?: object,
 *   samples: {size: number, key: boolean, index: number}[]}} video samples は復号する順。index は表示の順番。
 */
export function mp4Header({ width, height, fps, description, colorSpace, samples }) {
  // 1 フレームを 1000 とし、整数の fps の時刻を正確に表す。
  const TICKS = 1000, timescale = fps * TICKS, duration = samples.length * TICKS
  const movieDuration = Math.round((samples.length * 1000) / fps)
  // 前後のフレームを参照する符号化では、復号の順と表示の順が異なる。表示の時刻が復号より前にならないよう全体をずらす。
  const shift = samples.reduce((max, { index }, i) => Math.max(max, i - index), 0)
  const reordered = samples.some(({ index }, i) => index !== i)
  const keys = samples.flatMap(({ key }, i) => (key ? [i + 1] : []))
  const entry = box('avc1',
    new Uint8Array(6), u16(1), new Uint8Array(16), u16(width, height), u32(0x480000, 0x480000, 0), u16(1),
    new Uint8Array(32), u16(24, 0xffff), box('avcC', description), colorBox(colorSpace))
  const movie = (offset) => box('moov',
    fullBox('mvhd', 0, 0, u32(0, 0, 1000, movieDuration, 0x10000), u16(0x100, 0), u32(0, 0), MATRIX, new Uint8Array(24), u32(2)),
    box('trak',
      fullBox('tkhd', 0, 3, u32(0, 0, 1, 0, movieDuration, 0, 0), u16(0, 0, 0, 0), MATRIX, u32(width * 65536, height * 65536)),
      box('edts', fullBox('elst', 0, 0, u32(1, movieDuration, shift * TICKS), u16(1, 0))),
      box('mdia',
        // 0x55c4 は言語なし（und）。
        fullBox('mdhd', 0, 0, u32(0, 0, timescale, duration), u16(0x55c4, 0)),
        fullBox('hdlr', 0, 0, u32(0), text('vide'), u32(0, 0, 0), text('Video\0')),
        box('minf',
          fullBox('vmhd', 0, 1, u16(0, 0, 0, 0)),
          box('dinf', fullBox('dref', 0, 0, u32(1), fullBox('url ', 0, 1))),
          box('stbl',
            fullBox('stsd', 0, 0, u32(1), entry),
            fullBox('stts', 0, 0, u32(1, samples.length, TICKS)),
            ...(reordered
              ? [fullBox('ctts', 0, 0, u32(samples.length), u32List(samples.flatMap(({ index }, i) => [1, (index - i + shift) * TICKS])))]
              : []),
            fullBox('stss', 0, 0, u32(keys.length), u32List(keys)),
            // 全フレームを一つの塊として続けて置く。
            fullBox('stsc', 0, 0, u32(1, 1, samples.length, 1)),
            fullBox('stsz', 0, 0, u32(0, samples.length), u32List(samples.map(({ size }) => size))),
            fullBox('co64', 0, 0, u32(1), u64(offset)))))))
  const type = box('ftyp', text('isom'), u32(0x200), text('isomiso2avc1mp41'))
  const dataSize = samples.reduce((sum, { size }) => sum + size, 0)
  // 4 GiB を超えても表せる 64 bit の大きさを使う。
  const data = join([u32(1), text('mdat'), u64(dataSize + 16)])
  // 位置の欄は固定長なので、仮の位置で作った長さがそのまま使える。
  const offset = type.length + movie(0).length + data.length
  return join([type, movie(offset), data])
}

async function selectConfig(width, height, fps) {
  if (typeof VideoEncoder === 'undefined') throw new Error('H.264 encoding is unavailable')
  for (const config of videoConfigs(width, height, fps)) {
    const { supported } = await VideoEncoder.isConfigSupported(config).catch(() => ({}))
    if (supported) return config
  }
  throw new Error('H.264 encoding is unavailable')
}

/**
 * 番号順の画像から MP4 を作る。画像は使い終わると閉じる。
 * @param {{count: number, fps: number, image: (index: number) => Promise<ImageBitmap>}} frames
 * @param {AbortSignal} signal
 * @param {(progress: number) => void} report 0 から 1 までの進捗
 * @returns {Promise<Blob>}
 */
export async function encodeAnimationVideo({ count, fps, image }, signal, report) {
  const samples = [], blobs = []
  let chunks = [], encoder, metadata, failure, canvas, context, size
  const pending = []
  const seal = () => {
    // 符号化済みのデータはブラウザーが管理する Blob に移し、長い動画でもページのメモリーを増やさない。
    blobs.push(new Blob(chunks))
    chunks = []
  }
  const check = () => {
    checkSignal(signal)
    if (failure) throw failure
  }
  const request = (index) => {
    const loading = image(index)
    // 失敗は、そのフレームを使う順番が来たときに扱う。
    loading.catch(() => {})
    pending.push(loading)
  }
  try {
    for (let index = 0; index < count; index++) {
      // 次の画像の復号を、今の画像の符号化と並行して進める。
      while (pending.length < 2 && index + pending.length < count) request(index + pending.length)
      const bitmap = await pending.shift()
      try {
        check()
        if (!encoder) {
          size = videoSize(bitmap.width, bitmap.height)
          const config = await selectConfig(size.width, size.height, fps)
          check()
          canvas = new OffscreenCanvas(size.width, size.height)
          context = canvas.getContext('2d', { alpha: false })
          context.imageSmoothingQuality = 'high'
          encoder = new VideoEncoder({
            output(chunk, meta) {
              if (meta?.decoderConfig?.description) metadata ??= meta.decoderConfig
              const data = new Uint8Array(chunk.byteLength)
              chunk.copyTo(data)
              chunks.push(data)
              samples.push({ size: data.length, key: chunk.type === 'key', index: Math.round((chunk.timestamp * fps) / 1e6) })
              if (chunks.length >= BLOB_CHUNKS) seal()
            },
            error(error) { failure = error },
          })
          encoder.configure(config)
        }
        context.drawImage(bitmap, 0, 0, size.width, size.height)
      } finally {
        bitmap.close()
      }
      const frame = new VideoFrame(canvas, {
        timestamp: Math.round((index * 1e6) / fps), duration: Math.round(1e6 / fps),
      })
      encoder.encode(frame, { keyFrame: index % Math.round(fps * KEY_FRAME_SECONDS) === 0 })
      frame.close()
      while (encoder.encodeQueueSize > QUEUE_LIMIT && !failure && !signal.aborted) {
        // 失敗すると dequeue が届かないことがあるため、時間でも確かめ直す。
        await new Promise((resolve) => {
          encoder.addEventListener('dequeue', resolve, { once: true })
          setTimeout(resolve, 100)
        })
      }
      check()
      report((index + 1) / count)
    }
    await encoder.flush()
    check()
    if (!metadata || samples.length !== count) throw new Error('H.264 encoding returned incomplete data')
    seal()
    const { description, colorSpace } = metadata
    const bytes = ArrayBuffer.isView(description)
      ? new Uint8Array(description.buffer, description.byteOffset, description.byteLength)
      : new Uint8Array(description)
    return new Blob([mp4Header({ ...size, fps, description: bytes, colorSpace, samples }), ...blobs], { type: 'video/mp4' })
  } catch (error) {
    throw failure ?? error
  } finally {
    if (encoder && encoder.state !== 'closed') encoder.close()
    for (const { value } of await Promise.allSettled(pending)) value?.close()
  }
}

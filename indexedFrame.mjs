// 一時保存専用の可逆形式。隣からの予測が効かなくても、同じ色が多ければ色番号を短く書ける。
// フレーム間の参照は持たず、シーク時にも一枚だけで復号できる。
const TYPE = 'application/x-fractal-rans'
const TOTAL = 65536, LOWER = 1 << 23, HEADER = 16
const MAX_COLORS = TOTAL / 2

// 色を数え、画素を色番号に置き換える。衝突したら次の空きへ進む。
export function indexedFrame(pixels, width, height, limit) {
  const count = width * height
  if (pixels.length !== count || !count || count > 2 ** 23 || limit <= HEADER) return null
  const slots = new Uint16Array(2 * TOTAL), colors = new Uint32Array(MAX_COLORS)
  const ids = new Uint16Array(count), counts = new Uint32Array(MAX_COLORS)
  const findSlot = (color) => {
    let slot = Math.imul(color, 0x9e3779b1) >>> 15
    while (slots[slot] && colors[slots[slot] - 1] !== color) slot = (slot + 1) & (slots.length - 1)
    return slot
  }
  let used = 0
  for (let i = 0; i < count; i++) {
    const color = pixels[i] >>> 0
    if (color >>> 24 !== 255) return null
    const slot = findSlot(color)
    if (!slots[slot]) {
      if (used === MAX_COLORS) return null
      colors[used] = color
      slots[slot] = ++used
    }
    const id = slots[slot] - 1
    ids[i] = id
    counts[id]++
  }

  // 各色に最低一つ割り当て、残った幅を残りの画素数に比例配分する。
  let bits = 0
  let left = count, sum = 0, pos = HEADER
  for (let id = 0; id < used; id++) {
    const n = counts[id]
    const freq = Math.max(1, Math.min(TOTAL - sum - (used - id - 1), Math.round(n * (TOTAL - sum) / left)))
    bits += n * (16 - Math.log2(freq))
    counts[id] = freq
    sum += freq
    left -= n
  }

  // 色番号だけで WebP を超えそうなら、並べ替えと符号化を省く。
  if (bits / 8 + HEADER + used >= limit) return null
  const starts = new Uint32Array(used), bytes = new Uint8Array(limit)
  // 色を昇順に並べ、隣との差と頻度を可変長整数で記録する。
  const write = (n) => {
    while (n >= 128) {
      bytes[pos++] = n | 128
      n >>>= 7
    }
    bytes[pos++] = n
  }
  let previous = -1
  sum = 0
  const sorted = colors.slice(0, used).sort()
  for (let i = 0; i < used; i++) {
    const color = sorted[i], id = slots[findSlot(color)] - 1
    starts[id] = sum
    sum += counts[id]
    const rgb = color & 0xffffff
    // 低頻度の色は差分の下位 3 ビットに頻度も収める。
    write((rgb - previous - 1) * 8 + Math.min(7, counts[id] - 1))
    if (counts[id] >= 8) write(counts[id] - 8)
    if (pos >= limit) return null
    previous = rgb
  }
  // rANS は末尾から符号化し、先頭から展開する。状態は常に 31 ビット以内。
  let state = LOWER, end = limit
  for (let i = count - 1; i >= 0; i--) {
    const id = ids[i], freq = counts[id]
    while (state >= freq * (LOWER / TOTAL * 256)) {
      if (--end <= pos) return null
      bytes[end] = state
      state >>>= 8
    }
    // 余りは state - quotient * freq なので、一度の除算で状態を更新できる。
    const quotient = (state / freq) | 0
    state = (state + Math.imul(quotient, TOTAL - freq) + starts[id]) | 0
  }
  new Uint32Array(bytes.buffer, 0, 4).set([width, height, used, state])
  return new Blob([bytes.subarray(0, pos), bytes.subarray(end)], { type: TYPE })
}

export function unpackFrame(buffer) {
  const [width, height, used, initial] = new Uint32Array(buffer, 0, 4)
  const count = width * height, bytes = new Uint8Array(buffer)
  const invalid = () => { throw new Error('Invalid indexed animation frame') }
  if (!count || count > 2 ** 23 || !used || used > MAX_COLORS || HEADER + used > bytes.length) invalid()
  const colors = new Uint32Array(TOTAL), frequencies = new Uint32Array(TOTAL), offsets = new Uint16Array(TOTAL)
  let pos = HEADER, sum = 0, rgb = -1
  const read = () => {
    let value = 0
    for (let shift = 0; shift <= 21 && pos < bytes.length; shift += 7) {
      const byte = bytes[pos++]
      value |= (byte & 127) << shift
      if (byte < 128) return value
    }
    invalid()
  }
  for (let id = 0; id < used; id++) {
    const entry = read()
    rgb += (entry >>> 3) + 1
    const freq = (entry & 7) === 7 ? 8 + read() : 1 + (entry & 7)
    if (rgb > 0xffffff || sum + freq > TOTAL) invalid()
    const color = rgb | 0xff000000
    for (let k = 0; k < freq; k++) {
      colors[sum] = color
      frequencies[sum] = freq
      offsets[sum++] = k
    }
  }
  if (sum !== TOTAL || initial < LOWER || initial >= 2 ** 31) invalid()
  const pixels = new Uint32Array(count)
  let state = initial
  for (let i = 0; i < count; i++) {
    const slot = state & (TOTAL - 1)
    pixels[i] = colors[slot]
    state = frequencies[slot] * (state >>> 16) + offsets[slot]
    while (state < LOWER) {
      if (pos === bytes.length) invalid()
      state = (state << 8) | bytes[pos++]
    }
  }
  if (state !== LOWER || pos !== bytes.length) invalid()
  return { width, height, pixels }
}

export async function decodeFrame(blob) {
  if (blob.type !== TYPE) return createImageBitmap(blob)
  const { width, height, pixels } = unpackFrame(await blob.arrayBuffer())
  return createImageBitmap(new ImageData(new Uint8ClampedArray(pixels.buffer), width, height))
}

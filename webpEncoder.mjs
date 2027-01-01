// 不透明な RGBA 画像を可逆 WebP（VP8L）にする。アニメーションの一時保存用に、縮め方の探索を省いて速さを優先する。
// 反復数から決まる色は滑らかに変わり、RGB の差も互いに比例する。左と上からの予測と、緑に比例する分の差し引きで、
// 残差はごく少ない種類の色になる。よく出る残差は色のキャッシュの番号だけで表せるので、1 画素を 1 記号で書ける。
// 出現回数は一部の行だけで見積もり、全画素は一度だけ通る。回数を全画素で数えると、書き出しより時間がかかる。
// 形式: https://developers.google.com/speed/webp/docs/webp_lossless_bitstream_specification

const MAX_WEBP_SIZE = 16384
// 予測方式と色の係数を決める区画の幅（2 の冪）と、方式と出現回数を調べる行の間隔。
const TILE_BITS = 5
const SAMPLE_ROWS = 8
const CACHE_BITS = 10, CACHE_SIZE = 1 << CACHE_BITS
export const HASH = 0x1e35a7bd
export const LITERALS = 256, FIRST_CACHED = LITERALS + 24
const MAX_RUN = 4096
const MAX_CODE_LENGTH = 15
const LENGTH_ORDER = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
// 左、上、左と上の平均。どれも 4 成分をまとめて計算できる。
const LEFT = 1, TOP = 2, AVERAGE = 7

class BitWriter {
  constructor(words) {
    this.words = words
    this.length = 0
    this.bits = 0
    this.count = 0
    // 書いた画素すべての論理積。上位 8 ビットから、透明な画素の有無が分かる。
    this.opaque = -1
  }

  // 一度に 16 ビットまで、下位のビットから書く。
  put(value, count) {
    this.bits |= value << this.count
    this.count += count
    if (this.count >= 16) {
      this.words[this.length++] = this.bits
      this.bits >>>= 16
      this.count -= 16
    }
  }

  finish() {
    if (this.count) this.words[this.length++] = this.bits
    this.bits = this.count = 0
    return new Uint8Array(this.words.buffer, 0, 2 * this.length)
  }
}

const reverse = (code, length) => {
  let result = 0
  for (let i = 0; i < length; i++) result |= ((code >> i) & 1) << (length - 1 - i)
  return result
}

/** 出現回数から、長さを limit までに抑えた接頭符号を作る。 */
function prefixCode(counts, limit) {
  const lengths = new Uint8Array(counts.length), codes = new Uint16Array(counts.length), used = []
  for (let i = 0; i < counts.length; i++) if (counts[i]) used.push(i)
  if (used.length < 2) return { lengths, codes, used }
  const size = used.length, weights = new Float64Array(2 * size), parents = new Uint16Array(2 * size)
  const keys = new Float64Array(size), depths = new Uint8Array(2 * size)
  // 深くなりすぎたら、少ない記号の回数を底上げして作り直す。
  for (let least = 1; ; least *= 2) {
    for (let i = 0; i < size; i++) keys[i] = Math.max(counts[used[i]], least) * 65536 + used[i]
    keys.sort()
    for (let i = 0; i < size; i++) weights[i] = Math.floor(keys[i] / 65536)
    let leaf = 0, node = size
    for (let next = size; next < 2 * size - 1; next++) {
      const take = () => (leaf < size && (node >= next || weights[leaf] <= weights[node]) ? leaf++ : node++)
      const a = take(), b = take()
      weights[next] = weights[a] + weights[b]
      parents[a] = parents[b] = next
    }
    let deepest = 0
    depths[2 * size - 2] = 0
    for (let i = 2 * size - 3; i >= 0; i--) deepest = Math.max(deepest, depths[i] = Math.min(255, depths[parents[i]] + 1))
    if (deepest <= limit) break
  }
  for (let i = 0; i < size; i++) lengths[keys[i] % 65536] = depths[i]
  const next = new Uint32Array(limit + 2), histogram = new Uint32Array(limit + 1)
  for (const symbol of used) histogram[lengths[symbol]]++
  for (let i = 1; i <= limit; i++) next[i + 1] = (next[i] + histogram[i]) << 1
  // 符号は上位のビットから読まれるので、逆順にしておく。
  for (const symbol of used) codes[symbol] = reverse(next[lengths[symbol]]++, lengths[symbol])
  return { lengths, codes, used }
}

function writeCode(out, { lengths, used }) {
  if (used.length < 2 && (used[0] ?? 0) < 256) {
    // 1 種類だけの記号は、番号だけを書く。本体では 1 ビットも使わない。
    out.put(1, 1)
    out.put(0, 1)
    out.put(1, 1)
    out.put(used[0] ?? 0, 8)
    return
  }
  const tokens = [], counts = new Uint32Array(19)
  const add = (symbol, extra = 0, bits = 0) => {
    counts[symbol]++
    tokens.push([symbol, extra, bits])
  }
  // 1 種類だけでも、番号が大きければ長さの並びで表す。
  const at = used.length < 2 ? (i) => Number(i === used[0]) : (i) => lengths[i]
  for (let i = 0, last = -1; i < lengths.length;) {
    const value = at(i)
    let run = 1
    while (i + run < lengths.length && at(i + run) === value) run++
    i += run
    if (!value) {
      while (run >= 3) {
        const step = Math.min(run, 138)
        if (step > 10) add(18, step - 11, 7)
        else add(17, step - 3, 3)
        run -= step
      }
    } else {
      if (value !== last) {
        add(value)
        run--
      }
      last = value
      while (run >= 3) {
        const step = Math.min(run, 6)
        add(16, step - 3, 2)
        run -= step
      }
    }
    while (run-- > 0) add(value)
  }
  const code = prefixCode(counts, 7), size = (symbol) => (code.used.length < 2 ? Number(symbol === code.used[0]) : code.lengths[symbol])
  let count = 19
  while (count > 4 && !size(LENGTH_ORDER[count - 1])) count--
  out.put(0, 1)
  out.put(count - 4, 4)
  for (let i = 0; i < count; i++) out.put(size(LENGTH_ORDER[i]), 3)
  out.put(0, 1)
  for (const [symbol, extra, bits] of tokens) {
    out.put(code.codes[symbol], code.lengths[symbol])
    if (bits) out.put(extra, bits)
  }
}

// 区画ごとの値の小さい画像。成分は [赤, 緑, 青] で、連続もキャッシュも使わない。
function writeTiles(out, channels) {
  out.put(0, 1)
  const codes = channels.map((values, k) => {
    const counts = new Uint32Array(k === 1 ? FIRST_CACHED : LITERALS)
    for (const value of values) counts[value]++
    return prefixCode(counts, MAX_CODE_LENGTH)
  })
  const [red, green, blue] = codes, only = { used: [0] }
  for (const code of [green, red, blue, only, only]) writeCode(out, code)
  // 1 種類の値しかない成分は、本体では 1 ビットも使わない。
  const written = [1, 0, 2].filter((k) => codes[k].used.length > 1).map((k) => ({ values: channels[k], packed: pack(codes[k]) }))
  for (let i = 0; i < channels[0].length; i++)
    for (const { values, packed } of written) out.put(packed[values[i]] >> 4, packed[values[i]] & 15)
}

// 残差の大きさから見積もる符号の長さ。
const weight = Uint8Array.from({ length: 256 }, (_, v) => Math.round(8 * Math.log2(1 + Math.min(v, 256 - v))))
// 4 成分をまとめて計算する。
const subtract = (a, b) => ((a | 0x80808080) - (b & 0x7f7f7f7f)) ^ ((a ^ ~b) & 0x80808080)
const average = (a, b) => ((a & b) + (((a ^ b) & 0xfefefefe) >>> 1)) | 0

// 区画の一部の行から、予測方式と、緑の残差に比例して赤と青から引く係数を選ぶ。
function chooseTile(pixels, width, height, left, top, { modes, toRed, toBlue }, tile) {
  const right = Math.min(width, left + (1 << TILE_BITS)), bottom = Math.min(height, top + (1 << TILE_BITS))
  let costLeft = 0, costTop = 0, costAverage = 0
  const start = Math.max(1, left), first = top + (SAMPLE_ROWS >> 1)
  for (let y = first; y < bottom; y += SAMPLE_ROWS)
    for (let i = y * width + start, end = y * width + right; i < end; i++) {
      const pixel = pixels[i], l = pixels[i - 1], t = pixels[i - width]
      if (pixel === l && pixel === t) continue
      let v = subtract(pixel, l)
      costLeft += weight[v & 255] + weight[(v >> 8) & 255] + weight[(v >> 16) & 255]
      v = subtract(pixel, t)
      costTop += weight[v & 255] + weight[(v >> 8) & 255] + weight[(v >> 16) & 255]
      v = subtract(pixel, average(l, t))
      costAverage += weight[v & 255] + weight[(v >> 8) & 255] + weight[(v >> 16) & 255]
    }
  const mode = costAverage <= costLeft && costAverage <= costTop ? AVERAGE : costLeft < costTop ? LEFT : TOP
  let gg = 0, rg = 0, bg = 0
  for (let y = first; y < bottom; y += SAMPLE_ROWS)
    for (let i = y * width + start, end = y * width + right; i < end; i++) {
      const pixel = pixels[i], l = pixels[i - 1], t = pixels[i - width]
      const v = subtract(pixel, mode === AVERAGE ? average(l, t) : mode === LEFT ? l : t), g = (v << 16) >> 24
      gg += g * g
      rg += ((v << 24) >> 24) * g
      bg += ((v << 8) >> 24) * g
    }
  const fit = (sum) => Math.max(-128, Math.min(127, Math.round((32 * sum) / (gg || 1))))
  modes[tile] = mode
  toRed[tile] = fit(rg)
  toBlue[tile] = fit(bg)
}

// 左の画素 l と、above 個前の上の画素からの予測。方式ごとの分岐を避け、使わない方をもう一方で置き換える。
const guess = (l, t, useLeft, useTop) => average((l & useLeft) | (t & ~useLeft), (t & useTop) | (l & ~useTop))
function residual(pixel, guess, red, blue) {
  const v = subtract(pixel, guess), g = (v << 16) >> 24
  return (((v - ((red * g) >> 5)) & 255) << 16) | (v & 0xff00) | (((v >> 16) - ((blue * g) >> 5)) & 255)
}

// 区画の幅の画素の記号を数える。
function countRow(pixels, start, end, l, above, mode, red, blue, { cache, greens, reds, blues }) {
  const useTop = mode === LEFT ? 0 : -1, useLeft = mode === TOP ? 0 : -1
  for (let i = start; i < end; i++) {
    const pixel = pixels[i], v = residual(pixel, guess(l, pixels[i - above], useLeft, useTop), red, blue)
    const slot = Math.imul(HASH, v) >>> (32 - CACHE_BITS)
    l = pixel
    if (cache[slot] === v) greens[FIRST_CACHED + slot]++
    else {
      cache[slot] = v
      greens[(v >> 8) & 255]++
      reds[v >> 16]++
      blues[v & 255]++
    }
  }
}

// 区画の幅の画素を書く。1 画素ごとに通るので、整数の演算だけで済ませる。
// 分岐の予測が外れないよう、16 ビットに満たなくても書き、満ちたときだけ先へ進む。
function writeRow(pixels, start, end, l, above, mode, red, blue, { cache }, { greens, reds, blues }, out) {
  const useTop = mode === LEFT ? 0 : -1, useLeft = mode === TOP ? 0 : -1, { words } = out
  let { length, bits, count, opaque } = out
  for (let i = start; i < end; i++) {
    const pixel = pixels[i], v = residual(pixel, guess(l, pixels[i - above], useLeft, useTop), red, blue)
    const slot = Math.imul(HASH, v) >>> (32 - CACHE_BITS), cached = cache[slot] === v
    l = pixel
    opaque &= pixel
    let code = greens[cached ? FIRST_CACHED + slot : (v >> 8) & 255]
    bits |= (code >> 4) << count
    count += code & 15
    words[length] = bits
    length += count >> 4
    bits >>>= count & 16
    count &= 15
    if (cached) continue
    cache[slot] = v
    code = reds[v >> 16]
    bits |= (code >> 4) << count
    count += code & 15
    words[length] = bits
    length += count >> 4
    bits >>>= count & 16
    count &= 15
    code = blues[v & 255]
    bits |= (code >> 4) << count
    count += code & 15
    words[length] = bits
    length += count >> 4
    bits >>>= count & 16
    count &= 15
  }
  out.length = length
  out.bits = bits
  out.count = count
  out.opaque = opaque
}

// 残差 0 の連続を書く。直前の残差は 0 とは限らないので、先頭の 0 は必ず書き、残りを左の画素の繰り返しにする。
// 残差 0 のキャッシュの番号は 0 で、別の色が入っていれば色として書く。
function writeRun(run, { cache }, { greens, reds, blues }, out) {
  const put = (code) => out.put(code >> 4, code & 15)
  if (cache[0]) for (const codes of [greens, reds, blues]) put(codes[0])
  else put(greens[FIRST_CACHED])
  cache[0] = 0
  run--
  while (run) {
    const length = Math.min(run, MAX_RUN), prefix = lengthPrefix(length), extra = Math.max(0, (prefix - 2) >> 1)
    put(greens[LITERALS + prefix])
    out.put((length - 1) & ((1 << extra) - 1), extra)
    run -= length
  }
}
const lengthPrefix = (length) => {
  if (length <= 4) return length - 1
  const high = 31 - Math.clz32(length - 1)
  return 2 * high + (((length - 1) >> (high - 1)) & 1)
}

// 符号と長さを一つの数にまとめ、1 回で引けるようにする。
function pack({ codes, lengths }) {
  const packed = new Int32Array(codes.length)
  for (let i = 0; i < codes.length; i++) packed[i] = (codes[i] << 4) | lengths[i]
  return packed
}

// 画像の大きさから、画素の予測と色の差し引きの区画までを書く。
function writeTransforms(out, width, height, modes, toRed, toBlue, tileBits = TILE_BITS) {
  out.put(0x2f, 8)
  out.put(width - 1, 14)
  out.put(height - 1, 14)
  out.put(0, 4)
  // 画素の予測、色の差し引きの順に掛ける。
  const none = new Uint8Array(modes.length)
  out.put(1, 1)
  out.put(0, 2)
  out.put(tileBits - 2, 3)
  writeTiles(out, [none, modes, none])
  out.put(1, 1)
  out.put(1, 2)
  out.put(tileBits - 2, 3)
  writeTiles(out, [none, toBlue, toRed])
}

// 色のキャッシュの大きさと、緑、赤、青の符号の表を書く。
function writeCodes(out, cacheBits, codes) {
  writeCache(out, cacheBits)
  out.put(0, 1)
  writeCodeSet(out, codes)
}
function writeCache(out, cacheBits) {
  out.put(0, 1)
  out.put(1, 1)
  out.put(cacheBits, 4)
}
function writeCodeSet(out, codes) {
  // 連続はすべて左の画素の繰り返しなので、距離の記号は 1 種類になる。
  for (const code of [...codes, { used: [0] }, { used: [1] }]) writeCode(out, code)
}

function wrapWebp(body) {
  const head = new DataView(new ArrayBuffer(20))
  ;[0x52494646, 0, 0x57454250, 0x5650384c].forEach((value, i) => head.setUint32(4 * i, value))
  head.setUint32(4, 12 + body.length, true)
  head.setUint32(16, body.length, true)
  return new Blob([head, body], { type: 'image/webp' })
}

// 使い回す作業領域。アニメーションの全フレームは同じ大きさになる。
let scratch = null

/**
 * 画素を可逆 WebP にする。
 * @param {Uint8ClampedArray} rgba
 * @param {number} width
 * @param {number} height
 * @returns {Blob | null} 透明な画素がある場合と、WebP の上限より大きい場合は null
 */
export function encodeWebp(rgba, width, height) {
  if (width > MAX_WEBP_SIZE || height > MAX_WEBP_SIZE) return null
  const pixels = new Int32Array(rgba.buffer, rgba.byteOffset, width * height), size = 1 << TILE_BITS
  const columns = Math.ceil(width / size), rows = Math.ceil(height / size)
  if (scratch?.width !== width || scratch.height !== height) scratch = {
    width, height, cache: new Int32Array(CACHE_SIZE),
    greens: new Int32Array(FIRST_CACHED + CACHE_SIZE), reds: new Int32Array(LITERALS), blues: new Int32Array(LITERALS),
    modes: new Uint8Array(columns * rows), toRed: new Int8Array(columns * rows), toBlue: new Int8Array(columns * rows),
    // 1 画素は最長でも 45 ビット。残りは見出しと符号の表に使う。
    words: new Uint16Array(3 * width * height + 32768 + 2 * columns * rows),
  }
  const { cache, words, greens, reds, blues, modes, toRed, toBlue } = scratch
  for (let tile = 0; tile < modes.length; tile++)
    chooseTile(pixels, width, height, (tile % columns) << TILE_BITS, Math.floor(tile / columns) << TILE_BITS, scratch, tile)

  // 区画の幅ごとに、すべて同じ色なら flat、そうでなければ row を呼ぶ。残差 0 の連続は、この単位でだけまとめる。
  // 画素ごとに調べると、分岐の予測が外れて遅くなる。
  const visit = (first, step, flat, row) => {
    cache.fill(0)
    for (let y = first; y < height; y += step) {
      for (let left = 0, tile = (y >> TILE_BITS) * columns; left < width; left += size, tile++) {
        const start = y * width + left, end = Math.min(start + size, (y + 1) * width)
        // 上端は左、左端は上から予測する。左上だけは黒とする。
        const l = left ? pixels[start - 1] : y ? pixels[start - width] : -16777216
        let i = start
        if (y) while (i < end && pixels[i] === l && pixels[i - width] === l) i++
        if (i === end) flat(end - start)
        // 上端は左だけを使うので、上の画素の代わりにその画素自身を読ませ、配列の外を読まない。
        else row(start, end, l, y ? width : 0, y ? modes[tile] : LEFT, toRed[tile], toBlue[tile])
      }
    }
  }
  for (const values of [greens, reds, blues]) values.fill(0)
  visit(Math.min(SAMPLE_ROWS >> 1, height - 1), SAMPLE_ROWS, () => {
    greens[FIRST_CACHED]++
  }, (start, end, l, above, mode, red, blue) => countRow(pixels, start, end, l, above, mode, red, blue, scratch))
  // 調べた行に出なかった記号も書けるように、すべてに符号を割り当てる。
  const [green, red, blue] = [greens, reds, blues].map((counts) => {
    for (let i = 0; i < counts.length; i++) counts[i] = counts[i] * SAMPLE_ROWS + 1
    return prefixCode(counts, MAX_CODE_LENGTH)
  })

  const out = new BitWriter(words)
  writeTransforms(out, width, height, modes, new Uint8Array(toRed.buffer), new Uint8Array(toBlue.buffer))
  writeCodes(out, CACHE_BITS, [green, red, blue])
  const codes = { greens: pack(green), reds: pack(red), blues: pack(blue) }
  let run = 0
  const endRun = () => {
    if (run) writeRun(run, scratch, codes, out)
    run = 0
  }
  visit(0, 1, (length) => {
    run += length
  }, (start, end, l, above, mode, red, blue) => {
    endRun()
    writeRow(pixels, start, end, l, above, mode, red, blue, scratch, codes, out)
  })
  endRun()
  if (out.opaque >>> 24 !== 255) return null

  return wrapWebp(out.finish())
}

/**
 * GPU で符号化するための符号の表。
 * @param {Uint32Array | null} counts 緑・連続・キャッシュ、赤、青の順に並べた、一部の画素の出現回数。省くと、0 に近い残差ほど多いとみなす
 * @returns packed は GPU が読む符号（下位 4 ビットが長さ）、header は画像に書く表
 */
export function prefixTables(counts, cacheBits) {
  const greens = FIRST_CACHED + (1 << cacheBits), starts = [0, greens, greens + LITERALS]
  const usual = (v) => 1 + Math.round(4096 / (1 + Math.min(v, LITERALS - v)) ** 2)
  // 数えなかった画素だけに出る記号も書けるように、すべてに符号を割り当てる。
  const all = Uint32Array.from({ length: greens + 2 * LITERALS }, (_, i) =>
    counts ? counts[i] * SAMPLE_ROWS + 1 : i < LITERALS || i >= greens ? usual((i < greens ? i : i - greens) % LITERALS) : 16)
  const codes = starts.map((start, k) => prefixCode(all.subarray(start, starts[k + 1]), MAX_CODE_LENGTH)), packed = new Uint32Array(all.length)
  codes.forEach((code, k) => packed.set(pack(code), starts[k]))
  const header = new BitWriter(new Uint16Array(8192))
  writeCodeSet(header, codes)
  return { packed, header }
}

/**
 * GPU が書いた bits ビットの列 body に見出しを付ける。
 * @param tiles 区画ごとの予測方式、赤と青の係数、符号の組の番号を 8 ビットずつ詰めた値
 * @param tables 符号の組ごとの表
 */
export function frameWebp(width, height, tiles, tileBits, cacheBits, tables, body, bits) {
  const words = new Uint16Array(2 * (body.length + 3 * tiles.length + 2048 + tables.reduce((sum, { header }) => sum + header.length + 1, 0))), out = new BitWriter(words)
  const [none, modes, toRed, toBlue, groups] = Array.from({ length: 5 }, () => new Uint8Array(tiles.length))
  let last = 0
  for (let i = 0; i < tiles.length; i++) {
    const tile = tiles[i]
    modes[i] = tile
    toRed[i] = tile >>> 8
    toBlue[i] = tile >>> 16
    groups[i] = tile >>> 24
    last = Math.max(last, groups[i])
  }
  writeTransforms(out, width, height, modes, toRed, toBlue, tileBits)
  writeCache(out, cacheBits)
  // 表の数は、区画が使う最も大きい番号で決まる。
  out.put(+(last > 0), 1)
  if (last) {
    out.put(tileBits - 2, 3)
    writeTiles(out, [none, groups, none])
  }
  for (const { header } of tables.slice(0, last + 1)) {
    for (let i = 0; i < header.length; i++) out.put(header.words[i], 16)
    out.put(header.bits, header.count)
  }
  // 見出しの端数だけずらして、32 ビットずつ続ける。
  const target = new Uint32Array(words.buffer), half = out.length & 1, at = out.length >> 1, shift = 16 * half + out.count
  if (shift) {
    let carry = half ? words[out.length - 1] | (out.bits << 16) : out.bits
    for (let i = 0; i < body.length; i++) {
      const value = body[i]
      target[at + i] = carry | (value << shift)
      carry = value >>> (32 - shift)
    }
    target[at + body.length] = carry
  } else target.set(body, at)
  return wrapWebp(new Uint8Array(words.buffer, 0, 2 * Math.ceil((32 * at + shift + bits) / 16)))
}

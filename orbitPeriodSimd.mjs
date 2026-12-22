// WebAssembly SIMD は Worker でのみ使う最適化。SIMD や実行が許可されない場合は従来の JS に戻す。
// 生成する命令は https://webassembly.github.io/spec/core/ の標準 SIMD（relaxed SIMD は使わない）。
export const PAIR_TAIL_START = 12

function foldedKernel() {
  // 以下の符号なし値は 14 ビット以内（命令番号とセクションサイズ）。
  const leb = n => n < 128 ? [n] : [(n & 127) | 128, n >>> 7]
  const section = (id, data) => [id, ...leb(data.length), ...data]
  const simd = (op, ...args) => [0xfd, ...leb(op), ...args]
  const get = n => [0x20, n], set = n => [0x21, n], tee = n => [0x22, n]
  const small = n => [0x41, n]
  const [first, last, n, offset, re, im, cr, ci, bailout, sign, rr, ii] =
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
  const [add, sub, mul, abs, le, all] = [0xf0, 0xf1, 0xf2, 0xec, 0x4b, 0xc3].map(op => simd(op))
  const load = (local, index) => [...small(0), ...simd(0, 4, index), ...set(local)]
  const store = (index, local, address = small(0)) => [...address, ...get(local), ...simd(11, 4, index)]
  const tail = PAIR_TAIL_START * 8
  const body = [
    2, 2, 0x7f, 8, 0x7b, // i32 × 2、v128 × 8 のローカル変数
    ...load(re, 0), ...load(im, 16), ...load(cr, 32), ...load(ci, 48), ...load(bailout, 64), ...load(sign, 80),
    0x02, 0x40, 0x03, 0x40, // block / loop
    // 片方でも脱出したら、その反復の状態を返し、残りは JS が同じ座標から続ける。
    ...get(re), ...get(re), ...mul, ...tee(rr), ...get(im), ...get(im), ...mul, ...tee(ii),
    ...add, ...get(bailout), ...le, ...all, 0x45, 0x0d, 1, // i32.eqz / br_if
    // 末尾だけ保持する。両方の標本の実部、次に虚部。
    ...get(n), ...get(first), 0x4f, 0x04, 0x40, // i32.ge_u / if
    ...get(n), ...get(first), 0x6b, ...small(5), 0x74, ...tee(offset), // (n-first) << 5
    ...get(re), ...simd(11, 4, tail), ...store(tail + 16, im, get(offset)), 0x0b,
    ...get(n), ...get(last), 0x46, 0x04, 0x40, // i32.eq / if
    ...get(n), ...small(1), 0x6a, ...set(n), 0x0c, 2, 0x0b, // 最終点は再反復しない
    // sign * |(re + re) * im| + ci と rr - ii + cr。積和の丸めを混ぜない。
    ...get(re), ...get(re), ...add, ...get(im), ...mul, ...abs, ...get(sign), ...mul, ...get(ci), ...add, ...set(im),
    ...get(rr), ...get(ii), ...sub, ...get(cr), ...add, ...set(re),
    ...get(n), ...small(1), 0x6a, ...set(n), 0x0c, 0, 0x0b, 0x0b, // n++ / br / end / end
    ...store(0, re), ...store(16, im), ...get(n), 0x0b,
  ]
  return Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0,
    ...section(1, [1, 0x60, 2, 0x7f, 0x7f, 1, 0x7f]), // (first:i32, last:i32) -> i32
    ...section(3, [1, 0]), ...section(5, [1, 0, 1]),
    ...section(7, [2, 1, 109, 2, 0, 1, 112, 0, 0]), // exports: m (memory), p (関数)
    ...section(10, [1, ...leb(body.length), ...body]))
}

export function createFoldedOrbitPair(tailLength) {
  try {
    const { m, p } = new WebAssembly.Instance(new WebAssembly.Module(foldedKernel())).exports
    return { scratch: new Float64Array(m.buffer, 0, PAIR_TAIL_START + 4 * tailLength), advance: p }
  } catch {
    return null
  }
}

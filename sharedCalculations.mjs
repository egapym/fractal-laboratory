/**
 * @author Bert Baron
 * @modified
 */

import * as fxp from './fxp.mjs'

// c をメイン画像から固定する成分。下位ビットが実部、次のビットが虚部。0 は通常描画。
export function juliaMask(isJulia, components) {
  if (!isJulia) return 0
  return components === 'real' ? 1 : components === 'imag' ? 2 : 3
}

// CPU とシェーダーで共有する。下位2ビットは c の固定成分、上位2ビットは
// z0 に画素座標を使う成分（4 が実部、8 が虚部）。Julia の z0 は常に画素座標。
export function coordinateMask(isJulia, { juliaComponents, z0Components }) {
  if (isJulia) return 12 | juliaMask(true, juliaComponents)
  return z0Components === 'real' ? 8 : z0Components === 'imag' ? 4 : z0Components === 'none' ? 12 : 0
}

// signs の下位ビットは終点の象限を保持する。
export const CONVERGED_FLAG = 4

/**
 * スムーズカラーリング用の bailout 値です。
 * 反復回数補間の式に使うため、やや大きめの値を使います。
 */
export const BAILOUT_SMOOTH = 128

/**
 * 通常カラーリング用の bailout 値です。
 * 脱出半径 2 に対応します。
 */
export const BAILOUT_MIN = 0

// z0=0、脱出半径 2 以上の二次式でのみ使う。主カージオイドと周期 2 の円の
// 境界付近は f32 の丸めに余裕を取り、通常どおり反復して判定する。
const INTERIOR_MARGIN = 0.0001

export function insideMainBulbs(re, im) {
  if (re < -1.25 || re > 0.375 || Math.abs(im) > 0.75) return false
  const y2 = im * im
  const x = re - 0.25
  const q = x * x + y2
  return (re + 1) * (re + 1) + y2 < 0.0625 - INTERIOR_MARGIN || q * (q + x) < 0.25 * y2 - INTERIOR_MARGIN
}

export const MAIN_BULBS_WGSL = `
fn insideMainBulbs(c: vec2<f32>) -> bool {
  if (c.x < -1.25 || c.x > 0.375 || abs(c.y) > 0.75) { return false; }
  let y2 = c.y * c.y;
  let x = c.x - 0.25;
  let q = x * x + y2;
  return (c.x + 1.0) * (c.x + 1.0) + y2 < 0.0625 - ${INTERIOR_MARGIN} ||
         q * (q + x) < 0.25 * y2 - ${INTERIOR_MARGIN};
}
`

/**
 * @param {BigInt} re
 * @param {BigInt} im
 * @param {number} max_iter
 * @param {number} bailout
 * @param {BigInt} bigScale
 * @param {number} scale
 * @returns {[number, BigInt, [number, number, zq][]]} [反復回数, zq, 軌道列]。軌道列は [zr, zi, zq] の配列
 */
export function mandelbrot_high_precision(re, im, max_iter, bailout, bigScale, scale) {
  const scale_1 = bigScale - 1n
  // 固定小数点の右シフトを四捨五入方向に丸めるための半値（0.5 ULP）
  // >> bigScale は切り捨てなので、正の二乗値に対して halfBigScale を足すことで
  // 丸め誤差の系統的な偏りを除去し、摂動計算の参照軌道精度を向上させる
  const halfBigScale = 1n << scale_1
  let zr = 0n
  let zi = 0n
  let iter = -1
  let zrq = 0n
  let ziq = 0n
  let zq = 0
  const seq = []
  while (zq <= bailout) {
    if (iter++ === max_iter) {
      return [2, 0, seq]
    }
    zi = ((zr * zi) >> scale_1) + im
    zr = zrq - ziq + re
    // zr*zr は常に非負なので halfBigScale を加算した四捨五入が安全に適用できる
    zrq = (zr * zr + halfBigScale) >> bigScale
    ziq = (zi * zi + halfBigScale) >> bigScale
    const z_real = fxp.toNumber(zr, scale)
    const z_imag = fxp.toNumber(zi, scale)
    zq = z_real * z_real + z_imag * z_imag
    seq.push([z_real, z_imag, zq])
  }
  zi = ((zr * zi) >> scale_1) + im
  zr = zrq - ziq + re
  const z_real = fxp.toNumber(zr, scale)
  const z_imag = fxp.toNumber(zi, scale)
  seq.push([z_real, z_imag, z_real * z_real + z_imag * z_imag])
  return [iter + 4, zq, seq]
}

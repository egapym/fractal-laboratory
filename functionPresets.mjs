/**
 * Based on bertbaron/mandelbrot by Bert Baron
 * This file is part of the Mandelbrot Formula Explorer project.
 * Licensed under GPL-3.0.
 */

import { bessel, formatProgram, zetaNewton } from './formulaPresets.mjs'

/**
 * 定義済みのフラクタル反復式一覧。
 *
 * 各プリセットには次の項目を含められる。
 * - expr: 反復式
 * - label: 表示名
 * - palette: 既定パレット選択時に適用する推奨パレット
 * - fractalType: 'mandelbrot' または 'custom'
 * - z0Real, z0Imag: 初期 z 値
 * - coordX, coordY: 表示の中心座標（実部・虚部。虚部は上が正）
 * - zoom: プリセット選択時とリセット時の倍率
 *
 * 旧座標系で追加された上下非対称な式は、従来の図形になるよう
 * 上向きの虚数軸に合わせた式と初期値で定義する。
 */
export const functionPresets = [
  {
    expr: 'z*z + c',
    label: 'Mandelbrot',
    fractalType: 'mandelbrot',
    z0Real: 0,
    z0Imag: 0,
    coordX: -0.5,
    coordY: 0,
  },
  {
    expr: '(|Re(z)| - i*|Im(z)|)^2 + c',
    label: 'Burning Ship',
    z0Real: 0,
    z0Imag: 0,
    coordX: -0.5,
    coordY: 0.5,
  },
  {
    expr: 'conj(z)^2 + c',
    label: 'Tricorn',
  },
  { expr: 'sin(z) + c', label: 'Sine', z0Real: 0, z0Imag: 0 },
  { expr: 'cos(z) + c', label: 'Cosine', z0Real: 0, z0Imag: 0 },
  { expr: 'tan(z)^2 + c', label: 'Tangent', z0Real: 0, z0Imag: 0 },
  { expr: 'exp((z^2*Im(z))) + c', label: 'Exponential', z0Real: 0, z0Imag: 0 },
  { expr: '0.5*(z+0.5)! + c', label: 'Factorial', z0Real: 0, z0Imag: 0 },
  { expr: 'sinh(z*z) + c', label: 'sinh stretch', z0Real: 0, z0Imag: 0 },
  { expr: 'cosh(z*z) + c', label: 'cosh arch', z0Real: 0, z0Imag: 0 },
  { expr: 'tanh(z*z) + c', label: 'tanh square', z0Real: 0, z0Imag: 0 },
  { expr: 'z*z + 0.1*arg(Re(z+c) - i*Im(z+c)) + c', label: 'argument drift', z0Real: 0, z0Imag: 0 },
  { expr: 'z*z + c/(1+abs2(z))', label: 'abs2 damping', z0Real: 0, z0Imag: 0 },
  { expr: 'rotate(z*z, pi/2) + c', label: 'z^2 rotated 90°', z0Real: 0, z0Imag: 0, coordX: 0, coordY: 0.5 },
  { expr: 'conj(fold(z^2))^2 + c', label: 'Quartic Fold Mirror', z0Real: 0, z0Imag: 0 },
  { expr: 'boxFold(z^2, 1)^2 + c', label: 'Quartic Box Fold', z0Real: 0, z0Imag: 0 },
  { expr: 'fract(z) + c*2', label: 'fract tiling', z0Real: 0, z0Imag: 0 },
  { expr: 'z*z + 3*mod(c*c, 1+i) - (2.1 + 1.5*i)', label: 'mod lattice', z0Real: 0, z0Imag: 0 },
  { expr: 'z*z + c + 0.01*sin(n*z)', label: 'iteration ripple', z0Real: 0, z0Imag: 0 },
  { expr: 'z*z + c - 0.15*zAt(20)', label: 'zAt feedback', z0Real: 0, z0Imag: 0 },
  { expr: 'z*z + c + 0.2*zDelay(5)', label: 'zDelay feedback', z0Real: 0, z0Imag: 0 },
  { expr: 'exp((z^2 + z) / atanSqrt(c^3))', label: 'atan half-angle root', z0Real: 1, z0Imag: -1 },
  { expr: 'zeta(c) + z', label: 'Riemann zeta', z0Real: 0, z0Imag: 0, coordX: 0, coordY: 0 },
  {
    expr: 'converge(z, (2/3)*z + (c - (2/3)*(c-1)*z)/(3*z^2+(c-1)), z^3+(c-1)*z-c, 1e-5)',
    label: 'Newton · Mandelbrot Copy',
    palette: 'convergence',
    coordX: 0.36,
    coordY: 0,
    zoom: 1.9e2,
  },
  {
    // 極の近くから遠くへ飛んだ軌道でも、更新式に z^3 の中間値を作らない。
    expr: 'converge(z+c, (2/3)*z + 1/(3*z^2), z^3-1, 1e-5)',
    label: 'Newton · Cube Roots of Unity',
    palette: 'convergence',
  },
  {
    expr: 'converge(sin(2.6*Re(z+c)) + i*sin(2.6*Im(z+c)), (3/4)*z + 1/(4*z^3), z^4-1, 1e-5)',
    label: 'Newton · Square Weave',
    palette: 'convergence',
  },
  {
    expr: formatProgram(bessel('j', 0, bessel('h', 1, 'converge(z+c,res,j(z),z+res/h(z),1e-5)'))),
    label: 'Newton · Bessel Zeros',
    palette: 'convergence',
    coordX: 2.4,
    zoom: 0.5,
  },
  {
    expr: formatProgram(zetaNewton),
    label: 'Newton · Zeta Zeros',
    palette: 'convergence',
    coordX: 0.5,
    coordY: 17.5,
    zoom: 0.45,
  },
  {
    expr: '(Re(z) - i*|Im(z)|)^2 + c',
    z0Real: 0,
    z0Imag: 0,
    coordX: -0.5,
    coordY: 0,
  },
  { expr: '(|Re(z)| - i*|Im(z)|) * conj(c) + c', z0Real: 0, z0Imag: 0 },
  { expr: 'conj(z) * sin(z) + c', z0Real: 0, z0Imag: 0 },
  { expr: 'sin(z) * (1 + |z|) + c', z0Real: 0, z0Imag: 0 },
  {
    expr: 'sqrt(cos(z * i) ^ pi) + c * conj(ln((Re(c) - i*Im(c)) ^ e)) / (c / e)',
    z0Real: 0,
    z0Imag: 0,
  },
  {
    expr: 'sin(|Re(z)| + i*Im(c)) * conj(z) + exp(-i*|z|) * c',
    z0Real: 0,
    z0Imag: 0,
  },

  { expr: 'z^(z/c) + c', z0Real: 0, z0Imag: 0 },
  { expr: 'z/(c+1) + c', z0Real: 0, z0Imag: 0, coordX: -1, coordY: 0 },
  {
    expr: '(1.000333 * conj(z)^3) - (0.000333 * conj(z)^2 * i) - (0.932635 * conj(z)) + (0.361745 * conj(z) * i) + c',
    z0Real: 0,
    z0Imag: 0,
  },
  { expr: 'c*(z+1/z)', z0Real: 1, z0Imag: 0 },
  { expr: 'z*z / c*c', z0Real: 1, z0Imag: 0 },
  { expr: 'z*z + 0.5/c', z0Real: 0, z0Imag: 0, coordX: 0.5, coordY: 0 },
  { expr: 'z*z + z/c', z0Real: -1, z0Imag: 0 },
  { expr: '((z + (c^2)-1) / c^2)^2', z0Real: 0, z0Imag: 0 },
  { expr: 'exp((z^2-1.00001*z)/c^3)', z0Real: 0, z0Imag: 0 },
  { expr: 'c/z^(c/z)', z0Real: 0, z0Imag: 0 },
  {
    expr: 'conj(z) * (|Re(c)| + i*|Im(c)|) + sin(Re(z) ^ 2) + ((z^c)/(z+c))^(0.1) + 0.05/(c*0.14)',
    z0Real: 0,
    z0Imag: 0,
  },
  {
    expr: '(1/z)*(1/z) + z/c',
    z0Real: 1,
    z0Imag: 0,
  },
  { expr: 'i*z*Re(|c|) + c' },
  { expr: '((1/z)/c)*(z+1/z)', z0Real: 1, z0Imag: 0 },
  { expr: 'conj(c/z)^2 + z', z0Real: 1, z0Imag: 0 },
  { expr: 'rotate(c,-n)*(z+1/z)', label: 'Nebula Dragon(Buddhabrot)', z0Real: 1, z0Imag: 0 },
  { expr: 'c^2*(z^2+1/(2*z^2))', z0Real: 1, z0Imag: 0 },
]

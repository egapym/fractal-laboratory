// 数値欄の上限。計算で扱える範囲を超える値は設定へ渡さず、欄の下に理由を表示する。
import { MAX_DELTA_BITS, MAX_LONG_ITERATIONS } from './customDeepZoom.mjs'
import { translate as t } from './site-i18n.mjs'

/** 差分の指数で表せる倍率。画素の間隔まで表すため、キャンバスの幅と計算の余裕（5 bit）の分を差し引く。 */
export const maxZoom = (width) => `1e${Math.floor((MAX_DELTA_BITS - 5) * Math.log10(2) - Math.log10(width))}`
// シェーダーの f32 で表せる大きさと、二乗しても f32 に収まる大きさ。
const MAX_SINGLE = '3.4e38'
const MAX_SQUARED = '1.8e19'
// シェーダーの f32 で、反復番号を一つずつ区別できる範囲。
const MAX_STEP = String(2 ** 24)
const compact = (value) => String(value).replace('e+', 'e')

// max は十進の文字列。min を省いた欄は、負の側にも同じ大きさの下限を置く。下限が 0 の欄は、上限だけを調べる。
// commits の欄は、入力の途中では設定へ反映せず、確定時の値を使う。text の欄は、長い座標を消さないよう書き戻さない。
export const INPUT_LIMITS = {
  // これより深いと、z^2 + c でも一度の探索に十秒以上かかる。
  'mini-copy-min-zoom': { max: '1e5000', min: 0, text: true },
  'mini-copy-max-zoom': { max: '1e5000', min: 0, text: true },
  'max-iterations': { max: compact(MAX_LONG_ITERATIONS), min: 0, commits: true },
  coordX: { max: '1.7e308', text: true },
  coordY: { max: '1.7e308', text: true },
  coordZoom: { get max() { return maxZoom(document.getElementById('mandelbrot-canvas').width || 1920) }, min: 0, text: true },
  'z0-real': { max: MAX_SINGLE },
  'z0-imag': { max: MAX_SINGLE },
  'escape-radius': { max: MAX_SQUARED, min: 0 },
  // 色の周期は 2^(density/10) 倍になる。24 bit の反復回数を掛けても f32 に収める。
  'palette-density-input': { max: '1040' },
  'palette-rotate-input': { max: '180' },
  'anim-min-iterations': { max: String(Number.MAX_SAFE_INTEGER), min: 0 },
  // 8×8 のスーパーサンプリングを掛けても、標本の番号を整数で区別できる数。
  'buddha-iterations': { max: String(2 ** 47), min: 0, commits: true },
  'ot-size': { max: MAX_SQUARED, min: 0 },
  'ot-angle': { max: MAX_SINGLE },
  'ot-tx': { max: MAX_SQUARED },
  'ot-ty': { max: MAX_SQUARED },
  'ot-threshold': { max: MAX_SQUARED, min: 0 },
  'ot-start-iter': { max: MAX_STEP, min: 0 },
  'ot-capture-step': { max: MAX_STEP, min: 0 },
  'ot-cosine-rgb-cycles': { max: '64', min: 0, commits: true },
  'ot-tia-triangle-cycles': { max: '64', min: 0, commits: true },
}

// 十進文字列を、符号・先頭の桁の指数・有効数字に分ける。Number や BigInt にしないので、桁数や指数が大きくても軽い。
function decimalParts(text) {
  const match = /^([+-]?)(\d*)(?:\.(\d*))?(?:e([+-]?\d+))?$/i.exec(text.trim())
  if (!match || !(match[2] || match[3])) return null
  const [, sign, whole, fraction = '', power = '0'] = match
  const digits = whole + fraction, first = digits.search(/[1-9]/)
  if (first < 0) return { negative: false, exponent: -Infinity, digits: '' }
  return { negative: sign === '-', exponent: Number(power) + whole.length - 1 - first, digits: digits.slice(first) }
}

/** 正の十進文字列の log2。倍精度の範囲を超える 1e5000 なども読む。正の数として読めなければ NaN。 */
export function log2Of(text) {
  const value = decimalParts(text)
  if (!value?.digits || value.negative) return NaN
  return Math.log2(Number(`0.${value.digits.slice(0, 20)}`)) + (value.exponent + 1) * Math.log2(10)
}

/** 十進文字列が limit の範囲を超えるかどうか。数値として読めない文字列は false。 */
export function exceedsLimit(text, { max, min }) {
  const value = decimalParts(text), bound = decimalParts(max)
  if (!value || (value.negative && min === 0)) return false
  if (value.exponent !== bound.exponent) return value.exponent > bound.exponent
  const length = Math.max(value.digits.length, bound.digits.length)
  return value.digits.padEnd(length, '0') > bound.digits.padEnd(length, '0')
}

const errors = new Map()

export function clearLimitError(input) {
  const error = errors.get(input)
  if (!error) return
  errors.delete(input)
  error.remove()
  input.classList.remove('is-invalid')
  input.removeAttribute('aria-invalid')
  input.removeAttribute('aria-errormessage')
}

function showLimitError(input, { max, min }) {
  if (errors.has(input)) return
  // 横に並ぶ欄（z0 の実部と虚部）は、エラーの表示場所を共有する。
  const row = input.parentElement.matches('.d-flex') ? input.parentElement : null
  for (const other of row?.children ?? []) clearLimitError(other)
  const error = document.createElement('div')
  error.id = `${input.id}-limit-error`
  error.className = 'invalid-feedback d-block'
  error.setAttribute('role', 'alert')
  error.textContent = min === 0
    ? t('Enter a value no greater than {limit}.', { limit: max })
    : t('Enter a value from -{limit} to {limit}.', { limit: max })
  ;(row ?? input).after(error)
  input.classList.add('is-invalid')
  input.setAttribute('aria-invalid', 'true')
  input.setAttribute('aria-errormessage', error.id)
  errors.set(input, error)
}

/** 欄の値が範囲内なら true。範囲外ならエラーを表示して false を返す。 */
export function checkInputLimit(input) {
  const limit = INPUT_LIMITS[input.id]
  if (limit && exceedsLimit(input.value, limit)) {
    showLimitError(input, limit)
    return false
  }
  clearLimitError(input)
  return true
}

/** 各欄の処理より先に値を調べ、範囲外の値を渡さない。 */
export function initInputLimits() {
  const accepted = new WeakMap()
  const listen = (type, run) => document.addEventListener(type, (event) => {
    const limit = Object.hasOwn(INPUT_LIMITS, event.target.id ?? '') && INPUT_LIMITS[event.target.id]
    if (limit) run(event.target, limit, event)
  }, true)
  // リセットやプリセットの選択で値が入れ替わったら、前の入力のエラーを残さない。
  const clearAll = () => [...errors.keys()].forEach(clearLimitError)
  document.addEventListener('click', (event) => {
    if (event.target.closest?.('#reset, .slider-reset')) clearAll()
  }, true)
  document.addEventListener('change', (event) => {
    if (event.target.matches?.('#fractalType')) clearAll()
  }, true)
  listen('focusin', (input) => accepted.set(input, input.value))
  listen('input', (input, limit, event) => {
    if (!checkInputLimit(input)) event.stopImmediatePropagation()
    else if (!limit.commits && input.value !== '') accepted.set(input, input.value)
  })
  listen('change', (input, limit) => {
    // 数値欄は、倍精度を超える値（1e309 など）を空文字と badInput で知らせる。
    const unreadable = input.validity.badInput
    if (unreadable) showLimitError(input, limit)
    else if (checkInputLimit(input)) {
      accepted.set(input, input.value)
      return
    }
    if (limit.text) return
    input.value = accepted.get(input) ?? input.defaultValue
    // 読めない値の途中経過を受け取った処理へ、戻した値を伝える。エラーは次に入力するまで残す。
    if (unreadable) {
      input.dispatchEvent(new Event('input', { bubbles: true }))
      showLimitError(input, limit)
    }
  })
}

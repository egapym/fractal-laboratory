// 指定した式と倍率で、小さい相似形の核を作り、アプリで開ける共有リンクを出力する。
import { parseArgs } from 'node:util'
import { functionPresets } from '../functionPresets.mjs'
import { encodeSettings, MAX_LINK_SCALE, writeLinkParams } from '../settingsState.mjs'
import { findNuclei } from './nucleusSearch.mjs'

const usage = `node test/findNucleus.mjs [FORMULA] --zoom ZOOM [options]

Finds nuclei of small copies of the set (c for which the critical point returns to itself)
at any depth, and prints links that open each copy at the size of a zoom-1 view.

FORMULA            iteration formula in z and c (default: z^2 + c)
--zoom ZOOM        magnification that shows the copy at that size: 1e300, 2^1000 or 5000 (at least 1e6)
--z0 X,Y           critical point where the orbit starts (default: 0,0; 0.5,0 for c*z*(1-z))
--count N          number of nuclei (default: 1)
--seed N           choose other nuclei (default: 1)
--iterations N     iteration limit in the link (default: 50 periods; more than 100000 needs WebGPU)
--escape-radius R  escape radius (default: 4)
--url URL          app address (default: http://localhost:3030/)
--json             print one JSON object per line`

const DECIMAL = Math.log10(2)

/** 倍率の文字列を log2 で返す。倍精度の範囲を超える 1e5000 や 2^20000 も読む。 */
export function parseZoom(text) {
  const power = /^2\^(\d+(?:\.\d+)?)$/.exec(text),
    decimal = /^(\d+(?:\.\d+)?)(?:e\+?(\d+))?$/i.exec(text)
  const value = power
    ? Number(power[1])
    : decimal
      ? Math.log2(Number(decimal[1])) + Number(decimal[2] ?? 0) / DECIMAL
      : NaN
  if (!(value >= Math.log2(1e6) - 1e-9 && value < Infinity))
    throw new Error('--zoom must be at least 1e6, for example 1e300 or 2^1000')
  return value
}

/** log2 の倍率を 1.23e456 の形で書く。 */
export function formatZoom(depth) {
  const digits = depth * DECIMAL,
    exponent = Math.floor(digits)
  return (10 ** (digits - exponent)).toFixed(2) + 'e' + exponent
}

/** 2^-bits を単位とした整数を、digits 桁の小数で書く。 */
export function formatDecimal(value, bits, digits) {
  const unit = 1n << BigInt(bits),
    size = value < 0n ? -value : value
  const text = ((size * 10n ** BigInt(digits) + unit / 2n) / unit).toString().padStart(digits + 1, '0')
  return (value < 0n ? '-' : '') + text.slice(0, -digits) + '.' + text.slice(-digits)
}

/** 核を中心に、相似形が倍率 1 の図形と同じ大きさに見える画角の共有リンク。桁が多すぎて開けなければ null を返す。 */
export function nucleusLink({ c, bits, depth }, { formula, z0, radius, iterations, url }) {
  // 核から画面の大きさまでの桁に、画面の中を拡大できる余裕を足す。
  const scale = Math.min(bits, Math.ceil(depth) + 128)
  if (scale > MAX_LINK_SCALE) return null
  const index = functionPresets.findIndex(({ expr }) => expr === formula),
    preset = functionPresets[index]
  const link = new URL(url),
    whole = Math.floor(depth),
    rest = BigInt(Math.round(2 ** (depth - whole) * 2 ** 40))
  writeLinkParams(
    link,
    encodeSettings({
      // 共有リンクの虚部は、画面と同じく下が正になる。
      center: [c[0], -c[1]].map((v) => ({ bigInt: v >> BigInt(bits - scale), scale })),
      zoom: { bigInt: rest << BigInt(whole + scale - 40), scale },
      max_iter: iterations,
      fractalType: preset ? preset.fractalType || 'custom' : 'custom',
      fractalLabel: preset?.label ?? 'Custom',
      fractalDataPresetIndex: `preset:${index}`,
      iterationFunction: formula,
      z0,
      escapeRadius: radius,
    }),
  )
  return link.href
}

function readNumber(text, name, valid) {
  const value = Number(text)
  if (text.trim() === '' || !valid(value)) throw new Error(`Invalid --${name}: ${text}`)
  return value
}

function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      zoom: { type: 'string' },
      z0: { type: 'string', default: '0,0' },
      count: { type: 'string', default: '1' },
      seed: { type: 'string', default: '1' },
      iterations: { type: 'string' },
      'escape-radius': { type: 'string', default: '4' },
      url: { type: 'string', default: 'http://localhost:3030/' },
      json: { type: 'boolean' },
      help: { type: 'boolean' },
    },
  })
  if (values.help || !values.zoom || positionals.length > 1) {
    console.log(usage)
    if (!values.help) process.exitCode = 1
    return
  }
  const positive = (v) => Number.isSafeInteger(v) && v > 0
  const formula = positionals[0] ?? 'z^2 + c',
    depth = parseZoom(values.zoom),
    count = readNumber(values.count, 'count', positive)
  const seed = readNumber(values.seed, 'seed', (v) => Number.isSafeInteger(v) && v >= 0),
    radius = readNumber(values['escape-radius'], 'escape-radius', (v) => v > 0 && v < Infinity)
  const z0 = values.z0.split(',').map((v) => readNumber(v, 'z0', Number.isFinite))
  if (z0.length !== 2) throw new Error('--z0 must be X,Y')
  const limit = values.iterations && readNumber(values.iterations, 'iterations', positive)
  let shown = 0
  for (const nucleus of findNuclei({ formula, depth, z0, radius, seed })) {
    const { period, c, bits } = nucleus,
      iterations = limit || Math.max(1000, 50 * period)
    const digits = Math.ceil((nucleus.depth + 64) * DECIMAL),
      [re, im] = c.map((v) => formatDecimal(v, bits, digits))
    const link = nucleusLink(nucleus, { formula, z0, radius, iterations, url: values.url }),
      zoom = formatZoom(nucleus.depth)
    if (values.json) console.log(JSON.stringify({ formula, z0, period, zoom, iterations, re, im, link }))
    else {
      console.log(`${shown ? '\n' : ''}period ${period}, zoom ${zoom}, ${iterations} iterations\nre ${re}\nim ${im}`)
      console.log(link ?? `(no link: shared links hold coordinates up to ${MAX_LINK_SCALE} bits)`)
    }
    if (++shown === count) return
  }
  console.error(shown ? `Found only ${shown} of ${count} nuclei` : 'No nucleus found; try another --seed')
  process.exitCode = 1
}

if (import.meta.main) {
  try {
    main()
  } catch (error) {
    console.error(error.message)
    process.exitCode = 1
  }
}

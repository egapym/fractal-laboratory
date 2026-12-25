import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import vm from 'node:vm'
import { getBuddhabrotProjection } from '../buddhabrotProjection.mjs'
import { mixBuddhabrotSampleWord } from '../buddhabrotSampling.mjs'
import { DEFAULT_RENDER_POINT_BATCH_SIZE, normalizeRenderPointBatchSize } from '../buddhabrotRenderConfig.mjs'
import { compileIterationFunction, isConvergenceIteration, stepIterationNumber } from '../customFunctionParser.mjs'
import { functionPresets } from '../functionPresets.mjs'
import * as fxp from '../fxp.mjs'
import { MandelbrotCustom } from '../mandelbrotCustom.mjs'
import { compileIterationToWGSL, historyPrefixSize, prepareOrbitIteration } from '../wgslCompiler.mjs'

test('動的履歴は全参照が n を 2 の累乗で割る場合だけ末尾を省く', () => {
  assert.equal(historyPrefixSize('zAt(n/2)+c', 1024), 512)
  assert.equal(historyPrefixSize('zDelay(n/2)+c', 1024), 513)
  assert.equal(historyPrefixSize('zAt(n/2)+zDelay(n/4)', 1024), 769)
  assert.equal(historyPrefixSize('zAt(n/8)', 512), 512)
  assert.equal(historyPrefixSize('zAt(n/2)', 128), 128)
  for (const term of ['zDelay(n/z)', 'zAt(n/(2+c))', 'zAt(n/3)', 'zDelay(1)', 'zAt(Re(c))', 'zAt(n)']) {
    assert.equal(historyPrefixSize('zAt(n/2)+' + term, 1024), 1024, term)
  }
})

test('WebGPU evaluates a repeated c-only special function once per orbit', () => {
  const source = compileIterationToWGSL('(c+c)*zeta(c/2)+z')
  const { iteration, setup, declarations } = prepareOrbitIteration(source)
  assert.equal(setup.match(/complexZeta\(/g)?.length, 1)
  assert.match(setup, /let orbitConstant_0 = complexZeta\(/)
  assert.doesNotMatch(iteration.step, /complexZeta\(/)
  assert.equal(declarations, '')
  assert.match(source.step, /complexZeta\(/)
  const privateOrbit = prepareOrbitIteration(source, { privateScope: true })
  assert.equal(privateOrbit.declarations, 'var<private> orbitConstant_0: vec2f;')
  assert.match(privateOrbit.setup, /^orbitConstant_0 = complexZeta\(/)
  const nested = prepareOrbitIteration(compileIterationToWGSL('zeta(z+zeta(c+c))+z'))
  assert.equal(nested.setup.match(/complexZeta\(/g)?.length, 1)
  assert.equal(nested.iteration.step.match(/complexZeta\(/g)?.length, 1)
  // 原点を分ける偏角の関数も、c だけの式なら軌道ごとに一度の計算に含める。
  const angle = prepareOrbitIteration(compileIterationToWGSL('zeta(arg(c)+2)+z'))
  assert.match(angle.setup, /complexZeta\(.*complexArg\(/)
  assert.doesNotMatch(angle.iteration.step, /complexArg\(/)
})

test('WebGPU does not hoist special function arguments that change or carry formula state', () => {
  for (const formula of [
    'zeta(z+c)+z',
    'zeta(c+n)+z',
    '(c/2)!+z',
    'zeta(c+2)+(c/2)!+z',
    'zeta(c+zDelay(2))+z',
    'zeta(c+zDelay(n))+z',
    'iflt(Re(z),0,zeta(c+1),z+c)',
    'converge(z+c,zeta(z),z-zeta(c+1),1e-5)',
  ]) {
    const source = compileIterationToWGSL(formula, { orbitHistory: true })
    const prepared = prepareOrbitIteration(source)
    assert.equal(prepared.iteration, source, formula)
    assert.equal(prepared.setup, '', formula)
  }
})

const workerSource = readFileSync(new URL('../buddhabrotWorker.mjs', import.meta.url), 'utf8')
  .replace(/^import .*$/gm, '')
  .replace('    const keep =', '    observe(escaped, trajLen, cr, ci)\n    const keep =')

async function sample(expr, options = {}, oracle) {
  const orbits = []
  const context = vm.createContext({
    mixBuddhabrotSampleWord,
    isConvergenceIteration,
    self: {},
    console,
    postMessage() {},
    setTimeout,
    Date,
    Math: Object.assign(Object.create(Math), { random: () => 0.25 }),
    getBuddhabrotProjection,
    DEFAULT_RENDER_POINT_BATCH_SIZE,
    normalizeRenderPointBatchSize,
    observe(escaped, length, cr, ci) {
      orbits.push({ escaped, length, c: [cr, ci] })
    },
  })
  vm.runInContext(workerSource, context)
  vm.runInContext('running = true; currentJobId = 1', context)
  const compiled = compileIterationFunction(expr)
  await context.runSampling({
    samples: 128,
    width: 32,
    height: 32,
    maxIter: 64,
    center: { x: 0, y: 0 },
    zoom: 1,
    escapeRadius: 4,
    iterationFunction: expr,
    ...options,
    iterationFunctionCompiled(zr, zi, cr, ci, n, history) {
      const actual = compiled(zr, zi, cr, ci, n, history)
      if (oracle) {
        const expected = oracle([zr, zi], [cr, ci])
        assert.deepEqual(actual.map(value => value + 0), expected.map(value => value + 0), expr)
      }
      return actual
    },
  })
  return orbits
}

test('Buddhabrot chooses z0 from the sampled c without changing c', async () => {
  const options = { samples: 1, sampleSeed: 1234, z0Real: 0.25, z0Imag: -0.5 }
  const [{ c: [re, im] }] = await sample('z*z+c', options)
  for (const [z0Components, expected] of [['real', [0.25, im]], ['imag', [re, -0.5]], ['none', [re, im]]]) {
    let first
    const [orbit] = await sample('z+c', { ...options, z0Components }, (z, c) => {
      first ??= z
      return [z[0] + c[0], z[1] + c[1]]
    })
    assert.deepEqual(first, expected)
    assert.deepEqual(orbit.c, [re, im])
  }
})

test('Julia Buddhabrot takes unfixed components from the initial sample', async () => {
  const options = { samples: 1, sampleSeed: 1234 }
  const [{ c: [re, im] }] = await sample('z*z+c', options)
  for (const [juliaComponents, expected] of [['real', [-0.75, im]], ['imag', [re, 0.5]]]) {
    const [orbit] = await sample('z*z+c', {
      ...options, fractalType: 'julia-custom', juliaRe: -0.75, juliaIm: 0.5, juliaComponents,
    })
    assert.deepEqual(orbit.c, expected)
  }
})

const add = (a, b) => [a[0] + b[0], a[1] + b[1]]
const mul = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
const cases = [
  ['4+Im(c)', (_z, c) => [4 + c[1], 0]],
  ['z+i', (z) => add(z, [0, 1])],
  ['c*i', (_z, c) => [-c[1], c[0]]],
  ['c+i', (_z, c) => add(c, [0, 1])],
  ['z*z+c*i', (z, c) => add(mul(z, z), [-c[1], c[0]])],
  ['z*z + rotate(c, i*|Im(z)|)', (z, c) => add(mul(z, z), c.map(v => v * Math.exp(-Math.abs(z[1]))))],
  ['z*z + rotate(c, i*|Re(z)|)', (z, c) => add(mul(z, z), c.map(v => v * Math.exp(-Math.abs(z[0]))))],
  ['z*z+c+i', (z, c) => add(add(mul(z, z), c), [0, 1])],
  ['z*z+i+c/i', (z, c) => add(add(mul(z, z), [0, 1]), [c[1], -c[0]])],
]

test('iteration reads z, c and their history on the same imaginary axis', () => {
  const iterate = compileIterationFunction('z + c + zAt(0) + zDelay(1)')
  const history = { z: [] }
  const first = iterate(0, 0.25, 0, 0.5, 0, history)
  assert.deepEqual(first, [0, 1])
  assert.deepEqual(iterate(...first, 0, 0.5, 1, history), [0, 2])
  assert.deepEqual(history.z, [[0, 0.25], [0, 1]])
})

test('asymmetric presets follow their specified imaginary-axis orientation', () => {
  const previous = [
    ['Burning Ship', '(|Re(z)| + i*|Im(z)|)^2 + c'],
    ['argument drift', 'z*z + 0.1*arg(z+c) + c'],
    ['Nebula Dragon(Buddhabrot)', 'rotate(c,n)*(z+1/z)'],
  ]
  // 数式が更新されたプリセットは、現在の定義を複素数演算で個別に確かめる。
  const updated = [
    ['z^2 rotated 90°', (z, c) => {
      const [real, imag] = mul(z, z)
      return add([-imag, real], c)
    }],
    ['Quartic Fold Mirror', (z, c) => {
      const [real, imag] = mul(z, z)
      const reflected = [Math.abs(real), -Math.abs(imag)]
      return add(mul(reflected, reflected), c)
    }],
    ['fract tiling', ([real, imag], [cr, ci]) => [
      real - Math.floor(real) + 2 * cr,
      imag - Math.floor(imag) + 2 * ci,
    ]],
  ]
  const probes = [
    [0.3, 0.4, -0.9, 0.22],
    [0.31, -0.33, 0.2, 0.7],
    [-0.81, 0.21, 0.4, -0.41],
    [-0.15, 0, -0.7, 0],
  ]
  const historical = previous.map(([label, expression]) => {
    const iterate = compileIterationFunction(expression)
    return [label, ([zr, zi], [cr, ci]) => {
      // 実軸上で atan2 の分岐が変わらないよう、旧座標変換と同じ減算を使う。
      const [real, screenY] = iterate(zr, 0 - zi, cr, 0 - ci, 3)
      return [real, 0 - screenY]
    }]
  })
  for (const [label, expected] of [...historical, ...updated]) {
    const preset = functionPresets.find((item) => item.label === label)
    assert.ok(preset, `Missing preset: ${label}`)
    const iterate = compileIterationFunction(preset.expr)
    for (const [zr, zi, cr, ci] of probes) {
      const [expectedReal, expectedImag] = expected([zr, zi], [cr, ci])
      const [real, imag] = iterate(zr, zi, cr, ci, 3)
      assert.ok(Math.hypot(real - expectedReal, imag - expectedImag) < 1e-12,
        `${label}: (${zr}, ${zi}), (${cr}, ${ci}) → [${real}, ${imag}], expected [${expectedReal}, ${expectedImag}]`)
    }
  }
})

test('ordinary CPU and Buddhabrot match independent complex arithmetic and escape classification', async () => {
  for (const [expr, oracle] of cases) {
    const renderer = new MandelbrotCustom({})
    renderer.compiledFunction = compileIterationFunction(expr)
    for (const orbit of await sample(expr, {}, oracle)) {
      let z = [0, 0]
      let escaped = false
      let insidePoints = 0
      for (let n = 0; n < 64; n++) {
        z = oracle(z, orbit.c)
        if (z[0] * z[0] + z[1] * z[1] > 16) {
          escaped = true
          break
        }
        insidePoints++
      }
      assert.equal(orbit.escaped, escaped, expr)
      assert.equal(orbit.length, insidePoints, expr)
      assert.equal(renderer.iterate(...orbit.c, 64, 16)[0] !== 2, escaped, expr)
    }
  }
})

test('iteration limits include exactly maxIter evaluations, including Julia', async () => {
  const renderer = new MandelbrotCustom({})
  renderer.compiledFunction = compileIterationFunction('z+i')
  renderer.juliaRe = renderer.juliaIm = 0
  for (const maxIter of [0, 1, 4, 5]) {
    const expected = maxIter >= 5
    assert.equal(renderer.iterate(0, 0, maxIter, 16)[0] !== 2, expected)
    assert.equal(renderer.juliaIterate(0, 0, maxIter, 16)[0] !== 2, expected)
    for (const orbit of await sample('z+i', { maxIter })) assert.equal(orbit.escaped, expected)
  }
})

test('Smooth preserves escape classification for custom/Julia formulas and all sampling modes', async () => {
  for (const fractalType of ['custom', 'julia-custom']) {
    for (const supersampling of [0, 2]) {
      for (const [expr, radius, escaped] of [
        ['c+i', 4, true],
        ['c+i', 8, false],
        ['0.5*i', 0.25, true],
      ]) {
        for (const smooth of [false, true]) {
          const result = await new MandelbrotCustom({ shouldStop: () => false }).process({
            w: 1,
            h: 1,
            frameWidth: 1,
            frameHeight: 1,
            xOffset: 0,
            yOffset: 0,
            frameTopLeft: [fxp.fromNumber(0), fxp.fromNumber(fractalType === 'custom' ? -5 : 0)],
            frameBottomRight: [fxp.fromNumber(0), fxp.fromNumber(fractalType === 'custom' ? -5 : 0)],
            maxIter: 16,
            fractalType,
            iterationFunction: expr,
            escapeRadius: radius,
            juliaRe: 0,
            juliaIm: 5,
            smooth,
            supersampling,
          })
          assert.equal(
            result.values[0] >= 4,
            escaped,
            `${fractalType}, ${expr}, R=${radius}, SS=${supersampling}, smooth=${smooth}`,
          )
        }
      }
    }
  }
})

test('NaN, Infinity and extreme values escape rather than becoming a different formula', async () => {
  for (const expr of ['exp(1000)*i+c', 'exp(1000)', '1e21+i', '1e20+i']) {
    const renderer = new MandelbrotCustom({})
    renderer.compiledFunction = compileIterationFunction(expr)
    assert.ok(renderer.iterate(0, 0, 4, 16)[0] >= 4, expr)
    for (const orbit of await sample(expr, { maxIter: 4 })) {
      assert.equal(orbit.escaped, true, expr)
      assert.equal(orbit.length, 0, expr)
    }
  }
})

test('initial points outside the escape radius produce no Buddhabrot hits', async () => {
  const renderer = new MandelbrotCustom({})
  renderer.z0Imag = 5
  renderer.compiledFunction = compileIterationFunction('0')
  assert.ok(renderer.iterate(0, 0, 4, 16)[0] !== 2)
  for (const orbit of await sample('0', { z0Imag: 5 })) {
    assert.equal(orbit.escaped, true)
    assert.equal(orbit.length, 0)
  }
})

test('fast escape checks retain component limits for very large escape radii', async () => {
  for (const [expr, escapeRadius, escaped] of [
    ['8e19+8e19*i', 2e20, false],
    ['1e20+i', 2e20, true],
    ['exp(1000)', Infinity, true],
    ['exp(1000)*i+c', Infinity, true],
    ['0.5*i', 0, true],
  ]) {
    const orbits = await sample(expr, { escapeRadius, maxIter: 1, samples: 1 })
    assert.equal(orbits.length, 1, expr)
    assert.equal(orbits[0].escaped, escaped, expr)
  }
})

test('Orbit overlay uses the same radius, iteration limit and invalid-value rules', () => {
  const source = readFileSync(new URL('../index.js', import.meta.url), 'utf8')
    .split('function _computeOrbitPoints(')[1]
    .split('function _getOrbitGradientColor(')[0]
  const orbit = vm.runInNewContext(`(function _computeOrbitPoints(${source})`)
  const bailoutSource = readFileSync(new URL('../index.js', import.meta.url), 'utf8')
    .split('function _getOrbitBailout(')[1]
    .split('/**')[0]
  const bailout = vm.runInNewContext(`(function _getOrbitBailout(${bailoutSource})`, { BAILOUT_SMOOTH: 128, isConvergenceIteration })
  assert.equal(bailout({ fractalType: 'custom', smooth: true, escapeRadius: 4 }), 16)
  assert.equal(bailout({ fractalType: 'julia-custom', smooth: true, escapeRadius: 0.25 }), 0.0625)
  assert.equal(bailout({ fractalType: 'custom', iterationFunction: 'converge(1, z/2, z, 0.25)', escapeRadius: 0.25 }), Infinity)
  for (const [expr, z0, limit, expected] of [
    ['z+i', 0, 4, false],
    ['z+i', 0, 5, true],
    ['0', 5, 4, true],
    ['exp(1000)*i+c', 0, 4, true],
    ['1e21+i', 0, 4, true],
  ]) {
    assert.equal(orbit(0, z0, 0, 0, compileIterationFunction(expr), null, limit, 16).escaped, expected, expr)
  }
})

test('convergence preserves the terminal point and composes with history and the iteration limit', async () => {
  const expr = 'converge(z+c, z/2, z-zDelay(1), 0.3)'
  const run = compileIterationFunction(expr)
  const history = { z: [] }
  assert.deepEqual(run(1, 0, 1, 0, 0, history), [2, 0])
  assert.deepEqual(run(2, 0, 1, 0, 1, history), [1, 0])
  assert.deepEqual(run(1, 0, 1, 0, 2, history), [0.5, 0])
  assert.deepEqual(run(0.5, 0, 1, 0, 3, history), [0.25, 0])
  assert.deepEqual(run(0.25, 0, 1, 0, 4, history), [0.25, 0, true])
  const renderer = new MandelbrotCustom({})
  renderer.compiledFunction = run
  renderer.z0Real = 1
  assert.equal(renderer.iterate(1, 0, 4, 16)[0], 2)
  assert.equal(renderer.iterate(1, 0, 5, 16)[0], 8)
  assert.equal(renderer.iterate(1, 0, 5, 1)[4], undefined)
  const orbits = await sample('converge(1, z/2, z, 0.25)', { escapeRadius: 0.1 })
  assert.ok(orbits.length > 0)
  assert.ok(orbits.every(({ escaped, length }) => escaped && length === 3))
  for (const invalid of ['converge(z,z,z)', 'converge(z,,z,z,1)', 'converge(z,z,z,1)+z', 'z+converge(z,z,z,1)']) {
    assert.throws(() => compileIterationFunction(invalid), invalid)
  }
})

function step(marked, direction = 1) {
  const start = marked.indexOf('▏')
  assert.notEqual(start, -1)
  const source = marked.replace('▏', '')
  const edit = stepIterationNumber(source, start, start, direction)
  return edit ? source.slice(0, edit.start) + edit.text + source.slice(edit.end) : null
}

test('整数と小数を最小の表記桁で増減する', () => {
  assert.equal(step('z^3▏ + 0.4*c'), 'z^4 + 0.4*c')
  assert.equal(step('z^3 + ▏0.4*c', -1), 'z^3 + 0.3*c')
  assert.equal(step('0.▏40'), '0.41')
  assert.equal(step('0.▏99'), '1.00')
  assert.equal(step('1.▏00', -1), '0.99')
  assert.equal(step('9007199254740992▏'), '9007199254740993')
})

test('負号、減算、科学表記を区別する', () => {
  assert.equal(step('(-0.▏1)'), '(0.0)')
  assert.equal(step('0.▏0', -1), '-0.1')
  assert.equal(step('z - 0.▏4'), 'z - 0.5')
  assert.equal(step('z * - 0.4▏'), 'z * - 0.3')
  assert.equal(step('z^(-.▏9)', -1), 'z^(-1.0)')
  assert.equal(step('|-0.▏4|'), '|-0.3|')
  assert.equal(step('z + 1.20E-▏3'), 'z + 1.21E-3')
  assert.equal(step('2▏i + c'), '3i + c')
})

test('識別子内の数字・式全体にまたがる選択・空白は変更しない', () => {
  assert.equal(step('abs▏2(z)'), null)
  assert.equal(step('3 + ▏  c'), null)
  assert.equal(step('z +\n▏  c'), null)
  assert.equal(stepIterationNumber('3 + 0.4', 0, 7, 1), null)
  assert.deepEqual(stepIterationNumber('3 + 0.4', 4, 7, -1), { start: 4, end: 7, text: '0.3' })
})

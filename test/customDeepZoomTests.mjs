import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import test from 'node:test'
import { borrowDeepGpuScratch } from '../customDeepGpuScratch.mjs'
import { CustomDeepZoom, canPerturbOnGpu, needsCustomDeepZoom } from '../customDeepZoom.mjs'
import { fixedFormula } from '../customFixedFormula.mjs'
import { fixedMath } from '../customFixedMath.mjs'
import { compileIterationFunction, getParsedIteration } from '../customFunctionParser.mjs'
import { fixedOverlayOrbit, orbitProjection } from '../customOrbitOverlay.mjs'
import { boundedInputLimit, buildBla, makeDelta, orbitStaysInside, perturbationProgram } from '../customPerturbation.mjs'
import { checkedQuadraticDigits, fixedQuadratic, foldedPrefix, quadraticAxes, quadraticShader } from '../customQuadraticGpu.mjs'
import { FixedOrbit } from '../deepReference.mjs'
import { functionPresets } from '../functionPresets.mjs'
import { compileIterationToWGSL } from '../wgslCompiler.mjs'
import { fromNumber, FxP, toNumber } from '../fxp.mjs'
import { MandelbrotCustom } from '../mandelbrotCustom.mjs'
import { fixedZoomFrame, renderCases } from './renderPerformanceBrowser.mjs'

const context = { shouldStop: () => false }
const renderer = new MandelbrotCustom(context)
const precision = 224
const unit = 1n << 224n
function scene(iterationFunction, x, y, zoom = 45) {
  const half = (2n * unit) / 10n ** BigInt(zoom)
  const corner = (sign) => [
    new FxP((BigInt(x * 100) * unit) / 100n + sign * half, precision),
    new FxP((-BigInt(y * 100) * unit) / 100n + sign * half, precision),
  ]
  return {
    fractalType: 'custom',
    iterationFunction,
    w: 8,
    h: 8,
    frameWidth: 8,
    frameHeight: 8,
    xOffset: 0,
    yOffset: 0,
    precision,
    frameTopLeft: corner(-1n),
    frameBottomRight: corner(1n),
    requiredPrecision: Math.ceil(zoom * Math.log2(10)) + 8,
    smooth: true,
    supersampling: 0,
    maxIter: 192,
    escapeRadius: 4,
  }
}

test('大きな整数の相殺で残る小さな係数を通常・固定小数点・摂動・WGSL で共有する', async () => {
  for (const [term, value] of [
    ['(64^10+4)-64^10', 4], ['64^10-(64^10+4)', -4], ['(64^5+4)-64^5', 4],
    ['9007199254740993-9007199254740992', 1], ['(64^5*64^5+4)-64^10', 4],
  ]) {
    const expr = `(${term})*z+c`
    assert.deepEqual(getParsedIteration(expr), getParsedIteration(`${value}*z+c`))
    assert.deepEqual(compileIterationToWGSL(expr), compileIterationToWGSL(`${value}*z+c`))
    assert.deepEqual([...compileIterationFunction(expr)(1, 2, 3, 4)], [value + 3, value * 2 + 4])
  }
  assert.match(getParsedIteration('((64^10+0.5)-64^10)*z+c').step, /complexSubtract/)
  const spec = renderCases['deep-integer-cancellation']
  for (const zoom of [13, 100]) {
    const task = { ...scene(spec.expression, 0, 0, zoom), w: 16, h: 10, frameWidth: 16, frameHeight: 10,
      maxIter: 256, ...(zoom === 100 ? fixedZoomFrame(spec, 16, 10, FxP) : { requiredPrecision: 60 }) }
    assert.ok(needsCustomDeepZoom(task))
    const expected = await renderer.process({ ...task, iterationFunction: '4*z+c', directOnly: true })
    assert.equal(expected.values.filter((n) => n === 2).length, 1)
    const actual = await renderer.process(task)
    for (const key of ['values', 'signs', 'smooth']) assert.deepEqual(actual[key], expected[key])
  }
})

test('回転を伴う縮小は最大特異値で判定し、拡大・不完全な参照・許容幅超過を除く', () => {
  const task = { ...scene('(0.65+0.6i)*z+c', 0.1, 0.12, 13), maxIter: 1000 }
  const deep = new CustomDeepZoom(task, context.shouldStop)
  const ref = deep.references[0]
  assert.ok(!ref.bla)
  let checks = 0
  const interrupted = Object.create(deep)
  interrupted.stopped = () => ++checks === 2
  assert.equal(orbitStaysInside(interrupted, ref), false)
  assert.ok(deep.allInside())
  assert.equal(orbitStaysInside(deep, ref, 1e-15), false)
  assert.equal(orbitStaysInside(deep, { ...ref, orbit: ref.orbit.slice(1) }), false)
  assert.equal(orbitStaysInside(deep, { ...ref, orbit: ref.orbit.with(50, [3.999, 0]) }), false)
  for (const expr of ['4*z+c', '0.5*z+0.1*zDelay(1)+c', 'iflt(Re(z),0,z*z+c,z*z-c)', '0.5*z+9000*c']) {
    const other = new CustomDeepZoom(scene(expr, 0, 0, 13), context.shouldStop)
    assert.equal(orbitStaysInside(other, other.references[0]), false, expr)
  }
})

test('GPU の近傍参照は同じ条件の非脱出判定に限定し、新しい中心として保存しない', () => {
  const task = scene('0.65*sin(z)+c', 0.1, 0.12, 13)
  const prepare = (opts) => new CustomDeepZoom({ ...task, ...opts }, context.shouldStop, true, undefined, true)
  const original = prepare({}).references[0]
  const moved = (bits) => {
    const shift = ([x, y]) => [new FxP(x.bigInt + (unit >> BigInt(bits)), precision), y]
    return { frameTopLeft: shift(task.frameTopLeft), frameBottomRight: shift(task.frameBottomRight) }
  }
  const next = prepare(moved(16))
  assert.equal(next.insideReference.orbit, original.orbit)
  assert.equal(next.references.length, 0)
  assert.equal(next.preparations.length, 1)
  for (const [i, opts] of [
    { readEscapeZ: true }, { recordOrbit: true }, { z0Real: 1 }, { escapeRadius: 8 }, { maxIter: 200 },
    { fractalType: 'julia-custom' }, { convergenceSupersampling: true }, moved(8), { precision: precision + 1 },
  ].entries()) {
    prepare({})
    const deep = prepare({ ...moved(17 + i), ...opts })
    assert.equal(deep.insideReference, undefined)
    assert.ok(deep.references[0])
  }
  // 旧中心だけが非脱出でも周辺が発散する場合は、その中心から再開しない。
  const growing = scene('((64^10+4)-64^10)*z+c', 0, 0, 13)
  assert.equal(prepare(growing).references[0].result[0], 2)
  const shift = ([x, y]) => [new FxP(x.bigInt + (unit >> 16n), precision), y]
  const shifted = prepare({ ...growing, frameTopLeft: shift(growing.frameTopLeft), frameBottomRight: shift(growing.frameBottomRight) })
  assert.equal(shifted.insideReference, undefined)
  assert.equal(shifted.references[0].result[0], 13)
})

test('深いズームで全プリセットの高精度評価が通常の反復規約に従う', async () => {
  for (const { expr } of functionPresets) {
    const { evaluate, math } = fixedFormula(expr, precision)
    const fn = compileIterationFunction(expr)
    const frame = { z: [0.3, 0.2].map(math.literal), c: [0.1, 0.4].map(math.literal), history: [] }
    const history = { z: [] }
    for (const n of [0, 1, 2]) {
      frame.n = n
      const expected = fn(0.3, 0.2, 0.1, 0.4, n, history)
      const actual = evaluate(frame)
      if (expected[2]) assert.equal(actual, null, expr)
      else
        for (let i = 0; i < 2; i++) {
          const value = Number(actual[i]) / Number(unit)
          assert.ok(
            Math.abs(value - expected[i]) < 1e-9 * Math.max(1, Math.abs(expected[i])),
            `${expr} ${value} ${expected[i]}`,
          )
        }
    }
    const task = { ...scene(expr, 0.1, 0.4), w: 2, h: 2, maxIter: 3 }
    const result = await renderer.process(task)
    assert.ok(
      result.values.every((v) => v >= 2),
      expr,
    )
  }
})

test('符号付き級数は2の冪を先に除いてもゼロ方向の丸めを保つ', () => {
  for (const bits of [128, 224, 1295]) {
    const math = fixedMath(bits), { unit, functions: f } = math
    const logTwo = math.log(2n * unit), halfPi = math.pi() / 2n
    for (const x of [0n, 1n, -1n, logTwo + 1n, -logTwo + 1n, -logTwo - 1n,
      halfPi, halfPi + 1n, halfPi - 1n, -halfPi - 1n, -5n * halfPi + 1n]) {
      const er = x % logTwo
      let term = unit, sum = unit
      for (let k = 1n; term; k++) {
        term = (term * er) / (k * unit)
        sum += term
      }
      assert.equal(math.exp(x), sum << (x / logTwo))
      const sr = x % halfPi, quadrant = Number(((x / halfPi) % 4n + 4n) % 4n)
      let sin = sr, cos = unit
      term = sr
      for (let k = 2n; term; k++) {
        term = (term * sr) / (unit * k)
        const signed = k % 4n >= 2n ? -term : term
        if (k % 2n === 0n) cos += signed
        else sin += signed
      }
      const pair = [[cos, sin], [-sin, cos], [-cos, -sin], [sin, -cos]][quadrant]
      assert.deepEqual([f['Math.cos'](x), f['Math.sin'](x)], pair)
      const z = [x, -unit / 3n]
      assert.deepEqual(f.complexTan(z), math.divide(f.complexSin(z), f.complexCos(z), true))
      assert.deepEqual(f.complexTanh(z), math.divide(f.complexSinh(z), f.complexCosh(z), true))
    }
  }
})

test('長い桁の指数・対数・三角関数は、桁を増やして足した級数と最下位の数桁まで合う', () => {
  const extra = 192n
  for (const bits of [384, 700, 1295, 2900]) {
    const math = fixedMath(bits, null, true), { unit, functions: f } = math, wide = unit << extra
    const close = (value, exact, name) => {
      const error = (value << extra) - exact
      assert.ok((error < 0n ? -error : error) < 16n << extra, `${bits} ${name}: ${Number(error >> extra)}`)
    }
    for (const x of [0n, 1n, -1n, unit / 3n, -unit / 3n, unit / 7919n, (unit * 69n) / 100n, -(unit * 69n) / 100n, unit >> BigInt(bits >> 1)]) {
      const r = x << extra
      let term = wide, even = wide, odd = 0n, cos = wide, sin = 0n
      for (let k = 1n; term; k++) {
        term = (term * r) / (wide * k)
        const sign = k % 4n >= 2n ? -1n : 1n
        if (k % 2n) {
          odd += term
          sin += sign * term
        } else {
          even += term
          cos += sign * term
        }
      }
      close(math.exp(x), even + odd, 'exp')
      close(f['Math.cosh'](x), even, 'cosh')
      close(f['Math.sinh'](x), odd, 'sinh')
      close(f['Math.cos'](x), cos, 'cos')
      close(f['Math.sin'](x), sin, 'sin')
      // 対数と偏角は、指数と三角関数の逆になる。
      close(math.log(math.exp(x)), r, 'log')
      close(f.complexArg([f['Math.cos'](x), f['Math.sin'](x)]), r, 'arg')
      assert.deepEqual([f['Math.sin'](-x), f['Math.sinh'](-x)], [-f['Math.sin'](x), -f['Math.sinh'](x)])
    }
    const eighth = f.complexArg([unit, unit])
    for (const [z, turn] of [[[-unit, unit], 3n], [[-unit, -unit], -3n], [[unit, -unit], -1n]]) close(f.complexArg(z), (eighth * turn) << extra, 'arg')
  }
})
test('掛け算を減らした式の計算は、桁を増やした計算と最下位の数桁まで合う', () => {
  for (const formula of ['z^2 + c', 'z^3 + c', '2.5*z^2 - 3*z + c', '0.1*z^2 + c', 'z^2/(1+0.2*z^2) + c', 'conj(z)^5 + c', 'c*z*(1-z)', 'z*exp(z) + z^2*exp(z) + c', 'sin(z)*cos(z) + c']) {
    for (const bits of [200, 1100]) {
      const { evaluate } = fixedFormula(formula, bits, null, true), { evaluate: fine } = fixedFormula(formula, bits + 128), one = 1n << BigInt(bits)
      // 続けて別の点を渡しても、前の点の値を使い回さない。
      for (const [x, y] of [[3n, -7n], [-5n, 2n], [0n, 4n], [6n, 0n], [-5n, -2n]]) {
        const z = [(one * x) / 9n, (one * y) / 9n], c = [one / 7n, -one / 3n], wide = (v) => v << 128n
        const value = evaluate({ z, c, n: 1, history: [] }), exact = fine({ z: z.map(wide), c: c.map(wide), n: 1, history: [] })
        value.forEach((v, k) => {
          const error = Number((wide(v) - exact[k]) >> 118n) / 1024
          assert.ok(Math.abs(error) < 256, `${formula} ${bits} ${x},${y}: ${error}`)
        })
      }
    }
  }
})
test('掛け算を減らした階乗とゼータは、旧来の丸めより正確になる', () => {
  const extra = 256
  for (const bits of [1024, 1760]) {
    const { math } = fixedFormula('zeta(z)+(z)!', bits, null, true), fine = fixedFormula('zeta(z)+(z)!', bits + extra).math
    for (const point of [['2.125', '0.3125'], ['-0.625', '0.21875'], ['-1.125', '-0.171875'], ['0.875', '0'], ['0', '0.3125']]) {
      for (const name of ['complexFactorial', 'complexZeta']) {
        const exact = fine.functions[name](point.map(fine.literal))
        math.functions[name](point.map(math.literal)).forEach((value, k) => {
          const error = Math.abs(Number(((value << BigInt(extra)) - exact[k]) >> BigInt(extra)))
          assert.ok(error < 2 ** 15, `${name} ${bits} ${point}: ${error}`)
        })
      }
    }
  }
})
test('双曲線関数は正負の指数を別々に計算したときと同じ桁で丸める', () => {
  for (const bits of [128, 397, 1295]) {
    const { unit, exp, log, functions } = fixedMath(bits)
    const ln2 = log(2n * unit)
    for (const k of [0, 1, bits, bits + 1, bits + 2, bits + 1024]) {
      for (const sign of [-1n, 1n]) {
        const x = sign * (BigInt(k) * ln2 + unit / 3n)
        assert.equal(functions['Math.cosh'](x), (exp(x) + exp(-x)) / 2n)
        assert.equal(functions['Math.sinh'](x), (exp(x) - exp(-x)) / 2n)
      }
    }
    assert.throws(() => functions['Math.sinh'](-BigInt(bits + 1026) * ln2), RangeError)
  }
})

test('固定小数点の変換は符号と2進桁境界の丸めを維持する', () => {
  const reference = (value, scale) => {
    const magnitude = value < 0n ? -value : value
    const leading = Math.max(0, magnitude.toString(2).length - 513)
    // 冪だけが倍精度の範囲を下回る場合も、表せる積は 0 にしない。
    const exponent = leading - scale
    return Number(value >> BigInt(leading)) * 2 ** Math.max(-1000, exponent) * 2 ** Math.min(0, exponent + 1000)
  }
  for (const size of [0, 1, 53, 54, 511, 512, 513, 514, 1023, 1024, 1162, 1661, 4096]) {
    const power = 1n << BigInt(size)
    const half = power >> 53n
    for (const value of [power - 1n, power, power + 1n, power + half - 1n, power + half, power + half + 1n]) {
      for (const sign of [1n, -1n]) {
        for (const scale of [-2048, 0, size - 1024, size, size + 1022, size + 1074, size + 1075]) {
          assert.ok(Object.is(toNumber(sign * value, scale), reference(sign * value, scale)))
        }
      }
    }
  }
})

test('画素座標の再利用はタイル位置、標本の丸め、虚数軸の符号を維持する', () => {
  const inner = scene('z*z+c+0.01*n', 0.12, -0.48)
  for (const supersampling of [0, 2, 8, 32]) {
    for (const xOffset of [-13, 0, 11]) {
      const task = { ...inner, xOffset, yOffset: -7, w: 53, h: 37, frameWidth: 77, frameHeight: 59, supersampling, precision: 1220, requiredPrecision: 1160 }
      const deep = new CustomDeepZoom({ ...task, directOnly: true }, context.shouldStop)
      const denominator = 2 * (supersampling || 1)
      const d = BigInt(denominator)
      const [x0,y0] = task.frameTopLeft.map(v => v.withScale(deep.precision).bigInt)
      const [x1,y1] = task.frameBottomRight.map(v => v.withScale(deep.precision).bigInt)
      const points = [[0,0], [11.25, 12.75], [3 / 16, 12.75], [37.5, -0.5], [51.96875, 35.03125]]
      for (const [x, y] of [...points, ...points, ...points.slice().reverse()]) {
        assert.deepEqual(deep.coordinate(x, y), [
          x0 + (x1 - x0) * BigInt(Math.round((x + xOffset) * denominator)) / (77n * d),
          -y0 + (y0 - y1) * BigInt(Math.round((y - 7) * denominator)) / (59n * d),
        ])
      }
      assert.ok(deep.coordinateCache.every((axis) => axis.size > 0))
    }
  }
})

test('高精度の平方根は軸上と完全平方の前後を厳密に切り捨てる', () => {
  const { magnitude } = fixedMath(256)
  for (const size of [1, 23, 63, 64, 65, 127, 128, 256, 661, 1153]) {
    const k = (1n << BigInt(size)) + 1n
    assert.equal(magnitude([3n * k, 4n * k]), 5n * k)
    assert.equal(magnitude([0n, -k]), k)
    assert.equal(magnitude([-k, 0n]), k)
    for (const offset of [-1n, 1n]) {
      const x = 3n * k, y = 4n * k + offset
      const squared = x * x + y * y
      const root = magnitude([x, -y])
      assert.ok(root * root <= squared && squared < (root + 1n) ** 2n)
    }
  }
})

test('階乗は係数表の再利用後も全桁を保ち、ゼータは項数切り替え後も丸め誤差の範囲で正しい', () => {
  const references = new Map([
    [128, '4b33cb92dc56aa8895c4e02886284e19fc4a13217eeda007c774857df6a0bcaf'],
    [1024, 'a82b5688221194dea5a77e7cbde959d1c8e793202a13b5e53da08803ddc57808'],
    [1300, '385ef6a87fc6453034e0c7aa8c764c028870f429fd016090b66e0514164b8849'],
    [1760, '1a084e09d01195e014a3c8ab893abaec05d36e39aaf0408a81aa19577a21c55f'],
  ])
  const extra = 256
  // 正・反射側、軸付近、旧 256 項の前後と、キャッシュ上限外を含む。
  for (const bits of [128, 1024, 1300, 1760, 128]) {
    const { math } = fixedFormula('zeta(z)+(z)!', bits), fine = fixedFormula('zeta(z)', bits + extra).math
    const values = []
    for (const point of [['2.125', '0.3125'], ['-0.625', '0.21875'], ['-1.125', '-0.171875'], ['0.875', '0'], ['0', '0.3125']]) {
      values.push(...math.functions.complexFactorial(point.map(math.literal)))
      // 項ごとの丸めは項数に比例して積み重なる。桁を増やした値との差を、最下位の桁を単位に調べる。
      const exact = fine.functions.complexZeta(point.map(fine.literal))
      math.functions.complexZeta(point.map(math.literal)).forEach((value, k) => {
        const error = Math.abs(Number(((value << BigInt(extra)) - exact[k]) >> BigInt(extra)))
        assert.ok(error < 2 ** 18, `${bits} ${point}: ${error}`)
      })
    }
    assert.equal(createHash('sha256').update(values.join(',')).digest('hex'), references.get(bits))
  }
})

test('ゼータの実軸と虚軸の再利用は下位ビット、符号、項数を区別する', () => {
  const { functions, unit } = fixedFormula('zeta(z)', 128).math
  const h = 1n << 80n
  for (const x of [0n, h, -h, 1n, 0n]) {
    for (const y of [0n, h, -h, 1n, 0n]) {
      const s = [2n * unit + x, unit + y]
      const fresh = fixedFormula('zeta(z)', 128).math.functions.complexZeta(s)
      assert.deepEqual(functions.complexZeta(s), fresh)
    }
  }
})

test('履歴と局所モデルの差分上限は脱出・未完了・座標依存の添字に適用しない', () => {
  const formula = 'z*z+0.1*zDelay(n/2)+c'
  assert.deepEqual(perturbationProgram(formula).disk, { quadratic: 1, linear: 0.1, parameter: 1, offset: 0 })
  for (const expr of ['z+zDelay(1)', 'zAt(Re(c))*0.1+c', 'sin(z)+0.1*zAt(2)', '0.2*zDelay(n)+n*c']) {
    assert.equal(perturbationProgram(expr).disk, null, expr)
  }
  for (const expr of [formula, '0.5*z+0.125*zAt(n/2)+c', '0.3*zeta(z+2)+c']) {
    const deep = new CustomDeepZoom({ ...scene(expr, expr.includes('zeta') ? -0.3 : 0.1, 0.4), localOnly: true }, context.shouldStop, true)
    const ref = deep.references[0]
    assert.ok(boundedInputLimit(deep, ref, 0.001) > Math.abs(deep.scaledStep[0]) * 8, expr)
    assert.equal(boundedInputLimit(deep, { ...ref, result: [4] }, 0.001), 0)
    assert.equal(boundedInputLimit(deep, { ...ref, orbit: ref.orbit.slice(1) }, 0.001), 0)
    assert.equal(boundedInputLimit(deep, { ...ref, orbit: ref.orbit.with(1, [3.9999, 0]) }, 0.001), 0)
  }
})

test('深い分岐式は固定初期値での等号を許し、画素依存の等号や変位の拡大を除外する', () => {
  const sine = 'iflt(Re(z),0,0.2*sin(z)+c,0.4*sin(z)+c)'
  const check = (expr, x, extra = {}, zoom = 45) => {
    const task = { ...scene(expr, x, 0.4, zoom), ...extra }
    const deep = new CustomDeepZoom(task, context.shouldStop, true)
    return boundedInputLimit(deep, deep.references[0], 0.001)
  }
  assert.ok(check(sine, 0.1) > 0)
  assert.ok(check(sine, -0.1) > 0)
  assert.equal(check(sine, 0.1, {}, 6), 0)
  assert.equal(check(sine, 0, { fractalType: 'julia-custom', juliaRe: 0.1, juliaIm: 0.4 }), 0)
  assert.equal(check('iflt(Re(c),1,5,0)', 1), 0)
  assert.equal(check('iflt(Re(z),0,0.2*z+c,0.4*z+c)', 0), 0)
  assert.equal(check('iflt(Re(c),0,z+c,0.2*z+c)', 0.1), 0)
  assert.equal(check('iflt(Re(c),0,0.2*z+c,5*c)', 1), 0)
  assert.equal(perturbationProgram('iflt(Re(c),0,0.2*tan(z)+c,c)').branchBound, false)
})

test('主参照は同じ固定座標で再利用し、BLAの幅や比較値の条件は別に扱う', () => {
  const source = 'iflt(Re(z),0,0.4*z+c+0.01*sin(c),0.5*z+c+0.01*sin(c))+0.000001*n'
  const task = { ...scene(source, 0.1, 0.4), maxIter: 93 }
  const prepare = (overrides = {}, stop = context.shouldStop, gpu = true, record) =>
    new CustomDeepZoom({ ...task, ...overrides }, stop, gpu, record)
  const first = prepare()
  const a = first.references[0]
  assert.ok(a.orbit.testParts.length)
  const options = { smooth: false, recordOrbit: true, xOffset: 1, w: task.w - 2 }
  const second = prepare(options).references[0]
  assert.equal(second.orbit, a.orbit)
  assert.notEqual(second.x, a.x)
  assert.equal(second.bla, null)
  const shift = (edge, by) => [new FxP(edge[0].bigInt + by, precision), edge[1]]
  const analytical = { ...task, iterationFunction: '0.45*sin(z)+c', maxIter: 96 }
  const narrow = new CustomDeepZoom(analytical, context.shouldStop, true)
  const extra = (task.frameBottomRight[0].bigInt - task.frameTopLeft[0].bigInt) / 2n
  const wider = new CustomDeepZoom({ ...analytical, frameTopLeft: shift(task.frameTopLeft, -extra),
    frameBottomRight: shift(task.frameBottomRight, extra) }, context.shouldStop, true)
  assert.equal(wider.references[0].orbit, narrow.references[0].orbit)
  assert.ok(wider.references[0].bla.length)
  assert.notEqual(wider.references[0].bla, narrow.references[0].bla)
  assert.deepEqual(wider.references[0].bla, buildBla(wider.program, wider.references[0].orbit,
    wider.references[0].c, wider.blaBound(), wider.bailout))
  prepare()
  for (const different of [
    { frameTopLeft: shift(task.frameTopLeft, 1n), frameBottomRight: shift(task.frameBottomRight, 1n) },
    { maxIter: 94 },
    { escapeRadius: 4.1 },
    { z0: [0.001, 0] },
    { precision: precision + 1 },
  ]) assert.notEqual(prepare(different).references[0].orbit, a.orbit)
  const cpu = prepare({}, context.shouldStop, false).references[0].orbit
  assert.ok(cpu.tests.length)
  assert.equal(cpu.testParts.length, 0)
  let checks = 0
  // Worker の通知は間引かれるため、観測した一度だけ true を返す場合も記録しない。
  const aborted = prepare({ maxIter: 98 }, () => ++checks === 1).references[0].orbit
  assert.equal(aborted.length, 1)
  const complete = prepare({ maxIter: 98 }).references[0].orbit
  assert.equal(complete.length, 99)
  assert.notEqual(complete, aborted)
  const points = []
  const recording = prepare(options, context.shouldStop, true, (n, re, im, z) => points.push([n, re, im, z]))
  const expected = []
  const result = recording.direct(second.x, second.y, null, (n, re, im, z) => expected.push([n, re, im, z]))
  assert.deepEqual(points, expected)
  assert.deepEqual(recording.references[0].result, result)
  assert.notEqual(recording.references[0].orbit, second.orbit)
})

test('途中再開に依存する数値局所モデルを軌道色へ再利用しない', () => {
  const task = { ...scene('iflt(Re(z),0.25,0.5*z+c,0.1*zeta(z+2))', 0.25, 0), localOnly: true }
  const normal = new CustomDeepZoom(task, context.shouldStop, true)
  assert.ok(normal.program.local)
  assert.equal(normal.references[0].steps.length, 1)
  const again = new CustomDeepZoom(task, context.shouldStop, true)
  assert.equal(again.references[0].steps, normal.references[0].steps)
  assert.equal(new CustomDeepZoom({ ...task, recordOrbit: true }, context.shouldStop, true).references.length, 0)
})

test('高コスト項の再利用はcを固定値で照合し、分岐の記録・履歴・局所変数を省かない', () => {
  const a = fixedFormula('iflt(Re(z),0,sin(c),cos(c))+0.01*sin(zDelay(n/2))+0.02*sin(n/3)', 300)
  const { math } = a
  const opts = [0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2]
  const c = ['0.2', '0.4'].map(math.literal)
  const history = []
  for (const [n, offset] of opts.entries()) {
    const z = [math.literal(n % 2 === 0 ? 0.1 : -0.1), 0n]
    const frame = { c: [c[0] + BigInt(offset), c[1]], z, n, path: '', history }
    const [x, y] = a.evaluate(frame)
    const d = math.functions[z[0] < 0n ? 'complexSin' : 'complexCos'](frame.c)
    const zh = n > 0 ? history[n - Math.floor(n / 2)] : z
    const expected = math.add(math.add(d, math.product([math.literal(0.01), 0n], math.functions.complexSin(zh))),
      math.product([math.literal(0.02), 0n], math.functions.complexSin(math.divide(math.real(n), math.real(3), true))))
    assert.deepEqual([x, y], expected)
    assert.equal(frame.path, z[0] < 0n ? 'L' : 'R')
  }
  const local = fixedFormula('let(k,z,sin(k))+sin(c)', 300)
  for (const x of [0.1, 0.2, -0.1]) {
    const z = [math.literal(x), 0n]
    assert.deepEqual(local.evaluate({ c, z, n: 0, history: [] }),
      math.add(math.functions.complexSin(z), math.functions.complexSin(c)))
  }
})

test('固定小数点の脱出判定は内接・外接の境界と符号にかかわらず厳密', () => {
  for (const escapeRadius of [0, 4, 4.1, -4, 1e20]) {
    const deep = new CustomDeepZoom({ ...scene('c', 0, 0), escapeRadius, directOnly: true }, context.shouldStop)
    const { abs, literal } = fixedMath(deep.precision)
    const r = abs(literal(escapeRadius)), inner = (181n * r) >> 8n
    const points = [0n, 1n, r - 1n, r, r + 1n, inner - 1n, inner, inner + 1n]
    for (const x of [...points, ...points.map(v => -v)])
      for (const y of [...points, ...points.map(v => -v)])
        assert.equal(deep.fixedEscapes(x, y), x * x + y * y > r * r)
  }
})

test('記録しないCPU補正の終点は脱出・飽和・収束でも軌道を記録した場合と一致する', () => {
  const newton = functionPresets.find(p => p.label === 'Newton · Cube Roots of Unity').expr
  for (const [formula, x, y, radius] of [
    ['c', 4, 0, 4],
    ['c', 0, 5, 4],
    ['1e20+c', 0, 0, 4],
    ['0.5*z+c+0.125*zDelay(n/2)', 0.1, 0.4, 4],
    ['iflt(Re(z),0,0.5*z+c,0.3*z+c)', 0.1, 0.4, 4],
    [newton, 0.71, 0.32, 4],
  ]) {
    const deep = new CustomDeepZoom({ ...scene(formula, x, y), escapeRadius: radius, directOnly: true }, context.shouldStop)
    for (const [px, py] of [[0, 0], [2, 3], [4, 4], [7, 5]]) {
      const orbit = [], traced = []
      const values = deep.direct(px, py, orbit, (n, re, im) => { traced[n] = [re, im] })
      assert.deepEqual(deep.direct(px, py), values, formula)
      assert.deepEqual(traced, orbit, formula)
    }
  }
  const deep = new CustomDeepZoom({ ...scene('0.5*z+0*n', 0, 0), directOnly: true }, context.shouldStop)
  const number = deep.number.bind(deep)
  let conversions = 0
  deep.number = value => { conversions++; return number(value) }
  assert.equal(deep.direct(4, 4)[0], 2)
  assert.equal(conversions, 2)
})

test('深い収束域の境界では不完全なGPU局所モデルを採用しない', () => {
  const newton = functionPresets.find(p => p.label === 'Newton · Cube Roots of Unity').expr
  const task = {
    ...scene(newton, 0, 0),
    w: 377, h: 440, frameWidth: 377, frameHeight: 440,
    frameTopLeft: [1710304419504946914650327n, -891288317083742499296119n].map(v => new FxP(v, 84)),
    frameBottomRight: [1710311893187795736833703n, -891279594483070133883161n].map(v => new FxP(v, 84)),
    precision: 84, requiredPrecision: 36, maxIter: 1000, localOnly: true,
  }
  assert.ok(needsCustomDeepZoom(task, true))
  const deep = new CustomDeepZoom(task, context.shouldStop, true)
  assert.equal(deep.allowResume, false)
  assert.equal(deep.references.length, 0)
  const interior = new CustomDeepZoom({ ...scene(newton, 0.71, 0.32), localOnly: true }, context.shouldStop, true)
  assert.ok(interior.references[0]?.converged)
})

test('自動生成した摂動と一次近似を高精度の画素別反復と比較する', async () => {
  for (const [formula, x, y] of [
    ['z^2+2*c', 0, 0.5],
    ['conj(z)^2+c', -2, 0],
    ['z*z+c*c-1', 0, 1],
    ['z^3+3*z+c', 0, 0],
    ['(|Re(z)| - i*|Im(z)|)^2 + c', -2, 0],
    ['z*z+c/(1+abs2(z))', 0, 1],
    ['sin(z)+c', 0.3, 0.1],
  ]) {
    for (const [smooth, supersampling] of [
      [true, 0],
      [false, 0],
      [true, 2],
    ]) {
      const task = { ...scene(formula, x, y), smooth, supersampling }
      const deep = new CustomDeepZoom(task, context.shouldStop)
      assert.ok(deep.program, formula)
      if (!formula.includes('Re(')) assert.ok(deep.references[0].bla?.length >= 8, formula)
      const expected = renderer.renderDeepSamples(task, (px, py) => deep.direct(px, py))
      const actual = await renderer.process(task)
      for (const key of ['values', 'signs', 'smooth']) assert.deepEqual(actual[key], expected[key], `${formula} ${key}`)
    }
  }
})

test('一次近似は同じ作業領域から独立した行列を保ち、折り返しをまたがない', () => {
  const limit = 32, bound = 1e-25, c = [0.1, -0.2]
  const orbit = [[0, 0]]
  for (let n = 0; n < limit; n++) orbit.push(orbit[n].map((v, i) => 0.5 * v + c[i]))
  const first = buildBla(perturbationProgram('0.5*z+c'), orbit, c, bound, 16)
  const dz = 2 ** -limit, dc = 2 * (1 - dz)
  assert.equal(first.length, limit)
  assert.deepEqual(first.matrix, [dz, 0, dc, 0, 0, dz, 0, dc])

  const folded = new CustomDeepZoom(scene('(Re(z) - i*|Im(z)|)^2 + c', 0.1, 0.2), context.shouldStop, true)
  const fold = folded.references[0].bla
  assert.equal(fold?.length, 0)
  assert.ok(fold?.blocks[1]?.length >= 8)
  assert.deepEqual(first.matrix, [dz, 0, dc, 0, 0, dz, 0, dc])
})

test('完全一致の参照周期は出力軌道とBLAを保ち、非自律の式と記録には適用しない', () => {
  for (const [formula, reusable] of [
    ['0.25*z+c', true],
    ['-z+c', true],
    ['z+0.002*n', false],
    ['0.5*z+c+0.05*zDelay(2)', false],
    ['iflt(Re(z),0,0.5*z+c,0.25*z+c)', false],
    ['4.1+c', false],
    ['1e20+c', false],
  ]) {
    const task = { ...scene(formula, 0.1, 0.2), maxIter: 512 }
    const deep = new CustomDeepZoom(task, context.shouldStop, true)
    const full = new CustomDeepZoom({ ...task, recordOrbit: true }, context.shouldStop, true)
    const evaluate = deep.evaluate
    let calls = 0
    deep.evaluate = data => { calls++; return evaluate(data) }
    deep.addReference(4, 4)
    const a = deep.references[0], b = full.references[0]
    assert.deepEqual(a.orbit, b.orbit, formula)
    assert.deepEqual(a.result, b.result, formula)
    assert.deepEqual(a.bla, buildBla(deep.program, b.orbit, b.c, deep.bound, deep.bailout), formula)
    if (reusable) assert.ok(calls < task.maxIter / 2, formula)
    else assert.equal(calls, b.orbit.length - 1, formula)

    if (!reusable) continue
    const visited = []
    calls = 0
    deep.direct(4, 4, [], n => visited.push(n))
    assert.equal(calls, task.maxIter, formula)
    assert.deepEqual(visited, Array.from({ length: task.maxIter + 1 }, (_, i) => i), formula)
  }
})

test('参照軌道の周期の複製中にも停止を確認する', () => {
  const task = { ...scene('-z+c', 0.1, 0.2), maxIter: 1024 }
  let checks = 0
  const deep = new CustomDeepZoom(task, () => ++checks >= 3, true)
  assert.equal(deep.references[0].orbit.length, 257)
})

test('分岐と履歴式の固定小数点計算で Float64 以下の画素差を保持する', async () => {
  const task = scene('iflt(Re(c), 1, 5, zDelay(1))', 1, 0)
  assert.equal(canPerturbOnGpu({ ...task, max_iter: 192 }), true)
  const result = await renderer.process(task)
  assert.deepEqual(Array.from(result.values.slice(0, 8)), [4, 4, 4, 4, 2, 2, 2, 2])
  assert.equal(needsCustomDeepZoom({ ...task, requiredPrecision: 25 }), false)
  for (const option of [{ trapSpec: {} }, { periodRotation: 0 }, { fractalType: 'julia-custom' }]) {
    assert.equal(needsCustomDeepZoom({ ...task, ...option }), true)
  }
})

test('参照点が先に発散した後は別の参照点で続行する', () => {
  const task = scene('z^2+2*c', -1, 0, 24)
  const deep = new CustomDeepZoom(task, context.shouldStop)
  deep.references.length = 0
  deep.addReference(0, 4)
  assert.ok(deep.references[0].orbit.length < task.maxIter)
  assert.deepEqual(deep.sample(4, 4), [2, 0, 0, 0])
  assert.equal(deep.references.length, 2)
})

test('自動生成した非線形差分を全対応プリセットの通常計算と照合する', () => {
  const z = [0.32, -0.41],
    c = [-0.14, 0.27],
    dz = [-0.55, 0.12],
    dc = [0.13, -0.1]
  for (const { expr } of functionPresets) {
    const program = perturbationProgram(expr)
    if (!program) continue
    const fn = compileIterationFunction(expr)
    const initial = [...fn(...z, ...c, 3)]
    const expected = fn(z[0] + dz[0], z[1] + dz[1], c[0] + dc[0], c[1] + dc[1], 3)
    const delta = makeDelta(program)(z, c, dz, dc, 3)
    for (let i = 0; i < 2; i++)
      assert.ok(
        Math.abs(initial[i] + delta[i] - expected[i]) < 1e-9 * Math.max(1, Math.abs(expected[i]), Math.abs(initial[i])),
        expr,
      )
  }
})

test('折り返し後に BLA を再開し、サブタイルの画素位置と初期値を維持する', async () => {
  const task = { ...scene('fold(z)^2+c', 0.2, 0.1), maxIter: 64 }
  const deep = new CustomDeepZoom(task, context.shouldStop)
  assert.equal(deep.references[0].bla.length, 0)
  assert.ok(deep.references[0].bla.blocks[1].length >= 8)
  for (const z0Components of ['both', 'real', 'imag', 'none']) {
    const tile = { ...scene('z^2+2*c', 0, 0.5), z0Components, xOffset: 3, yOffset: 1, w: 4, h: 6, supersampling: 2 }
    const direct = new CustomDeepZoom(tile, context.shouldStop)
    const expected = renderer.renderDeepSamples(tile, (x, y) => direct.direct(x, y))
    const actual = await renderer.process(tile)
    for (const key of ['values', 'signs', 'smooth']) assert.deepEqual(actual[key], expected[key])
  }
})

test('倍精度の指数範囲外の画素差も固定小数点で保持する', async () => {
  const precision = 1300
  const unit = 1n << 1300n
  const half = unit / 10n ** 350n
  const edge = (sign) => [new FxP(unit + sign * half, precision), new FxP(sign * half, precision)]
  const task = {
    ...scene('iflt(Re(c),1,5,0)', 1, 0),
    precision,
    requiredPrecision: 1170,
    frameTopLeft: edge(-1n),
    frameBottomRight: edge(1n),
  }
  const result = await renderer.process(task)
  assert.deepEqual(Array.from(result.values.slice(0, 8)), [4, 4, 4, 4, 2, 2, 2, 2])
})

test('Julia の固定成分は主画像の下位ビットを保ち、未固定成分は画素座標に従う', async () => {
  const juliaFixed = [new FxP(unit - 1n, precision), new FxP(-unit, precision)].map((v) => v.toJSON())
  for (const juliaComponents of ['both', 'real', 'imag']) {
    const task = { ...scene('iflt(Re(c),1,5,0)', 1, 0), fractalType: 'julia-custom', juliaFixed, juliaComponents }
    const deep = new CustomDeepZoom(task, context.shouldStop)
    const { c, z } = deep.frame(4, 4)
    assert.equal(c[1], juliaComponents === 'real' ? z[1] : 1n << BigInt(deep.precision))
    const { values } = await renderer.process(task)
    assert.deepEqual(
      Array.from(values.slice(0, 8)),
      juliaComponents === 'imag' ? [4, 4, 4, 4, 2, 2, 2, 2] : Array(8).fill(4),
    )
  }
})

test('軌道トラップと周期ラベルに分岐前後の画素差を反映する', async () => {
  const task = { ...scene('iflt(Re(c),1,5,0.25)', 1, 0), maxIter: 64, supersampling: 2 }
  const trapSpec = { mode: 'distance_closest', shape: 'ring', size: 0.5 }
  const { otData } = await renderer.process({ ...task, trapSpec })
  assert.notEqual(otData[3], otData[4])
  const { orbitPeriods } = await renderer.process({ ...task, periodRotation: 0, showPeriodLabels: true })
  assert.deepEqual(Array.from(orbitPeriods.slice(0, 8)), [0, 0, 0, 0, 1, 1, 1, 1])
})

test('履歴と分岐を差分として扱い、条件をまたぐ区間の BLA を無効にする', () => {
  const task = scene('z^2+c+0.1*zDelay(1)+0.01*zAt(2)', 0.1, 0.4)
  const deep = new CustomDeepZoom(task, context.shouldStop)
  assert.ok(deep.program.history)
  assert.ok(!deep.references[0].bla?.length)
  assert.deepEqual(deep.sample(3, 4), deep.direct(3, 4))
  const branch = new CustomDeepZoom(scene('iflt(Re(c),1,5,0)', 1, 0), context.shouldStop)
  assert.equal(branch.program.comparisons, 1)
  assert.equal(branch.references[0].bla, null)
  assert.notEqual(branch.sample(3, 4)[0], branch.sample(4, 4)[0])
  assert.equal(canPerturbOnGpu({ ...task, requiredPrecision: 512 }), true)
  assert.equal(canPerturbOnGpu({ ...task, requiredPrecision: 1500 }), true)
})

test('深いズームの軌道表示で画面を横切る線・ピン・Julia の位置を保つ', () => {
  const zoom = new FxP(unit << 150n, precision)
  const center = [new FxP(unit, precision), new FxP(0n, precision)]
  const point = [new FxP(unit + (unit >> 156n), precision), new FxP(unit >> 156n, precision)]
  const view = { zoom, center }
  const projection = orbitProjection(view, { width: 1024, height: 512 }, 512, 256)
  assert.deepEqual(projection.marker(point), [258, 130])
  const far = 1n << 1200n
  assert.deepEqual(projection.segment([-far, -far], [far, far]), [-8, -8, 264, 264])
  assert.equal(projection.segment([far, 0n], [far, 1n]), null)
  for (const fractalType of ['custom', 'julia-custom']) {
    const renderer = { fractalType, iterationFunction: fractalType === 'custom' ? 'c' : 'z', max_iter: 4 }
    const { orbit, escaped } = fixedOverlayOrbit(renderer, point, projection, [0, 0], 16)
    assert.equal(escaped, false)
    assert.deepEqual(projection.screen(...orbit[1]), [258, 130])
  }
})

test('軌道が十分近いときだけ集計を共有し、画素ごとの高精度計算に一致する', async () => {
  const trapSpec = { mode: 'distance_closest', shape: 'ring', size: 0.5 }
  for (const mode of [{ trapSpec }, { periodRotation: 0, showPeriodLabels: true }]) {
    const task = { ...scene('z*z+c', -1, 0), ...mode, supersampling: 2, maxIter: 64 }
    const deep = new CustomDeepZoom(task, context.shouldStop)
    assert.equal(deep.sharedOrbit().length, 65)
    const actual = await renderer.process(task)
    const expected = await renderer.process({ ...task, directOnly: true })
    for (const key of mode.trapSpec ? ['values', 'signs', 'smooth', 'otData'] : ['rgba', 'orbitPeriods']) {
      assert.deepEqual(actual[key], expected[key], key)
    }
    const boundary = new CustomDeepZoom({ ...scene('z*z+c', -2, 0), ...mode }, context.shouldStop)
    assert.equal(boundary.sharedOrbit(), null)
  }
})

test('局所モデルは高い反復上限でも早期に脱出する式を受け付ける', () => {
  const task = { ...scene('exp(z)+c', 2, 0), maxIter: 100000 }
  assert.ok(canPerturbOnGpu(task))
  const deep = new CustomDeepZoom(task, context.shouldStop)
  assert.ok(deep.references[0].orbit.length < 10)
  assert.equal(deep.sample(1, 1)[0], deep.direct(1, 1)[0])
})

test('二次式と実数倍の合成で中間値と返却済みの結果を保持する', () => {
  const fn = compileIterationFunction('z*z+c-0.1*sin(z)')
  const a = fn(0.375, -0.75, 1, -1, 1)
  const b = fn(0, 1, 0, 0, 2)
  assert.deepEqual(a, [
    0.375 ** 2 - 0.75 ** 2 + 1 - 0.1 * Math.sin(0.375) * Math.cosh(-0.75),
    -2 * 0.375 * 0.75 - 1 - 0.1 * Math.cos(0.375) * Math.sinh(-0.75),
  ])
  assert.deepEqual(b, [-1, -0.1 * Math.sinh(1)])
})

test('二次式の定数項は z、反復番号、履歴に依存する場合は固定しない', () => {
  for (const formula of ['z^2+2*c', 'z*z+c*c-1', 'z^2+sin(c)']) {
    assert.equal(perturbationProgram(formula).parameterQuadratic, true, formula)
  }
  for (const formula of ['z^2+2*z', 'z^2+sin(n*c)', 'z^2+c+zDelay(1)', 'z^2+sin(z)']) {
    assert.equal(perturbationProgram(formula).parameterQuadratic, false, formula)
  }
})

test('小さい整数倍の c だけを高精度 GPU の二次式として扱う', () => {
  for (const [formula, multiple] of [['z^2+2*c', 2], ['z*z-c*3', -3], ['8*c+z^2', 8],
    ['z^2+2.5*c', 0], ['z^2+9*c', 0], ['z^2+c*c', 0], ['(z^2+c)+2*c', 0], ['z^2+2*Re(c)', 0]]) {
    const deep = new CustomDeepZoom(scene(formula, 0, 0.5), context.shouldStop, true)
    assert.equal(deep.program.parameterMultiple, multiple, formula)
    assert.equal(fixedQuadratic(deep), null, formula)
    assert.equal(fixedQuadratic(deep, true)?.multiple ?? 0, multiple, formula)
  }
})

test('動的な履歴と入れ子の分岐で高精度の直接評価に一致する', async () => {
  for (const formula of ['z*z+c+0.1*zDelay(n/2)', 'zAt(n-1)+c', 'iflt(Re(c),1,iflt(Im(c),0,5,6),0)']) {
    const task = { ...scene(formula, 1, 0), maxIter: 32 }
    const deep = new CustomDeepZoom(task, context.shouldStop, true)
    assert.ok(deep.program)
    const expected = await renderer.process({ ...task, directOnly: true })
    const actual = await renderer.process(task)
    for (const key of ['values', 'signs', 'smooth']) assert.deepEqual(actual[key], expected[key], formula)
    if (deep.program.dynamic) {
      for (const maxIter of [2048, 2049, 3000]) {
        const long = { ...task, maxIter }
        assert.ok(canPerturbOnGpu(long))
        const gpu = new CustomDeepZoom(long, context.shouldStop, true)
        assert.equal(gpu.bufferedHistory, maxIter > 2048)
        assert.equal(gpu.historySize, maxIter > 2048 ? 0 : 2048)
      }
    }
  }
})

test('参照点の実部が丸めで分岐境界に重なる場合も比較値を保持する', () => {
  const task = scene('iflt(Re(c),1,5,0)', 1, 0)
  const deep = new CustomDeepZoom(task, context.shouldStop)
  deep.references.length = 0
  deep.addReference(3, 4)
  for (let x = 0; x < 8; x++) assert.equal(deep.sample(x, 4)[0], deep.direct(x, 4)[0])
})

test('動的な添字が整数の直前にある参照でも切り捨て先を保持する', () => {
  const task = scene('5*zAt(Re(c))+c', 1, 0)
  const deep = new CustomDeepZoom(task, context.shouldStop)
  deep.references.length = 0
  deep.addReference(3, 4)
  assert.notEqual(deep.direct(3, 4)[0], deep.direct(4, 4)[0])
  for (let x = 0; x < 8; x++) assert.equal(deep.sample(x, 4)[0], deep.direct(x, 4)[0])
})

test('浮動小数点範囲を超えるズームで GPU 用の画素間隔を正規化する', () => {
  const precision = 1750,
    unit = 1n << 1750n,
    span = unit / 10n ** 500n
  const edge = (sign) => [new FxP(sign * span, precision), new FxP(sign * span, precision)]
  const task = {
    ...scene('z^2+2*c', 0, 0),
    precision,
    requiredPrecision: 1680,
    frameTopLeft: edge(-1n),
    frameBottomRight: edge(1n),
  }
  const deep = new CustomDeepZoom(task, context.shouldStop, true)
  assert.equal(deep.step[0], 0)
  assert.ok(Math.fround(deep.scaledStep[0]) > 0 && Math.fround(deep.scaledStep[1]) < 0)
  assert.equal(new CustomDeepZoom(task, context.shouldStop).references.length, 0)
})

test('虚部だけを折り返す二次式は実部の符号と軸をまたいだ差分を維持する', () => {
  const formula = '(Re(z) - i*|Im(z)|)^2 + c'
  const iterate = compileIterationFunction(formula)
  for (const x of [-1, 1]) {
    for (const y of [-0.5, 0.5]) assert.deepEqual([...iterate(x, y, 0, 0)], [0.75, -x])
  }
  const task = { ...scene(formula, -1.9, 0, 7), precision: 87, requiredPrecision: 39, maxIter: 60 }
  const deep = new CustomDeepZoom(task, context.shouldStop)
  assert.equal(fixedQuadratic(deep).digits, 9)
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const actual = deep.sample(x, y)
      const expected = deep.direct(x, y)
      assert.equal(actual[0], expected[0])
      assert.ok(Math.abs(actual[3] - expected[3]) < 1e-8)
    }
  }
})

test('GPU の継続計算を 72 ビットで止めず、固定小数点の各桁からサブピクセルを復元できる', () => {
  for (const requiredPrecision of [72, 73, 90, 140, 200, 300, 1200]) {
    const task = { ...scene('(|Re(z)| - i*|Im(z)|)^2 + c', -1.77, 0.03), requiredPrecision, supersampling: 2 }
    const deep = new CustomDeepZoom(task, context.shouldStop, true)
    assert.ok(deep.allowResume)
    const fixed = fixedQuadratic(deep)
    if (requiredPrecision > 225) {
      assert.equal(fixed, null)
      continue
    }
    assert.equal(fixed.variant, 'burning_ship_conjugate')
    const axes = quadraticAxes(deep, fixed)
    const digits = fixed.digits
    for (const axis of [0, 1]) {
      for (let i = 0; i < 16; i++) {
        const offset = (4 + axis * 16 + i) * digits
        const value = axes.slice(offset, offset + digits).reduce((a, b) => (a << 13n) + BigInt(b), 0n)
        const sample = (i + 0.5) / 2
        assert.equal(value, deep.coordinate(sample, sample)[axis] >> BigInt(deep.precision - 13 * (digits - 1)))
      }
    }
  }
})

test('特殊関数の参照が周期的なら 4096 反復を超えても局所モデルを使う', () => {
  const task = { ...scene('z+arg(1+c)', 0, 0), maxIter: 5000, localOnly: true }
  const deep = new CustomDeepZoom(task, context.shouldStop, true)
  const reference = deep.references[0]
  assert.equal(reference.orbit.length, 5001)
  assert.equal(reference.steps[1], reference.steps[4999])
  assert.notEqual(reference.steps[0], reference.steps[1])
  assert.equal(deep.sample(1, 2)[0], deep.direct(1, 2)[0])
})


test('高倍率の一時領域の確保前に、サイズの違う未使用バッファを解放する', () => {
  const mib = 1024 ** 2
  let allocated = 0
  const device = { createBuffer({ size, usage }) {
    assert.ok(allocated + size <= 96 * mib)
    allocated += size
    let destroyed = false
    return { size, usage, mapState: 'unmapped', destroy() {
      assert.equal(destroyed, false)
      destroyed = true
      allocated -= size
    } }
  } }
  const first = borrowDeepGpuScratch(device)
  first.allocate(80 * mib, 1)
  first.finish(true)
  const resized = borrowDeepGpuScratch(device)
  resized.allocate(72 * mib, 1)
  assert.equal(allocated, 72 * mib)
  resized.finish(false)
  assert.equal(allocated, 0)
})

test('GPU の省桁計算は本来の多桁経路が扱える範囲で使い、誤差を f32 の正規数で保持する', () => {
  assert.equal(checkedQuadraticDigits(69), 0)
  assert.equal(checkedQuadraticDigits(156), 14)
  assert.equal(checkedQuadraticDigits(157), 14)
  assert.equal(checkedQuadraticDigits(226), 0)
  for (let required = 70; required <= 225; required++) {
    const digits = checkedQuadraticDigits(required) - 1
    const code = quadraticShader({ digits, variant: 'fold_imag_conjugate', mask: 0, checked: true, prefix: true })
    for (const pattern of [/error\+0x1p-(\d+)/, /error\*0x1p-(\d+)/]) {
      const exponent = Number(code.match(pattern)?.[1])
      if (Number.isNaN(exponent)) continue
      assert.ok(exponent <= 126, 'f32 正規数を外れる: ' + required)
    }
    const ceiling = code.match(/error<\(1e-4\*0x1p(\d+)\)/)?.[1]
    if (ceiling) assert.ok(Number.isFinite(Math.fround(1e-4 * 2 ** Number(ceiling))))
  }
})

for (const [name, minimum] of [
  ['deep-fold-permalink', 300], ['extreme-fold-permalink', 900],
  ['deep-fold-precision-edge-a', 600], ['deep-fold-precision-edge-b', 610],
]) {
  test(`${name} の先頭区間を GPU 用の座標軸から誤差上限内で復元する`, () => {
    const spec = renderCases[name]
    const [w, h] = spec.viewportSize
    const task = {
      ...scene(spec.expression, 0, 0, 38), w, h, frameWidth: w, frameHeight: h, maxIter: spec.maxIter ?? 1000,
      ...fixedZoomFrame(spec, w, h, FxP),
    }
    const stopped = context.shouldStop
    const deep = new CustomDeepZoom(task, stopped, true)
    const full = fixedQuadratic(deep)
    const short = { ...full, digits: checkedQuadraticDigits(task.requiredPrecision) - 1 }
    const reference = deep.references[0]
    const prefix = foldedPrefix(deep, reference, full, short)
    assert.ok(prefix?.first >= minimum && prefix.first < task.maxIter)
    const axes = quadraticAxes(deep, short, prefix)
    const digits = short.digits
    const fromLimb = (i) => {
      let n = 0n
      for (let k = 0; k < digits; k++) n = (n << 13n) + BigInt(axes[i * digits + k])
      return new FxP(n, (digits - 1) * 13).withScale(deep.precision).bigInt
    }
    for (const [x, y] of [[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1], [45, 321], [188, 220]]) {
      const a = 6 + 5 * x, b = 6 + 5 * w + 3 * y
      const seed = [0, 1].map((i) => fromLimb(4 + i) + fromLimb(a + 1 + i) + fromLimb(b + 1 + i)
        + fromLimb(a + 3 + i) * BigInt(y - reference.y))
      const frame = deep.frame(x, y)
      for (; frame.n < prefix.first; frame.n++) frame.z = deep.evaluate(frame)
      const distance = Math.hypot(...seed.map((value, i) => deep.number(value - frame.z[i])))
      assert.ok(distance <= prefix.bound, `${x},${y}: ${distance} > ${prefix.bound}`)
    }
    const cross = new CustomDeepZoom({ ...scene(spec.expression, -1, 0, 38), maxIter: 2000 }, stopped, true)
    assert.equal(foldedPrefix(cross, cross.references[0], fixedQuadratic(cross), short), null)
  })
}

test('a shortened orbit reuses the known gaps from its start but not beyond its own end', () => {
  const orbit = new FixedOrbit([0n, 0n], 1200), point = (n) => [BigInt(n) << 1150n, -BigInt(n) << 1100n]
  const plain = (points) => {
    const fresh = new FixedOrbit([0n, 0n], 1200)
    for (const p of points.slice(1)) fresh.push(p)
    return points.map((_, n) => fresh.gap(n))
  }
  const read = (from) => Array.from({ length: from.length }, (_, n) => from.gap(n))
  // 始点は作ったときに入っている。
  for (let n = 1; n < 6; n++) orbit.push(point(n))
  const short = orbit.copy(3)
  assert.deepEqual(read(short), plain([0, 1, 2].map(point)))
  // 途中で切った軌道を別の点で延ばしても、元の軌道とは混ざらない。
  short.push(point(50))
  assert.deepEqual(read(short), plain([0, 1, 2, 50].map(point)))
  assert.deepEqual(read(orbit), plain([0, 1, 2, 3, 4, 5].map(point)))
  assert.deepEqual(read(short), plain([0, 1, 2, 50].map(point)))
  const moved = orbit.copy(4, (n, axis) => (axis ? [0, 0] : [n, -30]))
  assert.deepEqual(read(moved), plain([0, 1, 2, 3].map((n) => [point(n)[0] + (BigInt(n) << 1170n), point(n)[1]])))
})

test('moving a long orbit by tiny steps keeps only the digits that are still known', () => {
  // 全桁を残す量を超えるまで点を加え、その後の点の差が上位だけになる長さにする。
  const precision = 33000, count = 1200, one = 1n << BigInt(precision), orbit = new FixedOrbit([0n, 0n], precision)
  const point = (n) => [(one * BigInt(n + 1)) / 3001n, -(one * BigInt(n + 1)) / (n % 2 ? 7001n : 7001n << 300n)]
  for (let n = 1; n < count; n++) orbit.push(point(n))
  const digits = (v) => (v < 0n ? -v : v).toString(2).length
  for (const exponent of [-precision + 60, -600, -100]) {
    const moved = orbit.copy(count, () => [1, exponent]), shift = 1n << BigInt(precision + exponent)
    for (const n of [1, 500, count - 2, count - 1]) for (const axis of [0, 1]) {
      const exact = point(n)[axis] + shift, error = digits(moved.at(n)[axis] - exact)
      // 始めの方の点は全桁を、後の点は差の上位の桁を保つ。
      if (n < 1000) assert.equal(moved.at(n)[axis], exact)
      else assert.ok(error < digits(exact) - 120, `${exponent}:${n}:${axis}`)
      if (n > 1100) assert.ok(digits(moved.parts[2 * n + axis]) < 500)
    }
  }
})

// 中心と半分の幅から、gpu の参照を作る。
function referenceOf(iterationFunction, center, half, precision, options = {}) {
  const w = 64, h = 36, corner = (sign) => center.map((value, i) => fromNumber(value, precision).add(fromNumber(sign * half * (i ? h / w : 1), precision)))
  const deep = new CustomDeepZoom({ fractalType: 'custom', iterationFunction, w, h, frameWidth: w, frameHeight: h, xOffset: 0, yOffset: 0, smooth: true, supersampling: 0,
    maxIter: 1000, escapeRadius: 4, z0: [0, 0], z0Real: 0, z0Imag: 0, precision, requiredPrecision: Math.ceil(-Math.log2(half)) + 12, frameTopLeft: corner(-1), frameBottomRight: corner(1), ...options },
  context.shouldStop, true, undefined, true)
  return { deep, reference: deep.references[0] }
}

test('倍精度で進めた参照の点は、固定小数点の一反復から画素の間隔より十分に小さい差しか離れない', () => {
  const { expr } = functionPresets.find(({ label }) => label === 'Newton · Zeta Zeros')
  // 画面の描画では、着いた根で塗り分けるために終点の座標も求める。
  for (const [half, readEscapeZ] of [[2e-4, false], [2e-7, true]]) {
    const { deep, reference: { orbit } } = referenceOf(expr, [-0.721192 + half, -18.163993], half, 112, { readEscapeZ })
    assert.ok(orbit.rough && !orbit.rough.wrong && orbit.length > 300)
    let rounded = 0, worst = 0
    for (let n = 1; n < orbit.length - 2; n += 5) {
      const next = deep.evaluate({ z: orbit.fixed[n], c: orbit.fixedC, n, history: [] })
      const off = Math.hypot(...next.map((v, k) => toNumber(v - orbit.fixed[n + 1][k], deep.precision)))
      if (off) rounded++
      worst = Math.max(worst, off)
    }
    // 微分が 1 を下回る反復もあるので、画面の画素の間隔より小さい幅を基準にする。
    assert.ok(rounded > 20 && worst < half / 32 / 8, `${half}: ${rounded} rounded, ${worst}`)
  }
})

test('倍精度で進めた参照は、同じ中心の深い画角では作り直し、浅い画角では使い回す', () => {
  const { expr } = functionPresets.find(({ label }) => label === 'Newton · Zeta Zeros')
  const [wide, deep, again] = [2e-4, 2e-6, 2e-5].map((half) => referenceOf(expr, [-0.731192, -18.163993], half, 112).reference.orbit)
  assert.ok(wide.rough && deep.rough)
  assert.notEqual(deep, wide)
  assert.equal(again, deep)
})

test('周期へ落ち着いた参照は、軌道の点をすべて使う描画に限り、反復の上限まで延ばす', () => {
  const lengthOf = (recordOrbit) => {
    const { deep, reference: { orbit } } = referenceOf('((1/z)/c)*(z+1/z)', [0.31080498413533214, 0.3916634548137416], 2e-10, 128, { recordOrbit, z0: [1, 0], z0Real: 1 })
    while (orbit.fixed.length <= 900 && deep.extendReference(orbit));
    return orbit
  }
  const { fixed, turn } = lengthOf(true)
  assert.ok(fixed.length > 900 && turn > 0, `${fixed.length} points`)
  assert.deepEqual(fixed.at(-1), fixed.at(-1 - turn))
})

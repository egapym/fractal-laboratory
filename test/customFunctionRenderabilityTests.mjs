/*
 * カスタム式の描画テスト
 *
 * Bert Baron による bertbaron/mandelbrot を基に作成。
 * Fractal Laboratory プロジェクトの一部。
 * GPL-3.0 に基づき提供。詳細は LICENSE を参照。
 *
 */

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { checkComplexRotateCpu } from './complexRotateTests.mjs'
import { checkFormulaFormsCpu } from './formulaFormsCases.mjs'
import { compileIterationFunction, functionCache, getIterationHistoryRequirements, getParsedExpression } from '../customFunctionParser.mjs'
import { functionPresets } from '../functionPresets.mjs'
import { fixedMath } from '../customFixedMath.mjs'
import { compileUniversalProgram } from '../buddhabrotUniversalGpu.mjs'
import { compileIterationToWGSL, CUSTOM_FUNCTION_WGSL_HELPERS, jsExprToWGSL_safe } from '../wgslCompiler.mjs'

function linspace(a, b, n) {
  const out = []
  if (n === 1) return [(a + b) / 2]
  for (let i = 0; i < n; i++) out.push(a + (i * (b - a)) / (n - 1))
  return out
}

function hasBalancedDelimiters(expr) {
  const stack = []
  const pairs = new Map([
    [')', '('],
    [']', '['],
    ['}', '{'],
  ])
  for (const ch of expr) {
    if (ch === '(' || ch === '[' || ch === '{') {
      stack.push(ch)
    } else if (pairs.has(ch)) {
      if (stack.pop() !== pairs.get(ch)) return false
    }
  }
  return stack.length === 0
}

function hasVec2ResultShape(expr) {
  if (!hasBalancedDelimiters(expr)) return false
  const trimmed = expr.trim()
  return /^(?:vec2<f32>|select|complexZeta|complexFactorial|convergenceDivide)\s*\(/.test(trimmed)
}

function testRenderability(expr, opts = {}) {
  const { grid = 21, maxIter = 100, bailout = 4, xmin = -2, xmax = 2, z0Real = 0, z0Imag = 0 } = opts
  // 式を正規化してコンパイルを試す。
  const normalizedExpr = expr.normalize ? expr.normalize('NFKC') : expr
  let compiled
  try {
    compiled = compileIterationFunction(normalizedExpr)
  } catch (e) {
    // console.log(`${expr} : compile FAILED -> ${e.message}`);
    return { expr, compiled: false, renders: false, error: e.message }
  }

  const xs = linspace(xmin, xmax, grid)
  const ys = linspace(xmin, xmax, grid)
  let foundEscape = false
  let foundNonFinite = false
  let foundConvergence = false
  let runtimeErrors = 0
  outer: for (const cr of xs) {
    for (const ci of ys) {
      // プリセットに z0 があればその値から反復する。
      let zR = z0Real,
        zI = z0Imag
      for (let it = 0; it < maxIter; it++) {
        let res
        try {
          res = compiled(zR, zI, cr, ci, it)
        } catch (e) {
          // この試行での実行時エラー
          runtimeErrors++
          break
        }
        if (res?.[2] === true) {
          foundConvergence = true
          break outer
        }
        if ((!Array.isArray(res) && !(res instanceof Float64Array)) || res.length !== 2) break
        zR = res[0]
        zI = res[1]
        if (!Number.isFinite(zR) || !Number.isFinite(zI)) {
          foundNonFinite = true
          // 非有限値は例外的な結果として扱い、ここでは描画失敗としない。
          break
        }
        const zq = zR * zR + zI * zI
        if (zq >= bailout) {
          foundEscape = true
          break outer
        }
      }
    }
  }

  // const compiledEmoji = compiled ? "✅" : "❌";
  // const rendersEmoji = foundEscape ? "🟢" : "🔴";
  // const label = expr.length > 40 ? expr : expr.padEnd(40);
  // console.log(`${label} compiled=${compiledEmoji}   renders=${rendersEmoji}   (escape=${foundEscape})`);
  // 非有限値が出現しただけでは描画失敗にしない。
  const renders = foundEscape || foundNonFinite || foundConvergence

  // コンパイルできた式の WGSL を簡易検証する。
  let wgslValid = true
  let wgslError = null
  try {
    const { helpers, binding: _binding, ...iteration } = compileIterationToWGSL(normalizedExpr)
    for (const wgsl of Object.values(iteration)) {
      if (/\)\s+\(/.test(wgsl)) {
        wgslValid = false
        wgslError = 'missing operator between subexpressions'
      } else if (helpers ? !hasBalancedDelimiters(wgsl) : !hasVec2ResultShape(wgsl)) {
        wgslValid = false
        wgslError = 'malformed vec2 expression'
      }
    }
  } catch (e) {
    wgslValid = false
    wgslError = e.message
  }

  return {
    expr,
    compiled: true,
    renders,
    nonFinite: foundNonFinite,
    runtimeErrors,
    wgslValid,
    wgslError,
  }
}

function testRiemannZetaKnownValues() {
  const zeta = compileIterationFunction('zeta(z)')
  const cases = [
    { s: [2, 0], expected: [Math.PI ** 2 / 6, 0], tolerance: 1e-12 },
    { s: [0, 0], expected: [-0.5, 0], tolerance: 1e-12 },
    { s: [-1, 0], expected: [-1 / 12, 0], tolerance: 1e-12 },
    { s: [-2, 0], expected: [0, 0], tolerance: 1e-9 },
    { s: [0.5, 14.1347251417347], expected: [0, 0], tolerance: 2e-9 },
  ]

  for (const { s, expected, tolerance } of cases) {
    const actual = zeta(s[0], s[1], 0, 0, 0)
    assert.ok(Math.abs(actual[0] - expected[0]) <= tolerance, `zeta(${s}) real part: ${actual[0]}`)
    assert.ok(Math.abs(actual[1] - expected[1]) <= tolerance, `zeta(${s}) imaginary part: ${actual[1]}`)
  }

  const pole = zeta(1, 0, 0, 0, 0)
  assert.ok(Math.abs(pole[0]) >= 1e19, 'zeta(1) should be treated as a pole')
  assert.match(CUSTOM_FUNCTION_WGSL_HELPERS, /fn complexZeta\(s: vec2<f32>\)/)
  assert.match(jsExprToWGSL_safe(getParsedExpression('zeta(z)')), /^complexZeta\(z\)$/)
}

function testFactorialKnownValues() {
  const cases = [
    ['0!', [1, 0]],
    ['5!', [120, 0]],
    ['(-0.5)!', [Math.sqrt(Math.PI), 0]],
    ['(-1.5)!', [-2 * Math.sqrt(Math.PI), 0]],
    ['(.5)!', [Math.sqrt(Math.PI) / 2, 0]],
    ['i!', [0.498015668118356, -0.154949828301811]],
    ['(1+i)!', [0.652965496420167, 0.343065839816545]],
    ['(-1+i)!', [-0.154949828301811, -0.498015668118356]],
    ['(-1)!', [1e20, 0]],
    ['-3!', [-6, 0]],
    ['12 / -3!', [-2, 0]],
    ['2^3!', [64, 0]],
    ['(3!)!', [720, 0]],
    ['|z+c|!', [24, 0]],
    ['(z+c)!', [24, 0]],
    ['(1e-3)!', [0.9994237724845955, 0]],
  ]
  for (const [expression, expected] of cases) {
    for (const suffix of ['', ' + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0']) {
      const actual = compileIterationFunction(expression + suffix)(1, 0, 3, 0, 0)
      for (const [index, value] of expected.entries()) {
        assert.ok(Math.abs(actual[index] - value) <= 1e-12 * Math.max(1, Math.abs(value)), `${expression}: ${actual}`)
      }
    }
    assert.match(jsExprToWGSL_safe(getParsedExpression(expression)), /complexFactorial\(/)
  }
  assert.throws(() => getParsedExpression('!z'), /preceding operand/)
}

function testRemovedFunctionsAreUnavailable() {
  const removedExpressions = ['floor(z) + c', 'min(z, 1) + c', 'max(z, -1) + c', 'clamp(z, -1, 1)^2 + c', 'factorial(z)']
  const originalError = console.error
  console.error = () => {}

  try {
    for (const expr of removedExpressions) {
      assert.throws(() => compileIterationFunction(expr), /Unsupported function/)
      assert.throws(() => jsExprToWGSL_safe(getParsedExpression(expr)), /Unsupported function/)
    }
  } finally {
    console.error = originalError
  }
}

function testIterationIndexVariableAffectsModOrbit() {
  const fn = compileIterationFunction('mod(z*z, n) + c')
  const c = [-0.64, -0.015]
  const withIterationIndex = []
  const withoutIterationIndex = []
  let zrWith = 0
  let ziWith = 0
  let zrWithout = 0
  let ziWithout = 0

  for (let i = 0; i < 4; i++) {
    ;[zrWith, ziWith] = fn(zrWith, ziWith, c[0], c[1], i)
    ;[zrWithout, ziWithout] = fn(zrWithout, ziWithout, c[0], c[1])
    withIterationIndex.push([zrWith, ziWith])
    withoutIterationIndex.push([zrWithout, ziWithout])
  }

  assert.notDeepEqual(
    withIterationIndex,
    withoutIterationIndex,
    'orbit callers must pass the iteration index when an expression uses n',
  )
  assert.deepEqual(
    withoutIterationIndex.slice(1),
    withoutIterationIndex.slice(0, -1),
    'without n, mod(z*z, n) collapses to z=c on every step',
  )
}

function testOrbitHistoryReferences() {
  const c = [0.3, -0.2]
  const history = { z: [] }
  const at = compileIterationFunction('zAt(2)')
  const delay = compileIterationFunction('zDelay(1)')

  assert.deepEqual(at(1, 2, c[0], c[1], 0, history), [0, 0], 'zAt(2) must be zero before iteration 2')
  assert.deepEqual(delay(1, 2, c[0], c[1], 0, history), [0, 0], 'zDelay(1) must be zero at the first iteration')
  assert.deepEqual(at(3, 4, c[0], c[1], 2, history), [3, 4], 'zAt(2) must return the z value at iteration 2')
  assert.deepEqual(delay(5, 6, c[0], c[1], 3, history), [3, 4], 'zDelay(1) must return the previous z')

  assert.equal(getIterationHistoryRequirements('zAt(20)').supportedOnGpu, true)
  assert.equal(getIterationHistoryRequirements('zDelay(5)').supportedOnGpu, true)
  assert.equal(getIterationHistoryRequirements('zDelay(100)').supportedOnGpu, true)
  assert.deepEqual(getIterationHistoryRequirements('delayZ(5)').zDelay, [5])
  assert.equal(getIterationHistoryRequirements('zDelay(n)').supportedOnGpu, false)
  assert.match(jsExprToWGSL_safe(getParsedExpression('zAt(20)')), /historyZAt_20/)
  assert.match(jsExprToWGSL_safe(getParsedExpression('zDelay(5)')), /historyZDelay_5/)
  assert.match(jsExprToWGSL_safe(getParsedExpression('delayZ(5)')), /historyZDelay_5/)
}

function testGpuModuloSelfIdentity() {
  for (const operand of ['z', 'c', 'n']) {
    const wgsl = jsExprToWGSL_safe(getParsedExpression(`z*z + mod(${operand},${operand}) + c`))
    assert.match(wgsl, /^vec2<f32>\(/, `mod(${operand},${operand}) must still produce a complex WGSL expression`)
    assert.doesNotMatch(
      wgsl,
      /floor\(/,
      `mod(${operand},${operand}) must be folded to zero before f32 modulo arithmetic`,
    )
    assert.match(wgsl, /\+\s+\(?c\.x/)
    assert.match(wgsl, /\+\s+\(?c\.y/)
  }
}

function testNestedComplexAdditionAndSubtractionGrouping() {
  const expression = 'z*z - (c - 5)'
  const cpu = compileIterationFunction(expression)
  assert.deepEqual(cpu(0, 0, 1, 2, 0), [4, -2], 'CPU reference semantics for z² - (c - 5)')

  const wgsl = jsExprToWGSL_safe(getParsedExpression(expression))
  assert.match(wgsl, /-\s*\(\(c\.x\)\s*-\s*\(5\.0\)\)/, 'WGSL must preserve the nested real subtraction')
  assert.match(wgsl, /-\s*\(\(c\.y\)\s*-\s*\(0\.0\)\)/, 'WGSL must preserve the nested imaginary subtraction')
}

function testImplicitComplexMultiplication() {
  const expression = '(z+1-i)(z-1+i)/(z+1i)(z-1-i) + c'
  const explicit = '((z+1-i)*(z-1+i))/((z+i)*(z-1-i)) + c'
  const cpu = compileIterationFunction(expression)
  assert.deepEqual(cpu(0, 0, 0, 0), [-1, 1])
  assert.deepEqual(cpu(2, 1, 0, 0), [2.25, 0.75])
  assert.deepEqual(compileIterationFunction('z + .5e-2i')(1, 2, 0, 0), [1, 2.005])
  assert.equal(jsExprToWGSL_safe(getParsedExpression(expression)), jsExprToWGSL_safe(getParsedExpression(explicit)))
  assert.throws(() => getParsedExpression('z + 1foo'), /Unsupported function or variable/)
  for (const invalid of ['z : c', 'z c', 'z(', 'z'.repeat(2049), '('.repeat(65) + 'z' + ')'.repeat(65)]) {
    assert.throws(() => compileIterationFunction(invalid))
    assert.throws(() => getParsedExpression(invalid))
  }
  const identity = compileIterationFunction('z')
  const retained = identity(1, 2, 0, 0)
  assert.deepEqual(identity(3, 4, 0, 0), [3, 4])
  assert.deepEqual(retained, [1, 2])
  const constant = compileIterationFunction('pi')
  const constantResult = constant(0, 0, 0, 0)
  constantResult[0] = 0
  assert.deepEqual(constant(0, 0, 0, 0), [Math.PI, 0])
}

function testGpuRotationSpecialization() {
  const quarterTurn = jsExprToWGSL_safe(getParsedExpression('rotate(z*z, -pi/2) + c'))
  assert.match(quarterTurn, /\.yx \* vec2<f32>\(1\.0, -1\.0\)/)
  assert.doesNotMatch(quarterTurn, /rotationCosSin|exp\(/)
  const imaginaryAngle = jsExprToWGSL_safe(getParsedExpression('rotate(c, i*|Im(z)|)'))
  assert.match(imaginaryAngle, /exp\(-\(+abs\(z\.y\)/)
  assert.doesNotMatch(imaginaryAngle, /rotationCosSin|length\(/)
  const realAngle = jsExprToWGSL_safe(getParsedExpression('rotate(z*z, Re(z)) + c'))
  assert.equal([...realAngle.matchAll(/rotationCosSin\(/g)].length, 1)
  assert.doesNotMatch(realAngle, /exp\(/)
}

function testEquivalentFormulaNotation() {
  const equivalent = [
    ['|Z|+C', '|z|+c'],
    ['||z|-1|+c', '|(|z|-1)|+c'],
    ['|z+|c||', '|(z+(|c|))|'],
    ['sqrt (Z)+C', 'sqrt(z)+c'],
    ['Z^3+I*C+N', 'z^3+i*c+n'],
    ['z+1e-3', 'z+0.001'],
    ['1e-3*z-1e+3', '0.001*z-1000'],
    ['z^1e-3+c', 'z^0.001+c'],
    ['+z^+2+c', 'z^2+c'],
  ]
  for (const [input, canonical] of equivalent) {
    const args = [0.37, 0.19, -0.22, 0.1, 4]
    const actual = compileIterationFunction(input)(...args)
    const expected = compileIterationFunction(canonical)(...args)
    assert.ok(Math.hypot(actual[0] - expected[0], actual[1] - expected[1]) < 1e-12, input)
    assert.match(compileIterationToWGSL(input).step, /^(?:vec2<f32>|select)\(/)
  }

  for (const formula of ['sin(z,c)+c', 'sin(z,)+c', 'mod(z)', 'rotate(z,,1)', 'zDelay()', 'zAt(1,2)']) {
    assert.throws(() => compileIterationFunction(formula), /Expected .* argument/)
    assert.throws(() => compileIterationToWGSL(formula), /Expected .* argument/)
  }
  const convergence = 'converge(c,z-(z^3-1)/(3*z^2),z^3-1,1e-5)'
  const wrapped = `( ( ${convergence} ) )`
  assert.deepEqual(compileIterationFunction(wrapped)(1, 0, 0, 0, 1), [1, 0, true])
  assert.deepEqual(compileIterationToWGSL(wrapped), compileIterationToWGSL(convergence))
  assert.throws(() => compileIterationFunction(`(${convergence})+c`))
  assert.throws(() => compileIterationToWGSL(`(${convergence})+c`))

  for (const alias of ['02', '2.0', '2e+0']) {
    const formula = `ZAT (${alias})+zDelay(${alias})`
    assert.deepEqual(getIterationHistoryRequirements(formula), { zAt: [2], zDelay: [2], supportedOnGpu: true })
    assert.deepEqual(compileIterationToWGSL(formula), compileIterationToWGSL('zAt(2)+zDelay(2)'))
  }
  assert.equal(getIterationHistoryRequirements('zDelay(1025)').supportedOnGpu, false)
  assert.equal(getIterationHistoryRequirements('zAt(2147483648)').supportedOnGpu, false)
  const dynamic = 'z^2+c+zAt(n-1)'
  assert.doesNotThrow(() => compileIterationFunction(dynamic))
  assert.equal(getIterationHistoryRequirements(dynamic).supportedOnGpu, false)
  assert.match(compileIterationToWGSL(dynamic, { orbitHistory: true }).step, /orbitHistoryAt/)
  for (const literal of ['1e40', '1e-50']) {
    const formula = `z+${literal}*c`
    assert.doesNotThrow(() => compileIterationFunction(formula))
    assert.throws(() => compileIterationToWGSL(formula), /cannot represent.*f32/)
  }
}

function testFoldPatternEquivalence() {
  const burningShipExpr = '(|Re(z)| + i*|Im(z)|)^2 + c'
  const foldExprs = ['fold(z)^2 + c', 'fold(z) * fold(z) + c']

  const expectedParsed = getParsedExpression(burningShipExpr)
  const expectedWgsl = jsExprToWGSL_safe(expectedParsed)

  for (const expr of foldExprs) {
    functionCache.clear()
    const foldedParsed = getParsedExpression(expr)
    assert.equal(foldedParsed, expectedParsed, `${expr} should use the burning ship parsed expression`)
    assert.equal(jsExprToWGSL_safe(foldedParsed), expectedWgsl, `${expr} should use the burning ship WGSL expression`)

    const foldedFn = compileIterationFunction(expr)
    const burningShipFn = compileIterationFunction(burningShipExpr)
    for (const [zr, zi, cr, ci] of [
      [-1.2, -0.7, 0.1, 0.2],
      [0, 0, -0.4, 0.6],
      [1.5, -2.25, -0.3, -0.8],
    ]) {
      assert.deepEqual(
        Array.from(foldedFn(zr, zi, cr, ci)),
        Array.from(burningShipFn(zr, zi, cr, ci)),
        `${expr} should match burning ship at z=${zr}+${zi}i, c=${cr}+${ci}i`,
      )
    }
  }
  functionCache.clear()
}

async function main() {
  checkComplexRotateCpu()
  checkFormulaFormsCpu()
  for (const expression of [
    'abs(z)', 'ABS (Z)', 'let(x,z,abs(x))', 'erf(z)', 'jacobiSn(z,0.5)', 'hurwitzZeta(z,1)', 'besselJ0(z)', 'zetaPrime(z)', 'let(x,1,x)+x',
    'let(z,1,z)', 'sum(k,k,10,k)', 'sum(k,0,10)', 'sum(k,0,10,unknown(k))', 'iterate(k,k,2,0,k)',
    'formsum(0,0,1,formlocal0)', 'iflt(0,1,0,formlocal0)',
  ]) {
    assert.throws(() => compileIterationFunction(expression))
    assert.throws(() => compileIterationToWGSL(expression))
  }
  testGpuRotationSpecialization()
  testRiemannZetaKnownValues()
  testFactorialKnownValues()
  testRemovedFunctionsAreUnavailable()
  testIterationIndexVariableAffectsModOrbit()
  testOrbitHistoryReferences()
  testGpuModuloSelfIdentity()
  testNestedComplexAdditionAndSubtractionGrouping()
  testImplicitComplexMultiplication()
  testEquivalentFormulaNotation()
  testFoldPatternEquivalence()
  const results = []
  // 以前 GPU の不具合を引き起こした式も含める。
  results.push(testRenderability('sin(Re(z)) + i*cos(Im(z)) + c'))
  results.push(testRenderability('Re(sin(z)) + i*Im(cos(z)) + c'))
  results.push(testRenderability('Re(z+1) + c'))
  results.push(testRenderability('Im(z+1) + c'))
  results.push(testRenderability('Re(z+1) + i*Im(z+c) + c'))
  results.push(testRenderability('|Re(z+1)| + i*|Im(z+c)| + c'))
  results.push(testRenderability('sin(z+1) + c'))
  results.push(testRenderability('sqrt(z+1) + c'))
  results.push(testRenderability('Exp((z^2 + z) / atanSqrt(c^3))', { z0Real: 1, z0Imag: 1 }))
  results.push(testRenderability('mod(z*z, 1) + c'))
  results.push(testRenderability('mod(z*z, n) + c'))
  results.push(testRenderability('z*z + c - 0.15*zAt(20)'))
  results.push(testRenderability('z*z + c + 0.2*zDelay(5)'))
  results.push(testRenderability('zeta((0.35*z)) + c'))

  for (const preset of functionPresets) {
    const expr = preset.expr || preset
    const opts = {
      z0Real: preset.z0Real || 0,
      z0Imag: preset.z0Imag || 0,
    }
    const universal = compileUniversalProgram(expr, fixedMath(192), Array(24).fill(0n), null)
    assert.ok(universal.words.length > 0 && universal.words.length % 5 === 0, 'Universal GPU opcode coverage: ' + expr)
    results.push(testRenderability(expr, opts))
  }

  // 反復式ヘルプの Example 列に載せた式も、すべて描画できることを確認する。
  const help = readFileSync(new URL('../index.html', import.meta.url), 'utf8').split('id="iteration-function-help-title"')[1].split('</table>')[0]
  const examples = [...help.matchAll(/<td>((?:(?!<\/td>)[^])*)<\/td>\s*<\/tr>/g)].flatMap(([, cell]) =>
    [...cell.matchAll(/<code>(.*?)<\/code>/g)].map(([, expr]) => expr)).filter((expr) => expr !== 'zDelay(n/2)')
  assert.ok(examples.length >= 30, 'Iteration function examples not found')
  results.push(...examples.map((expr) => testRenderability(expr)))

  console.log('\nSummary:\n')
  for (const r of results) {
    const compiledEmoji = r.compiled ? '✅' : '❌'
    const rendersEmoji = r.renders ? '🟢' : '🔴'
    const wgslEmoji = r.wgslValid ? '✅' : '❌'
    const exprStr = String(r.expr)
    const label = exprStr.length > 60 ? exprStr : exprStr.padEnd(60)
    const nf = r.nonFinite ? ' ⚠️ non-finite' : ''
    const re = r.runtimeErrors ? ` (runtimeErr=${r.runtimeErrors})` : ''
    const wgslMsg = r.wgslValid ? '' : ` WGSL_FAIL:${r.wgslError}`
    console.log(`${label} compiled=${compiledEmoji}   renders=${rendersEmoji}${nf}${re}   wgsl=${wgslEmoji}${wgslMsg}`)
  }

  const compiledCount = results.filter((r) => r.compiled).length
  const rendersCount = results.filter((r) => r.renders).length
  const total = results.length
  console.log(`\ncompiled:${compiledCount}/${total}, renders:${rendersCount}/${total}`)

  const failures = results.filter((r) => !r.compiled || !r.renders || !r.wgslValid)
  if (failures.length > 0) {
    console.error(`\nFAILED:${failures.length}/${total}`)
    process.exitCode = 1
  }
}

if (import.meta.url === `file://${process.cwd()}/test/customFunctionRenderabilityTests.mjs`) {
  main()
} else {
  main()
}

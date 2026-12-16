// 反復式の中で使える、変数を束縛する有限演算。
export const FORMULA_LOOP_LIMIT = 256
export const FORMULA_WORK_LIMIT = 4096
// f32 で連続する整数を誤差なしに表せる範囲。
export const FORMULA_INDEX_LIMIT = 16777216
export const FORMULA_FORMS = {
  let: [1, 1],
  sum: [1, 2],
  prod: [1, 2],
  iterate: [2, 2],
  iterateuntil: [2, 3],
  series: [1, 2],
  seriesslope: [1, 4],
  poly: [0, -1],
  integral: [1, 4],
  iflt: [0, 3],
}
const formNames = Object.keys(FORMULA_FORMS).join('|')
export const FORMULA_FORM_PATTERN = new RegExp(`\\b(?:converge|def|${formNames})\\s*\\(`, 'i')
export const LOWERED_FORM_PATTERN = new RegExp(`\\bform(?:${formNames})\\(`)

// エディター向けの複数行表記を局所関数の入れ子に変換する。
export function parseFormulaDeclarations(source) {
  if (!source.includes(';') && !source.includes('=')) return null
  const parts = source.split(';').map((part) => part.trim())
  const result = parts.pop()
  if (!result || result.includes('=') || parts.length === 0) {
    throw new Error('Expected function definitions followed by an iteration expression')
  }
  const definitions = parts.map((part) => {
    const match = /^([a-z][a-z0-9]*)\s*\(\s*([a-z][a-z0-9]*)\s*\)\s*=\s*([^=]+)$/is.exec(part)
    if (!match) throw new Error('Expected a function definition such as f(x) = x*x')
    return match.slice(1)
  })
  return { result, definitions }
}

// 局所変数に内部番号を割り当てる。変数の有効範囲は各演算の最後の引数だけ。
export function lowerFormulaForms(expression, names, splitArgs) {
  let nextSlot = 0
  const isName = (name) =>
    /^[a-z][a-z0-9]*$/.test(name) && !names.has(name) && name !== 'def' && !Object.hasOwn(FORMULA_FORMS, name)
  const bind = (name, scope) => {
    if (!isName(name)) throw new Error(`Invalid local variable: ${name}`)
    const slot = nextSlot++
    scope.set(name, slot)
    return slot
  }

  function visit(source, scope, definitions) {
    const tokens = /(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?|[a-z][a-z0-9]*/g
    let cursor = 0
    let lowered = ''
    for (let match = tokens.exec(source); match; match = tokens.exec(source)) {
      const [name] = match
      const start = match.index
      const end = tokens.lastIndex
      lowered += source.slice(cursor, start)
      cursor = end
      if (!/^[a-z]/.test(name)) {
        lowered += name
        continue
      }
      if (scope.has(name) && source[end] !== '(') {
        const product = start > 0 && /[0-9.]/.test(source[start - 1]) ? '*' : ''
        lowered += `${product}formlocal${scope.get(name)}`
      } else if (name === 'def' || name === 'converge' || Object.hasOwn(FORMULA_FORMS, name) || definitions.has(name)) {
        if (source[end] !== '(') throw new Error(`Expected arguments for ${name}`)
        let depth = 1
        let close = end + 1
        while (depth > 0 && close < source.length) {
          if (source[close] === '(') depth++
          if (source[close] === ')') depth--
          if (depth > 0) close++
        }
        if (depth !== 0) throw new Error('Unbalanced parentheses')
        const args = splitArgs(source.slice(end + 1, close))
        if (args.some((arg) => !arg)) throw new Error(`Missing argument for ${name}`)
        lowered += lowerCall(name, args, scope, definitions)
        if (lowered.length > 32768) throw new Error('Expanded iteration function is too long')
        tokens.lastIndex = cursor = close + 1
      } else if (names.has(name)) {
        lowered += name
      } else {
        throw new Error(`Unsupported function or variable: ${name}`)
      }
    }
    return lowered + source.slice(cursor)
  }

  function lowerCall(name, args, scope, definitions) {
    if (name === 'converge') {
      if (args.length === 4) return `converge(${args.map((arg) => visit(arg, scope, definitions)).join(',')})`
      if (args.length !== 5)
        throw new Error(
          'Expected converge(seed, step, residual, tolerance) or converge(seed, name, residual, step, tolerance)',
        )
      const [seed, name, residual, step, tolerance] = args
      const innerScope = new Map(scope)
      const slot = bind(name, innerScope)
      return `converge(${visit(seed, scope, definitions)},formlocal${slot},${visit(residual, scope, definitions)},${visit(step, innerScope, definitions)},${visit(tolerance, scope, definitions)})`
    }
    if (name === 'def') {
      if (args.length !== 4 || !isName(args[0])) throw new Error('Expected def(name, parameter, body, result)')
      const functionScope = new Map(scope)
      const slot = bind(args[1], functionScope)
      const body = visit(args[2], functionScope, definitions)
      const resultScope = new Map(definitions)
      resultScope.set(args[0], { slot, body })
      // 本体は定義時点の範囲で解決するため、再帰にはならない。
      return visit(args[3], scope, resultScope)
    }
    if (definitions.has(name)) {
      if (args.length !== 1) throw new Error(`Expected 1 argument for ${name}`)
      const { slot, body } = definitions.get(name)
      return `formlet(${slot},${visit(args[0], scope, definitions)},${body})`
    }
    if (name === 'let') {
      if (args.length < 3 || args.length % 2 !== 1) throw new Error('Expected let(name, value, ..., body)')
      const innerScope = new Map(scope)
      const bindings = []
      for (let i = 0; i < args.length - 1; i += 2) {
        const value = visit(args[i + 1], innerScope, definitions)
        bindings.push([bind(args[i], innerScope), value])
      }
      return bindings.reduceRight(
        (body, [slot, value]) => `formlet(${slot},${value},${body})`,
        visit(args.at(-1), innerScope, definitions),
      )
    }
    if (name === 'poly') {
      if (args.length < 2 || args.length > FORMULA_LOOP_LIMIT + 1) throw new Error('Expected poly(x, c0, ..., cn)')
      return `formpoly(${args.length - 1},${args.map((arg) => visit(arg, scope, definitions)).join(',')})`
    }
    if (name === 'integral' && args.length === 5) args.splice(4, 0, '4')
    const [bindings, values] = FORMULA_FORMS[name]
    if (args.length !== bindings + values + 1)
      throw new Error(`Expected ${bindings + values + 1} argument(s) for ${name}`)
    const innerScope = new Map(scope)
    const declared = new Set()
    const slots = args.slice(0, bindings).map((variable) => {
      if (declared.has(variable)) throw new Error(`Invalid local variable: ${variable}`)
      declared.add(variable)
      return bind(variable, innerScope)
    })
    const argumentsCode = args
      .slice(bindings, -1)
      .map((arg, index) => visit(arg, name === 'seriesslope' && index === values - 1 ? innerScope : scope, definitions))
    return `form${name}(${[...slots, ...argumentsCode, visit(args.at(-1), innerScope, definitions)].join(',')})`
  }
  return visit(expression, new Map(), new Map())
}

// 4点 Gauss–Legendre 求積。節点と重みは各小区間の [0, 1] に変換済み。
export const FORMULA_QUADRATURE = [
  [0.06943184420297371, 0.17392742256872692],
  [0.33000947820757187, 0.32607257743127305],
  [0.6699905217924281, 0.32607257743127305],
  [0.9305681557970262, 0.17392742256872692],
]

const QUADRATURE_SIDE = [
  [0.002406390001489345, 0.006170614899993667],
  [0.012635722014345263, 0.014265694314466906],
  [0.030862723998633601, 0.022138719408709838],
  [0.056792236497799464, 0.029649292457718329],
  [0.08999900701304853, 0.036673240705540136],
  [0.12993790421072282, 0.04309508076597661],
  [0.17595317403151223, 0.048809326052056949],
  [0.22728926430558022, 0.05372213505798281],
  [0.28310324618697741, 0.057752834026862807],
  [0.3424786601519183, 0.060835236463901675],
  [0.40444056626319186, 0.062918728173414193],
  [0.46797155356869719, 0.063969097673376121],
]
export const FORMULA_QUADRATURE_24 = QUADRATURE_SIDE.flatMap(([node, weight]) => [
  [node, weight],
  [1 - node, weight],
])

const pole = [1e20, 0]
const real = (value) => value[0] ?? value
const imaginary = (value) => value[1] ?? 0
const indexIsValid = (value) =>
  imaginary(value) === 0 && Number.isInteger(real(value)) && Math.abs(real(value)) <= FORMULA_INDEX_LIMIT

export function makeFormulaPolynomial(argument, coefficients) {
  if (coefficients.every((coefficient) => coefficient.constant?.[1] === 0)) {
    const values = coefficients.map((coefficient) => coefficient.constant[0])
    return (frame) => {
      frame.formulaBudget -= values.length - 1
      if (frame.formulaBudget < 0) return pole
      const [x, y] = argument(frame)
      let re = values.at(-1)
      let im = 0
      for (let k = values.length - 2; k >= 0; k--) {
        const next = re * x - im * y + values[k]
        im = re * y + im * x
        re = next
      }
      return [re, im]
    }
  }
  return (frame) => {
    frame.formulaBudget -= coefficients.length - 1
    if (frame.formulaBudget < 0) return pole
    const [x, y] = argument(frame)
    let [re, im] = coefficients.at(-1)(frame)
    for (let k = coefficients.length - 2; k >= 0; k--) {
      const [cr, ci] = coefficients[k](frame)
      const next = re * x - im * y + cr
      im = re * y + im * x + ci
      re = next
    }
    return [re, im]
  }
}

export function makeFormulaForm(name, slots, args, body, multiply) {
  if (name === 'let') {
    return (frame) => {
      frame.locals[slots[0]] = args[0](frame)
      return body(frame)
    }
  }
  if (name === 'iflt') {
    return (frame) => (real(args[0](frame)) < real(args[1](frame)) ? args[2](frame) : body(frame))
  }
  return (frame) => {
    const first = args[0](frame)
    const second = args[1](frame)
    if (name === 'integral') {
      const panels = args[2](frame)
      if (!indexIsValid(panels) || real(panels) < 1 || real(panels) > FORMULA_LOOP_LIMIT) {
        frame.formulaFailed = true
        return pole
      }
      const points = args[3](frame)
      if (!indexIsValid(points) || (real(points) !== 4 && real(points) !== 24)) {
        frame.formulaFailed = true
        return pole
      }
      const quadrature = real(points) === 24 ? FORMULA_QUADRATURE_24 : FORMULA_QUADRATURE
      const count = real(panels)
      frame.formulaBudget -= quadrature.length * count
      if (frame.formulaBudget < 0) return pole
      const dx = [(second[0] - first[0]) / count, (second[1] - first[1]) / count]
      const sum = [0, 0]
      for (let panel = 0; panel < count && frame.formulaBudget >= 0 && !frame.formulaFailed; panel++) {
        for (const [node, weight] of quadrature) {
          const t = panel + node
          frame.locals[slots[0]] = [first[0] + t * dx[0], first[1] + t * dx[1]]
          const value = body(frame)
          sum[0] += value[0] * weight
          sum[1] += value[1] * weight
          if (frame.formulaBudget < 0 || frame.formulaFailed) break
        }
      }
      return multiply(dx, sum)
    }
    if (name === 'seriesslope') {
      const count = real(first)
      if (!indexIsValid(first) || count < 0 || count > FORMULA_LOOP_LIMIT) {
        frame.formulaFailed = true
        return pole
      }
      frame.formulaBudget -= count
      if (frame.formulaBudget < 0) return pole
      let [tr, ti] = second
      let [dr, di] = args[2](frame)
      let re = dr
      let im = di
      for (let k = 1; k <= count && frame.formulaBudget >= 0 && !frame.formulaFailed; k++) {
        frame.locals[slots[0]] = [k, 0]
        const [ar, ai] = args[3](frame)
        const [br, bi] = body(frame)
        const slopeReal = dr * ar - di * ai + tr * br - ti * bi
        di = dr * ai + di * ar + tr * bi + ti * br
        dr = slopeReal
        re += dr
        im += di
        const termReal = tr * ar - ti * ai
        ti = tr * ai + ti * ar
        tr = termReal
      }
      return [re, im]
    }
    if (name === 'series') {
      const count = real(second)
      if (!indexIsValid(second) || count < 0 || count > FORMULA_LOOP_LIMIT) {
        frame.formulaFailed = true
        return pole
      }
      frame.formulaBudget -= count
      if (frame.formulaBudget < 0) return pole
      let term = [1, 0]
      const result = [1, 0]
      for (let k = 1; k <= count && frame.formulaBudget >= 0 && !frame.formulaFailed; k++) {
        frame.locals[slots[0]] = [k, 0]
        term = multiply(multiply(term, first), body(frame))
        result[0] += term[0]
        result[1] += term[1]
      }
      return result
    }
    const earlyStop = name === 'iterateuntil'
    const iterate = name === 'iterate' || earlyStop
    const tolerance = earlyStop ? Math.hypot(...args[2](frame)) : 0
    if (!indexIsValid(first) || (!iterate && !indexIsValid(second))) {
      frame.formulaFailed = true
      return pole
    }
    const start = iterate ? 0 : real(first)
    const count = iterate ? real(first) : Math.max(0, real(second) - start + 1)
    if (count < 0 || count > FORMULA_LOOP_LIMIT) {
      frame.formulaFailed = true
      return pole
    }
    frame.formulaBudget -= count
    if (frame.formulaBudget < 0) return pole
    let accumulator = iterate ? second : name === 'sum' ? [0, 0] : [1, 0]
    for (let k = 0; k < count && frame.formulaBudget >= 0 && !frame.formulaFailed; k++) {
      frame.locals[slots[0]] = [start + k, 0]
      if (iterate) frame.locals[slots[1]] = accumulator
      const value = body(frame)
      if (iterate) {
        const previous = accumulator
        accumulator = value
        if (
          earlyStop &&
          Math.hypot(value[0] - previous[0], value[1] - previous[1]) <= tolerance * (1 + Math.hypot(...value))
        )
          break
      } else if (name === 'prod') accumulator = multiply(accumulator, value)
      else {
        accumulator[0] += value[0]
        accumulator[1] += value[1]
      }
    }
    return accumulator
  }
}

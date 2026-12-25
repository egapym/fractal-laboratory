import {
  FORMULA_FORMS,
  FORMULA_INDEX_LIMIT,
  FORMULA_LOOP_LIMIT,
  FORMULA_QUADRATURE,
  FORMULA_QUADRATURE_24,
} from './formulaForms.mjs'

export const FORMULA_FORMS_WGSL = /* wgsl */ `
var<private> formulaBudget: i32;
var<private> formulaFailed: bool;
const formulaPi = 3.141592653589793;
const formulaOne = vec2f(1.0, 0.0);
const formulaPole = vec2f(1e20, 0.0);

fn formulaMul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn formulaDiv(a: vec2f, b: vec2f) -> vec2f {
  let size = max(abs(b.x), abs(b.y));
  if (size == 0.0) { return formulaPole; }
  if (b.y == 0.0) { return a / b.x; }
  let unit = b / size;
  return formulaMul((a / size) / dot(unit, unit), vec2f(unit.x, -unit.y));
}

fn formulaInv(a: vec2f) -> vec2f {
  return formulaDiv(formulaOne, a);
}

fn formulaNorm(z: vec2f) -> f32 {
  let size = max(abs(z.x), abs(z.y));
  if (size == 0.0) { return 0.0; }
  return size * length(z / size);
}

// WGSL の組み込み関数はバックエンドによって精度が異なる。複素位相と
// 級数の重みは CPU と同等の分岐を保つよう、縮約後に小さな多項式で評価する。
fn formulaRealLog(input: f32) -> f32 {
  if (input == 0.0) { return -3.402823466e38; }
  if (!(input > 0.0 && input <= 3.402823466e38)) { return input; }
  let tiny = input < 1.17549435e-38;
  let value = select(input, input * 16777216.0, tiny);
  let bits = bitcast<u32>(value);
  var mantissa = bitcast<f32>((bits & 0x007fffffu) | 0x3f800000u);
  var exponent = i32(bits >> 23u) - 127 - select(0, 24, tiny);
  if (mantissa > 1.4142135623730951) {
    mantissa *= 0.5;
    exponent++;
  }
  let t = (mantissa - 1.0) / (mantissa + 1.0);
  let square = t * t;
  let polynomial = 1.0 + square * (1.0 / 3.0 + square * (1.0 / 5.0 + square *
    (1.0 / 7.0 + square * (1.0 / 9.0 + square / 11.0))));
  return fma(f32(exponent), 0.6931471805599453, 2.0 * t * polynomial);
}

fn formulaRealExp(x: f32) -> f32 {
  if (x < -103.972084) { return 0.0; }
  if (x > 88.722839) { return 3.402823466e38; }
  let rounded = round(x * 1.4426950408889634);
  let t = fma(-rounded, 0.0000014286068203094172, fma(-rounded, 0.693145751953125, x));
  let value = 1.0 + t * (1.0 + t * (0.5 + t * (1.0 / 6.0 + t * (1.0 / 24.0 +
    t * (1.0 / 120.0 + t * (1.0 / 720.0 + t * (1.0 / 5040.0 + t / 40320.0)))))));
  return ldexp(value, i32(rounded));
}

fn formulaArgument(z: vec2f) -> f32 {
  if (z.y == 0.0) { return select(0.0, formulaPi, z.x < 0.0); }
  let x = abs(z.x);
  let y = abs(z.y);
  var ratio = min(x, y) / max(x, y);
  var offset = 0.0;
  if (ratio > 0.4142135623730950) {
    ratio = (ratio - 1.0) / (ratio + 1.0);
    offset = formulaPi * 0.25;
  }
  let square = ratio * ratio;
  let polynomial = 1.0 - square * (1.0 / 3.0 - square * (1.0 / 5.0 - square *
    (1.0 / 7.0 - square * (1.0 / 9.0 - square * (1.0 / 11.0 - square *
    (1.0 / 13.0 - square * (1.0 / 15.0 - square / 17.0)))))));
  var angle = fma(ratio, polynomial, offset);
  if (y > x) { angle = formulaPi * 0.5 - angle; }
  if (z.x < 0.0) { angle = formulaPi - angle; }
  return select(angle, -angle, z.y < 0.0);
}

fn formulaLog(z: vec2f) -> vec2f {
  return vec2f(formulaRealLog(formulaNorm(z)), formulaArgument(z));
}

fn formulaExp(z: vec2f) -> vec2f {
  let magnitude = formulaRealExp(z.x);
  if (z.y == 0.0) { return vec2f(magnitude, 0.0); }
  return magnitude * rotationCosSin(z.y);
}

fn formulaSqrt(z: vec2f) -> vec2f {
  if (all(z == vec2f(0.0))) { return z; }
  let large = sqrt(0.5 * (formulaNorm(z) + abs(z.x)));
  if (z.x >= 0.0) { return vec2f(large, z.y / (2.0 * large)); }
  return vec2f(abs(z.y) / (2.0 * large), select(large, -large, z.y < 0.0));
}

fn formulaSinhSmall(x: f32) -> f32 {
  let square = x * x;
  return x * (1.0 + square * (1.0 / 6.0 + square * (1.0 / 120.0 + square / 5040.0)));
}

fn formulaHyperbolic(x: f32) -> vec2f {
  let positive = formulaRealExp(abs(x));
  let negative = 1.0 / positive;
  let odd = select(0.5 * (positive - negative) * sign(x), formulaSinhSmall(x), abs(x) < 0.25);
  return vec2f(0.5 * (positive + negative), odd);
}

fn formulaSin(z: vec2f) -> vec2f {
  return rotationCosSin(z.x).yx * formulaHyperbolic(z.y);
}

fn formulaCos(z: vec2f) -> vec2f {
  return rotationCosSin(z.x) * formulaHyperbolic(z.y) * vec2f(1.0, -1.0);
}

fn formulaIndex(a: vec2f) -> bool {
  return a.y == 0.0 && abs(a.x) <= ${FORMULA_INDEX_LIMIT}.0 && trunc(a.x) == a.x;
}

fn formulaCharge(cost: i32) -> bool {
  formulaBudget -= cost;
  return formulaBudget >= 0 && !formulaFailed;
}

fn formulaPower(base: vec2f, exponent: vec2f) -> vec2f {
  if (exponent.y == 0.0 && abs(exponent.x) <= ${FORMULA_INDEX_LIMIT}.0 && trunc(exponent.x) == exponent.x) {
    var n = u32(abs(exponent.x));
    var value = formulaOne;
    var factor = base;
    if (exponent.x < 0.0) {
      if (all(base == vec2f(0.0))) { return formulaPole; }
      factor = formulaInv(base);
    }
    while (n > 0u) {
      if ((n & 1u) != 0u) { value = formulaMul(value, factor); }
      n >>= 1u;
      if (n > 0u) { factor = formulaMul(factor, factor); }
    }
    return value;
  }
  if (all(base == vec2f(0.0))) {
    return select(vec2f(0.0), formulaPole, exponent.y == 0.0 && exponent.x < 0.0);
  }
  return formulaExp(formulaMul(exponent, formulaLog(base)));
}
fn formulaSquaredNorm(z: vec2f) -> f32 { return dot(z, z); }
fn formulaLog10(z: vec2f) -> vec2f { return formulaLog(z) / 2.302585092994046; }
fn formulaAtanSqrt(z: vec2f) -> vec2f {
  if (all(z == vec2f(0.0))) { return z; }
  return sqrt(formulaNorm(z)) * rotationCosSin(0.5 * atan(z.y / z.x));
}
fn formulaTan(z: vec2f) -> vec2f { return formulaDiv(formulaSin(z), formulaCos(z)); }
fn formulaSinh(z: vec2f) -> vec2f { return formulaHyperbolic(z.x).yx * rotationCosSin(z.y); }
fn formulaCosh(z: vec2f) -> vec2f { return formulaHyperbolic(z.x) * rotationCosSin(z.y); }
fn formulaTanh(z: vec2f) -> vec2f { return formulaDiv(formulaSinh(z), formulaCosh(z)); }
fn formulaMod(z: vec2f, d: vec2f) -> vec2f {
  return select(z - d * floor(z / d), vec2f(0.0), d == vec2f(0.0));
}
fn formulaRotate(z: vec2f, a: vec2f) -> vec2f {
  return formulaRealExp(-a.y) * rotateByDirection(z, rotationCosSin(a.x));
}
fn formulaBoxFold(z: vec2f, r: vec2f) -> vec2f {
  return 2.0 * clamp(z, vec2f(-abs(r.x)), vec2f(abs(r.x))) - z;
}
const formulaQuadrature = array<vec2f, 4>(
  ${FORMULA_QUADRATURE.map(([node, weight]) => `vec2f(${node}, ${weight})`).join(',\n  ')}
);
const formulaQuadrature24 = array<vec2f, 24>(
  ${FORMULA_QUADRATURE_24.map(([node, weight]) => `vec2f(${node}, ${weight})`).join(',\n  ')}
);
`

const binaryOperators = { complexAdd: '+', complexSubtract: '-' }
const functionNames = {
  complexMultiply: 'formulaMul',
  complexDivide: 'formulaDiv',
  complexPower: 'formulaPower',
  complexExp: 'formulaExp',
  complexLog: 'formulaLog',
  complexLog10: 'formulaLog10',
  complexSin: 'formulaSin',
  complexCos: 'formulaCos',
  complexTan: 'formulaTan',
  complexSinh: 'formulaSinh',
  complexCosh: 'formulaCosh',
  complexTanh: 'formulaTanh',
  complexSqrt: 'formulaSqrt',
  complexAtanSqrt: 'formulaAtanSqrt',
  complexMod: 'formulaMod',
  complexFold: 'abs',
  complexBoxFold: 'formulaBoxFold',
  complexFract: 'fract',
  complexRotate: 'formulaRotate',
  complexFactorial: 'complexFactorial',
  complexZeta: 'complexZeta',
  convergenceDivide: 'convergenceDivide',
}

function readStaticHistory(node) {
  if (node.type === 'number') return Number(node.value)
  if (node.type === 'tuple' && readStaticHistory(node.items[1]) === 0) return readStaticHistory(node.items[0])
  if (node.type === 'unary' && node.op === '+') return readStaticHistory(node.arg)
  return NaN
}

export function createFormulaFormsEmitter(safeNumberLiteral, orbitHistory) {
  const helpers = []
  let nextHelper = 0

  const scalar = (node) => {
    if (node.type === 'number') return safeNumberLiteral(node.value)
    if (node.type === 'ident') {
      const names = {
        'Math.PI': 'formulaPi',
        'Math.E': '2.718281828459045',
        iterIndex: 'n',
        zReal: 'z.x',
        zImag: 'z.y',
        cReal: 'c.x',
        cImag: 'c.y',
      }
      if (Object.hasOwn(names, node.name)) return names[node.name]
    }
    return `(${emit(node)}).x`
  }
  function emit(node) {
    if (node.type === 'number') return `vec2f(${safeNumberLiteral(node.value)}, 0.0)`
    if (node.type === 'tuple') return `vec2f(${node.items.map(scalar).join(', ')})`
    if (node.type === 'ident') {
      if (/^(?:z|c|formlocal\d+)$/.test(node.name)) return node.name
      if (/^(?:Math\.(?:PI|E)|iterIndex|[zc](?:Real|Imag))$/.test(node.name)) return `vec2f(${scalar(node)}, 0.0)`
      throw new Error(`Unsupported identifier in formula form: ${node.name}`)
    }
    if (node.type === 'unary') return node.op === '-' ? `(-${emit(node.arg)})` : emit(node.arg)
    if (node.type !== 'call') throw new Error('Invalid expression in formula form')
    const { name, args } = node
    if (name === 'complexZetaCentral') return `complexZetaCentral(${emit(args[0])}, ${scalar(args[1])})`
    if (name === 'formpoly') return emitPolynomial(args.slice(1))
    if (name.startsWith('form')) return emitForm(name.slice(4), args)
    const values = args.map(emit)
    if (Object.hasOwn(binaryOperators, name)) return `(${values.join(` ${binaryOperators[name]} `)})`
    if (Object.hasOwn(functionNames, name)) return `${functionNames[name]}(${values.join(', ')})`
    const a = values[0]
    switch (name) {
      case 'complexAbs':
        return `vec2f(formulaNorm(${a}), 0.0)`
      case 'complexAbs2':
        return `vec2f(formulaSquaredNorm(${a}), 0.0)`
      case 'complexArg':
        return `vec2f(formulaArgument(${a}), 0.0)`
      case 'complexRe':
        return `vec2f((${a}).x, 0.0)`
      case 'complexIm':
        return `vec2f((${a}).y, 0.0)`
      case 'complexConj':
        return `(${a} * vec2f(1.0, -1.0))`
      case 'complexZAt':
      case 'complexZDelay': {
        const kind = name === 'complexZAt' ? 'At' : 'Delay'
        if (orbitHistory) return `orbitHistory${kind}(${scalar(args[0])}, n)`
        const index = readStaticHistory(args[0])
        if (!Number.isInteger(index) || index < 0)
          throw new Error('Direct WebGPU rendering requires a static non-negative integer history index')
        return `historyZ${kind}_${index}`
      }
      default:
        throw new Error(`Unsupported function in formula form: ${name}`)
    }
  }

  function emitPolynomial([argument, ...coefficients]) {
    const real = coefficients.map(readStaticHistory)
    const isReal = real.every(Number.isFinite)
    const key = `formulaEvaluate${nextHelper++}`
    const count = coefficients.length
    // 係数が定数なら、GPU にも組み込み定数として渡す。
    if (isReal) {
      helpers.push(`fn ${key}(x: vec2f) -> vec2f {
  if (!formulaCharge(${count - 1})) { return formulaPole; }
  let coefficients = array<f32, ${count}>(${real.map((value) => safeNumberLiteral(String(value))).join(', ')});
  var value = vec2f(coefficients[${count - 1}], 0.0);
  for (var k = ${count - 2}; k >= 0; k--) {
    value = formulaMul(value, x) + vec2f(coefficients[k], 0.0);
  }
  return value;
}`)
      return `${key}(${emit(argument)})`
    }
    const names = coefficients.map((_, index) => `coefficient${index}`)
    helpers.push(`fn ${key}(x: vec2f, ${names.map((name) => `${name}: vec2f`).join(', ')}) -> vec2f {
  if (!formulaCharge(${count - 1})) { return formulaPole; }
  var value = ${names.at(-1)};
  ${names
    .slice(0, -1)
    .reverse()
    .map((name) => `value = formulaMul(value, x) + ${name};`)
    .join('\n  ')}
  return value;
}`)
    return `${key}(${[argument, ...coefficients].map(emit).join(', ')})`
  }

  function emitForm(name, args) {
    const [bindings, values] = FORMULA_FORMS[name]
    const locals = args.slice(0, bindings).map((node) => `formlocal${readStaticHistory(node)}`)
    const parameters = args.slice(bindings, -1)
    const body = emit(args.at(-1))
    const lazyArgument = name === 'iflt' ? 2 : name === 'seriesslope' ? 3 : values
    const conditionOrBranch = lazyArgument < values ? emit(parameters[lazyArgument]) : ''
    const captures = [
      ...new Set(`${body} ${conditionOrBranch}`.match(/\b(?:formlocal\d+|historyZ(?:At|Delay)_\d+)\b/g) ?? []),
    ].filter((variable) => !locals.includes(variable))
    const inputs = parameters.slice(0, lazyArgument).map(emit)
    const argumentsNames = inputs.map((_, i) => `argument${i}`)
    const functionName = `formulaEvaluate${nextHelper++}`
    const signature = [
      'z: vec2f',
      'c: vec2f',
      'n: f32',
      ...[...captures, ...argumentsNames].map((variable) => `${variable}: vec2f`),
    ]
    const code = emitFormBody(name, locals, body, conditionOrBranch)
    helpers.push(`fn ${functionName}(${signature.join(', ')}) -> vec2f {\n${code}\n}`)
    return `${functionName}(${['z', 'c', 'n', ...captures, ...inputs].join(', ')})`
  }
  return { emit, helpers }
}

function emitFormBody(name, [variable, state], body, yesBranch) {
  if (name === 'let') return `let ${variable} = argument0;\nreturn ${body};`
  if (name === 'iflt') return `if (argument0.x < argument1.x) { return ${yesBranch}; }\nreturn ${body};`
  if (name === 'integral') {
    return `
  if (!formulaIndex(argument2) || argument2.x < 1.0 || argument2.x > ${FORMULA_LOOP_LIMIT}.0) {
    formulaFailed = true;
    return formulaPole;
  }
  if (argument3.y != 0.0 || (argument3.x != 4.0 && argument3.x != 24.0)) {
    formulaFailed = true;
    return formulaPole;
  }
  let count = i32(argument2.x);
  let points = u32(argument3.x);
  if (!formulaCharge(i32(points) * count)) { return formulaPole; }
  let dx = (argument1 - argument0) / argument2.x;
  var total = vec2f(0.0);
  for (var panel = 0; panel < count && formulaBudget >= 0 && !formulaFailed; panel++) {
    for (var q = 0u; q < points && formulaBudget >= 0 && !formulaFailed; q++) {
      var point = formulaQuadrature24[q];
      if (points == 4u) { point = formulaQuadrature[q]; }
      let ${variable} = argument0 + dx * (f32(panel) + point.x);
      total += point.y * ${body};
    }
  }
  return formulaMul(dx, total);`
  }
  if (name === 'seriesslope')
    return `
  if (!formulaIndex(argument0) || argument0.x < 0.0 || argument0.x > ${FORMULA_LOOP_LIMIT}.0) {
    formulaFailed = true;
    return formulaPole;
  }
  let count = i32(argument0.x);
  if (!formulaCharge(count)) { return formulaPole; }
  var term = argument1;
  var slope = argument2;
  var total = slope;
  for (var k = 1; k <= count && formulaBudget >= 0 && !formulaFailed; k++) {
    let ${variable} = vec2f(f32(k), 0.0);
    let ratio = ${yesBranch};
    slope = formulaMul(slope, ratio) + formulaMul(term, ${body});
    total += slope;
    term = formulaMul(term, ratio);
  }
  return total;`
  if (name === 'series')
    return `
  if (!formulaIndex(argument1) || argument1.x < 0.0 || argument1.x > ${FORMULA_LOOP_LIMIT}.0) {
    formulaFailed = true;
    return formulaPole;
  }
  let count = i32(argument1.x);
  if (!formulaCharge(count)) { return formulaPole; }
  var term = formulaOne;
  var total = formulaOne;
  for (var k = 1; k <= count && formulaBudget >= 0 && !formulaFailed; k++) {
    let ${variable} = vec2f(f32(k), 0.0);
    term = formulaMul(formulaMul(term, argument0), ${body});
    total += term;
  }
  return total;`
  const iterate = name === 'iterate' || name === 'iterateuntil'
  const rangeCheck = iterate ? '!formulaIndex(argument0)' : '!formulaIndex(argument0) || !formulaIndex(argument1)'
  const start = iterate ? '0' : 'i32(argument0.x)'
  const count = iterate ? 'i32(argument0.x)' : 'max(0, i32(argument1.x) - start + 1)'
  const initial = iterate ? 'argument1' : name === 'prod' ? 'formulaOne' : 'vec2f(0.0)'
  const stop =
    name === 'iterateuntil'
      ? 'if (formulaNorm(total - previous) <= formulaNorm(argument2) * (1.0 + formulaNorm(total))) { break; }'
      : ''
  const update = iterate
    ? `total = ${body};`
    : name === 'prod'
      ? `total = formulaMul(total, ${body});`
      : `total += ${body};`
  return `
  if (${rangeCheck}) { formulaFailed = true; return formulaPole; }
  let start = ${start};
  let count = ${count};
  if (count < 0 || count > ${FORMULA_LOOP_LIMIT}) { formulaFailed = true; return formulaPole; }
  if (!formulaCharge(count)) { return formulaPole; }
  var total = ${initial};
  for (var k = 0; k < count && formulaBudget >= 0 && !formulaFailed; k++) {
    let ${variable} = vec2f(f32(start + k), 0.0);
    ${iterate ? `let ${state} = total;` : ''}
    ${stop ? 'let previous = total;' : ''}
    ${update}
    ${stop}
  }
  return total;`
}

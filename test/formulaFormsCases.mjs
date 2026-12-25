import { compileIterationFunction } from '../customFunctionParser.mjs'
import { approximationExpressions } from '../formulaPresets.mjs'
import { functionPresets } from '../functionPresets.mjs'
import {
  CONVERGENCE_WGSL,
  compileIterationToWGSL,
  getCustomFunctionWgslHelpers,
  wgslIterationStep,
} from '../wgslCompiler.mjs'

const zetaNewton = functionPresets.find(({ label }) => label === 'Newton · Zeta Zeros').expr

export const formulaCases = [
  ['((64^10+4)-64^10)*z+c', [1, -2], [4, -8]],
  ['(64^10-(64^10+4))*z+c', [1, -2], [-4, 8]],
  ['f(x) = x*x; f(f(z))', [2, 0], [16, 0]],
  ['let(zarg,2*z,shift,zarg+1,shift^2)', [1, 0], [9, 0]],
  ['series(k,z,3,1/k)', [2, 0], [19 / 3, 0]],
  ['seriesSlope(k,3,z,1,z,1)', [2, 0], [49, 0]],
  ['poly(z,1,2,3)', [2, 0], [17, 0]],
  ['integral(t,0,z,1,24,t*t)', [1, 1], [-2 / 3, 2 / 3]],
  ['iterateUntil(k,w,10,1,0.1,w/2)', [0, 0], [0.0625, 0]],
  ['iterateUntil(k,w,3,0,0,iflt(k,1,w,w+1))', [0, 0], [0, 0]],
  ['let(w,3,let(w,w+1,w)+w)', [0, 0], [7, 0]],
  ['sum(k,-1,1,sum(j,0,2,k+2*j))', [0, 0], [18, 0]],
  ['sum(k,0,z,k^2)', [3, 0], [14, 0]],
  ['sum(k,0,z,2k)', [3, 0], [12, 0]],
  ['sum(k,1,0,k)+prod(k,1,0,k)', [0, 0], [1, 0]],
  ['prod(k,1,4,k)', [0, 0], [24, 0]],
  ['let(w,1e-3,w^-3)', [0, 0], [1e9, 0]],
  ['let(w,-1,w^16777215)', [0, 0], [-1, 0]],
  ['iterate(k,w,3,z,w*w+1)', [1, 0], [26, 0]],
  ['iterate(k,w,0,i,w+1)', [0, 0], [0, 1]],
  ['integral(t,0,z,4,t*t)', [1, 1], [-2 / 3, 2 / 3]],
  ['iflt(z,0,3,sum(k,1,257,k))', [-1, 0], [3, 0]],
  ['iflt(z,0,3,sum(k,1,257,k))', [0, 0], [1e20, 0]],
  ['sum(k,1,256,sum(j,1,256,1))', [0, 0], [1e20, 0]],
  ['sum(k,1,z,k)', [2, 1], [1e20, 0]],
  ['integral(t,0,1,0,t)', [0, 0], [1e20, 0]],
  ['sum(k,1,2,zDelay(1)+k)', [0, 0], [7, -2]],
  ['sum(k,0,n,k)', [0, 0], [1, 0]],
  // 原点の偏角は、フォームの有無によらず CPU と同じ 0 とする。
  ['arg(z)', [0, 0], [0, 0]],
  ['arg(Re(z))+2', [0, 0], [2, 0]],
  ['let(w,z,arg(w))', [0, 0], [0, 0]],
  ['arg(z)', [-1.5, 0], [Math.PI, 0]],
  // 負の実数の平方根と対数は、虚部が正の主値になる。
  ['sqrt(z)', [-1.5, 0], [0, Math.sqrt(1.5)]],
  ['sqrt(z)', [-1.5, -0.7], [0.27865259349653004, -1.2560442937501617]],
  ['sqrt(Re(z)+1)', [-1.5, 0.7], [0, Math.SQRT1_2]],
  ['sqrt(-1.5)', [0, 0], [0, Math.sqrt(1.5)]],
  ['let(w,z,sqrt(w))', [-1.5, 0], [0, Math.sqrt(1.5)]],
  ['ln(Re(z))', [-1.5, 0], [Math.log(1.5), Math.PI]],
  ['ln(sin(Re(z)))', [-1.5, 0], [Math.log(Math.sin(1.5)), Math.PI]],
  ['ln(-1.5)', [0, 0], [Math.log(1.5), Math.PI]],
  ['log(Re(z))', [-1.5, 0], [Math.log10(1.5), Math.PI / Math.LN10]],
  // 引数が差の式でも、虚部の計算で項の符号を保つ。
  ['sqrt(z-1)', [0, 1.5], [0.6335517491618166, 1.1838022718621541]],
  ['sqrt(1-z)', [1.5, 0.7], [0.4244010642683773, -0.8246916171225044]],
  // 積の実部が -0 になっても、虚軸上の偏角の符号を保つ。
  ['ln(-z)', [0, 1.5], [Math.log(1.5), -Math.PI / 2]],
  ['arg(z*i)', [1.5, 0], [Math.PI / 2, 0]],
  ['(z*i)^0.5', [-1.5, 0], [Math.sqrt(0.75), -Math.sqrt(0.75)]],
  // mpmath の40桁演算による参照値。ここでの入力は各プリセットの近似範囲内。
  [approximationExpressions.besselJ0, [-3, -0.25], [-0.2717632835625776, -0.08522671296599849]],
  [approximationExpressions.besselJ0, [0, 0], [1.0, 0.0]],
  [approximationExpressions.besselJ0, [2.404825557695773, 0], [-6.10876525973673e-17, 0.0]],
  [approximationExpressions.besselJ1, [-3, 2], [-0.7801488485792538, -1.2609820602388484]],
  [approximationExpressions.besselJ1, [2, 0], [0.5767248077568734, 0.0]],
  ['zeta(z)', [0, 0], [-0.5, 0], 2e-6],
  ['zeta(z)', [-2, 0], [0, 0], 1e-7],
  ['zeta(z)', [-20, 0.01], [0.01564440816221778, 1.322768638111148], 4e-5],
  ['zeta(z)', [0.5, 79.33737502024937], [0, 0], 1e-4],
  ['zeta(z)', [0.5, -82.91038085408603], [0, 0], 1e-4],
  ['zeta(z)', [0.5, 200], [4.590577374969053, -3.189401247579144], 1e-4],
  [approximationExpressions.zetaPrime, [0, 0], [-0.9189385332046728, 0.0]],
  [approximationExpressions.zetaPrime, [0.5, 14.1347251], [0.7832965022770807, 0.12469985539037501]],
  [approximationExpressions.zetaPrime, [0.5, 21.0220396], [1.109295579648611, -0.24872973759672604]],
  [zetaNewton, [0.5, 17.5], [2.398304594149993, 17.17846243389828], 4e-5],
  [zetaNewton, [0.5, 20.24], [0.813866030811598, 20.90193436031948]],
  [zetaNewton, [0.5, 20.26], [0.79958306869623, 20.9096651115627]],
  [approximationExpressions.errorFunction, [1, 2], [-0.536643565778565, -5.049143703447035]],
  [approximationExpressions.errorFunction, [2, -2], [1.1513108663980691, -0.1272916294631408]],
  [approximationExpressions.lambertW, [-1, 0], [-0.31813150520476413, 1.3372357014306895]],
  [approximationExpressions.lambertW, [1, 0], [0.5671432904097838, 0.0]],
  [approximationExpressions.lambertW, [-0.368, 0], [-0.9997815589515944, 0.025598720984392642]],
  [approximationExpressions.lambertW, [-1, -0.001], [-0.3175376750528053, -1.336538830793864]],
  [approximationExpressions.weierstrassP, [0.5, 0.5], [1.578465251940714e-40, -1.7489472011757697e-56]],
  [approximationExpressions.weierstrassP, [0.25, 0.125], [8.109834623634848, -9.644273035921975]],
  [approximationExpressions.weierstrassP, [1.25, 1.125], [8.109834623634848, -9.644273035921975]],
  [approximationExpressions.dilog, [0.5, -0.25], [0.5458675049640797, -0.33913769923976905]],
  [approximationExpressions.dilog, [1, 0], [1.6449340668482264, 0.0]],
  [approximationExpressions.dilog, [2, 0], [2.4674011002723395, -2.177586090303602]],
  [approximationExpressions.dilog, [2, 0.001], [2.4658305540763403, 2.1775864828359683]],
  [approximationExpressions.dilog, [0, -5.5], [-1.8561193990080895, -2.858970204204559]],
  [approximationExpressions.digamma, [-1, 0.25], [0.4352706507186617, 4.630552142937565]],
  [approximationExpressions.digamma, [1, 0], [-0.5772156649015329, 0.0]],
  [approximationExpressions.airyAi, [0, 0], [0.3550280538878172, 0.0]],
  [approximationExpressions.airyAi, [3, -2], [-0.00967720105861024, -0.005524689111732706]],
  [approximationExpressions.airyAiPrime, [0, 0], [-0.2588194037928068, 0.0]],
  [approximationExpressions.airyAiPrime, [3, -2], [0.020990085245160245, 0.005347465695574646]],
  [approximationExpressions.airyAiPrime, [4.99, -0.00001], [-0.00025288791911267543, -5.5312075253243495e-9], 2e-6],
  [approximationExpressions.hurwitzZeta, [2, 0], [2.5418796476716063, 0.0]],
  [approximationExpressions.hurwitzZeta, [0.6, 21], [1.0290019551845528, -0.5586028962989491]],
  [approximationExpressions.jacobiSn, [0, 2], [1.1680066898759586e-56, -9.63973127197119]],
  [approximationExpressions.jacobiSn, [1, 0.25], [0.8246007688916366, 0.12205773405895322]],
  [approximationExpressions.jacobiCn, [3, 2], [0.3870950101755002, -1.9266667770162853]],
  [approximationExpressions.jacobiDn, [2, -2], [-0.10427037725240515, -0.10207346357401861]],
]

function assertValue(description, actual, expected, tolerance) {
  const error = Math.hypot(actual[0] - expected[0], actual[1] - expected[1])
  if (!(error <= tolerance * Math.max(1, Math.hypot(...expected)))) {
    throw new Error(`${description}: expected ${expected}, got ${Array.from(actual)}`)
  }
}

export function checkFormulaFormsCpu() {
  for (const [formula, z, expected] of formulaCases) {
    assertValue(
      `CPU ${formula} at ${z}`,
      compileIterationFunction(formula)(...z, 0, 0, 1, { z: [[2, -1]] }),
      expected,
      2e-7,
    )
  }
}

export async function checkFormulaFormsGpu(device) {
  const formulas = [...new Set(formulaCases.map(([formula]) => formula))]
  const iterations = formulas.map((formula, index) => {
    const iteration = compileIterationToWGSL(formula)
    const rename = (code = '') => code.replaceAll('formulaEvaluate', `formulaTest${index}_`)
    return {
      ...iteration,
      step: rename(iteration.step),
      helpers: rename(iteration.helpers),
      seed: iteration.seed && rename(iteration.seed),
      residual: iteration.residual && rename(iteration.residual),
      tolerance: iteration.tolerance && rename(iteration.tolerance),
    }
  })
  const cases = iterations
    .map(
      (iteration, index) => `
    case ${index}u: {
      ${wgslIterationStep(iteration, 'answer')}
      results[id.x] = answer;
    }`,
    )
    .join('\n')
  const helpers = getCustomFunctionWgslHelpers({ helpers: iterations.map((entry) => entry.helpers).join('\n') })
  const shader = device.createShaderModule({
    code: `
    ${helpers}
    ${CONVERGENCE_WGSL}
    @group(0) @binding(0) var<storage, read> samples: array<vec4f>;
    @group(0) @binding(1) var<storage, read_write> results: array<vec2f>;
    @compute @workgroup_size(32)
    fn main(@builtin(global_invocation_id) id: vec3u) {
      if (id.x >= arrayLength(&results)) { return; }
      let sample = samples[id.x];
      let z = sample.xy;
      let c = vec2f(0.0);
      let n = 1.0;
      let historyZDelay_1 = vec2f(2.0, -1.0);
      switch u32(sample.z) {
        ${cases}
        default: {}
      }
    }
  `,
  })
  const errors = (await shader.getCompilationInfo()).messages.filter(({ type }) => type === 'error')
  if (errors.length) throw new Error(errors.map(({ message }) => message).join('\n'))
  const pipeline = await device.createComputePipelineAsync({
    layout: 'auto',
    compute: { module: shader, entryPoint: 'main' },
  })
  const samples = Float32Array.from(formulaCases.flatMap(([formula, z]) => [...z, formulas.indexOf(formula), 0]))
  const source = device.createBuffer({
    size: samples.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  })
  const result = device.createBuffer({
    size: 8 * formulaCases.length,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  })
  const readback = device.createBuffer({ size: result.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
  try {
    device.queue.writeBuffer(source, 0, samples)
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: source } },
        { binding: 1, resource: { buffer: result } },
      ],
    })
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, bindGroup)
    pass.dispatchWorkgroups(Math.ceil(formulaCases.length / 32))
    pass.end()
    encoder.copyBufferToBuffer(result, 0, readback, 0, result.size)
    device.queue.submit([encoder.finish()])
    await readback.mapAsync(GPUMapMode.READ)
    const actual = new Float32Array(readback.getMappedRange())
    formulaCases.forEach(([formula, z, expected, tolerance = 2e-4], i) => {
      assertValue(`WebGPU ${formula} at ${z}`, actual.subarray(i * 2, i * 2 + 2), expected, tolerance)
    })
  } finally {
    source.destroy()
    result.destroy()
    readback.destroy()
  }
}

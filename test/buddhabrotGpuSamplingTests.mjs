import assert from 'node:assert/strict'
import { createGpuSamplingPipelines } from '../buddhabrotGpuSampling.mjs'
globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, UNIFORM: 4 }
function device(failAt = Infinity) {
  const buffers = [], entries = []
  let pipelines = 0
  return {
    buffers, entries,
    createBuffer(options) {
      const buffer = { ...options, destroyed: 0, destroy() { this.destroyed++ } }
      buffers.push(buffer)
      return buffer
    },
    createShaderModule: () => ({}),
    createComputePipeline({ compute }) {
      if (++pipelines === failAt) throw new Error('GPU pipeline unavailable')
      return { compute, getBindGroupLayout: () => ({}) }
    },
    createBindGroup({ entries: bindings }) { entries.push(bindings); return {} },
  }
}
const uniformAndDensity = Array.from({ length: 6 }, () => ({}))
const gpu = device()
const sampling = createGpuSamplingPipelines(gpu, 'shader', uniformAndDensity, 480000, true)
assert.deepEqual(sampling.passes.map(p => p.pipeline.compute.entryPoint), ['classify', 'main'])
assert.deepEqual(gpu.entries[0].map(e => e.binding), [0, 1, 2, 3, 4, 5, 6, 7], 'Short trajectories use the same density buffers')
assert.equal(gpu.buffers[0].size, 480000 * 4)
assert.equal(gpu.buffers[1].size, 4)
sampling.destroy()
assert.ok(gpu.buffers.every(b => b.destroyed === 1), 'Completion/Stop must release both queue buffers')
for (const failedPipeline of [1, 2]) {
  const broken = device(failedPipeline)
  assert.throws(() => createGpuSamplingPipelines(broken, 'shader', uniformAndDensity, 480000, true))
  assert.ok(broken.buffers.every(b => b.destroyed === 1), 'Partial setup failure leaked queues')
}
const small = device()
const fallback = createGpuSamplingPipelines(small, 'shader', uniformAndDensity, 16, false)
assert.equal(fallback.passes.length, 1)
assert.equal(small.buffers.length, 0, 'Small/limited GPU jobs must avoid queue allocation')
fallback.destroy()
const wide = device()
const highBuffers = Array.from({ length: 3 }, () => ({}))
const wideSampling = createGpuSamplingPipelines(wide, 'wide shader', uniformAndDensity, 160, true, highBuffers)
assert.deepEqual(wide.entries[0].map(e => e.binding), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
assert.deepEqual(wide.entries[0].slice(-3).map(e => e.resource.buffer), highBuffers)
assert.deepEqual(wide.entries[1].map(e => e.binding), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
assert.deepEqual(wide.entries[1].slice(-3).map(e => e.resource.buffer), highBuffers)
wideSampling.destroy()
const colored = device()
const coloredSampling = createGpuSamplingPipelines(colored, 'palette shader', uniformAndDensity, 160, true, highBuffers, 1024)
assert.equal(coloredSampling.prepareColors.pipeline.compute.entryPoint, 'prepareColors')
assert.deepEqual(colored.entries[0].map(e => e.binding), [0, 4, 5, 11])
const colorTable = colored.entries[0].at(-1).resource.buffer
assert.equal(colorTable.size, 1024 * 16)
assert.equal(colorTable.usage, GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE)
assert.equal(colored.entries[1].at(-1).resource.buffer, colorTable)
assert.equal(colored.entries[2].at(-1).resource.buffer, colorTable)
coloredSampling.destroy()
assert.ok(colored.buffers.every(b => b.destroyed === 1))
console.log('PASS: generic GPU queue binding, bounded capacity, cleanup on Stop/completion/setup failure and small-job path')

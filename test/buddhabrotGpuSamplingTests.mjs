import assert from 'node:assert/strict'
import { createGpuSamplingPipelines, planBuddhabrotGpuBatches } from '../buddhabrotGpuSampling.mjs'
import { advanceRecordedTrajectories } from '../buddhabrotGpuPlayback.mjs'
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

// 標本をまとめても、停止時に完了を待つ標本数とGPUのキュー上限は増やさない。
{
  const standard = { pixels: 377 * 440, samples: Infinity, maxIter: 1000,
    maxGroups: 65_535, maxBindingBytes: 134_217_728, interactive: false, hardware: true }
  for (const pixels of [377 * 440, 754 * 880, 1920 * 1080]) {
    for (const samples of [1000, pixels + 10, pixels * 3, Infinity]) {
      const test = { ...standard, pixels, samples }
      const original = planBuddhabrotGpuBatches({ ...test, hardware: false })
      const actual = planBuddhabrotGpuBatches(test)
      assert.ok(actual.invocations * actual.completionBatches <= original.invocations * original.completionBatches)
      assert.ok(actual.invocations <= samples && actual.invocations <= actual.capacity)
    }
  }
  assert.deepEqual(planBuddhabrotGpuBatches(standard), {
    capacity: 331_760, invocations: 331_760, completionBatches: 4,
  })
  for (const constraint of [{ interactive: true }, { hardware: false }, { maxIter: 1001 }, { maxIter: 32 },
    { maxGroups: 4000 }, { maxBindingBytes: 1_000_000 }, { pixels: 1920 * 1080 }, { samples: 125_000 }]) {
    assert.equal(planBuddhabrotGpuBatches({ ...standard, ...constraint }).capacity, constraint.pixels ?? standard.pixels)
  }
}


// 縮小した枠の軌道は次のステップを失わない。黒や画面外の点も1ステップだが、描画には渡さない。
{
  const track = visits => ({ words: Uint32Array.from(visits.flat()), next: 0 })
  const active = [
    track([[1, 1, 0, 0], [0xffffffff, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 1]]),
    track([[4, 0, 1, 0], [5, 5, 0, 0]]),
  ]
  const visible = []
  const visit = (...v) => visible.push(v)
  assert.equal(advanceRecordedTrajectories(active, 2, visit), 0)
  assert.equal(advanceRecordedTrajectories(active, 1, visit), 0)
  assert.equal(advanceRecordedTrajectories(active, 1, visit), 0)
  assert.equal(advanceRecordedTrajectories(active, 2, visit), 2)
  assert.equal(active.length, 0)
  assert.deepEqual(visible, [[1, 1, 0, 0], [4, 0, 1, 0], [3, 0, 0, 1], [5, 5, 0, 0]])
}

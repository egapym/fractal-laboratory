import assert from 'node:assert/strict'
import { createGpuSamplingPipelines, planBuddhabrotGpuBatches } from '../buddhabrotGpuSampling.mjs'
import { createLanePipelines, getLaneCapacity, planLaneGroup } from '../buddhabrotLaneGpu.mjs'
import { advanceRecordedTrajectories } from '../buddhabrotGpuPlayback.mjs'
globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, UNIFORM: 4, COPY_SRC: 8, MAP_READ: 16 }
globalThis.GPUMapMode = { READ: 1 }
function device(failAt = Infinity) {
  const buffers = [], groups = [], writes = []
  let pipelines = 0
  const createComputePipeline = ({ compute }) => {
    if (++pipelines === failAt) throw new Error('GPU pipeline unavailable')
    return { compute, getBindGroupLayout: () => ({}) }
  }
  return {
    buffers, groups, writes, counts: new Uint32Array(8),
    createBuffer(options) {
      const buffer = { ...options, destroyed: 0, destroy() { this.destroyed++ }, unmap() {},
        mapAsync: async () => {}, getMappedRange: () => this.counts.buffer }
      buffers.push(buffer)
      return buffer
    },
    createShaderModule: () => ({}),
    createComputePipeline,
    createComputePipelineAsync: async (options) => createComputePipeline(options),
    createBindGroup({ entries }) { groups.push(entries.map(({ binding }) => binding)); return {} },
    createCommandEncoder: () => ({
      clearBuffer() {}, copyBufferToBuffer() {}, finish: () => ({}),
      beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
    }),
    queue: { submit() {}, writeBuffer: (buffer, offset, data) => writes.push([buffer.label, offset, ...data]) },
  }
}

// 1標本1レーンの描画は、列を確保しない。
{
  const buffers = Array.from({ length: 5 }, () => ({}))
  const plain = device()
  const sampling = createGpuSamplingPipelines(plain, 'shader', buffers)
  assert.deepEqual(plain.groups, [[0, 1, 4, 5, 8]])
  assert.equal(plain.buffers.length, 0)
  sampling.destroy()
  const colored = device()
  createGpuSamplingPipelines(colored, 'shader', buffers, 1024).destroy()
  assert.deepEqual(colored.groups, [[0, 4, 5, 11], [0, 1, 4, 5, 8, 12]])
  assert.equal(colored.buffers[0].size, 1024 * 16)
  assert.ok(colored.buffers.every(b => b.destroyed === 1))
  const broken = device(2)
  assert.throws(() => createGpuSamplingPipelines(broken, 'shader', buffers, 1024))
  assert.ok(broken.buffers.every(b => b.destroyed === 1), 'Partial setup failure leaked buffers')
}

// 判定と再生を分けた描画。どの段階も WebGPU が保証する8個のストレージバッファに収める。
const lane = { uniforms: {}, bands: [{}, {}], histogram: [{}, {}], pixels: 1000, capacity: 4096, flights: 2, colorCount: 1024 }
{
  const gpu = device()
  const lanes = await createLanePipelines(gpu, 'shader', { ...lane, checked: false })
  assert.equal(lanes.slots.length, 2)
  assert.equal(gpu.buffers.filter(b => b.label === 'Buddhabrot long samples').length, 2)
  assert.ok(gpu.groups.every(bindings => bindings.filter(b => ![0, 4, 5, 12].includes(b)).length <= 8))

  // 歩数の上限で残った件数。余分に進んだ取り出し位置は、実際の件数で頭打ちにする。
  gpu.counts.set([100, 164, 40, 25, 0, 0, 0, 0])
  let words = await lanes.start(lanes.slots[0], 1000)
  assert.equal(words.remaining, 15)
  assert.ok(!words.invalid && !words.overflow)
  gpu.counts.set([100, 60, 70, 134, 0, 0, 0, 0])
  words = await lanes.start(lanes.slots[0], 1000)
  assert.equal(words.remaining, 40)
  gpu.writes.length = 0
  await lanes.resume(lanes.slots[0], words)
  assert.deepEqual(gpu.writes, [['Buddhabrot lane counts', 0, 100, 60, 70, 70, 0, 0, 0, 0]],
    'Accepted orbits must not be skipped after an over-advanced fetch position')
  gpu.counts.set([4097, 0, 0, 0, 0, 0, 1, 0])
  words = await lanes.start(lanes.slots[1], 1000)
  assert.ok(words.overflow && words.invalid)
  lanes.destroy()
  assert.ok(gpu.buffers.every(b => b.destroyed === 1), 'Completion/Stop must release every queue buffer')

  const checked = device()
  const safe = await createLanePipelines(checked, 'shader', { ...lane, checked: true })
  assert.ok(checked.groups.some(bindings => bindings.includes(8)), 'Checked additions need the high words')
  assert.ok(!checked.buffers.some(b => b.label === 'Buddhabrot density audit'))
  safe.rebase()
  assert.equal(checked.writes.length, 0)
  safe.destroy()
  for (const failAt of [1, 3, 5]) {
    const broken = device(failAt)
    await assert.rejects(createLanePipelines(broken, 'shader', { ...lane, checked: false }))
    assert.ok(broken.buffers.every(b => b.destroyed === 1), 'Partial setup failure leaked queues')
  }
}

// 一群の大きさ。実測前は全標本が長い軌道でも列に収まり、実測後も列の余裕を残す。
{
  const maxGroups = 65_535
  for (const pixels of [1, 1200, 377 * 440, 754 * 880, 3840 * 2160]) {
    const capacity = getLaneCapacity(pixels, Infinity, maxGroups, 134_217_728)
    const plan = (options) => planLaneGroup({ pixels, capacity, maxGroups, interactive: false, ...options })
    assert.ok(plan({}) <= capacity)
    assert.ok(plan({ interactive: true }) <= Math.min(pixels, capacity))
    for (const share of [0, 0.01, 0.1, 0.5, 1]) {
      const size = plan({ measured: { samples: 1000, queued: 1000 * share } })
      assert.ok(size >= 1 && size <= maxGroups * 64 && size <= Math.max(capacity, pixels * 8))
      assert.ok(size <= capacity || size * share <= capacity * 0.751, 'Expected queue exceeds its capacity')
    }
  }
  assert.equal(getLaneCapacity(1e6, Infinity, maxGroups, 1_000_000), 62_500)
  // 少数の標本では列を縮める。長さの種類は増やさない。
  assert.deepEqual([32768, 100_000, 131_073, 1e7].map((samples) => getLaneCapacity(1e6, samples, maxGroups, 134_217_728)),
    [131072, 131072, 262144, 524288])
}

// 1標本1レーンの描画が、完了通知までに待つ標本数。
{
  const standard = { pixels: 377 * 440, samples: Infinity, maxIter: 32, interactive: false }
  assert.deepEqual(planBuddhabrotGpuBatches(standard), { invocations: 165_880, completionBatches: 8 })
  assert.equal(planBuddhabrotGpuBatches({ ...standard, interactive: true }).completionBatches, 1)
  assert.equal(planBuddhabrotGpuBatches({ ...standard, maxIter: 1e6 }).completionBatches, 1)
  assert.equal(planBuddhabrotGpuBatches({ ...standard, samples: 1000 }).invocations, 1000)
}
console.log('PASS: GPU queue binding, bounded capacity, resume positions and cleanup on Stop/completion/setup failure')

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

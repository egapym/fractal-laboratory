/** Fractal Laboratory プロジェクトの一部。ライセンスは GPL-3.0。 */
import { MAX_RENDER_POINT_BATCH_SIZE } from './buddhabrotRenderConfig.mjs'

// 画素番号と色の整数寄与を1ステップずつ記録する。画面外や色が黒い点もステップとしては数える。
export const ORBIT_VISIT_WORDS = 4
const INVISIBLE_PIXEL = 0xffffffff
export const MAX_DEPOSIT_VISITS = 16384

// 長い軌道でも readback を小さく保つ。必要な長さに対応できないデバイスでは呼び出し側が CPU へ切り替える。
export function createGpuOrbitPlayback(device, code, { uniforms, uniformOffset, histogramBindings, bandBindings, maxIter }) {
  const rowWords = 1 + (maxIter + 1) * ORBIT_VISIT_WORDS
  const rowBytes = rowWords * 4
  const capacity = Math.min(MAX_RENDER_POINT_BATCH_SIZE,
    Math.floor(Math.min(8 * 1024 * 1024, device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) / rowBytes))
  if (capacity < 1) throw new Error('Buddhabrot trajectory exceeds the GPU playback buffer limit')
  const makeBuffer = (label, size, usage) => device.createBuffer({ label, size, usage })
  let records, staging, visits, presented, presentationReadback
  const destroy = () => {
    records?.destroy()
    staging?.destroy()
    visits?.destroy()
    presented?.destroy()
    presentationReadback?.destroy()
  }
  try {
    records = makeBuffer('Buddhabrot trajectory records', capacity * rowBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    staging = makeBuffer('Buddhabrot trajectory readback', capacity * rowBytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    visits = makeBuffer('Buddhabrot visible trajectory steps', MAX_DEPOSIT_VISITS * ORBIT_VISIT_WORDS * 4,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
    const presentationBytes = MAX_RENDER_POINT_BATCH_SIZE * ORBIT_VISIT_WORDS * 4
    presented = makeBuffer('Buddhabrot sparse presented density', presentationBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    presentationReadback = makeBuffer('Buddhabrot sparse presentation readback', presentationBytes,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    const module = device.createShaderModule({ code })
    const uniform = { binding: 0, resource: { buffer: uniforms } }
    const makePass = (entryPoint, bindings) => {
      const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint } })
      const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [uniform, ...bindings] })
      return { pipeline, group }
    }
    const recordPass = makePass('recordTrajectory', [...bandBindings, { binding: 13, resource: { buffer: records } }])
    const visitBinding = { binding: 14, resource: { buffer: visits } }
    const depositPass = makePass('depositTrajectoryVisits', [...histogramBindings, visitBinding])
    const readPass = makePass('readTrajectoryDensity', [...histogramBindings, visitBinding, { binding: 15, resource: { buffer: presented } }])
    const dispatch = (encoder, { pipeline, group }, count) => {
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      pass.dispatchWorkgroups(Math.ceil(count / 64))
      pass.end()
    }
    const sampleOffsets = new Uint32Array(3)
    const countWord = new Uint32Array(1)
    const writeCount = count => {
      countWord[0] = count
      device.queue.writeBuffer(uniforms, uniformOffset, countWord)
    }
    function beginDeposit(words) {
      const count = words.length / ORBIT_VISIT_WORDS
      writeCount(count)
      device.queue.writeBuffer(visits, 0, words)
      const encoder = device.createCommandEncoder()
      dispatch(encoder, depositPass, count)
      return { encoder, count }
    }
    return {
      capacity, destroy,
      async record(count, offset) {
        writeCount(count)
        sampleOffsets[1] = offset
        sampleOffsets[2] = Math.floor(offset / 0x100000000)
        device.queue.writeBuffer(uniforms, 96, sampleOffsets)
        const encoder = device.createCommandEncoder()
        dispatch(encoder, recordPass, count)
        encoder.copyBufferToBuffer(records, 0, staging, 0, count * rowBytes)
        device.queue.submit([encoder.finish()])
        await staging.mapAsync(GPUMapMode.READ, 0, count * rowBytes)
        try {
          const words = new Uint32Array(staging.getMappedRange(0, count * rowBytes))
          const accepted = []
          for (let i = 0; i < count; i++) {
            const start = i * rowWords
            const length = words[start]
            if (length > maxIter + 1) throw new Error('Invalid GPU Buddhabrot trajectory length')
            if (length) accepted.push({ words: words.slice(start + 1, start + 1 + length * ORBIT_VISIT_WORDS), next: 0 })
          }
          return accepted
        } finally {
          staging.unmap()
        }
      },
      deposit(words) {
        if (!words.length) return
        const { encoder } = beginDeposit(words)
        device.queue.submit([encoder.finish()])
      },
      async present(words) {
        const { encoder, count } = beginDeposit(words)
        dispatch(encoder, readPass, count)
        const bytes = words.byteLength
        encoder.copyBufferToBuffer(presented, 0, presentationReadback, 0, bytes)
        device.queue.submit([encoder.finish()])
        await presentationReadback.mapAsync(GPUMapMode.READ, 0, bytes)
        try {
          return new Float32Array(presentationReadback.getMappedRange(0, bytes)).slice()
        } finally {
          presentationReadback.unmap()
        }
      },
    }
  } catch (error) {
    destroy()
    throw error
  }
}

// 先頭の同時枠だけを進める。枠を減らしても、余った軌道は捨てずに再開できる。
export function advanceRecordedTrajectories(active, limit, visit) {
  let remaining = 0
  const total = active.length
  for (let i = 0; i < total; i++) {
    const track = active[i]
    if (i < limit) {
      const { words, next } = track
      const pixel = words[next], r = words[next + 1], g = words[next + 2], b = words[next + 3]
      track.next += ORBIT_VISIT_WORDS
      if (pixel !== INVISIBLE_PIXEL && (r || g || b)) visit(pixel, r, g, b)
      if (track.next >= words.length) continue
    }
    active[remaining++] = track
  }
  active.length = remaining
  return total - remaining
}

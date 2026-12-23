import { borrowDeepGpuScratch } from './customDeepGpuScratch.mjs'

export const BUDDHA_GPU_VISITS = 8
export const BUDDHA_GPU_VISITS_OVERFLOW = BUDDHA_GPU_VISITS + 1
export const BUDDHA_GPU_STRIDE = 2 + 2 * BUDDHA_GPU_VISITS

export function buddhabrotSparseCapacity(device) {
  const { maxStorageBufferBindingSize, maxBufferSize, maxComputeWorkgroupsPerDimension } = device.limits
  const bytes = BUDDHA_GPU_STRIDE * 4
  return Math.min(4096, Math.floor(maxStorageBufferBindingSize / bytes),
    Math.floor(maxBufferSize / bytes), maxComputeWorkgroupsPerDimension * 64)
}

// 両方の高精度軌道で同じ疎な結果を返す。必要なときだけ全歩数のキャッシュ表現へ戻す。
export function prepareBuddhabrotSparseGpu(device, {
  pipeline, uniforms, capacity, width, coordinates, inputWords, writeSample, leadingPixel, inputStop, capacityTag,
}) {
  const { allocate, finish } = borrowDeepGpuScratch(device)
  const bytes = BUDDHA_GPU_STRIDE * 4
  const leading = leadingPixel ? 1 : 0
  let inFlight = false, reusable = false, disposed = false
  try {
    const input = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    const positions = allocate(capacity * inputWords * 4, input)
    const settings = allocate(uniforms.byteLength, input)
    const output = allocate(capacity * bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const read = allocate(capacity * bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    const layout = pipeline.getBindGroupLayout(0)
    device.queue.writeBuffer(settings, 0, uniforms)
    return {
      capacity,
      sparse: BUDDHA_GPU_VISITS + leading,
      dispose() {
        if (disposed) return
        disposed = true
        finish(reusable && !inFlight)
      },
      async compute(count, random) {
        if (disposed || inFlight || !(count > 0 && count <= capacity)) throw new RangeError('Invalid orbit batch')
        inFlight = true
        reusable = false
        const size = count * bytes
        try {
          if (inputStop) {
            // 固定小数点の不変項が重い式でも、標本の準備中に Stop や新しい描画を受け付ける。
            let started = performance.now()
            for (let i = 0; i < count; i++) {
              writeSample(coordinates, i * inputWords, ...random(i))
              if ((i & 31) === 31 && performance.now() - started >= 8) {
                await new Promise(resolve => setTimeout(resolve, 0))
                if (inputStop()) return () => null
                started = performance.now()
              }
            }
          } else for (let i = 0; i < count; i++) writeSample(coordinates, i * inputWords, ...random(i))
          device.queue.writeBuffer(positions, 0, coordinates.subarray(0, count * inputWords))
          const bindGroup = device.createBindGroup({ layout, entries: [
            { binding: 0, resource: { buffer: positions, size: count * inputWords * 4 } },
            { binding: 1, resource: { buffer: settings } }, { binding: 2, resource: { buffer: output } },
          ] })
          const encoder = device.createCommandEncoder()
          const pass = encoder.beginComputePass()
          pass.setPipeline(pipeline)
          pass.setBindGroup(0, bindGroup)
          pass.dispatchWorkgroups(Math.ceil(count / 64))
          pass.end()
          encoder.copyBufferToBuffer(output, 0, read, 0, size)
          device.queue.submit([encoder.finish()])
          await read.mapAsync(GPUMapMode.READ, 0, size)
          let result
          try { result = new Uint32Array(read.getMappedRange(0, size)).slice() } finally { read.unmap() }
          reusable = true
          const decode = (points, i, visible) => {
            const offset = i * BUDDHA_GPU_STRIDE, length = result[offset]
            if (length === 0xffffffff) return null
            if (!length) return 0
            const first = leadingPixel ? leadingPixel(...random(i)) : 0
            if (first === null) return null
            const shown = result[offset + 1]
            const initial = first >= 0 ? leading : 0
            if (visible) visible[0] = shown + initial
            else points.fill(-1, 0, 2 * length)
            if (initial) {
              if (visible) visible[1] = 0
              points[0] = first % width
              points[1] = Math.floor(first / width)
            }
            for (let k = 0; k < shown; k++) {
              const step = result[offset + 2 + k * 2], pixel = result[offset + 3 + k * 2]
              if (visible) visible[k + 1 + initial] = step
              points[2 * step] = pixel % width
              points[2 * step + 1] = Math.floor(pixel / width)
            }
            return length
          }
          decode.needsFallback = i => {
            const length = result[i * BUDDHA_GPU_STRIDE]
            return length === 0xffffffff || (length !== 0 && leading !== 0 && leadingPixel(...random(i)) === null)
          }
          decode.exceedsCapacity = i => capacityTag !== undefined && result[i * BUDDHA_GPU_STRIDE + 1] === capacityTag
          return decode
        } finally { inFlight = false }
      },
    }
  } catch (error) {
    finish(false)
    throw error
  }
}

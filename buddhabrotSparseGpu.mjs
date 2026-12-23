import { borrowDeepGpuScratch } from './customDeepGpuScratch.mjs'

export const BUDDHA_GPU_VISITS = 8
export const BUDDHA_GPU_VISITS_OVERFLOW = BUDDHA_GPU_VISITS + 1
export const BUDDHA_GPU_STRIDE = 2 + 2 * BUDDHA_GPU_VISITS
// 上位15bitの末尾16種類を、中心2×2画素の並び（最大16訪問）に予約する。
export const BUDDHA_GPU_PATTERN_START = 32752

export function buddhabrotSparseCapacity(device, slots = BUDDHA_GPU_VISITS) {
  const { maxStorageBufferBindingSize, maxBufferSize, maxComputeWorkgroupsPerDimension } = device.limits
  const bytes = (2 + 2 * slots) * 4
  return Math.min(4096, Math.floor(maxStorageBufferBindingSize / bytes),
    Math.floor(maxBufferSize / bytes), maxComputeWorkgroupsPerDimension * 64)
}

// 両方の高精度軌道で同じ疎な結果を返す。必要なときだけ全歩数のキャッシュ表現へ戻す。
export function prepareBuddhabrotSparseGpu(device, {
  pipeline, uniforms, capacity, width, height, coordinates, inputWords, writeSample, leadingPixel, inputStop, capacityTag, runLimit, scratchBytes = 0, slots = BUDDHA_GPU_VISITS,
}) {
  const { allocate, finish } = borrowDeepGpuScratch(device)
  const stride = 2 + 2 * slots
  const bytes = stride * 4
  const leading = leadingPixel ? 1 : 0
  let inFlight = false, reusable = false, disposed = false
  try {
    const input = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    const positions = allocate(capacity * inputWords * 4, input)
    const settings = allocate(uniforms.byteLength, input)
    const output = allocate(capacity * bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const read = allocate(capacity * bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    const scratch = scratchBytes ? allocate(scratchBytes, GPUBufferUsage.STORAGE) : null
    const layout = pipeline.getBindGroupLayout(0)
    device.queue.writeBuffer(settings, 0, uniforms)
    return {
      capacity,
      sparse: runLimit ?? (slots + leading),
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
            ...(scratch ? [{ binding: 3, resource: { buffer: scratch } }] : []),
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
            const offset = i * stride, length = result[offset]
            if (length === 0xffffffff) return null
            if (!length) return 0
            const first = leadingPixel ? leadingPixel(...random(i)) : 0
            if (first === null) return null
            const shown = result[offset + 1]
            const initial = first >= 0 ? leading : 0
            let visits = initial
            if (!visible) points.fill(-1, 0, 2 * length)
            if (initial) {
              if (visible) visible[1] = 0
              points[0] = first % width
              points[1] = Math.floor(first / width)
            }
            for (let k = 0; k < shown; k++) {
              const packed = result[offset + 2 + k * 2], pixel = result[offset + 3 + k * 2]
              // 17bit の開始反復と 15bit の連続回数。既存の1点形式は回数1と同じビット列。
              const start = runLimit ? packed & 0x1ffff : packed
              const tag = runLimit ? packed >>> 17 : 0
              if (tag >= BUDDHA_GPU_PATTERN_START) {
                const x = Math.floor((width - 1) / 2), y = Math.floor((height - 1) / 2)
                const count = tag - BUDDHA_GPU_PATTERN_START + 1
                for (let k = 0; k < count; k++) {
                  const code = (pixel >>> (2 * k)) & 3
                  const step = start + k
                  if (visible) visible[++visits] = step
                  points[2 * step] = x + (code & 1)
                  points[2 * step + 1] = y + (code >> 1)
                }
              } else {
                const x = pixel % width, y = Math.floor(pixel / width)
                for (let step = start; step <= start + tag; step++) {
                  if (visible) visible[++visits] = step
                  points[2 * step] = x
                  points[2 * step + 1] = y
                }
              }
            }
            if (visible) visible[0] = visits
            return length
          }
          decode.needsFallback = i => {
            const length = result[i * stride]
            return length === 0xffffffff || (length !== 0 && leading !== 0 && leadingPixel(...random(i)) === null)
          }
          decode.exceedsCapacity = i => capacityTag !== undefined && result[i * stride + 1] === capacityTag
          return decode
        } finally { inFlight = false }
      },
    }
  } catch (error) {
    finish(false)
    throw error
  }
}

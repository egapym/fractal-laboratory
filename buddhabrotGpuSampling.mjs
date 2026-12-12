/** This file is part of Mandelbrot Formula Explorer. Licensed under GPL-3.0. */
// 高速・低速キューには元のサンプル ID を入れ、乱数座標を再生成しない。
// 再計算は n、zAt、zDelay の履歴を含む元の状態から始める。
export function createGpuSamplingPipelines(device, code, buffers, capacity, compact, highBuffers = [], colorCount = 0) {
  let ids, counts, colors
  const destroy = () => {
    ids?.destroy()
    counts?.destroy()
    colors?.destroy()
  }
  try {
    if (compact) {
      ids = device.createBuffer({ label: 'Buddhabrot sample IDs', size: capacity * 8, usage: GPUBufferUsage.STORAGE })
      counts = device.createBuffer({
        label: 'Buddhabrot sample counts',
        size: 8,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
    }
    const module = device.createShaderModule({ code })
    const entries = buffers.map((buffer, binding) => ({ binding, resource: { buffer } }))
    if (compact) entries.push({ binding: 6, resource: { buffer: ids } }, { binding: 7, resource: { buffer: counts } })
    entries.push(...highBuffers.map((buffer, i) => ({ binding: 8 + i, resource: { buffer } })))
    if (colorCount) {
      colors = device.createBuffer({ label: 'Buddhabrot step colors', size: colorCount * 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM })
      entries.push({ binding: 12, resource: { buffer: colors } })
    }
    const makePass = (entryPoint, constants, bindings = entries) => {
      const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint, constants } })
      return { pipeline, group: device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: bindings }) }
    }
    const prepareColors = colors ? makePass('prepareColors', {}, [
      entries[0], entries[4], entries[5], { binding: 11, resource: { buffer: colors } },
    ]) : null
    const passes = compact
      ? [
          makePass('classify', {}, [entries[0], entries[6], entries[7]]),
          makePass('main', { queueKind: 0 }),
          makePass('main', { queueKind: 1 }),
        ]
      : [makePass('main', {})]
    return { passes, counts, prepareColors, destroy }
  } catch (error) {
    destroy()
    throw error
  }
}

/** Fractal Laboratory プロジェクトの一部。ライセンスは GPL-3.0。 */
// 描画面積と1回の投入規模を分ける。連続した完了通知までに投入する最大標本数は従来を超えない。
export function planBuddhabrotGpuBatches({ pixels, samples, maxIter, maxGroups, maxBindingBytes, interactive, hardware }) {
  const previousInvocations = Math.min(pixels, samples)
  const previousBatches = interactive ? 1 : Math.max(1, Math.min(8,
    Math.floor(3_840_000_000 / (previousInvocations * Math.max(1000, maxIter)))))
  const doubled = hardware && !interactive && previousBatches >= 2 &&
    maxIter > 32 && maxIter <= 1000 && samples > pixels && samples >= 32768 &&
    pixels * 2 <= Math.min(1_400_000, maxGroups * 64) && pixels * 8 <= maxBindingBytes
  const capacity = doubled ? pixels * 2 : pixels
  const invocations = Math.min(capacity, samples)
  const completionBatches = doubled ? Math.floor(previousInvocations * previousBatches / invocations) : previousBatches
  return { capacity, invocations, completionBatches }
}

// 未確定の軌道は元のサンプル ID をキューに残す。
// 再計算には同じ乱数列を使い、n、zAt、zDelay の履歴も元の状態から始める。
export function createGpuSamplingPipelines(device, code, buffers, capacity, compact, highBuffers = [], colorCount = 0) {
  let ids, counts, colors
  const destroy = () => {
    ids?.destroy()
    counts?.destroy()
    colors?.destroy()
  }
  try {
    if (compact) {
      ids = device.createBuffer({ label: 'Buddhabrot sample IDs', size: capacity * 4, usage: GPUBufferUsage.STORAGE })
      counts = device.createBuffer({
        label: 'Buddhabrot sample counts',
        size: 4,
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
          makePass('classify', {}),
          makePass('main', {}),
        ]
      : [makePass('main', {})]
    return { passes, counts, prepareColors, destroy }
  } catch (error) {
    destroy()
    throw error
  }
}

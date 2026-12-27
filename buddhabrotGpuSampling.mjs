/** Fractal Laboratory プロジェクトの一部。ライセンスは GPL-3.0。 */
// 1標本1レーンの描画で、完了通知までに投入する標本数を決める。
export function planBuddhabrotGpuBatches({ pixels, samples, maxIter, interactive }) {
  const invocations = Math.min(pixels, samples)
  const completionBatches = interactive ? 1 : Math.max(1, Math.min(8,
    Math.floor(3_840_000_000 / (invocations * Math.max(1000, maxIter)))))
  return { invocations, completionBatches }
}

/** 少数の標本や短い反復のための、1標本1レーンの描画。 */
export function createGpuSamplingPipelines(device, code, [uniforms, bands, contributions, low, high], colorCount = 0, extra = {}) {
  let colors
  const destroy = () => colors?.destroy()
  try {
    const module = device.createShaderModule({ code })
    const makePass = (entryPoint, buffers) => {
      const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint } })
      const entries = Object.entries(buffers).map(([binding, buffer]) => ({ binding: Number(binding), resource: { buffer } }))
      return { pipeline, group: device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }) }
    }
    if (colorCount) {
      colors = device.createBuffer({ label: 'Buddhabrot step colors', size: colorCount * 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM })
    }
    const prepareColors = colors
      ? makePass('prepareColors', { 0: uniforms, 4: bands, 5: contributions, 11: colors })
      : null
    const main = makePass('main', { 0: uniforms, 1: low, 4: bands, 5: contributions, 8: high, ...(colors ? { 12: colors } : {}), ...extra })
    return { main, prepareColors, destroy }
  } catch (error) {
    destroy()
    throw error
  }
}

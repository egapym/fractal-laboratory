/** Fractal Laboratory プロジェクトの一部。ライセンスは GPL-3.0。 */
export const BUDDHA_WIDE_DENSITY_WGSL = `
// 整数は一度だけ丸める。ワードごとに変換してから足すと、桁上がり後に Float32 の丸め境界で下位ワードを二重に丸めることがある。
fn wideToFloat(low: u32, high: u32) -> f32 {
  if (high == 0u) { return f32(low); }
  let shift = firstLeadingBit(high) + 9u;
  var top: u32;
  var roundUp: bool;
  if (shift < 32u) {
    top = (high << (32u - shift)) | (low >> shift);
    let rest = low & ((1u << shift) - 1u);
    let half = 1u << (shift - 1u);
    roundUp = rest > half || (rest == half && (top & 1u) != 0u);
  } else if (shift == 32u) {
    top = high;
    roundUp = low > 0x80000000u || (low == 0x80000000u && (top & 1u) != 0u);
  } else {
    let highShift = shift - 32u;
    top = high >> highShift;
    let rest = high & ((1u << highShift) - 1u);
    let half = 1u << (highShift - 1u);
    roundUp = rest > half || (rest == half && (low != 0u || (top & 1u) != 0u));
  }
  if (roundUp) { top = top + 1u; }
  return f32(top) * exp2(f32(shift));
}

// ヒストグラムの上位ワードは 2^31 単位。
fn histogramToFloat(low: u32, high: u32) -> f32 {
  let sum = low + (high << 31u);
  return wideToFloat(sum, (high >> 1u) + select(0u, 1u, sum < low));
}
`

// 画素ごとに R/G/B を並べた整数ヒストグラム。値は accHigh * 2^31 + acc。
export const BUDDHA_HISTOGRAM_WGSL = `
@group(0) @binding(1) var<storage, read_write> acc: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> accHigh: array<atomic<u32>>;
`

// 2ワードの整数ヒストグラムを GPU で変換し、表示に使う Float32 の3チャンネルだけを読み戻す。
export function createGpuDensityReadback(device, histogram, size, scale) {
  const pixels = size / 12
  if (
    size > (device.limits?.maxStorageBufferBindingSize || 134217728) ||
    Math.ceil(pixels / 256) > (device.limits?.maxComputeWorkgroupsPerDimension || 65535)
  )
    return null
  const output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
  try {
    const module = device.createShaderModule({
      code: `
@group(0) @binding(0) var<storage, read> low: array<u32>;
@group(0) @binding(1) var<storage, read> high: array<u32>;
@group(0) @binding(2) var<storage, read_write> density: array<f32>;
${BUDDHA_WIDE_DENSITY_WGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= ${pixels}u) { return; }
  for (var ch = 0u; ch < 3u; ch++) {
    density[i + ch * ${pixels}u] = histogramToFloat(low[3u * i + ch], high[3u * i + ch]) / ${scale}.0;
  }
}
`,
    })
    const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } })
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [...histogram, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
    })
    return {
      output,
      encode(encoder) {
        const pass = encoder.beginComputePass()
        pass.setPipeline(pipeline)
        pass.setBindGroup(0, group)
        pass.dispatchWorkgroups(Math.ceil(pixels / 256))
        pass.end()
      },
      destroy() {
        output.destroy()
      },
    }
  } catch (error) {
    output.destroy()
    throw error
  }
}

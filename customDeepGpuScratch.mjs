// 深いズームの連続描画で大きな storage と読み戻しバッファを再確保しない。
// 使用中または失敗したバッファは再利用せず、操作が止まればアイドル分も解放する。
// 同じデバイスで並行して描くフレームも、空いたバッファを分け合う。
const pools = new WeakMap()
const MAX_IDLE_SCRATCH = 96 * 1024 ** 2
const SCRATCH_IDLE_MS = 1000

export function borrowDeepGpuScratch(device) {
  if (!pools.has(device)) pools.set(device, { idle: [], bytes: 0, active: 0, turn: 0, timeout: 0 })
  const pool = pools.get(device), used = []
  const drop = (index) => {
    const [{ buffer }] = pool.idle.splice(index, 1)
    pool.bytes -= buffer.size
    return buffer
  }
  // 古いものから解放する。
  const trim = (limit, oldest = -1) => {
    while (pool.idle.length && (pool.bytes > limit || pool.idle[0].turn < oldest)) drop(0).destroy()
  }
  clearTimeout(pool.timeout)
  pool.active++
  pool.turn++
  let reserved = 0
  return {
    allocate(size, usage) {
      const index = pool.idle.findIndex(({ buffer }) => buffer.size === size && buffer.usage === usage)
      // リサイズ時は、新旧の大きな未使用バッファを同時に抱えない。
      if (index < 0) trim(MAX_IDLE_SCRATCH - reserved - size)
      const buffer = index < 0 ? device.createBuffer({ size, usage }) : drop(index)
      reserved += size
      used.push(buffer)
      return buffer
    },
    finish(completed) {
      pool.active--
      for (const buffer of used.splice(0)) {
        if (completed && buffer.mapState === 'unmapped' && buffer.size <= MAX_IDLE_SCRATCH) {
          pool.idle.push({ buffer, turn: pool.turn })
          pool.bytes += buffer.size
        } else buffer.destroy()
      }
      // 並行する描画が一巡する間に使わなかったバッファは、大きさが変わったとみなす。
      trim(MAX_IDLE_SCRATCH, pool.turn - 2 * pool.active)
      if (!pool.active) pool.timeout = setTimeout(() => trim(-1), SCRATCH_IDLE_MS)
    },
  }
}

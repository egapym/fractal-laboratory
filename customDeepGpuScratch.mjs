// 深いズームの連続描画で大きな storage と読み戻しバッファを再確保しない。
// 使用中または失敗したバッファは再利用せず、操作が止まればアイドル分も解放する。
const idleScratch = new WeakMap()
const MAX_IDLE_SCRATCH = 96 * 1024 ** 2
const SCRATCH_IDLE_MS = 1000

export function borrowDeepGpuScratch(device) {
  const idle = idleScratch.get(device)
  if (idle) {
    clearTimeout(idle.timeout)
    idleScratch.delete(device)
  }
  const available = idle?.buffers.sort((a, b) => a.size - b.size) ?? []
  const used = []
  let reservedBytes = available.reduce((sum, buffer) => sum + buffer.size, 0)
  return {
    allocate(size, usage) {
      const index = available.findIndex((buffer) => buffer.size === size && buffer.usage === usage)
      let buffer
      if (index >= 0) {
        buffer = available.splice(index, 1)[0]
      } else {
        // リサイズ時は、新旧の大きな未使用バッファを同時に抱えない。
        while (available.length && reservedBytes + size > MAX_IDLE_SCRATCH) {
          const stale = available.pop()
          reservedBytes -= stale.size
          stale.destroy()
        }
        buffer = device.createBuffer({ size, usage })
        reservedBytes += size
      }
      used.push(buffer)
      return buffer
    },
    finish(completed) {
      for (const buffer of available) buffer.destroy()
      if (!completed || idleScratch.has(device)) {
        for (const buffer of used) buffer.destroy()
        return
      }
      let bytes = 0
      const buffers = []
      for (const buffer of used) {
        if (buffer.mapState === 'unmapped' && bytes + buffer.size <= MAX_IDLE_SCRATCH) {
          buffers.push(buffer)
          bytes += buffer.size
        } else {
          buffer.destroy()
        }
      }
      if (buffers.length === 0) return
      const entry = { buffers }
      entry.timeout = setTimeout(() => {
        for (const buffer of buffers) buffer.destroy()
        if (idleScratch.get(device) === entry) idleScratch.delete(device)
      }, SCRATCH_IDLE_MS)
      idleScratch.set(device, entry)
    },
  }
}

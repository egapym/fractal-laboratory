import { CustomDeepZoom } from '../customDeepZoom.mjs'

// 参照の先頭へ戻る共通カーネルを使わず、続けられない画角で使う従来の計算を確かめる。
export async function withoutRebase(run) {
  Object.defineProperty(CustomDeepZoom.prototype, 'rebasable', { configurable: true, get: () => false, set() {} })
  try {
    return await run()
  } finally {
    delete CustomDeepZoom.prototype.rebasable
  }
}

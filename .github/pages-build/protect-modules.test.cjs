const assert = require('node:assert/strict')
const test = require('node:test')
const { protectModules, propertyOptions } = require('./protect-modules.cjs')

test('WGSL の復元時に改行、Unicode、補間の順番を保ち、未使用の公開名を除外する', async () => {
  const source = [
    'let n = 0',
    'const shader = `fn test() { // 円 🌐\\nlet x = ${++n}; let y = ${++n}; }`',
    'const helper = "fn part() { return; }"',
    'const result = [shader, helper, n]',
    'export { result as BuddhabrotRunner, result as JuliaRenderer, result as other }',
  ].join('\n')
  const { mangleCache } = propertyOptions()
  const [{ code }] = await protectModules([{ path: 'fixture.js', text: source }], mangleCache)
  assert.doesNotMatch(code, /fn test|fn part|JuliaRenderer|BuddhabrotRunner/)
  const mod = await import('data:text/javascript,' + encodeURIComponent(code))
  assert.deepEqual(mod.other, ['fn test() { // 円 🌐\nlet x = 1; let y = 2; }', 'fn part() { return; }', 2])
  assert.equal(mod[mangleCache.BuddhabrotRunner], mod.other)
  assert.equal(Object.keys(mod).length, 2)
})

test('ビルド間で名前を共有せず、設定やブラウザーのプロパティは維持する', () => {
  const { mangleCache, mangleProps } = propertyOptions()
  assert.notEqual(mangleCache.BuddhabrotRunner, propertyOptions().mangleCache.BuddhabrotRunner)
  for (const key of ['iterationFunction', 'sampleSeed', 'createShaderModule', 'postMessage']) {
    assert.equal(mangleProps.test(key), false)
  }
  for (const key of ['_shaderCode', 'prepareReference', ...Object.keys(mangleCache)]) {
    assert.equal(mangleProps.test(key), true)
  }
})

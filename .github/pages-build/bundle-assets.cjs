const { randomBytes } = require('node:crypto')
const { readFileSync, readdirSync, renameSync, writeFileSync } = require('node:fs')
const { join } = require('node:path')
const { protectModules, propertyOptions } = require('./protect-modules.cjs')
const { build } = require('esbuild')

const randomName = () => randomBytes(12).toString('hex')
const entries = ['published-app.mjs', 'worker.js', 'buddhabrotWorker.mjs', 'animationFrameWorker.mjs']
const standalone = new Map()
for (const file of readdirSync('dist')) {
  if (/\.(?:m?js|css)$/.test(file)) {
    standalone.set(file, randomName() + file.match(/(?:\.min)?\.\w+$/)[0])
  }
}

async function bundleAssets() {
  const entryNames = Object.fromEntries(entries.map((file) => [file, randomName()]))
  const result = await build({
    write: false,
    // Worker と本体で共通の内部プロパティだけを同時に短縮する。
    ...propertyOptions(),
    entryPoints: entries.map((file) => ({ in: file, out: entryNames[file] })),
    outdir: 'dist',
    bundle: true,
    format: 'esm',
    splitting: true,
    // ハッシュを残してチャンクを区別しつつ、元ファイル名を出力しない。
    chunkNames: randomName() + '-[hash]',
    define: {
      FRACTAL_MANDELBROT_WORKER_URL: JSON.stringify('./' + entryNames['worker.js'] + '.js'),
      FRACTAL_BUDDHABROT_WORKER_URL: JSON.stringify('./' + entryNames['buddhabrotWorker.mjs'] + '.js'),
      FRACTAL_ANIMATION_WORKER_URL: JSON.stringify('./' + entryNames['animationFrameWorker.mjs'] + '.js'),
    },
    minifyIdentifiers: true,
    sourcemap: false,
  })

  const modules = await protectModules(result.outputFiles, result.mangleCache)
  for (const { path, code } of modules) writeFileSync(path, code)

  for (const [source, name] of standalone) {
    const target = join('dist', name)
    renameSync(join('dist', source), target)
    if (/\.min\.(?:js|css)$/.test(source)) {
      // 配布済みのライセンス表記を残し、公開しないソースマップへの参照を削除する。
      const code = readFileSync(target, 'utf8')
      writeFileSync(target, code.replace(/\s*(?:\/\/# sourceMappingURL=[^\r\n]+|\/\*# sourceMappingURL=[^*]+\*\/)\s*$/, ''))
    }
  }
  standalone.set('published-app.mjs', entryNames['published-app.mjs'] + '.js')

  for (const entry of readdirSync('dist', { recursive: true, withFileTypes: true })) {
    if (!entry.isFile() || !entry.name.endsWith('.html')) continue
    const path = join(entry.parentPath, entry.name)
    const html = readFileSync(path, 'utf8').replace(
      /\b(src|href)="(\.\/|\/)([^"/]+)"/g,
      (match, attribute, prefix, source) => standalone.has(source)
        ? `${attribute}="${prefix}${standalone.get(source)}"` : match,
    )
    writeFileSync(path, html)
  }
}

bundleAssets().catch((error) => {
  console.error(error)
  process.exitCode = 1
})

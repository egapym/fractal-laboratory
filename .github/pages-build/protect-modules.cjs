const { randomBytes, randomInt } = require('node:crypto')
const { minify } = require('terser')
const { parse } = require('acorn')

// 動的 import の公開名と参照側を同時に変換する。新しい公開名は確認するまで保持する。
const dynamicKeys = [
  'BuddhabrotRunner', 'BuddhabrotWebGPU', 'prepareBuddhabrotGpu',
  'isQuadraticIteration', 'isAutonomousIteration', 'getIterationHistoryRequirements',
]
// 公開ビルドの動的 import で使わないテスト・開発用などの公開名。
const unusedExports = new Set([
  'JuliaRenderer', 'Mandelbrot', 'createBuddhaRunner', 'prepareBuddhabrotWorkers', 'colorMapDensity',
  'ITERATION_FUNCTION_GENERATION_CATALOG', 'MAX_DYNAMIC_HISTORY', 'compileIterationFunction',
  'functionCache', 'getParsedExpression', 'getParsedIteration', 'getPeriodFunction', 'getQuadraticOrbitVariant',
  'isAutonomousStep', 'isConvergenceIteration', 'splitTopLevelArgs', 'stepIterationNumber', 'usesIterationHistory',
])
const opaqueName = () => '$' + randomBytes(6).toString('hex')
const shader = /\bfn\s+\w+\s*\(|@(?:compute|binding|group|builtin)\b|\b(?:vec[234][fiu]?|mat[234]x[234]f?)\s*[<(]|\bvar<storage/

function shuffle(items) {
  for (let i = items.length - 1; i > 0; i--) {
    const j = randomInt(i + 1)
    ;[items[i], items[j]] = [items[j], items[i]]
  }
  return items
}

// モジュールごとに短縮名の割り当て順を変える。先頭に数字を使わない。
function identifiers() {
  const first = shuffle([...'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ$_'])
  const rest = [...first, ...'0123456789']
  return {
    get(n) {
      let name = first[n % first.length]
      n = Math.floor(n / first.length)
      while (n > 0) {
        n--
        name += rest[n % rest.length]
        n = Math.floor(n / rest.length)
      }
      return name
    },
  }
}

// 通常の文字列やタグ付きテンプレートの raw 値、式の評価順を変更しない。
function collect(node, parts) {
  if (!node?.type) return
  if (node.type === 'TaggedTemplateExpression') return
  if (node.type === 'TemplateLiteral' && node.quasis.some((q) => shader.test(q.value.cooked))) {
    for (const q of node.quasis) {
      if (q.value.cooked.length >= 16) parts.push({ ...q, text: q.value.cooked })
    }
  }
  if (node.type === 'Literal' && typeof node.value === 'string' && shader.test(node.value)) {
    parts.push({ ...node, text: node.value })
  }
  for (const child of Object.values(node)) {
    if (Array.isArray(child)) {
      for (const item of child) collect(item, parts)
    } else if (typeof child === 'object') collect(child, parts)
  }
}

// WGSL の断片をビルドごとに並べ替え、モジュールの初期化時に一度だけ復元する。
// GPU に渡すコード自体は同一。暗号化やアクセス制御の代わりにはならない。
function pack(parts, edits) {
  if (!parts.length) return ''
  const table = opaqueName()
  shuffle(parts)
  const values = parts.map((part, index) => {
    const value = table + '[' + index + ']'
    edits.push({ ...part, replacement: part.type === 'TemplateElement' ? '${' + value + '}' : value })
    return part.text
  })
  // atob だけで復元できるよう、日本語などは JSON のエスケープにする。
  const ascii = JSON.stringify(values).replace(/[^\x00-\x7f]/g, (c) => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'))
  const encoded = Buffer.from(ascii).toString('base64')
  return `const ${table}=JSON.parse(atob("${encoded}"));\n`
}

async function protectModules(files, cache) {
  const modules = []
  for (const { path, text } of files) {
    const ast = parse(text, { ecmaVersion: 'latest', sourceType: 'module' })
    const edits = []
    // 動的 import の参照側は esbuild が短縮する。公開名も同じ対応表に合わせる。
    // 開発用の公開名は除外する。静的 import の短縮名や未確認の公開名はそのまま残す。
    for (const statement of ast.body) {
      if (statement.type !== 'ExportNamedDeclaration' || statement.source || statement.declaration) continue
      const kept = []
      for (const specifier of statement.specifiers) {
        const name = specifier.exported.name
        if (unusedExports.has(name)) continue
        kept.push(dynamicKeys.includes(name)
          ? specifier.local.name + ' as ' + cache[name]
          : text.slice(specifier.start, specifier.end))
      }
      edits.push({ ...statement, replacement: 'export {' + kept.join(',') + '};' })
    }
    const parts = []
    collect(ast, parts)
    let code = pack(parts, edits)
    let offset = 0
    for (const edit of edits.sort((a, b) => a.start - b.start)) {
      if (edit.start < offset) throw new Error('Overlapping module edits')
      code += text.slice(offset, edit.start) + edit.replacement
      offset = edit.end
    }
    const result = await minify(code + text.slice(offset), {
      module: true,
      compress: { passes: 2 },
      mangle: { toplevel: true, nth_identifier: identifiers() },
      format: { comments: false },
    })
    if (/sourceMappingURL|\bfn\s+\w+\s*\(|@compute\b|\._calculateReferencePoint\b/.test(result.code)) {
      throw new Error('Unexpected source marker in ' + path)
    }
    modules.push({ path, code: result.code })
  }
  return modules
}

function propertyOptions() {
  const internal = [
    /_[a-zA-Z]\w*/.source, 'getShadercode', 'generateShader', 'prepareReference', 'quadraticSample',
    'renderDeepSamples', 'iterateOrbit', 'startNext(?:Custom|OrbitTrap)?GpuJob',
  ]
  return {
    mangleProps: new RegExp('^(?:' + [...internal, ...dynamicKeys].join('|') + ')$'),
    mangleCache: Object.fromEntries(dynamicKeys.map((name) => [name, opaqueName()])),
  }
}

module.exports = { protectModules, propertyOptions }

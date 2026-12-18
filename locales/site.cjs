// 公開する言語とページをここで管理する。既定言語のURLには接頭辞を付けない。
const { lstatSync, readFileSync, realpathSync, mkdirSync, writeFileSync } = require('node:fs')
const { join, resolve } = require('node:path')

const root = resolve(__dirname, '..')
const origin = 'https://fractal-laboratory.com'
if (readFileSync(join(root, 'CNAME'), 'utf8').trim() !== new URL(origin).hostname) {
  throw new Error('CNAME must match the canonical site hostname')
}
const languages = {
  en: { name: 'English', languageMenu: 'Change language', prefix: '', ogLocale: 'en_US', direction: 'ltr' },
  ja: { name: '日本語', languageMenu: '表示言語を変更', prefix: '/ja', ogLocale: 'ja_JP', direction: 'ltr' },
}
// ソースと公開ビルドのファイル名は維持し、公開 URL だけ Cloudflare Pages に合わせる。
const pageSlugs = new Map([
  ['index.html', ''],
  ['user-guide.html', 'user-guide'],
  ['examples.html', 'examples'],
])
const filenames = [...pageSlugs.keys()]
const escape = (value) => value.replace(/[&<>"]/g, (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[char])
const pagePath = (language, file) => languages[language].prefix + '/' + pageSlugs.get(file)
const pageRoutes = new Map(Object.keys(languages).flatMap((language) =>
  filenames.map((file) => [pagePath(language, file), { language, file }]),
))
const pageAliases = new Map()
for (const [pathname, { language, file }] of pageRoutes) {
  pageAliases.set(languages[language].prefix + '/' + file, pathname)
  const slashVariant = pathname.endsWith('/') ? pathname.slice(0, -1) : pathname + '/'
  if (slashVariant) pageAliases.set(slashVariant, pathname)
}

const messageAttributes = /(^|\s)(aria-label|title|alt|placeholder|data-bs-title)="([^"]*)"/g
const templateToken = /<!--[^]*?-->|<(script|style|code|pre)\b[^>]*>[^]*?<\/\1\s*>|<(?:[^<>"']|"[^"]*"|'[^']*')+>|[^<]+|</gi
const entities = { amp: '&', quot: '"', apos: "'", lt: '<', gt: '>', nbsp: ' ' }

function readTemplate(directory, file) {
  const filename = resolve(realpathSync(directory), file)
  if (realpathSync(filename) !== filename || !lstatSync(filename).isFile()) {
    throw Object.assign(new Error('Invalid page template'), { code: 'ENOENT' })
  }
  return readFileSync(filename, 'utf8')
}

function lookup(value, messages) {
  const key = value.trim().replace(/&([a-z]+);/gi, (entity, name) => entities[name] ?? entity).replace(/\s+/g, ' ')
  return Object.hasOwn(messages, key) ? escape(messages[key]) : null
}

function localizeTemplate(source, locale, currentPath) {
  const messages = locale.messages ?? {}
  return source.replace(templateToken, (token) => {
    if (/^(?:<!--|<(?:script|style|code|pre)\b)/i.test(token)) {
      // 外部スクリプトのパスだけは、通常のタグと同様に言語別ページから解決する。
      if (!/^<script\b[^>]*\bsrc="/i.test(token)) return token
    }
    if (token.startsWith('<')) {
      return token.replace(messageAttributes, (match, space, attr, value) => {
        const translation = lookup(value, messages)
        return translation === null ? match : `${space}${attr}="${translation}"`
      }).replace(/(\s)(href|src)="([^"]+)"/g, (match, space, attr, value) => {
        if (!locale.prefix || /^(?:[/?#]|[a-z][a-z\d+.-]*:)/i.test(value)) return match
        const target = new URL(value, origin + currentPath)
        const prefix = locale.prefix + '/'
        if (target.origin !== origin || !target.pathname.startsWith(prefix)) return match
        const topLevelFile = target.pathname.slice(prefix.length)
        if (pageRoutes.has(target.pathname)) return match
        return `${space}${attr}="/${topLevelFile}${target.search}${target.hash}"`
      })
    }
    const translation = lookup(token, messages)
    return translation === null ? token : token.replace(/\S(?:[^]*\S)?/, () => translation)
  })
}

function renderPage(language, file, sourceRoot = root, { published = false } = {}) {
  // ローカルサーバーの起動後に編集した翻訳も、HTML と一緒に読み直す。
  const locale = language === 'en' ? languages.en : {
    ...languages[language],
    ...JSON.parse(readTemplate(join(__dirname, language), 'site.json')),
  }
  const pathname = pagePath(language, file)
  let source = readTemplate(sourceRoot, file)
  const page = locale.pages?.[file]
  if (language !== 'en' && (!page?.title || !page.description || !page.imageAlt)) {
    throw new Error(`Missing translated metadata: ${language}/${file}`)
  }
  if (page?.body) {
    const body = readTemplate(join(__dirname, language), page.body).trim()
    source = source.replace(/<main\b[^>]*>[\s\S]*?<\/main>/, () => body)
  }
  if (published && file === 'index.html') {
    // 保存時にスクリプトが欠けても、案内と公式サイトへのリンクを表示する。
    source = source
      .replace('</head>', `  <style id="official-site-guard">
      @layer official-site-guard {
        .site-header, #main { display: none !important }
      }
    </style>
  </head>`)
      .replace('<body id="app">', `<body id="app">
    <main id="official-site-notice" class="container py-4">
      <p>Please use Fractal Laboratory on the official website.</p>
      <a href="${origin + pathname}">Open the official website</a>
    </main>`)
      .replace('src="./index.js"', 'src="./published-app.mjs"')
  }
  source = source.replace(/(<(p|td|li)\b[^>]* data-copy="([^"]+)"[^>]*>)[^]*?(<\/\2>)/g,
    (match, start, _tag, id, end) => {
      if (language === 'en') return match
      if (!Object.hasOwn(locale.paragraphs ?? {}, id)) {
        throw new Error(`Missing translated HTML copy: ${language}/${file}:${id}`)
      }
      return start + locale.paragraphs[id] + end
    })
  source = localizeTemplate(source, locale, pathname)
  if (page) {
    source = source
      .replace(/<title>[^<]*<\/title>/, () => `<title>${escape(page.title)}</title>`)
      .replace(/(<meta\s+(?:name="description"|property="og:description")\s+content=")[^"]*(")/g,
        (_, start, end) => start + escape(page.description) + end)
      .replace(/(<meta\s+property="og:title"\s+content=")[^"]*(")/,
        (_, start, end) => start + escape(page.title) + end)
      .replace(/(<meta\s+property="og:image:alt"\s+content=")[^"]*(")/,
        (_, start, end) => start + escape(page.imageAlt) + end)
  }
  const alternates = Object.keys(languages).map((code) =>
    `<link rel="alternate" hreflang="${code}" href="${origin + pagePath(code, file)}" />`,
  )
  alternates.push(`<link rel="alternate" hreflang="x-default" href="${origin + pagePath('en', file)}" />`)
  alternates.push(`<meta property="og:locale" content="${locale.ogLocale}" />`)
  for (const [code, other] of Object.entries(languages)) {
    if (code !== language) alternates.push(`<meta property="og:locale:alternate" content="${other.ogLocale}" />`)
  }

  const links = Object.entries(languages).filter(([code]) => code !== language).map(([code, other]) =>
    `<li><a href="${pagePath(code, file)}" lang="${code}" hreflang="${code}" data-language-link>${escape(other.name)}</a></li>`,
  )
  return source
    .replace('<html lang="en"', `<html lang="${language}" dir="${locale.direction}"`)
    .replace(/(<link rel="canonical" href=")[^"]+(" \/>)/, (_, start, end) =>
      `${start}${origin + pathname}${end}\n    ${alternates.join('\n    ')}`)
    .replace(/(<meta property="og:url" content=")[^"]+(")/, (_, start, end) => start + origin + pathname + end)
    .replace('<!--language-links-->', () => `<details class="site-language">
          <summary aria-label="${escape(locale.languageMenu + ': ' + locale.name)}">${escape(locale.name)}</summary>
          <ul>${links.join('')}</ul>
        </details>`)
}

function renderSitemap() {
  const urls = Object.keys(languages).flatMap((language) =>
    filenames.map((file) => `  <url><loc>${origin + pagePath(language, file)}</loc></url>`),
  )
  return `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls.join('\n')}\n</urlset>\n`
}

function buildSite(destination) {
  // 既定言語の出力でテンプレートを上書きする前に、全言語を生成しておく。
  const pages = Object.entries(languages).flatMap(([language, locale]) =>
    filenames.map((file) => [locale.prefix, file, renderPage(language, file, destination, { published: true })]),
  )
  for (const [prefix, file, html] of pages) {
    mkdirSync(join(destination, prefix), { recursive: true })
    writeFileSync(join(destination, prefix, file), html)
  }
  writeFileSync(join(destination, 'sitemap.xml'), renderSitemap())

  // HTML の正規 URL と旧 URL だけに CSP の Pages Function を適用する。
  const routes = [...pageRoutes.keys(), ...pageAliases.keys()]
  writeFileSync(join(destination, '_routes.json'), JSON.stringify({
    version: 1,
    include: routes,
    exclude: [],
  }, null, 2) + '\n')
}

module.exports = { languages, origin, pageRoutes, pageAliases, renderPage, renderSitemap }
if (require.main === module) {
  if (!process.argv[2]) throw new Error('Specify the Pages staging directory')
  buildSite(process.argv[2])
}

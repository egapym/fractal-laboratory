import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import localization from '../locales/site.cjs'

const { languages, pageRoutes, renderPage, renderSitemap } = localization
const site = 'https://fractal-laboratory.com'
const routes = [...pageRoutes.entries()].filter(([path]) => !path.endsWith('/index.html'))

test('言語別ページの正規URL、対応する言語のリンク、サイトマップが一致する', () => {
  const pages = new Map(routes.map(([path, route]) => [path, renderPage(route.language, route.file)]))
  const sitemap = [...renderSitemap().matchAll(/<loc>(.*?)<\/loc>/g)].map((match) => match[1])
  assert.deepEqual(new Set(sitemap), new Set([...pages.keys()].map((path) => site + path)))

  for (const [path, { language, file }] of routes) {
    const html = pages.get(path)
    assert.match(html, /<head>[\s\S]*?<\/head>/)
    assert.ok(html.includes(`<html lang="${language}"`))
    assert.ok(html.includes(`<link rel="canonical" href="${site + path}"`))
    assert.ok(html.includes(`<meta property="og:url" content="${site + path}"`))
    const head = html.slice(0, html.indexOf('</head>'))
    const title = head.match(/<title>([^<]+)<\/title>/)?.[1]
    assert.match(title, /^Fractal Laboratory \| /)
    assert.ok(head.includes(`<meta property="og:title" content="${title}"`))
    assert.ok(head.includes('<meta property="og:site_name" content="Fractal Laboratory"'))
    const alternates = new Map([...head.matchAll(/hreflang="([^"]+)" href="([^"]+)"/g)].map(([, lang, href]) => [lang, href]))
    assert.equal(alternates.size, Object.keys(languages).length + 1)
    for (const [alternatePath, alternate] of routes.filter(([, route]) => route.file === file)) {
      assert.equal(alternates.get(alternate.language), site + alternatePath)
      if (alternate.language === 'en') assert.equal(alternates.get('x-default'), site + alternatePath)
      if (alternate.language !== language) {
        assert.ok(html.includes(`href="${alternatePath}" lang="${alternate.language}" hreflang="${alternate.language}" data-language-link`))
      }
    }
  }

  assert.equal(pageRoutes.has('/quick-start.html'), false)
  assert.equal(pageRoutes.has('/docs/BEGINNER_GUIDE_JA.md'), false)
})

test('日本語版もアプリの入力値と作例の再現設定を保つ', () => {
  const app = renderPage('ja', 'index.html')
  assert.match(app, /<title>Fractal Laboratory \| マンデルブロ集合ビューア<\/title>/)
  assert.match(app, /src="\/index\.js"/)
  assert.match(app, /src="\/embedded-mode\.js"/)
  assert.match(app, /href="\/style\.css"/)
  assert.match(app, /href="\.\/user-guide\.html">使い方/)
  assert.match(app, /aria-label="設定を隠す"/)
  assert.match(app, />発散半径<\/label/)
  assert.match(app, />\s*ブッダブロを描画\s*<\/button>/)
  const inputs = (html) => Array.from(html.matchAll(/<(?:option|input)\b[^>]*\bvalue="([^"]+)"/g), (match) => match[1])
  assert.deepEqual(inputs(app), inputs(renderPage('en', 'index.html')))

  const guide = renderPage('ja', 'user-guide.html')
  assert.match(guide, /<h1>マンデルブロ集合ビューアの使い方<\/h1>/)
  assert.match(guide, /<dt>滑らかな配色・発散半径<\/dt>/)
  assert.match(guide, /src="\/images\/mandelbrot-set\.webp"/)

  const payloads = (html) => Array.from(html.matchAll(/href="\.\/\?params=([^"]+)"/g), (match) => match[1])
  const examples = renderPage('ja', 'examples.html')
  assert.match(examples, /<h1>フラクタルの作例と数式<\/h1>/)
  assert.equal(payloads(examples).length, 8)
  assert.deepEqual(payloads(examples), payloads(renderPage('en', 'examples.html')))
})

test('言語別ページでも共通のスタイルシートとスクリプトを参照する', (testContext) => {
  function assets(html, pagePath) {
    return Array.from(
      html.matchAll(/<(?:script\b[^>]*?\bsrc|link\b[^>]*?\bhref)="([^"]+\.(?:m?js|css))"/g),
      ([, href]) => new URL(href, site + pagePath).pathname,
    )
  }

  const english = assets(renderPage('en', 'index.html'), '/')
  assert.ok(english.includes('/bootstrap.min.css'))
  assert.ok(english.includes('/bootstrap.bundle.min.js'))
  assert.deepEqual(assets(renderPage('ja', 'index.html'), '/ja/'), english)

  const templates = mkdtempSync(join(tmpdir(), 'fractal-locale-'))
  testContext.after(() => rmSync(templates, { recursive: true, force: true }))
  const source = readFileSync(new URL('../index.html', import.meta.url), 'utf8')
  writeFileSync(join(templates, 'index.html'), source.replaceAll('"./bootstrap.', '"bootstrap.'))
  assert.deepEqual(assets(renderPage('ja', 'index.html', templates), '/ja/'), english)
})

test('公開版のアプリにだけ言語別の公式サイト案内と起動ガードを含める', () => {
  const published = { published: true }
  for (const [language, url] of [['en', site + '/'], ['ja', site + '/ja/']]) {
    const app = renderPage(language, 'index.html', undefined, published)
    assert.match(app, /id="official-site-notice"/)
    assert.match(app, /<style id="official-site-guard">\s*@layer official-site-guard\s*\{\s*\.site-header, #main \{ display: none !important \}/)
    assert.ok(app.includes(`<a href="${url}">`))
    assert.ok(app.includes(language === 'ja'
      ? 'Fractal Laboratory は公式サイトからご利用ください。'
      : 'Please use Fractal Laboratory on the official website.'))
    assert.ok(app.includes(language === 'ja' ? '公式サイトで開く' : 'Open the official website'))
    assert.match(app, /src="(?:\.\/|\/)published-app\.mjs"/)
    assert.doesNotMatch(app, /src="(?:\.\/|\/)index\.js"/)

    const local = renderPage(language, 'index.html')
    assert.doesNotMatch(local, /official-site-notice|published-app\.mjs/)
    assert.match(local, /src="(?:\.\/|\/)index\.js"/)
    assert.doesNotMatch(renderPage(language, 'user-guide.html', undefined, published), /official-site-notice/)
  }
})

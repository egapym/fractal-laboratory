import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { compileIterationFunction } from '../customFunctionParser.mjs'
import { functionPresets } from '../functionPresets.mjs'
import jaRuntime from '../locales/ja/runtime.mjs'
import localization from '../locales/site.cjs'
import { decodePermalinkSettings } from '../settingsState.mjs'

const { languages, pageRoutes, pageAliases, renderPage, renderSitemap } = localization
const site = 'https://fractal-laboratory.com'
const routes = [...pageRoutes.entries()]

test('実行時の日本語辞書はプレースホルダー・単位・プリセットの訳を保つ', () => {
  const placeholders = (text) => text.match(/\{\w+\}/g)?.sort() ?? []
  for (const [source, translation] of Object.entries(jaRuntime)) {
    assert.ok(translation.trim(), source)
    assert.deepEqual(placeholders(translation), placeholders(source), source)
  }

  for (const { label } of functionPresets) {
    if (label) assert.ok(Object.hasOwn(jaRuntime, label), label)
  }

  const warning = 'Rendering on a large display may be slow. Click to reduce the canvas to {scale}%.'
  assert.match(jaRuntime[warning], /\{scale\}%/)
  assert.match(jaRuntime['Phase (°)'], /°/)
  assert.equal(jaRuntime['Preparing image…'], '描画結果を反映中…')
})

test('言語別ページの正規URL、対応する言語のリンク、サイトマップが一致する', () => {
  const canonicalPaths = ['/', '/user-guide', '/examples', '/ja/', '/ja/user-guide', '/ja/examples']
  assert.deepEqual(new Set(pageRoutes.keys()), new Set(canonicalPaths))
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

  for (const prefix of ['', '/ja']) {
    for (const slug of ['user-guide', 'examples']) {
      assert.equal(pageAliases.get(prefix + '/' + slug + '.html'), prefix + '/' + slug)
      assert.equal(pageAliases.get(prefix + '/' + slug + '/'), prefix + '/' + slug)
    }
    assert.equal(pageAliases.get(prefix + '/index.html'), prefix + '/')
  }
  assert.equal(pageAliases.get('/ja'), '/ja/')
  assert.equal(pageAliases.has('/quick-start.html'), false)
  assert.equal(pageRoutes.has('/quick-start.html'), false)
  assert.equal(pageRoutes.has('/docs/BEGINNER_GUIDE_JA.md'), false)
})

test('公開版の内部リンクは現在の言語の正規 URL とアンカーを使う', () => {
  for (const [path, { language, file }] of routes) {
    const html = renderPage(language, file, undefined, { published: true })
    const prefix = languages[language].prefix
    const links = Array.from(html.matchAll(/<a\b[^>]*\bhref="([^"]+)"[^>]*>/g))
      .filter(([tag]) => !tag.includes('data-language-link'))
      .map(([, href]) => new URL(href, site + path))
    const learnLinks = links.filter((url) => url.origin === site && /\/(?:examples|user-guide)(?:\.html)?\/?$/.test(url.pathname))
    assert.ok(learnLinks.length >= 2, path)
    for (const url of learnLinks) {
      assert.ok(pageRoutes.has(url.pathname), url.href)
      assert.equal(pageRoutes.get(url.pathname).language, language, url.href)
    }
    for (const slug of ['user-guide', 'examples']) {
      assert.ok(learnLinks.some((url) => url.pathname === prefix + '/' + slug), path)
    }
    if (file === 'user-guide.html') {
      for (const hash of ['#fractal-formulas', '#buddhabrot']) {
        assert.ok(learnLinks.some((url) => url.pathname === prefix + '/examples' && url.hash === hash), path)
      }
    }
  }
})

test('日本語版もアプリの入力値と作例の再現設定を保つ', () => {
  const app = renderPage('ja', 'index.html')
  assert.match(app, /<title>Fractal Laboratory \| マンデルブロ集合ビューア<\/title>/)
  assert.match(app, /src="\/index\.js"/)
  assert.match(app, /src="\/embedded-mode\.js"/)
  assert.match(app, /href="\/style\.css"/)
  assert.match(app, /href="\.\/user-guide">使い方/)
  assert.match(app, /aria-label="設定を隠す"/)
  assert.match(app, />発散半径<\/label/)
  assert.match(app, />\s*ブッダブロを描画\s*<\/button>/)
  const labels = app.replace(/<svg [^>]*aria-hidden="true"[^>]*>.*?<\/svg>/gs, '')
  assert.match(labels, /aria-controls="panel-navigate">移動<\/button>/)
  assert.match(labels, /aria-controls="panel-trap">軌道トラップ<\/button>/)
  assert.equal(app.match(/<h3 id="[^"]*-editor-heading">パレット編集/g)?.length, 2)
  assert.match(app, /ディープズームは、マンデルブロ集合、カスタム反復式、ジュリア集合、軌道トラップ、軌道周期、ブッダブロに対応しています。/)
  const zoomHelp = (html) => html.match(/id="fractal-type-zoom-help"[^>]*>([\s\S]*?)<\/div>/)?.[1] ?? ''
  const jaZoomHelp = zoomHelp(app)
  const enZoomHelp = zoomHelp(renderPage('en', 'index.html'))
  assert.match(jaZoomHelp, /CPU 描画では、標準マンデルブロ集合（既定の初期値、軌道トラップなし）、カスタム反復式、ジュリア集合に固定の倍率上限はありません。/)
  assert.match(enZoomHelp, /CPU rendering has no fixed zoom limit for standard Mandelbrot \(default starting value, Orbit Trap off\), custom formulas, or Julia\./)
  for (const help of [jaZoomHelp, enZoomHelp]) {
    assert.doesNotMatch(help, /\bbits?\b|perturbation|ビット|摂動/i)
    assert.match(help, /10\^5,050,440/)
    assert.match(help, /1,920 px/)
  }
  assert.match(jaZoomHelp, /複雑な式や高精度の計算では、CPU に切り替えて描画することがあります。/)
  assert.match(enZoomHelp, /Rendering may switch to the CPU for complex formulas or high-precision calculations\./)
  assert.equal(app.match(/>パレット編集をリセット<\/button>/g)?.length, 2)
  assert.ok(app.includes(jaRuntime['Size of the shape (radius or side length)']))
  assert.doesNotMatch(app, /移動・再生|Orbit Trap|Palette editor/)
  const inputs = (html) => Array.from(html.matchAll(/<(?:option|input)\b[^>]*\bvalue="([^"]+)"/g), (match) => match[1])
  assert.deepEqual(inputs(app), inputs(renderPage('en', 'index.html')))

  const guide = renderPage('ja', 'user-guide.html')
  assert.match(guide, /<h1>マンデルブロ集合ビューアの使い方<\/h1>/)
  assert.match(guide, /<dt>滑らかな配色・発散半径<\/dt>/)
  assert.match(guide, /最大反復回数が2,048以下なら <code>k<\/code> を反復ごとに変えられます。/)
  assert.match(guide, /ブッダブロの GPU 描画を使い、利用できない場合は CPU で描画します。/)
  assert.ok(guide.includes(jaRuntime['Orbit Period (Labels)']))
  assert.ok(guide.includes(jaRuntime['Convergence Basins']))
  assert.match(guide, /src="\/images\/mandelbrot-set\.webp"/)

  const payloads = (html) => Array.from(html.matchAll(/href="\.\/\?params=([^"]+)"/g), (match) => match[1])
  const examples = renderPage('ja', 'examples.html')
  assert.match(examples, /<h1>フラクタルの作例と数式<\/h1>/)
  assert.ok(examples.includes(jaRuntime['Orbit Period (Labels)']))
  assert.equal(payloads(examples).length, 15)
  assert.deepEqual(payloads(examples), payloads(renderPage('en', 'examples.html')))
})

test('追加作例は全言語で同じプリセット・描画設定と対応する画像を使う', () => {
  const expected = [
    ['riemann-zeta', 'Riemann zeta', 'mandelbrot'],
    ['newton-zeta-zeros', 'Newton · Zeta Zeros', 'convergence'],
    ['newton-mandelbrot-copy', 'Newton · Mandelbrot Copy', 'convergence'],
    ['nebula-dragon-buddhabrot', 'Nebula Dragon(Buddhabrot)', 'mandelbrot'],
    ['orbit-period-labels', 'Mandelbrot', 'orbit_period_labels'],
    ['burning-ship-orbit-period', 'Burning Ship', 'orbit_period'],
    ['orbit-trap-tia', 'Mandelbrot', 'orbit_trap_custom'],
  ]
  const requestedViews = {
    'riemann-zeta': { title: { en: 'Riemann zeta function', ja: 'リーマンゼータ関数' }, grid: true, center: ['3989126032353527633', '-260310203544704015838'], zoom: '28319012811845586681', scale: 64 },
    'orbit-period-labels': { title: { en: 'Mandelbrot Set', ja: 'マンデルブロ集合' }, grid: false, center: ['-144115188075855872', '0'], zoom: '288230376151711744', scale: 58 },
    'burning-ship-orbit-period': { title: { en: 'Burning Ship fractal', ja: 'バーニングシップ・フラクタル' }, grid: false, center: ['-507083700763706183', '-4507923083012484'], zoom: '14411518807585587200', scale: 58 },
    'orbit-trap-tia': { title: { en: 'Triangle Inequality Average (TIA)', ja: '三角不等式平均（TIA）' }, grid: false, center: ['97667872999362568', '-164246194520280384'], zoom: '4039684728210333169', scale: 58 },
  }
  for (const [path, { language }] of routes.filter(([, route]) => route.file === 'examples.html')) {
    const html = renderPage(language, 'examples.html')
    for (const [id, presetLabel, paletteId] of expected) {
      const article = html.split(`<article id="${id}">`)[1]?.split('</article>')[0]
      assert.ok(article, `${language}/${id}`)
      const image = article.match(/src="([^"]+)" width="800" height="600" loading="lazy"\s+alt="([^"]+)"/)
      assert.ok(image, `${language}/${id}: preview`)
      assert.equal(new URL(image[1], site + path).pathname, `/images/${id}.webp`)
      const file = readFileSync(new URL(`../images/${id}.webp`, import.meta.url))
      assert.equal(file.toString('ascii', 8, 12), 'WEBP')
      if (language === 'ja') {
        assert.match(image[2], /[一-龯ぁ-んァ-ン]/)
        assert.match(article.match(/<h3>([^<]+)<\/h3>/)?.[1], /[一-龯ぁ-んァ-ン]/)
      }
      const href = article.match(/href="([^"]*\?params=[^"]+)"/)?.[1]
      const link = new URL(href, site + path)
      assert.equal(link.pathname, languages[language].prefix + '/')
      const settings = decodePermalinkSettings(link.searchParams.get('params'))
      const presetIndex = functionPresets.findIndex(({ label }) => label === presetLabel)
      assert.ok(presetIndex >= 0)
      const preset = functionPresets[presetIndex]
      assert.equal(settings.fractalType, preset.fractalType ?? 'custom')
      assert.equal(settings.fractalDataPresetIndex, `preset:${presetIndex}`)
      assert.equal(settings.iterationFunction, preset.expr)
      assert.doesNotThrow(() => compileIterationFunction(settings.iterationFunction))
      assert.deepEqual(settings.z0, [preset.z0Real ?? 0, preset.z0Imag ?? 0])
      assert.equal(settings.palette.id, paletteId)
      const view = requestedViews[id]
      if (view) {
        assert.ok(article.includes('<h3>' + view.title[language] + '</h3>'))
        assert.deepEqual(settings.center, view.center.map((bigInt) => ({ bigInt, scale: view.scale })))
        assert.deepEqual(settings.zoom, { bigInt: view.zoom, scale: view.scale })
        assert.equal(settings.controls['coordinate-grid-toggle'], view.grid)
        assert.equal(settings.controls.gpu, true)
        assert.equal(settings.max_iter, 1000)
      }
      if (id === 'orbit-trap-tia') {
        assert.equal(settings.orbitTrap.trapSpec.mode, 'tia')
        assert.equal(settings.orbitTrap.colorPattern, 'tia_triangle')
      }
      assert.equal(settings.buddhaView, id === 'nebula-dragon-buddhabrot')
      if (settings.buddhaView) {
        assert.equal(settings.controls.buddhaMode, 'buddha')
        assert.equal(settings.controls['buddha-continuous'], false)
      }
    }
  }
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

const notice = document.getElementById('official-site-notice')
const officialSite = notice.querySelector('a')

if (new URL(window.location.href).origin === officialSite.origin) {
  // 保存したHTMLに案内が残るよう、公開サイトでの表示切り替えはCSSOMで行う。
  const runningStyle = new CSSStyleSheet()
  runningStyle.replaceSync(`
    @layer official-site-guard {
      #app .site-header, #app #main { display: revert-layer !important }
    }
    #official-site-notice { display: none }
  `)
  document.adoptedStyleSheets.push(runningStyle)
  await import('./index.js')
}

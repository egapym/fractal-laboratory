const notice = document.getElementById('official-site-notice')
const officialSite = notice.querySelector('a')

if (new URL(window.location.href).origin === officialSite.origin) {
  // 保存したページには非表示ルールが残るよう、style 要素を変更せず CSSOM で適用を止める。
  document.getElementById('official-site-guard').sheet.media.mediaText = 'not all'
  const runningStyle = new CSSStyleSheet()
  runningStyle.replaceSync('#official-site-notice { display: none }')
  document.adoptedStyleSheets.push(runningStyle)
  await import('./index.js')
}

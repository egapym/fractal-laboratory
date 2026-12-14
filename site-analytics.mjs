// 開発環境での操作を公開サイトの計測に含めない。
const measurementId = 'G-4W09FBQQKN'
const pageLocation = new URL(window.location.href)
const siteLanguage = document.documentElement.lang
pageLocation.search = ''
pageLocation.hash = ''

if (pageLocation.hostname === 'mandelbrot-formula-explorer.com') {
  window.dataLayer = window.dataLayer || []
  window.gtag = function () {
    window.dataLayer.push(arguments)
  }
  window.gtag('js', new Date())
  const config = { page_location: pageLocation.href, site_language: siteLanguage }
  if (document.referrer) {
    const referrer = new URL(document.referrer)
    if (referrer.origin === pageLocation.origin) {
      referrer.search = ''
      referrer.hash = ''
      config.page_referrer = referrer.href
    }
  }
  window.gtag('config', measurementId, config)

  document.querySelectorAll('a[data-explorer-launch]').forEach((link) => {
    const trackOpen = (event) => {
      if (event.defaultPrevented || (event.type === 'auxclick' && event.button !== 1)) return
      trackSiteEvent('explorer_open_click', { source_page: link.dataset.explorerLaunch })
    }
    link.addEventListener('click', trackOpen)
    link.addEventListener('auxclick', trackOpen)
  })

  const script = document.createElement('script')
  script.async = true
  script.src = `https://www.googletagmanager.com/gtag/js?id=${measurementId}`
  document.head.appendChild(script)
}

export function trackSiteEvent(name, parameters = {}) {
  window.gtag?.('event', name, { page_location: pageLocation.href, site_language: siteLanguage, ...parameters })
}

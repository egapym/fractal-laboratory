const http = require('node:http')
const fs = require('node:fs')
const path = require('node:path')
const { pipeline } = require('node:stream/promises')
const { languages, origin, pageRoutes, pageAliases, renderPage, renderSitemap } = require('./locales/site.cjs')

const PORT = 3030
const ROOT = fs.realpathSync(__dirname)
const LOCAL_HOSTS = new Set([`localhost:${PORT}`, `127.0.0.1:${PORT}`])
const CONTENT_TYPES = new Map([
  ['.html', 'text/html; charset=utf-8'],
  ['.js', 'application/javascript; charset=utf-8'],
  ['.mjs', 'application/javascript; charset=utf-8'],
  ['.css', 'text/css; charset=utf-8'],
  ['.webp', 'image/webp'],
  ['.ico', 'image/x-icon'],
  ['.xml', 'application/xml; charset=utf-8'],
  ['.txt', 'text/plain; charset=utf-8'],
])

function respond(res, status) {
  res.writeHead(status)
  res.end()
}

function publicPath(pathname) {
  if (pathname === '/') return 'index.html'
  if (!pathname.startsWith('/') || /[\\\x00-\x1f\x7f]/.test(pathname)) return null
  const parts = pathname.slice(1).split('/')
  if (parts.some((part) => !part || part.startsWith('.'))) return null
  const localeAsset = parts.length === 3 && parts[0] === 'locales' &&
    Object.hasOwn(languages, parts[1]) && parts[2] === 'runtime.mjs'
  if (parts.length > 1 && parts[0] !== 'images' && parts[0] !== 'test' && !localeAsset) return null
  const filename = parts.join('/')
  if (filename === 'server.js' || !CONTENT_TYPES.has(path.extname(filename))) return null
  return filename
}

const server = http.createServer(async (req, res) => {
  res.setHeader('Cache-Control', 'no-store')
  res.setHeader('X-Content-Type-Options', 'nosniff')
  if (!LOCAL_HOSTS.has(req.headers.host)) return respond(res, 403)
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.setHeader('Allow', 'GET, HEAD')
    return respond(res, 405)
  }

  const queryStart = req.url.indexOf('?')
  let pathname
  try {
    pathname = decodeURIComponent(queryStart < 0 ? req.url : req.url.slice(0, queryStart))
  } catch {
    return respond(res, 400)
  }
  const canonicalPath = pageAliases.get(pathname)
  if (canonicalPath) {
    // リクエストの Host やクエリを転送先の決定には使わない。
    const target = new URL(canonicalPath, origin)
    if (queryStart >= 0) target.search = req.url.slice(queryStart)
    res.setHeader('Location', target.pathname + target.search)
    return respond(res, 308)
  }

  const page = pageRoutes.get(pathname)
  if (page || pathname === '/sitemap.xml') {
    try {
      const body = page ? renderPage(page.language, page.file) : renderSitemap()
      res.writeHead(200, {
        'Content-Type': page ? CONTENT_TYPES.get('.html') : CONTENT_TYPES.get('.xml'),
        'Content-Length': Buffer.byteLength(body),
      })
      return res.end(req.method === 'HEAD' ? undefined : body)
    } catch (error) {
      return respond(res, ['ENOENT', 'ENOTDIR', 'EACCES', 'ELOOP'].includes(error.code) ? 404 : 500)
    }
  }

  const filename = publicPath(pathname)
  if (!filename) return respond(res, 404)

  try {
    const filePath = await fs.promises.realpath(path.join(ROOT, filename))
    // 通常の公開ファイルだけを配信し、シンボリックリンクによる別ファイルの参照を拒否する。
    if (path.relative(ROOT, filePath) !== filename.split('/').join(path.sep)) return respond(res, 404)
    const info = await fs.promises.stat(filePath)
    if (!info.isFile()) return respond(res, 404)
    const headers = {
      'Content-Type': CONTENT_TYPES.get(path.extname(filename)),
      'Content-Length': info.size,
    }
    if (res.destroyed) return
    if (req.method === 'HEAD') {
      res.writeHead(200, headers)
      return res.end()
    }

    const file = await fs.promises.open(filePath, fs.constants.O_RDONLY | fs.constants.O_NOFOLLOW)
    try {
      if (res.destroyed) return
      res.writeHead(200, headers)
      await pipeline(file.createReadStream(), res)
    } finally {
      // ストリームの作成前に接続が切れたり、応答の準備が失敗したりしても閉じる。
      await file.close()
    }
  } catch (error) {
    if (!res.headersSent && !res.destroyed) {
      respond(res, ['ENOENT', 'ENOTDIR', 'EACCES', 'ELOOP'].includes(error.code) ? 404 : 500)
    }
  }
})

server.listen(PORT, '127.0.0.1', () => {
  console.log(`Server is running at http://localhost:${PORT}`)
})

const cspMeta = /<meta\s+http-equiv=(?:"Content-Security-Policy"|Content-Security-Policy)\s+content="([^"]+)"\s*\/?>/i
const scriptDirective = /(^|;\s*)(script-src\s+[^;]+)/i

export async function onRequestGet(context) {
  const requestHeaders = new Headers(context.request.headers)
  // nonce 付きの完全な HTML を返すため、静的ファイルの部分取得と再検証を使わない。
  for (const header of ['If-None-Match', 'If-Modified-Since', 'If-Range', 'Range']) {
    requestHeaders.delete(header)
  }
  const response = await context.next(new Request(context.request, { headers: requestHeaders }))
  if (response.status !== 200 || !response.headers.get('Content-Type')?.startsWith('text/html')) {
    return response
  }

  // テンプレートのポリシーを使い、Cloudflare が nonce を参照できるヘッダーへ移す。
  const html = await response.clone().text()
  const meta = html.match(cspMeta)
  if (!meta || !scriptDirective.test(meta[1])) {
    return response
  }

  const nonce = btoa(String.fromCharCode(...crypto.getRandomValues(new Uint8Array(16))))
  const policy = meta[1].replace(scriptDirective, (_, separator, directive) => (
    `${separator}${directive} 'nonce-${nonce}'`
  ))
  const headers = new Headers(response.headers)
  headers.set('Content-Security-Policy', policy)
  headers.set('Cache-Control', 'private, no-store')
  for (const header of ['Accept-Ranges', 'Content-Encoding', 'Content-Length', 'ETag', 'Last-Modified']) {
    headers.delete(header)
  }
  return new Response(html.replace(cspMeta, ''), { status: response.status, headers })
}

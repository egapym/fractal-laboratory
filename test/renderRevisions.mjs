// 比較する版のソースを、Git の作業ツリーとインデックスを変えずに一時ディレクトリへ取り出し、配信する。
import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { once } from 'node:events'
import { copyFile, cp, lstat, mkdir, readdir, readFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { dirname, extname, isAbsolute, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { moduleGraph, reachableModules } from './renderPerformanceAnalysis.mjs'

const exec = promisify(execFile)
export const repo = fileURLToPath(new URL('../', import.meta.url))
export const git = async (...args) => (await exec('git', args, { cwd: repo, maxBuffer: 64 * 1024 * 1024 })).stdout

const contentTypes = new Map([
  ['.html', 'text/html; charset=utf-8'], ['.js', 'text/javascript; charset=utf-8'], ['.mjs', 'text/javascript; charset=utf-8'],
  ['.css', 'text/css; charset=utf-8'], ['.json', 'application/json; charset=utf-8'], ['.wasm', 'application/wasm'],
  ['.webp', 'image/webp'], ['.png', 'image/png'], ['.ico', 'image/x-icon'],
])

export async function workingTreeState() {
  return {
    head: (await git('rev-parse', 'HEAD')).trim(),
    dirty: Boolean((await git('status', '--porcelain')).trim()),
  }
}

// 実アプリも開けるよう、描画モジュールだけでなく HTML・CSS・翻訳も含める。
export async function snapshotWorkingTree(destination, { tests = false } = {}) {
  const paths = await git('ls-files', '--cached', '--others', '--exclude-standard', '-z')
  for (const name of new Set(paths.split('\0'))) {
    if (!name || name.startsWith('docs/') || (!tests && name.startsWith('test/'))) continue
    const source = join(repo, name)
    const info = await lstat(source).catch((error) => {
      if (error.code !== 'ENOENT') throw error
    })
    if (!info?.isFile()) continue
    const target = join(destination, name)
    await mkdir(dirname(target), { recursive: true })
    await copyFile(source, target)
  }
}

export async function commitRevision(revision) {
  const head = (await git('rev-parse', '--verify', '--end-of-options', revision + '^{commit}')).trim()
  return { kind: 'commit', head, dirty: false }
}

async function archiveRevision(directory, label, revision) {
  const destination = join(directory, label)
  const archive = join(directory, label + '.tar')
  await mkdir(destination)
  await git('archive', '--format=tar', '--output=' + archive, revision.head)
  await exec('tar', ['-xf', archive, '-C', destination])
}

/** 版を directory/label へ取り出す。snapshot は --save-baseline で保存したディレクトリ。 */
export async function extractRevision(directory, label, revision) {
  const destination = join(directory, label)
  if (revision.kind === 'commit') await archiveRevision(directory, label, revision)
  else if (revision.kind === 'snapshot') await cp(revision.source, destination, { recursive: true })
  else await snapshotWorkingTree(destination)
}

export async function snapshotRevision(path) {
  const source = resolve(path)
  const metadata = JSON.parse(await readFile(join(source, 'benchmark-baseline.json'), 'utf8'))
  if (metadata.version !== 1 || typeof metadata.head !== 'string') throw new Error('Invalid benchmark baseline snapshot')
  return { kind: 'snapshot', head: metadata.head, dirty: metadata.dirty, source }
}

/**
 * 範囲の起点と、描画のソースを変えたコミットを古い順に返す。
 * 終点を省くと、未コミットの変更も最後の版に含める。
 */
export async function revisionHistory(range, workingTree) {
  const parts = range.split('..')
  if (parts.length > 2 || !parts[0]) throw new Error('--history needs REV..REV or REV')
  const from = await commitRevision(parts[0])
  const to = parts[1] ? await commitRevision(parts[1]) : { kind: 'commit', head: workingTree.head, dirty: false }
  const format = '--format=%H%x09%s'
  const log = async (...args) => (await git('log', format, ...args)).split('\n').filter(Boolean).map((line) => {
    const [head, ...subject] = line.split('\t')
    return { kind: 'commit', head, dirty: false, subject: subject.join('\t') }
  })
  const revisions = await log('-1', from.head, '--')
  revisions.push(...await log('--reverse', '--topo-order', from.head + '..' + to.head, '--', '*.js', '*.mjs', '*.wasm', ':!test', ':!docs'))
  if (!parts[1] && workingTree.dirty) revisions.push({ kind: 'working-tree', ...workingTree, subject: 'uncommitted changes' })
  return revisions
}

export async function readSources(root) {
  const names = (await readdir(root)).filter((name) => /\.(?:m?js|wasm)$/.test(name))
  return new Map(await Promise.all(names.map(async (name) =>
    // wasm の内容も取りこぼさずに比べられるよう、1 バイトを 1 文字として読む。
    [name, await readFile(join(root, name), 'latin1')])))
}

/** 配信するソースを比べ、変更したモジュールと依存関係を求める。 */
export async function compareSources(directory) {
  const [before, after] = [await readSources(join(directory, 'before')), await readSources(join(directory, 'after'))]
  const changed = [...new Set([...before.keys(), ...after.keys()])]
    .filter((name) => before.get(name) !== after.get(name)).sort()
  return { changed, graphs: [moduleGraph(before), moduleGraph(after)] }
}

/** モジュールごとに、依存先も含めた内容のハッシュを求める。同じなら、その入口が実行するコードも同じ。 */
export function closureHashes(sources) {
  const graph = moduleGraph(sources)
  return Object.fromEntries([...sources.keys()].map((entry) => {
    const hash = createHash('sha256')
    for (const name of [...reachableModules([graph], [entry])].sort()) hash.update(name + '\0' + (sources.get(name) ?? '') + '\0')
    return [entry, hash.digest('hex').slice(0, 16)]
  }))
}

/** directory を配信する。transform(path, body) は、文字列を返した場合だけ内容を差し替える。 */
export async function serveDirectory(directory, { transform, isolated = true } = {}) {
  const server = createServer(async (request, response) => {
    if (isolated) {
      // クロスオリジン分離により performance.now() の刻みを 0.1 ms から 5 µs にする。
      response.setHeader('Cross-Origin-Opener-Policy', 'same-origin')
      response.setHeader('Cross-Origin-Embedder-Policy', 'require-corp')
      response.setHeader('Cross-Origin-Resource-Policy', 'same-origin')
    }
    response.setHeader('Cache-Control', 'no-store')
    try {
      const path = decodeURIComponent(new URL(request.url, 'http://localhost').pathname)
      if (path === '/') {
        response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' })
        response.end('<!doctype html><meta charset="utf-8"><title>Fractal Lab renderer benchmark</title>')
        return
      }
      const file = resolve(directory, '.' + path)
      const subpath = relative(directory, file)
      const type = contentTypes.get(extname(file))
      if (!type || subpath.startsWith('..') || isAbsolute(subpath) || !(await lstat(file)).isFile()) {
        response.writeHead(404).end()
        return
      }
      const data = await readFile(file)
      response.writeHead(200, { 'Content-Type': type })
      response.end(transform?.(path, data) ?? data)
    } catch {
      response.writeHead(404).end()
    }
  })
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  return {
    origin: 'http://127.0.0.1:' + server.address().port,
    async close() {
      server.closeAllConnections()
      await new Promise((done) => server.close(done))
    },
  }
}

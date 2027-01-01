import assert from 'node:assert/strict'
import { test } from 'node:test'
import { AnimationFramePool } from '../animationFramePool.mjs'
import { packReference, ReferenceExchange, unpackReference } from '../animationReference.mjs'
import { FixedOrbit } from '../deepReference.mjs'
import * as fxp from '../fxp.mjs'

const PRECISION = 2000
function makeReference() {
  const fixed = new FixedOrbit([0n, 0n], PRECISION)
  for (let n = 1; n < 1200; n++) fixed.push([(BigInt(n) << 1990n) / 1201n, -(BigInt(n * n) << 1970n) / 7n])
  const orbit = Object.assign(Array.from({ length: fixed.length }, (_, n) => fixed.numbers(n)), { fixed, fixedC: [3n, -5n], period: 1200, precision: PRECISION })
  return { c: [0.25, -0.5], result: [2, 0, 0, 0], orbit, bla: null }
}
const view = { frameTopLeft: [1, 2].map((v) => fxp.fromNumber(v, 200)), frameBottomRight: [3, 4].map((v) => fxp.fromNumber(v, 200)), maxIter: 9 }
const sameReference = (actual, expected) => {
  assert.deepEqual([actual.c, actual.result, [...actual.orbit]], [expected.c, expected.result, [...expected.orbit]])
  for (const key of ['fixedC', 'period', 'precision']) assert.deepEqual(actual.orbit[key], expected.orbit[key])
  for (let n = 0; n < expected.orbit.fixed.length; n++) {
    assert.deepEqual(actual.orbit.fixed.at(n), expected.orbit.fixed.at(n))
    assert.deepEqual(actual.orbit.fixed.gap(n), expected.orbit.fixed.gap(n))
  }
}

test('a reference orbit survives the copy between workers with every digit', () => {
  const reference = makeReference()
  const copy = unpackReference(structuredClone(packReference(reference)))
  sameReference(copy, reference)
  // 受け取った軌道も、続きを足したり途中で切ったりできる。
  const short = copy.orbit.fixed.copy(700)
  assert.equal(short.length, 700)
  assert.deepEqual(short.at(699), reference.orbit.fixed.at(699))
  // 途中から周期に合流する参照は、合流の仕方も渡す。
  const joined = { period: undefined, junction: 900, cycle: 299, offset: { m: [0.5, 0.25], e: -40 }, turn: { m: [1, 0, 0, 1], e: -3 } }
  Object.assign(reference.orbit, joined)
  const { orbit } = unpackReference(structuredClone(packReference(reference)))
  for (const [key, value] of Object.entries(joined)) assert.deepEqual(orbit[key], value)
})

test('references tied to one view are not shared', () => {
  for (const key of ['gaps', 'rough']) {
    const reference = makeReference()
    reference.orbit[key] = {}
    assert.equal(packReference(reference), null)
  }
  assert.equal(packReference(null), null)
})

// pool と、その Worker の中の ReferenceExchange をつなぐ。
async function connect(size, started = size) {
  const workers = []
  let release
  const late = new Promise((resolve) => { release = resolve })
  const pool = new AnimationFramePool(size, null, async () => {
    const index = workers.length, worker = { terminate() {} }
    workers.push(worker)
    if (index >= started) await late
    worker.exchange = new ReferenceExchange((id) => worker.onmessage({ data: { type: 'path', id } }))
    worker.postMessage = (data, transfer = []) => {
      if (data.type !== 'path') return
      const { port } = structuredClone({ port: data.port ?? null }, { transfer: transfer.filter((item) => item === data.port) })
      // 座標は、実際の受け渡しと同じく、メソッドを失った値として届く。
      worker.exchange.receive({ ...data, port: port ?? undefined, view: data.view && structuredClone(data.view) })
    }
    return worker
  })
  if (started === size) await pool.opening
  else await new Promise((resolve) => setTimeout(resolve, 0))
  return { pool, workers, release }
}
const alive = new AbortController().signal

test('one worker computes the shared reference and hands it to the others', async () => {
  const { pool, workers } = await connect(3), reference = makeReference(), computed = []
  pool.path = { id: 'p', view }
  const compute = (index) => async (given) => {
    computed.push([index, given.maxIter, given.frameTopLeft[1].toNumber()])
    return reference
  }
  const found = await Promise.all([2, 0, 1, 0].map((index) => workers[index].exchange.obtain('p', alive, compute(index))))
  assert.deepEqual(computed, [[2, 9, 2]])
  assert.equal(found[0], reference)
  for (const other of found.slice(1)) sameReference(other, reference)
  assert.equal(await workers[1].exchange.obtain('p', alive, compute(1)), found[2], 'The received reference is reused')
  pool.dispose()
})

test('workers go on without the shared reference when it cannot be computed or they start late', async () => {
  const { pool, workers, release } = await connect(3, 2)
  pool.path = { id: 'p', view }
  const maker = workers[0].exchange.obtain('p', alive, async () => null)
  assert.equal(await workers[1].exchange.obtain('p', alive, assert.fail), undefined)
  assert.equal(await maker, undefined)
  release()
  await pool.opening
  assert.equal(await workers[2].exchange.obtain('p', alive, assert.fail), undefined)
  pool.dispose()
})

test('waiting for another worker stops with the preparation', async () => {
  const { pool, workers } = await connect(2), control = new AbortController()
  pool.path = { id: 'p', view }
  let finish
  const maker = workers[0].exchange.obtain('p', alive, () => new Promise((resolve) => { finish = resolve }))
  const waiting = workers[1].exchange.obtain('p', control.signal, assert.fail)
  control.abort(new DOMException('stop', 'AbortError'))
  await assert.rejects(waiting, { name: 'AbortError' })
  finish(null)
  await maker
  pool.dispose()
})

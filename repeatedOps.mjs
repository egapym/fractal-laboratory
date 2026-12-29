// 級数や総和を展開した演算列から、同じ形の繰り返しを見つけて WGSL のループに戻す。
// シェーダーのコンパイル時間は展開された演算の数より速く増えるため、項の多い式ほど効く。
// 項ごとに違う定数は配列から読み、前の項から受け取る値は変数に残す。
const REPEATABLE = new Set(['+', '-', '*', '/', 'max', 'abs', 'hypot', 'fract', 'sin', 'cos', 'sinh', 'cosh', 'exp', 'merge'])
const MAX_LENGTH = 40
// ループの前後で変数を写す手間に見合う、省ける演算数の下限。
const MIN_SAVED = 16
// ループの途中の項の値を、外で使うために取り出す数の上限。
const MAX_TAPS = 16
const inputsOf = ({ kind, a, b }) => (kind === 'merge' ? [a, ...b] : b === undefined ? [a] : [a, b])
const rebuild = (op, [a, ...rest]) => ({ ...op, a, b: op.kind === 'merge' ? rest : rest[0] })

// 位置 start から長さ length の並びが何回続くかを調べる。二回目の並びを型として、以降と比べる。
function measure(items, position, users, constant, start, length) {
  const at = (t, j) => items[start + t * length + j]
  if (start + 3 * length > items.length) return null
  for (let j = 0; j < length; j++)
    if (!REPEATABLE.has(at(0, j).op.kind) || at(0, j).op.kind !== at(1, j).op.kind || at(1, j).op.kind !== at(2, j).op.kind) return null
  const carried = new Map()
  const template = []
  for (let j = 0; j < length; j++) {
    const first = inputsOf(at(0, j).op)
    const inputs = inputsOf(at(1, j).op).map((id, q) => {
      const p = position.get(id) ?? -1
      if (constant(id)) return constant(first[q]) ? { kind: 'constant' } : null
      if (p >= start + length) return first[q] === at(0, p - start - length).id ? { kind: 'local', slot: p - start - length } : null
      if (p >= start) {
        // 最初の並びには、ループの外の値が初期値として入る。
        const slot = p - start, initial = first[q]
        if ((position.get(initial) ?? -1) >= start || (carried.get(slot) ?? initial) !== initial) return null
        carried.set(slot, initial)
        return { kind: 'carried', slot }
      }
      return first[q] === id ? { kind: 'outer', id } : null
    })
    if (inputs.includes(null)) return null
    template.push(inputs)
  }
  let count = 2
  while (start + (count + 1) * length <= items.length && template.every((inputs, j) => {
    const { op } = at(count, j)
    if (op.kind !== at(1, j).op.kind) return false
    return inputsOf(op).every((id, q) => {
      const { kind, slot, id: outer } = inputs[q]
      if (kind === 'constant') return constant(id)
      return id === (kind === 'outer' ? outer : at(kind === 'local' ? count : count - 1, slot).id)
    })
  })) count++
  // 途中の項の値をループの外で使う場合は、その項で値を取り出す。多すぎる場合は、上限に達した項までで区切る。
  const taps = [], end = start + count * length
  for (let t = 0; t < count - 1; t++) {
    const outside = []
    for (let j = 0; j < length; j++) if (users.get(at(t, j).id)?.some((p) => p >= end)) outside.push({ t, slot: j })
    if (taps.length + outside.length > MAX_TAPS) count = t + 1
    else taps.push(...outside)
  }
  if (count < 3 || (count - 1) * length < MIN_SAVED) return null
  return { start, length, count, carried, template, taps }
}

// 演算の一部（subset）だけを出力する場合は、keep に後で読む値の番号を渡す。繰り返しがなければ null。
export function findRepeats({ ops, output }, subset = null, keep = output) {
  const constant = (id) => ops[id - 4]?.kind === 'const'
  const items = []
  ops.forEach((op, k) => { if (op.kind !== 'const' && (!subset || subset(k))) items.push({ op, k, id: k + 4 }) })
  if (items.length < MIN_SAVED) return null
  const position = new Map(items.map(({ id }, p) => [id, p]))
  const users = new Map()
  const use = (id, p) => users.has(id) ? users.get(id).push(p) : users.set(id, [p])
  items.forEach(({ op }, p) => {
    if (REPEATABLE.has(op.kind) || op.kind === 'choose') for (const id of op.kind === 'choose' ? [op.a, ...op.b] : inputsOf(op)) use(id, p)
    else for (const id of [op.a, op.b]) if (Number.isInteger(id)) use(id, p)
    // べきは対数の入力も読む。
    if (op.kind === 'powr') for (const id of [ops[op.a - 4].a, ops[op.a - 4].b]) use(id, p)
  })
  for (const id of keep) use(id, Infinity)
  // 後ろから、出力する演算の数が最も少ない区切り方を選ぶ。
  const cost = new Float64Array(items.length + 1), choice = new Array(items.length).fill(null)
  for (let p = items.length - 1; p >= 0; p--) {
    cost[p] = 1 + cost[p + 1]
    for (let length = 1; length <= MAX_LENGTH; length++) {
      const loop = measure(items, position, users, constant, p, length)
      if (!loop) continue
      const total = length + 4 + loop.taps.length + cost[p + length * loop.count]
      if (total < cost[p]) {
        cost[p] = total
        choice[p] = loop
      }
    }
  }
  const parts = []
  for (let p = 0; p < items.length;) {
    const loop = choice[p]
    if (!loop) {
      parts.push({ k: items[p++].k })
      continue
    }
    const { start, length, count, carried, template, taps } = loop
    const at = (t, j) => items[start + t * length + j]
    const results = []
    for (let j = 0; j < length; j++) if (users.get(at(count - 1, j).id)?.some((q) => q >= start + length * count)) results.push(j)
    parts.push({ length, count, carried, template, taps, results, at })
    p += length * count
  }
  return parts.some(({ count }) => count) ? parts : null
}

// line(op, k, slot) は一つの演算の WGSL。op の入力は番号か、ループ内の値を指す名前になる。
// slot は表の中での演算の番号。types は値を持つ変数の接頭辞と型、constant は定数の宣言。
export function emitRepeats({ ops }, parts, { line, types, constant }) {
  const isConstant = (id) => ops[id - 4]?.kind === 'const'
  const used = new Set()
  const note = (id) => (isConstant(id) && used.add(id), id)
  let names = 0
  const body = parts.map((part) => {
    if (part.k !== undefined) {
      const { kind, a, b } = ops[part.k]
      for (const id of [a, ...(Array.isArray(b) ? b : [b])]) if (!['at', 'delay', 'read'].includes(kind)) note(id)
      if (kind === 'powr') for (const id of [ops[a - 4].a, ops[a - 4].b]) note(id)
      return line(ops[part.k], part.k, `${part.k}u`)
    }
    const { length, count, carried, template, taps, results, at } = part
    const step = `i${at(0, 0).id}`, arrays = [], reads = [], seen = new Map()
    const table = (values, type) => {
      const name = `${step}_${arrays.length}`
      arrays.push(`const ${name}=array<${type},${count}>(${values.join(',')});`)
      return `${name}[${step}]`
    }
    const every = (pick) => Array.from({ length: count }, (_, t) => pick(t))
    const name = (slot) => `r${at(0, slot).id}`
    const lines = Array.from({ length }, (_, j) => {
      const { op, k } = at(0, j)
      const inputs = inputsOf(op).map((id, q) => {
        const { kind, slot } = template[j][q]
        if (kind === 'carried') return name(slot)
        if (kind !== 'constant') return note(id)
        const values = every((t) => ops[inputsOf(at(t, j).op)[q] - 4].a), key = values.join()
        if (values.every((v) => v === values[0])) return note(id)
        if (!seen.has(key)) {
          seen.set(key, `c${++names}`)
          reads.push(constant(seen.get(key), values, table))
        }
        return seen.get(key)
      })
      const slots = every((t) => at(t, j).k), stride = slots[1] - k
      const slot = slots.every((v, t) => v === k + t * stride) ? `${k}u+${stride}u*${step}` : table(slots.map((v) => `${v}u`), 'u32')
      return line(rebuild(op, inputs), k, slot)
    })
    const held = new Set([...carried.keys(), ...results])
    const declare = [...held].map((slot) => types.map(([prefix, type]) =>
      `var ${prefix}${name(slot)}${carried.has(slot) ? `=${prefix}${note(carried.get(slot))}` : `:${type}`};`).join('')).join('')
    const keep = [...held].map((slot) => types.map(([prefix]) => `${prefix}${name(slot)}=${prefix}${at(0, slot).id};`).join('')).join('')
    const restore = results.map((slot) => types.map(([prefix]) => `let ${prefix}${at(count - 1, slot).id}=${prefix}${name(slot)};`).join('')).join('')
    const tapped = (pick) => taps.map(({ t, slot }) => pick(at(t, slot).id, t, slot)).join('')
    return `${arrays.join('\n')}
${declare}${tapped((id) => types.map(([prefix, type]) => `var ${prefix}t${id}:${type};`).join(''))}
for(var ${step}=0u;${step}<${count}u;${step}++){
${reads.join('')}
${lines.join('\n')}
${tapped((id, t, slot) => `if(${step}==${t}u){${types.map(([prefix]) => `${prefix}t${id}=${prefix}${at(0, slot).id};`).join('')}}`)}
${keep}
}
${restore}${tapped((id) => types.map(([prefix]) => `let ${prefix}${id}=${prefix}t${id};`).join(''))}`
  })
  const constants = [...used].sort((a, b) => a - b).map((id) => line(ops[id - 4], id - 4, `${id - 4}u`))
  return [...constants, ...body].join('\n')
}

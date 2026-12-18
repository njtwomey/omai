/**
 * The Bayesian Interchange Format (BIF), the text format the textbook networks are shared in: `readBif` parses a file's
 * text into a network and `writeBif` writes one. The reader takes the three probability forms of the format (rows by
 * parent states, `table` with the node's own states varying slowest, as pgmpy reads it, and `default`), skips
 * `property` statements and comments, and treats commas as space. Nothing is fetched or opened: the text is the input.
 */

import { OmaiError } from '../../base/index.ts'
import { type BayesNet, type BayesNode, bayesNet } from './bayes-net.ts'

/** A comment, a quoted name, one punctuation mark or a word; commas and space fall between matches. */
const TOKEN = /\/\/[^\n]*|\/\*[\s\S]*?\*\/|"[^"]*"|[{}()[\];|]|[^\s{}()[\];|,"]+/g

/** Names that need no quotes. */
const BARE = /^(?!\/\/|\/\*)[^\s{}()[\];|,"]+$/

interface Token {
  readonly text: string
  readonly at: number
}

/** A probability block before the variables' states are known to be complete. */
interface Table {
  readonly parents: string[]
  table?: number[]
  fallback?: number[]
  readonly rows: { readonly states: string[]; readonly values: number[]; readonly at: number }[]
}

/**
 * Parse a Bayesian network from the text of a BIF file.
 *
 * Rows that miss summing to one by no more than 0.01, as rounded files do (pgmpy's tolerance), are rescaled; rows that
 * miss by more are refused.
 *
 * @param text - The file's contents.
 * @returns The network, its parents and states in the file's order.
 * @throws OmaiError with code `value` for text that is not BIF, a variable without a table, a missing or repeated row,
 *   or a row that is not a distribution.
 * @concept bayes-networks
 * @index function Bayesian network read from the text of a BIF file.
 * @example
 * ```ts
 * import { readBif } from 'omai-engine/pgm'
 * const bn = readBif(`network coin { }
 * variable side { type discrete [ 2 ] { heads, tails }; }
 * probability ( side ) { table 0.3, 0.7; }`)
 * bn.nodes[0]?.cpt // => [0.3, 0.7]
 * ```
 */
export function readBif(text: string): BayesNet {
  const tokens: Token[] = [...text.matchAll(TOKEN)]
    .filter((m) => !m[0].startsWith('//') && !m[0].startsWith('/*'))
    .map((m) => ({ text: m[0], at: m.index }))
  let next = 0
  const line = (at: number): number => text.slice(0, at).split('\n').length
  const fail = (message: string, at: number = tokens[next - 1]?.at ?? text.length): never => {
    throw new OmaiError('value', `readBif: ${message} (line ${line(at)})`)
  }
  const peek = (): string | undefined => tokens[next]?.text
  const take = (): string => {
    const token = tokens[next++]
    return token === undefined ? fail('the text ends early', text.length) : token.text
  }
  const expect = (wanted: string): void => {
    const got = take()
    if (got !== wanted) fail(`expected ${wanted}, got ${got}`)
  }
  const name = (): string => {
    const got = take()
    if (/^[{}()[\];|]$/.test(got)) fail(`expected a name, got ${got}`)
    return got.startsWith('"') ? got.slice(1, -1) : got
  }
  const until = <T>(end: string, read: () => T): T[] => {
    const out: T[] = []
    while (peek() !== end) out.push(read())
    next++
    return out
  }
  const value = (): number => {
    const got = take()
    const v = Number(got)
    return Number.isFinite(v) ? v : fail(`expected a number, got ${got}`)
  }
  const skipStatement = (): void => {
    while (take() !== ';');
  }

  const states = new Map<string, string[]>()
  const tables = new Map<string, Table>()

  const variable = (): void => {
    const id = name()
    if (states.has(id)) fail(`variable ${id} is declared twice`)
    expect('{')
    while (peek() !== '}') {
      if (take() !== 'type') {
        skipStatement()
        continue
      }
      const type = take()
      if (type !== 'discrete') fail(`variable ${id} is ${type}; only discrete variables are read`)
      expect('[')
      const k = value()
      expect(']')
      expect('{')
      const names = until('}', name)
      if (names.length !== k) fail(`variable ${id} declares ${k} states and lists ${names.length}`)
      states.set(id, names)
      if (peek() === ';') next++
    }
    next++
    if (!states.has(id)) fail(`variable ${id} has no type`)
  }

  const probability = (): void => {
    expect('(')
    const child = name()
    if (tables.has(child)) fail(`${child} has two probability blocks`)
    const parents: string[] = []
    for (let token = peek(); token !== ')'; token = peek()) {
      if (token === '|') next++
      else parents.push(name())
    }
    next++
    const table: Table = { parents, rows: [] }
    tables.set(child, table)
    expect('{')
    while (peek() !== '}') {
      const at = tokens[next]?.at ?? text.length
      const head = take()
      if (head === 'table') table.table = until(';', value)
      else if (head === 'default') table.fallback = until(';', value)
      else if (head === '(') {
        const given = until(')', name)
        table.rows.push({ states: given, values: until(';', value), at })
      } else skipStatement()
    }
    next++
  }

  while (next < tokens.length) {
    const head = take()
    if (head === 'network') {
      while (take() !== '{');
      while (peek() !== '}') skipStatement()
      next++
    } else if (head === 'variable') variable()
    else if (head === 'probability') probability()
    else fail(`expected network, variable or probability, got ${head}`)
  }
  for (const child of tables.keys()) if (!states.has(child)) fail(`no variable ${child} for its probability block`)

  const nodes: BayesNode[] = [...states].map(([id, own]) => {
    const block = tables.get(id)
    if (block === undefined) return fail(`variable ${id} has no probability block`, text.length)
    const parentStates = block.parents.map((p) => states.get(p) ?? fail(`${id} has unknown parent ${p}`, text.length))
    const k = own.length
    const configurations = parentStates.reduce((n, s) => n * s.length, 1)
    const given = new Map<number, number[]>()
    const row = (values: number[], at: number): number[] => {
      if (values.length !== k) fail(`a row of ${id} has ${values.length} values for ${k} states`, at)
      const total = values.reduce((a, b) => a + b, 0)
      if (values.some((v) => v < 0) || !(Math.abs(total - 1) <= 0.01)) fail(`a row of ${id} sums to ${total}`, at)
      return Math.abs(total - 1) > 1e-9 ? values.map((v) => v / total) : values
    }
    if (block.table !== undefined) {
      const flat = block.table
      if (flat.length !== configurations * k)
        fail(`the table of ${id} has ${flat.length} values, not ${configurations * k}`, text.length)
      // The node's own state varies slowest in the file and fastest in the network.
      for (const r of Array(configurations).keys())
        given.set(
          r,
          row(
            own.map((_, c) => flat[c * configurations + r] as number),
            text.length,
          ),
        )
    }
    for (const entry of block.rows) {
      if (entry.states.length !== block.parents.length)
        fail(`a row of ${id} names ${entry.states.length} parent states`, entry.at)
      const r = entry.states.reduce((index, state, j) => {
        const s = parentStates[j]?.indexOf(state) ?? -1
        if (s < 0) fail(`${block.parents[j]} has no state ${state}`, entry.at)
        return index * (parentStates[j]?.length ?? 1) + s
      }, 0)
      if (given.has(r)) fail(`${id} gives the row (${entry.states.join(', ')}) twice`, entry.at)
      given.set(r, row(entry.values, entry.at))
    }
    const fallback = block.fallback === undefined ? undefined : row(block.fallback, text.length)
    const cpt = [...Array(configurations).keys()].flatMap(
      (r) => given.get(r) ?? fallback ?? fail(`${id} has no probabilities for parent configuration ${r}`, text.length),
    )
    return { name: id, states: own, parents: block.parents, cpt }
  })
  return bayesNet(nodes)
}

/**
 * The BIF text of a Bayesian network: a variable block per node and a probability block with one row per parent
 * configuration, numbers written so that `readBif` gets them back exactly.
 *
 * @param bn - The network.
 * @param options - `name`, the network's name in the file (default `unknown`).
 * @returns The file's text.
 * @throws OmaiError with code `value` for a name or state that holds a double quote.
 * @concept bayes-networks
 * @index function BIF text of a Bayesian network.
 * @example
 * ```ts
 * import { bayesNet, readBif, writeBif } from 'omai-engine/pgm'
 * const bn = bayesNet([{ name: 'a', states: ['no', 'yes'], parents: [], cpt: [0.25, 0.75] }])
 * readBif(writeBif(bn)).nodes[0]?.cpt // => [0.25, 0.75]
 * ```
 */
export function writeBif(bn: BayesNet, options: { readonly name?: string } = {}): string {
  const word = (s: string): string => {
    if (s.includes('"')) throw new OmaiError('value', `writeBif: ${s} holds a double quote`)
    return BARE.test(s) ? s : `"${s}"`
  }
  const byName = new Map(bn.nodes.map((n) => [n.name, n]))
  const states = (id: string): readonly string[] => (byName.get(id) as BayesNode).states
  const variables = bn.nodes.map(
    (n) => `variable ${word(n.name)} {
  type discrete [ ${n.states.length} ] { ${n.states.map(word).join(', ')} };
}`,
  )
  const blocks = bn.nodes.map((n) => {
    const k = n.states.length
    const values = (r: number): string => n.cpt.slice(r * k, (r + 1) * k).join(', ')
    if (n.parents.length === 0) return `probability ( ${word(n.name)} ) {\n  table ${values(0)};\n}`
    const sizes = n.parents.map((p) => states(p).length)
    const configurations = sizes.reduce((a, b) => a * b, 1)
    const rows = [...Array(configurations).keys()].map((r) => {
      let rest = r
      const given: string[] = []
      for (let j = n.parents.length - 1; j >= 0; j--) {
        given.unshift(word(states(n.parents[j] as string)[rest % (sizes[j] as number)] as string))
        rest = Math.floor(rest / (sizes[j] as number))
      }
      return `  (${given.join(', ')}) ${values(r)};`
    })
    return `probability ( ${word(n.name)} | ${n.parents.map(word).join(', ')} ) {\n${rows.join('\n')}\n}`
  })
  return [`network ${word(options.name ?? 'unknown')} {\n}`, ...variables, ...blocks, ''].join('\n')
}

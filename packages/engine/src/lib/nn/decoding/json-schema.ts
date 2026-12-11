/**
 * JSON Schema for constrained decoding: `jsonSchemaAutomaton` compiles an object, string, enum, number, array and
 * boolean subset of JSON Schema into a deterministic automaton over the tokens of a vocabulary (so `automatonConstraint`
 * masks a model to text that parses and satisfies the schema, whatever the pieces the tokenizer cuts it into), and
 * `validateJsonSchema` is the host-side check of a parsed value against the same subset, with a message for each
 * violation. Keywords outside the subset are refused rather than ignored, so what the automaton accepts always validates.
 */
import { OmaiError } from '../../base/index.ts'
import type { TokenAutomaton } from './constraints.ts'

/** The type names of JSON Schema. */
export type JsonSchemaType = 'object' | 'array' | 'string' | 'number' | 'integer' | 'boolean' | 'null'

/** The subset of JSON Schema that the automaton and the validator understand. */
export interface JsonSchema {
  readonly type?: JsonSchemaType | readonly JsonSchemaType[]
  readonly enum?: readonly unknown[]
  readonly const?: unknown
  readonly properties?: Readonly<Record<string, JsonSchema>>
  readonly required?: readonly string[]
  /** For the validator: `false` forbids other properties, a schema checks them. The automaton writes only declared properties. */
  readonly additionalProperties?: boolean | JsonSchema
  readonly items?: JsonSchema
  readonly minItems?: number
  readonly maxItems?: number
  readonly minLength?: number
  readonly maxLength?: number
  /** Checked by the validator only: the automaton refuses a schema with it. */
  readonly minimum?: number
  readonly maximum?: number
  readonly title?: string
  readonly description?: string
  readonly default?: unknown
}

/** Options of {@link jsonSchemaAutomaton}. */
export interface JsonSchemaAutomatonOptions {
  /** `'schema'`: properties appear in the order of the schema (optional ones may be skipped); `'any'`: in any order, each once (default `'schema'`). */
  readonly keyOrder?: 'schema' | 'any'
  /** `'none'`: compact JSON; `'single'`: one optional space after each colon and comma (default `'none'`). */
  readonly whitespace?: 'none' | 'single'
}

const ANNOTATIONS = ['title', 'description', 'default', 'examples', '$schema', '$id', 'deprecated']
const AUTOMATON_KEYWORDS = new Set([
  'type',
  'enum',
  'const',
  'properties',
  'required',
  'additionalProperties',
  'items',
  'minItems',
  'maxItems',
  'minLength',
  'maxLength',
  ...ANNOTATIONS,
])
const VALIDATOR_KEYWORDS = new Set([...AUTOMATON_KEYWORDS, 'minimum', 'maximum'])

/** Refuse a keyword outside the supported set, with the path of the schema that holds it. */
function checkKeywords(schema: JsonSchema, path: string, known: ReadonlySet<string>): void {
  for (const keyword of Object.keys(schema))
    if (!known.has(keyword))
      throw new OmaiError('not-implemented', `JSON Schema: the keyword '${keyword}' at ${path} is not supported`)
}

// ------------------------------------------------------------------------------------------------- the automaton

interface Prop {
  readonly text: string
  readonly node: Node
  readonly required: boolean
}

type Node =
  | { readonly t: 'object'; readonly props: readonly Prop[]; readonly order: 'schema' | 'any' }
  | { readonly t: 'array'; readonly items: Node; readonly min: number; readonly max: number }
  | { readonly t: 'string'; readonly min: number; readonly max: number }
  | { readonly t: 'number'; readonly integer: boolean }
  | { readonly t: 'lit'; readonly texts: readonly string[] }
  | { readonly t: 'union'; readonly alts: readonly Node[] }

type NumberPhase = 'minus' | 'zero' | 'int' | 'dot' | 'frac' | 'e' | 'esign' | 'exp'

type Frame =
  | { readonly k: 'value'; readonly node: Node; readonly ws: boolean }
  | { readonly k: 'str'; readonly node: Node & { t: 'string' }; readonly n: number; readonly esc: boolean }
  | { readonly k: 'lit'; readonly cands: readonly string[]; readonly pos: number }
  | { readonly k: 'num'; readonly integer: boolean; readonly p: NumberPhase }
  | {
      readonly k: 'obj'
      readonly node: Node & { t: 'object' }
      readonly seen: readonly number[]
      readonly cursor: number
      readonly current: number
      readonly phase: 'start' | 'comma' | 'key' | 'inKey' | 'colon' | 'after'
      readonly cands: readonly number[]
      readonly pos: number
    }
  | {
      readonly k: 'arr'
      readonly node: Node & { t: 'array' }
      readonly count: number
      readonly phase: 'start' | 'after'
    }

interface State {
  readonly frames: readonly Frame[]
}

const countOf = (v: number | undefined, fallback: number, what: string): number => {
  if (v === undefined) return fallback
  if (!Number.isInteger(v) || v < 0)
    throw new OmaiError('value', `JSON Schema: ${what} must be a non-negative integer, got ${v}`)
  return v
}

/** The characters a value of this node can start with. */
function firstChars(node: Node): Set<string> {
  switch (node.t) {
    case 'object':
      return new Set(['{'])
    case 'array':
      return new Set(['['])
    case 'string':
      return new Set(['"'])
    case 'number':
      return new Set([...'-0123456789'])
    case 'lit':
      return new Set(node.texts.map((t) => t.charAt(0)))
    case 'union':
      return new Set(node.alts.flatMap((a) => [...firstChars(a)]))
  }
}

/** Compile a schema into a node, refusing what the automaton cannot guarantee. */
function compile(schema: JsonSchema, path: string, order: 'schema' | 'any'): Node {
  checkKeywords(schema, path, AUTOMATON_KEYWORDS)
  if (schema.enum !== undefined) {
    if (schema.enum.length === 0) throw new OmaiError('value', `JSON Schema: the enum at ${path} is empty`)
    return { t: 'lit', texts: schema.enum.map((v) => JSON.stringify(v)) }
  }
  if (schema.const !== undefined) return { t: 'lit', texts: [JSON.stringify(schema.const)] }
  const types =
    schema.type === undefined ? [] : Array.isArray(schema.type) ? schema.type : [schema.type as JsonSchemaType]
  if (types.length === 0)
    throw new OmaiError('not-implemented', `JSON Schema: the schema at ${path} needs a type, an enum or a const`)
  if (types.length > 1) {
    const alts = types.map((t) => compile({ ...schema, type: t }, path, order))
    const seen = new Set<string>()
    for (const alt of alts)
      for (const c of firstChars(alt)) {
        if (seen.has(c))
          throw new OmaiError(
            'not-implemented',
            `JSON Schema: the types at ${path} cannot be told apart by their first character`,
          )
        seen.add(c)
      }
    return { t: 'union', alts }
  }
  switch (types[0]) {
    case 'object': {
      const properties = schema.properties ?? {}
      const required = schema.required ?? []
      for (const key of required)
        if (!(key in properties))
          throw new OmaiError('value', `JSON Schema: '${key}' is required at ${path} but has no property`)
      const props = Object.entries(properties).map(([key, sub]) => ({
        text: JSON.stringify(key),
        node: compile(sub, `${path}.${key}`, order),
        required: required.includes(key),
      }))
      return { t: 'object', props, order }
    }
    case 'array': {
      if (schema.items === undefined)
        throw new OmaiError('not-implemented', `JSON Schema: the array at ${path} needs items`)
      const min = countOf(schema.minItems, 0, `minItems at ${path}`)
      const max = countOf(schema.maxItems, Number.POSITIVE_INFINITY, `maxItems at ${path}`)
      if (min > max) throw new OmaiError('value', `JSON Schema: minItems exceeds maxItems at ${path}`)
      return { t: 'array', items: compile(schema.items, `${path}[]`, order), min, max }
    }
    case 'string': {
      const min = countOf(schema.minLength, 0, `minLength at ${path}`)
      const max = countOf(schema.maxLength, Number.POSITIVE_INFINITY, `maxLength at ${path}`)
      if (min > max) throw new OmaiError('value', `JSON Schema: minLength exceeds maxLength at ${path}`)
      return { t: 'string', min, max }
    }
    case 'number':
    case 'integer':
      return { t: 'number', integer: types[0] === 'integer' }
    case 'boolean':
      return { t: 'lit', texts: ['true', 'false'] }
    case 'null':
      return { t: 'lit', texts: ['null'] }
    default:
      throw new OmaiError('not-implemented', `JSON Schema: unknown type '${String(types[0])}' at ${path}`)
  }
}

/** The frames that replace a value frame once its first character is read, or undefined when the character cannot start the value. */
function begin(node: Node, ch: string): readonly Frame[] | undefined {
  switch (node.t) {
    case 'object':
      return ch === '{'
        ? [{ k: 'obj', node, seen: [], cursor: 0, current: -1, phase: 'start', cands: [], pos: 0 }]
        : undefined
    case 'array':
      return ch === '[' ? [{ k: 'arr', node, count: 0, phase: 'start' }] : undefined
    case 'string':
      return ch === '"' ? [{ k: 'str', node, n: 0, esc: false }] : undefined
    case 'number':
      if (ch === '-') return [{ k: 'num', integer: node.integer, p: 'minus' }]
      if (ch === '0') return [{ k: 'num', integer: node.integer, p: 'zero' }]
      return ch >= '1' && ch <= '9' ? [{ k: 'num', integer: node.integer, p: 'int' }] : undefined
    case 'lit': {
      const cands = node.texts.filter((t) => t.startsWith(ch))
      return cands.length > 0 ? [{ k: 'lit', cands, pos: ch.length }] : undefined
    }
    case 'union':
      for (const alt of node.alts) {
        const r = begin(alt, ch)
        if (r !== undefined) return r
      }
      return undefined
  }
}

const isDigit = (ch: string): boolean => ch >= '0' && ch <= '9' && ch.length === 1

/** Whether a frame may end where it is (a number or a literal has no closing character). */
function canEnd(f: Frame): boolean {
  if (f.k === 'lit') return f.cands.some((c) => c.length === f.pos)
  if (f.k === 'num') return f.p === 'zero' || f.p === 'int' || f.p === 'frac' || f.p === 'exp'
  return false
}

/** The properties an object may write next. */
function allowedKeys(f: Frame & { k: 'obj' }): number[] {
  const props = f.node.props
  const out: number[] = []
  if (f.node.order === 'schema') {
    for (let j = f.cursor; j < props.length; j++) {
      out.push(j)
      if (props[j]?.required === true) break
    }
  } else for (let j = 0; j < props.length; j++) if (!f.seen.includes(j)) out.push(j)
  return out
}

const requiredDone = (f: Frame & { k: 'obj' }): boolean =>
  f.node.props.every((p, j) => !p.required || f.seen.includes(j))

/** What replaces the top frame when it reads `ch`; undefined when it cannot read it. */
function stepFrame(f: Frame, ch: string, single: boolean): readonly Frame[] | undefined {
  switch (f.k) {
    case 'value':
      if (ch === ' ' && f.ws) return [{ ...f, ws: false }]
      return begin(f.node, ch)
    case 'str': {
      if (f.esc) return ch.length === 1 && '"\\/bfnrt'.includes(ch) ? [{ ...f, esc: false, n: f.n + 1 }] : undefined
      if (ch === '"') return f.n >= f.node.min ? [] : undefined
      const code = ch.codePointAt(0) ?? 0
      if (code < 0x20 || f.n >= f.node.max) return undefined
      return ch === '\\' ? [{ ...f, esc: true }] : [{ ...f, n: f.n + 1 }]
    }
    case 'lit': {
      const cands = f.cands.filter((c) => c.startsWith(ch, f.pos))
      return cands.length > 0 ? [{ k: 'lit', cands, pos: f.pos + ch.length }] : undefined
    }
    case 'num': {
      const next = (p: NumberPhase): readonly Frame[] => [{ ...f, p }]
      switch (f.p) {
        case 'minus':
          return ch === '0' ? next('zero') : ch >= '1' && ch <= '9' && ch.length === 1 ? next('int') : undefined
        case 'zero':
          if (f.integer) return undefined
          return ch === '.' ? next('dot') : ch === 'e' || ch === 'E' ? next('e') : undefined
        case 'int':
          if (isDigit(ch)) return next('int')
          if (f.integer) return undefined
          return ch === '.' ? next('dot') : ch === 'e' || ch === 'E' ? next('e') : undefined
        case 'dot':
          return isDigit(ch) ? next('frac') : undefined
        case 'frac':
          return isDigit(ch) ? next('frac') : ch === 'e' || ch === 'E' ? next('e') : undefined
        case 'e':
          return ch === '+' || ch === '-' ? next('esign') : isDigit(ch) ? next('exp') : undefined
        case 'esign':
        case 'exp':
          return isDigit(ch) ? next('exp') : undefined
      }
      return undefined
    }
    case 'obj': {
      const props = f.node.props
      const startKey = (): readonly Frame[] | undefined => {
        const cands = allowedKeys(f)
        return ch === '"' && cands.length > 0 ? [{ ...f, phase: 'inKey', cands, pos: 1 }] : undefined
      }
      switch (f.phase) {
        case 'start':
          if (ch === '}' && requiredDone(f)) return []
          return startKey()
        case 'comma':
          if (ch === ' ' && single) return [{ ...f, phase: 'key' }]
          return startKey()
        case 'key':
          return startKey()
        case 'inKey': {
          const cands = f.cands.filter((j) => (props[j]?.text ?? '').startsWith(ch, f.pos))
          if (cands.length === 0) return undefined
          const pos = f.pos + ch.length
          const done = cands.find((j) => (props[j]?.text.length ?? 0) === pos)
          if (done === undefined) return [{ ...f, cands, pos }]
          return [{ ...f, phase: 'colon', seen: [...f.seen, done], cursor: done + 1, current: done, cands: [], pos: 0 }]
        }
        case 'colon': {
          if (ch !== ':') return undefined
          const prop = props[f.current] as Prop
          return [
            { ...f, phase: 'after' },
            { k: 'value', node: prop.node, ws: single },
          ]
        }
        case 'after':
          if (ch === ',' && allowedKeys(f).length > 0) return [{ ...f, phase: 'comma' }]
          if (ch === '}' && requiredDone(f)) return []
          return undefined
      }
      return undefined
    }
    case 'arr': {
      if (f.phase === 'start') {
        if (ch === ']') return f.node.min === 0 ? [] : undefined
        const child = f.node.max >= 1 ? begin(f.node.items, ch) : undefined
        return child === undefined ? undefined : [{ ...f, count: 1, phase: 'after' }, ...child]
      }
      if (ch === ',') {
        return f.count < f.node.max
          ? [
              { ...f, count: f.count + 1 },
              { k: 'value', node: f.node.items, ws: single },
            ]
          : undefined
      }
      return ch === ']' && f.count >= f.node.min ? [] : undefined
    }
  }
}

/** Feed one character to a stack of frames (the top is last): the new stack, or undefined when the character is not allowed. */
function feed(frames: readonly Frame[], ch: string, single: boolean): readonly Frame[] | undefined {
  const top = frames[frames.length - 1]
  if (top === undefined) return undefined
  const below = frames.slice(0, -1)
  const replaced = stepFrame(top, ch, single)
  if (replaced !== undefined) return [...below, ...replaced]
  // A number or a literal ends when the next character is not part of it: that character belongs to what is below.
  return canEnd(top) ? feed(below, ch, single) : undefined
}

/**
 * Compile a JSON Schema into a token automaton for constrained decoding. The automaton reads the text of each token
 * of `vocabulary` character by character through a JSON parser that follows the schema, so a token is allowed exactly
 * when the text so far plus the token is the start of a document that satisfies the schema; tokens of any length work
 * (whole keys, single characters, pieces of both). Accepting states are the complete documents, where
 * `automatonConstraint` allows the end-of-sequence token.
 *
 * Supported: `type` (one or a list of types that start with different characters), `enum`, `const`, `properties`,
 * `required`, `items`, `minItems`, `maxItems`, `minLength`, `maxLength`; objects write only their declared properties;
 * enum and const values are matched as compact JSON; strings take the escapes \\ \" \/ \b \f \n \r \t. Any other
 * constraining keyword is refused.
 *
 * The automaton looks one token ahead and no further: it allows every token that keeps the text a valid prefix, so a
 * vocabulary that cannot spell a required piece (a key with a letter no token holds) can still lead decoding into a
 * state with no allowed token, where `automatonConstraint` returns an empty set.
 *
 * @param schema - The schema.
 * @param vocabulary - The text of each token, by id (a token of empty or unusable text is never allowed).
 * @param options - The order of properties and the whitespace allowed.
 * @returns The automaton (states are opaque and immutable; transitions are memoised).
 * @throws OmaiError with code `not-implemented` for a keyword or a construct outside the subset and `value` for an inconsistent schema.
 * @concept constrained-decoding
 * @index function Compile a JSON Schema into a token automaton for constrained decoding.
 * @example
 * ```ts
 * import { automatonConstraint, jsonSchemaAutomaton } from 'omai-engine/nn'
 * const vocabulary = ['{', '}', '"unit"', ':', '"celsius"', '"kelvin"']
 * const schema = { type: 'object', properties: { unit: { enum: ['celsius'] } }, required: ['unit'] } as const
 * const allowed = automatonConstraint(jsonSchemaAutomaton(schema, vocabulary), vocabulary.length)
 * // After {"unit": only the enumerated value may follow.
 * [...allowed([0, 2, 3])] // => [4]
 * ```
 */
export function jsonSchemaAutomaton(
  schema: JsonSchema,
  vocabulary: readonly string[],
  options: JsonSchemaAutomatonOptions = {},
): TokenAutomaton<unknown> {
  const root = compile(schema, '$', options.keyOrder ?? 'schema')
  const single = options.whitespace === 'single'
  const start: State = { frames: [{ k: 'value', node: root, ws: false }] }
  const memo = new WeakMap<State, Map<number, State | null>>()
  return {
    start,
    next: (state, token) => {
      const from = state as State
      let known = memo.get(from)
      if (known === undefined) {
        known = new Map()
        memo.set(from, known)
      }
      const cached = known.get(token)
      if (cached !== undefined) return cached ?? undefined
      let frames: readonly Frame[] | undefined = from.frames
      const text = vocabulary[token] ?? ''
      if (text === '') frames = undefined
      else for (const ch of text) frames = frames === undefined ? undefined : feed(frames, ch, single)
      const result: State | null = frames === undefined ? null : { frames }
      known.set(token, result)
      return result ?? undefined
    },
    accepting: (state) => (state as State).frames.every(canEnd),
  }
}

// ------------------------------------------------------------------------------------------------- the validator

const kindOf = (v: unknown): string =>
  v === null ? 'null' : Array.isArray(v) ? 'array' : Number.isInteger(v) ? 'integer' : typeof v

const matchesType = (v: unknown, t: JsonSchemaType): boolean =>
  t === 'number' ? typeof v === 'number' && Number.isFinite(v) : kindOf(v) === t

function same(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false
  if (Array.isArray(a) !== Array.isArray(b)) return false
  const ka = Object.keys(a)
  const kb = Object.keys(b)
  return (
    ka.length === kb.length &&
    ka.every((k) => same((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k]))
  )
}

function check(value: unknown, schema: JsonSchema, path: string, errors: string[]): void {
  checkKeywords(schema, path, VALIDATOR_KEYWORDS)
  if (schema.type !== undefined) {
    const types = Array.isArray(schema.type) ? schema.type : [schema.type as JsonSchemaType]
    if (!types.some((t) => matchesType(value, t))) {
      errors.push(`${path}: expected ${types.join(' or ')}, got ${kindOf(value)}`)
      return
    }
  }
  if (schema.enum !== undefined && !schema.enum.some((e) => same(e, value)))
    errors.push(`${path}: ${JSON.stringify(value)} is not one of ${JSON.stringify(schema.enum)}`)
  if (schema.const !== undefined && !same(schema.const, value))
    errors.push(`${path}: ${JSON.stringify(value)} is not the constant ${JSON.stringify(schema.const)}`)
  if (typeof value === 'string') {
    const length = [...value].length
    if (schema.minLength !== undefined && length < schema.minLength)
      errors.push(`${path}: the string has ${length} characters, fewer than ${schema.minLength}`)
    if (schema.maxLength !== undefined && length > schema.maxLength)
      errors.push(`${path}: the string has ${length} characters, more than ${schema.maxLength}`)
  }
  if (typeof value === 'number') {
    if (schema.minimum !== undefined && value < schema.minimum)
      errors.push(`${path}: ${value} is below the minimum ${schema.minimum}`)
    if (schema.maximum !== undefined && value > schema.maximum)
      errors.push(`${path}: ${value} is above the maximum ${schema.maximum}`)
  }
  if (Array.isArray(value)) {
    if (schema.minItems !== undefined && value.length < schema.minItems)
      errors.push(`${path}: ${value.length} items, fewer than ${schema.minItems}`)
    if (schema.maxItems !== undefined && value.length > schema.maxItems)
      errors.push(`${path}: ${value.length} items, more than ${schema.maxItems}`)
    const items = schema.items
    if (items !== undefined) for (let i = 0; i < value.length; i++) check(value[i], items, `${path}[${i}]`, errors)
  }
  if (typeof value === 'object' && value !== null && !Array.isArray(value)) {
    const record = value as Record<string, unknown>
    const properties = schema.properties ?? {}
    for (const key of schema.required ?? [])
      if (!(key in record)) errors.push(`${path}: missing required property "${key}"`)
    for (const [key, v] of Object.entries(record)) {
      const sub = properties[key]
      if (sub !== undefined) check(v, sub, `${path}.${key}`, errors)
      else if (schema.additionalProperties === false) errors.push(`${path}: unexpected property "${key}"`)
      else if (typeof schema.additionalProperties === 'object')
        check(v, schema.additionalProperties, `${path}.${key}`, errors)
    }
  }
}

/**
 * Check a parsed value against a schema of the supported subset, as the host does before it runs a tool: the result says
 * whether the value is valid and lists each violation with the path of the value (`$.unit`, `$.items[2]`). Applies `type`,
 * `enum`, `const`, `properties`, `required`, `additionalProperties` (as in JSON Schema: other properties are allowed
 * unless it is `false` or a schema), `items`, `minItems`, `maxItems`, `minLength`, `maxLength`, `minimum` and `maximum`.
 *
 * @param value - The parsed value (the result of `JSON.parse`).
 * @param schema - The schema.
 * @returns `valid` and the `errors`, one message per violation.
 * @throws OmaiError with code `not-implemented` for a keyword outside the subset.
 * @concept constrained-decoding
 * @index function Validate a parsed value against a JSON Schema subset, listing each violation.
 * @example
 * ```ts
 * import { validateJsonSchema } from 'omai-engine/nn'
 * const schema = {
 *   type: 'object',
 *   properties: { city: { type: 'string' }, unit: { enum: ['celsius', 'fahrenheit'] } },
 *   required: ['city', 'unit'],
 *   additionalProperties: false,
 * } as const
 * validateJsonSchema({ city: 'Cork', unit: 'kelvin' }, schema).errors // => ['$.unit: "kelvin" is not one of ["celsius","fahrenheit"]']
 * validateJsonSchema({ city: 'Cork', unit: 'celsius' }, schema).valid // => true
 * ```
 */
export function validateJsonSchema(
  value: unknown,
  schema: JsonSchema,
): { readonly valid: boolean; readonly errors: string[] } {
  const errors: string[] = []
  check(value, schema, '$', errors)
  return { valid: errors.length === 0, errors }
}

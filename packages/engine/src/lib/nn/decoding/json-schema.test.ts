import { describe, expect, it } from 'vitest'
import { key, normal, uniform } from '../../random/index.ts'
import { toFlat } from '../../tensor/index.ts'
import { bigramLanguageModel } from '../language-model.ts'
import { automatonConstraint, type TokenAutomaton } from './constraints.ts'
import { generate } from './generate.ts'
import { type JsonSchema, jsonSchemaAutomaton, validateJsonSchema } from './json-schema.ts'

/** Feed a text to an automaton whose vocabulary is its characters; the state, or undefined when a character is refused. */
function run(a: TokenAutomaton<unknown>, vocabulary: readonly string[], text: string): unknown {
  let s: unknown = a.start
  for (const ch of text) {
    s = a.next(s, vocabulary.indexOf(ch))
    if (s === undefined) return undefined
  }
  return s
}

/** Every complete text of at most maxLength characters that the automaton accepts, by depth-first search. */
function enumerate(a: TokenAutomaton<unknown>, vocabulary: readonly string[], maxLength: number): string[] {
  const out: string[] = []
  const walk = (state: unknown, text: string): void => {
    if (a.accepting?.(state) === true) out.push(text)
    if (text.length >= maxLength) return
    vocabulary.forEach((piece, token) => {
      const next = a.next(state, token)
      if (next !== undefined) walk(next, text + piece)
    })
  }
  walk(a.start, '')
  return out.sort()
}

const alphabetOf = (texts: readonly string[], extra = ''): string[] => [...new Set([...texts.join(''), ...extra])]
const accepts = (a: TokenAutomaton<unknown>, vocabulary: readonly string[], text: string): boolean => {
  const s = run(a, vocabulary, text)
  return s !== undefined && a.accepting?.(s) === true
}

describe('jsonSchemaAutomaton against the hand-written automaton of a tool call', () => {
  // The vocabulary of the function-calling note: whole pieces of a call, plain prose and the end token.
  const tokens = [
    '{',
    '}',
    ':',
    ',',
    '"city"',
    '"unit"',
    '"date"',
    '"Cork"',
    '"Paris"',
    '"celsius"',
    '"fahrenheit"',
    '"kelvin"',
    '"tomorrow"',
    'prose',
    '⟨end⟩',
  ]
  const schema: JsonSchema = {
    type: 'object',
    properties: { city: { type: 'string' }, unit: { type: 'string', enum: ['celsius', 'fahrenheit'] } },
    required: ['city', 'unit'],
    additionalProperties: false,
  }
  const isString = (t: number): boolean => t >= 4 && t <= 12
  const byHand: TokenAutomaton<number> = {
    start: 0,
    next: (s, t) => {
      if (s === 0) return t === 0 ? 1 : undefined
      if (s === 1) return t === 4 ? 2 : undefined
      if (s === 2 || s === 6) return t === 2 ? s + 1 : undefined
      if (s === 3) return isString(t) ? 4 : undefined
      if (s === 4) return t === 3 ? 5 : undefined
      if (s === 5) return t === 5 ? 6 : undefined
      if (s === 7) return t === 9 || t === 10 ? 8 : undefined
      if (s === 8) return t === 1 ? 9 : undefined
      return undefined
    },
    accepting: (s) => s === 9,
  }

  it('allows the same tokens and accepts at the same points in every reachable prefix', () => {
    const compiled = jsonSchemaAutomaton(schema, tokens)
    let visited = 0
    const walk = (a: number, b: unknown, depth: number): void => {
      visited++
      expect(compiled.accepting?.(b)).toBe(byHand.accepting?.(a))
      if (depth === 0) return
      for (let t = 0; t < tokens.length; t++) {
        const na = byHand.next(a, t)
        const nb = compiled.next(b, t)
        expect(nb === undefined).toBe(na === undefined)
        if (na !== undefined && nb !== undefined) walk(na, nb, depth - 1)
      }
    }
    walk(0, compiled.start, 11)
    // The call is a chain with nine string values in state 3 and two enum values in state 7: 4 + 9 * 4 + 18 + 18 prefixes.
    expect(visited).toBe(76)
  })

  it('masks a model through automatonConstraint to a call that parses and validates', () => {
    const compiled = jsonSchemaAutomaton(schema, tokens)
    const constraint = automatonConstraint(compiled, tokens.length, 14)
    const model = bigramLanguageModel(normal(key(5), [tokens.length, tokens.length]))
    for (let seed = 0; seed < 6; seed++) {
      const r = generate(model, [14], { maxNewTokens: 20, sample: true, constraint, eosId: 14, key: key(seed) })
      expect(r.finished).toBe('eos')
      const text = r.generated
        .filter((t) => t !== 14)
        .map((t) => tokens[t])
        .join('')
      expect(validateJsonSchema(JSON.parse(text), schema)).toEqual({ valid: true, errors: [] })
    }
  })
})

describe('jsonSchemaAutomaton objects', () => {
  const schema: JsonSchema = {
    type: 'object',
    properties: { a: { enum: [1, 2, 12] }, b: { enum: ['x', 'y'] }, c: { type: 'boolean' } },
    required: ['a'],
  }
  const A = ['1', '2', '12'].map((v) => `"a":${v}`)
  const B = ['"x"', '"y"'].map((v) => `"b":${v}`)
  const C = ['true', 'false'].map((v) => `"c":${v}`)
  const product = (lists: string[][]): string[] =>
    lists.reduce<string[]>((acc, list) => acc.flatMap((p) => list.map((v) => (p === '' ? v : `${p},${v}`))), [''])
  const permutations = <T>(xs: T[]): T[][] =>
    xs.length <= 1
      ? [xs]
      : xs.flatMap((x, i) => permutations([...xs.slice(0, i), ...xs.slice(i + 1)]).map((p) => [x, ...p]))

  it('writes properties in schema order, skipping optional ones', () => {
    const expected = [[A], [A, B], [A, C], [A, B, C]].flatMap((lists) => product(lists).map((t) => `{${t}}`)).sort()
    const vocabulary = alphabetOf(expected, ' .z')
    const found = enumerate(jsonSchemaAutomaton(schema, vocabulary), vocabulary, 40)
    expect(found).toEqual(expected)
    expect(found.length).toBe(27)
  })

  it('writes them in any order with keyOrder any, each at most once and the required one always', () => {
    const subsets: string[][][] = [[A], [A, B], [A, C], [A, B, C]]
    const expected = subsets
      .flatMap((lists) => permutations(lists).flatMap((order) => product(order)))
      .map((t) => `{${t}}`)
      .sort()
    const vocabulary = alphabetOf(expected, ' .z')
    const found = enumerate(jsonSchemaAutomaton(schema, vocabulary, { keyOrder: 'any' }), vocabulary, 40)
    expect(found).toEqual(expected)
    expect(found.length).toBe(99)
    for (const text of found) expect(validateJsonSchema(JSON.parse(text), schema).valid).toBe(true)
  })

  it('allows a single space after each colon and comma only when asked', () => {
    const vocabulary = [...'{}":,ab1 ']
    const tight = jsonSchemaAutomaton(
      { type: 'object', properties: { a: { type: 'integer' }, b: { type: 'integer' } } },
      vocabulary,
    )
    const loose = jsonSchemaAutomaton(
      { type: 'object', properties: { a: { type: 'integer' }, b: { type: 'integer' } } },
      vocabulary,
      {
        whitespace: 'single',
      },
    )
    expect(accepts(tight, vocabulary, '{"a":1,"b":1}')).toBe(true)
    expect(accepts(tight, vocabulary, '{"a": 1}')).toBe(false)
    expect(accepts(loose, vocabulary, '{"a":1,"b":1}')).toBe(true)
    expect(accepts(loose, vocabulary, '{"a": 1, "b": 1}')).toBe(true)
    for (const bad of ['{"a":  1}', ' {"a":1}', '{"a" :1}', '{"a":1 }', '{"a":1,  "b":1}', '{ "a":1}'])
      expect(accepts(loose, vocabulary, bad)).toBe(false)
  })

  it('leaves out the closing brace until every required property is written, and allows an empty object when none is', () => {
    const vocabulary = [...'{}":,a1']
    const required = jsonSchemaAutomaton(schema, vocabulary)
    expect(accepts(required, vocabulary, '{}')).toBe(false)
    expect(accepts(required, vocabulary, '{"a":1}')).toBe(true)
    const optional = jsonSchemaAutomaton({ type: 'object', properties: { a: { enum: [1] } } }, vocabulary)
    expect(accepts(optional, vocabulary, '{}')).toBe(true)
    expect(accepts(optional, vocabulary, '{"a":1}')).toBe(true)
    expect(accepts(optional, vocabulary, '{"a":1,}')).toBe(false)
    expect(accepts(optional, vocabulary, '{"a":1,"a":1}')).toBe(false)
  })
})

describe('jsonSchemaAutomaton arrays, strings and numbers', () => {
  it('counts the items of an array against minItems and maxItems', () => {
    const items: JsonSchema = { enum: [0, 1] }
    const vocabulary = [...'[],01']
    const bounded = enumerate(
      jsonSchemaAutomaton({ type: 'array', items, minItems: 1, maxItems: 3 }, vocabulary),
      vocabulary,
      12,
    )
    const expected: string[] = []
    for (let n = 1; n <= 3; n++)
      for (let bits = 0; bits < 2 ** n; bits++) expected.push(`[${[...bits.toString(2).padStart(n, '0')].join(',')}]`)
    expect(bounded).toEqual(expected.sort())
    expect(bounded.length).toBe(14)
    const open = jsonSchemaAutomaton({ type: 'array', items, maxItems: 2 }, vocabulary)
    expect(accepts(open, vocabulary, '[]')).toBe(true)
    expect(accepts(open, vocabulary, '[1,0,1]')).toBe(false)
    expect(accepts(jsonSchemaAutomaton({ type: 'array', items, maxItems: 0 }, vocabulary), vocabulary, '[0]')).toBe(
      false,
    )
    expect(
      accepts(jsonSchemaAutomaton({ type: 'array', items }, vocabulary), vocabulary, '[1,0,0,1,1,0,1,0,0,1,1]'),
    ).toBe(true)
  })

  it('counts the characters of a string against minLength and maxLength, an escape being one character', () => {
    const schema: JsonSchema = { type: 'string', minLength: 1, maxLength: 2 }
    const vocabulary = ['"', 'a', 'n', '\\']
    const found = enumerate(jsonSchemaAutomaton(schema, vocabulary), vocabulary, 8)
    const letters = ['a', 'n', '\\"', '\\\\', '\\n']
    const expected = [...letters, ...letters.flatMap((x) => letters.map((y) => x + y))].map((t) => `"${t}"`).sort()
    expect(found).toEqual(expected)
    expect(found.length).toBe(30)
    for (const text of found) expect(validateJsonSchema(JSON.parse(text), schema).valid).toBe(true)
  })

  it('reads integers and numbers as JSON does', () => {
    const vocabulary = [...'-+.eE0123456789']
    const integer = jsonSchemaAutomaton({ type: 'integer' }, vocabulary)
    for (const ok of ['0', '7', '-3', '10', '-120']) expect(accepts(integer, vocabulary, ok)).toBe(true)
    for (const bad of ['', '-', '01', '-01', '1.5', '1e3', '+1']) expect(accepts(integer, vocabulary, bad)).toBe(false)
    const number = jsonSchemaAutomaton({ type: 'number' }, vocabulary)
    for (const ok of ['0', '-0', '1.5', '-0.25', '10e3', '1E-2', '0.5e+10'])
      expect(accepts(number, vocabulary, ok)).toBe(true)
    for (const bad of ['.5', '1.', '1e', '1e+', '-', '00', '1.e3', '+1', '1.5.2'])
      expect(accepts(number, vocabulary, bad)).toBe(false)
  })

  it('ends a number at the next structural character and lets the enclosing array go on', () => {
    const vocabulary = [...'[],0123456789.-']
    const a = jsonSchemaAutomaton({ type: 'array', items: { type: 'number' } }, vocabulary)
    expect(accepts(a, vocabulary, '[1.5,-20,0.25]')).toBe(true)
    expect(accepts(a, vocabulary, '[1.5,-20,0.25')).toBe(false)
    expect(accepts(a, vocabulary, '[1.,2]')).toBe(false)
  })

  it('takes a list of types that start with different characters, and refuses ones that do not', () => {
    const vocabulary = [...'"anul0123']
    const nullable = jsonSchemaAutomaton({ type: ['string', 'null'] }, vocabulary)
    expect(accepts(nullable, vocabulary, '"a"')).toBe(true)
    expect(accepts(nullable, vocabulary, 'null')).toBe(true)
    expect(accepts(nullable, vocabulary, 'nul')).toBe(false)
    expect(accepts(nullable, vocabulary, '1')).toBe(false)
    expect(() => jsonSchemaAutomaton({ type: ['number', 'integer'] }, vocabulary)).toThrow(/told apart/)
  })

  it('works with multi-character tokens that cut the text at any point', () => {
    const schema: JsonSchema = {
      type: 'object',
      properties: {
        tags: { type: 'array', items: { type: 'string', maxLength: 3 }, maxItems: 2 },
        n: { type: 'integer' },
        ok: { type: 'boolean' },
      },
      required: ['tags', 'n'],
    }
    // Single characters and a few longer pieces, including some that straddle a quote or a colon.
    const vocabulary = [
      ...'{}[]":,-0123456789abtruefalsngok',
      '{"',
      '":',
      ',"',
      '"]',
      'tags',
      'true',
      'ok',
      ':[',
      '"a',
      'b"',
      '⟨end⟩',
    ]
    const a = jsonSchemaAutomaton(schema, vocabulary)
    const eos = vocabulary.length - 1
    const constraint = automatonConstraint(a, vocabulary.length, eos)
    // A uniform walk over the allowed tokens (the end token among them once the text is complete) never has to stop short.
    let completed = 0
    for (let seed = 0; seed < 40; seed++) {
      const u = toFlat(uniform(key(seed), [200]))
      let text = ''
      const generated: number[] = []
      for (let step = 0; step < 100; step++) {
        const allowed = [...constraint(generated)]
        expect(allowed.length, `dead end after ${text}`).toBeGreaterThan(0)
        const pick = allowed[Math.floor((u[step] ?? 0) * allowed.length)] as number
        // Stop on the end token as soon as it is allowed and the draw says so.
        if (pick === eos) break
        generated.push(pick)
        text += vocabulary[pick]
      }
      if (a.accepting?.(generated.reduce<unknown>((s, t) => (s === undefined ? s : a.next(s, t)), a.start)) !== true)
        continue
      completed++
      expect(validateJsonSchema(JSON.parse(text), schema)).toEqual({ valid: true, errors: [] })
    }
    expect(completed).toBeGreaterThan(10)
  })
})

describe('jsonSchemaAutomaton refusals', () => {
  it('refuses a keyword outside the subset, a schema with no type and inconsistent bounds', () => {
    const v = ['a']
    expect(() => jsonSchemaAutomaton({ type: 'string', pattern: 'a+' } as JsonSchema, v)).toThrow(
      /'pattern'.*not supported/,
    )
    expect(() => jsonSchemaAutomaton({ oneOf: [] } as JsonSchema, v)).toThrow(/'oneOf'/)
    expect(() => jsonSchemaAutomaton({ type: 'number', minimum: 0 }, v)).toThrow(/'minimum'/)
    expect(() => jsonSchemaAutomaton({}, v)).toThrow(/needs a type/)
    expect(() => jsonSchemaAutomaton({ type: 'array' }, v)).toThrow(/needs items/)
    expect(() => jsonSchemaAutomaton({ type: 'object', required: ['x'] }, v)).toThrow(/no property/)
    expect(() => jsonSchemaAutomaton({ type: 'array', items: { type: 'null' }, minItems: 3, maxItems: 1 }, v)).toThrow(
      /minItems/,
    )
    expect(() => jsonSchemaAutomaton({ enum: [] }, v)).toThrow(/empty/)
  })

  it('does not look ahead: a vocabulary without the letters of a required key can reach a state with no allowed token', () => {
    const vocabulary = [...'{}":,a1']
    const a = jsonSchemaAutomaton({ type: 'object', properties: { ab: { enum: [1] } }, required: ['ab'] }, vocabulary)
    const constraint = automatonConstraint(a, vocabulary.length)
    // After {"a only b can come next, and no token spells it.
    expect([...constraint([0, 2, 5])]).toEqual([])
    expect([...constraint([0, 2])]).toEqual([5])
  })

  it('never allows a token of empty or unknown text', () => {
    const a = jsonSchemaAutomaton({ type: 'null' }, ['', 'null'])
    expect(a.next(a.start, 0)).toBeUndefined()
    expect(a.next(a.start, 5)).toBeUndefined()
    expect(a.accepting?.(a.next(a.start, 1))).toBe(true)
  })
})

describe('validateJsonSchema', () => {
  const schema: JsonSchema = {
    type: 'object',
    properties: {
      city: { type: 'string', minLength: 2 },
      unit: { enum: ['celsius', 'fahrenheit'] },
      days: { type: 'integer', minimum: 1, maximum: 7 },
      tags: { type: 'array', items: { type: 'string' }, maxItems: 2 },
    },
    required: ['city', 'unit'],
    additionalProperties: false,
  }

  it('accepts a call that satisfies it and lists every violation of one that does not', () => {
    expect(validateJsonSchema({ city: 'Cork', unit: 'celsius', days: 3, tags: ['a'] }, schema)).toEqual({
      valid: true,
      errors: [],
    })
    const bad = validateJsonSchema({ city: 'C', unit: 'kelvin', days: 1.5, tags: ['a', 2, 'c'], extra: 1 }, schema)
    expect(bad.valid).toBe(false)
    expect(bad.errors).toEqual([
      '$.city: the string has 1 characters, fewer than 2',
      '$.unit: "kelvin" is not one of ["celsius","fahrenheit"]',
      '$.days: expected integer, got number',
      '$.tags: 3 items, more than 2',
      '$.tags[1]: expected string, got integer',
      '$: unexpected property "extra"',
    ])
    expect(validateJsonSchema({ unit: 'celsius' }, schema).errors).toEqual(['$: missing required property "city"'])
    expect(validateJsonSchema([], schema).errors).toEqual(['$: expected object, got array'])
    expect(validateJsonSchema({ city: 'Cork', unit: 'celsius', days: 9 }, schema).errors).toEqual([
      '$.days: 9 is above the maximum 7',
    ])
  })

  it('lets other properties through unless additionalProperties says otherwise, and applies a schema to them', () => {
    const open: JsonSchema = { type: 'object', properties: { a: { type: 'integer' } } }
    expect(validateJsonSchema({ a: 1, b: 'free' }, open).valid).toBe(true)
    const typed: JsonSchema = { ...open, additionalProperties: { type: 'string' } }
    expect(validateJsonSchema({ a: 1, b: 'free' }, typed).valid).toBe(true)
    expect(validateJsonSchema({ a: 1, b: 2 }, typed).errors).toEqual(['$.b: expected string, got integer'])
  })

  it('knows the types, constants and unions', () => {
    expect(validateJsonSchema(3, { type: 'number' }).valid).toBe(true)
    expect(validateJsonSchema(3.5, { type: 'integer' }).valid).toBe(false)
    expect(validateJsonSchema(null, { type: ['string', 'null'] }).valid).toBe(true)
    expect(validateJsonSchema(true, { type: ['string', 'null'] }).errors).toEqual([
      '$: expected string or null, got boolean',
    ])
    expect(validateJsonSchema({ k: [1, 2] }, { const: { k: [1, 2] } }).valid).toBe(true)
    expect(validateJsonSchema({ k: [1, 3] }, { const: { k: [1, 2] } }).errors).toEqual([
      '$: {"k":[1,3]} is not the constant {"k":[1,2]}',
    ])
    expect(() => validateJsonSchema(1, { type: 'number', multipleOf: 2 } as JsonSchema)).toThrow(/'multipleOf'/)
  })
})

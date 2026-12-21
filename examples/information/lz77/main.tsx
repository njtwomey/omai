/**
 * Example "Compressing a text by pointing back": the LZ77 parse (`lz77Algorithm`), one token a step. At each position
 * it finds the longest match in the window behind it and emits (how far back, how long, the next symbol). A text that
 * repeats itself, as a nursery rhyme does, is soon written mostly as pointers. Left, the bits written so far against the
 * symbols read: as plain bytes, as LZ77 tokens (each costs the bits of an offset, a length and a symbol), and at the
 * text's order-0 entropy (what a code for single symbols could reach at best); right, the length of each token's match
 * along the text. The window is chosen from the library's table of LZ77 windows.
 */
import { entropy, lz77Algorithm, lz77Windows } from 'omai-engine/information'
import { dict } from 'omai-engine/space'
import { bincount, item, tensor } from 'omai-engine/tensor'
import { iterate, policies, recorder, runAlgorithm } from 'omai-engine/trace'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Live, Outcome, Values } from '../../_shared/contract.ts'
import { Figure, Panel, panelFigure } from '../../_shared/figure.tsx'
import { optionsOf, valuesOf } from '../../_shared/options.ts'

export const meta: ExampleModule['meta'] = {
  title: 'Compressing a text by pointing back',
  summary: 'LZ77 one token a step on a rhyme: the bits written against plain bytes and the entropy, and the matches.',
  readme: false,
  task: 'compression',
  alt: 'The bits LZ77 writes for a rhyme against plain bytes and the order-0 entropy, and the length of each match along the text',
}

const TEXT = [
  'Twinkle, twinkle, little star, how I wonder what you are!',
  'Up above the world so high, like a diamond in the sky.',
  'Twinkle, twinkle, little star, how I wonder what you are!',
  'When the blazing sun is gone, when he nothing shines upon,',
  'then you show your little light, twinkle, twinkle, all the night.',
  'Twinkle, twinkle, little star, how I wonder what you are!',
].join('\n')

interface Token {
  /** The symbols read once the token is written. */
  readonly position: number
  readonly length: number
}

interface Result {
  readonly symbols: number
  /** The bits a token costs: an offset, a length and a symbol. */
  readonly tokenBits: number
  /** The text's order-0 entropy, in bits per symbol. */
  readonly entropy: number
  readonly tokens: readonly Token[]
}

/** The window and longest match, from the library's table of LZ77 windows. */
export const options: ExampleModule['options'] = optionsOf(dict({ window: lz77Windows.space }), ['window'], {
  window: 'standard',
})

/** The parse, and what is fixed about the text. */
function problem(values: Values) {
  const chosen = valuesOf(options as NonNullable<typeof options>, values)
  const { window, maxLength } = lz77Windows.make(chosen['window'] as never)
  const codes = Array.from(TEXT, (c) => c.charCodeAt(0))
  const frequencies = bincount(tensor(codes, { dtype: 'int32' }))
  const fixed = {
    symbols: codes.length,
    tokenBits: Math.ceil(Math.log2((window ?? 4096) + 1)) + Math.ceil(Math.log2((maxLength ?? 255) + 1)) + 8,
    entropy: item(entropy(frequencies, { base: 2 })),
  }
  return {
    fixed,
    algorithm: lz77Algorithm(TEXT, {
      ...(window === undefined ? {} : { window }),
      ...(maxLength === undefined ? {} : { maxLength }),
    }),
  }
}

export function run(values: Values = {}): Outcome<Result> {
  const { fixed, algorithm } = problem(values)
  // Each state is read as it is yielded: the parse adds its tokens in place.
  const tokens = Array.from(iterate(algorithm, { seed: 0, maxSteps: fixed.symbols }), ({ t, state }) =>
    t > 0 ? { position: state.position, length: state.tokens.at(-1)?.length ?? 0 } : undefined,
  ).filter((k): k is Token => k !== undefined)
  const tape = recorder()
  runAlgorithm(algorithm, { seed: 0, maxSteps: fixed.symbols, tracer: tape, policy: policies.teaching })
  const notes = [
    `${fixed.symbols} symbols in ${tokens.length} tokens: ${tokens.length * fixed.tokenBits} bits, against ${8 * fixed.symbols} as bytes and ${Math.round(fixed.entropy * fixed.symbols)} at ${fixed.entropy.toFixed(2)} bits a symbol`,
  ]
  return { result: { ...fixed, tokens }, tapes: { run: tape.run() }, notes }
}

/** Parsed live, as it is watched: each step is one token of the same parse. */
export function live(values: Values = {}): Live<Result> {
  const { fixed, algorithm } = problem(values)
  const states = iterate(algorithm, { seed: 0, maxSteps: fixed.symbols })
  states.next() // nothing read yet
  const tokens: Token[] = []
  return {
    step: () => {
      const next = states.next()
      if (next.done === true) return false
      const { state, status } = next.value
      tokens.push({ position: state.position, length: state.tokens.at(-1)?.length ?? 0 })
      return status === undefined
    },
    result: () => ({ ...fixed, tokens }),
  }
}

/** Played in the browser: one frame per token. */
export const frames = (result: Result): number => result.tokens.length - 1

export function View({ result, at, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const last = result.tokens.length - 1
  const i = at === undefined ? last : Math.min(at, last)
  const shown = result.tokens.slice(0, i + 1)
  const read = [0, ...shown.map((k) => k.position)]
  const written = read.map((_, j) => j * result.tokenBits)
  const ends = [0, result.symbols]
  const bits = cartesian(
    [
      lines(
        [
          { x: ends, y: ends.map((n) => 8 * n), name: 'plain bytes', dash: 'dashed' },
          { x: ends, y: ends.map((n) => result.entropy * n), name: 'order-0 entropy', dash: 'dotted' },
          { x: read, y: written, name: 'LZ77 tokens', width: 2 },
        ],
        { mode },
      ),
    ],
    {
      mode,
      figure: panelFigure(480, 380, mode),
      x: { label: 'symbols read', limits: [0, result.symbols] },
      y: { label: 'bits written' },
    },
  )
  const matches = cartesian(
    [points([{ x: shown.map((k) => k.position), y: shown.map((k) => k.length), name: 'match', size: 5 }], { mode })],
    {
      mode,
      figure: panelFigure(480, 380, mode),
      x: { label: 'symbols read', limits: [0, result.symbols] },
      y: { label: 'length of the match' },
      legend: false,
    },
  )
  return (
    <Figure width={980} height={410} title={meta.alt} mode={mode}>
      <Panel x={0} width={480} height={380} title={`${i + 1} tokens, ${read.at(-1)} symbols`} still={bits} />
      <Panel x={500} width={480} height={380} title="the matches" still={matches} />
    </Figure>
  )
}

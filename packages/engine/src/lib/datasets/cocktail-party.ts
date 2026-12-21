/**
 * The cocktail party problem: a few sources in a room, each heard at several microphones with a gain that falls off
 * with the distance, and nothing else (no delay and no echo), so a microphone signal is a fixed positive combination of
 * the sources. The sources are what independent component analysis must find and they are not Gaussian: voices (a
 * harmonic stack with vibrato, switched on and off by syllables), a melody (a sawtooth that steps through a scale) and
 * percussion (noise bursts that die away). Where the sources and the microphones stand, the gains and the unmixing
 * matrix are the truth.
 */

import { type DatasetGenerator, type RegressionData, type Truth, xy } from '../data/index.ts'
import { pinv } from '../numerics/linalg/index.ts'
import { foldIn, type Key, normal, randint, uniform } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  cast,
  concat,
  div,
  exp,
  floor,
  matmul,
  maximum,
  mean,
  mul,
  reshape,
  sin,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  take,
  tensor,
  toFlat,
  transpose,
  type Value,
} from '../tensor/index.ts'
import { numbered, stamp } from './_util.ts'

/** The kinds of source in a party, in the order they are dealt out to the sources. */
export const PARTY_SOURCE_KINDS: readonly ['voice', 'melody', 'percussion'] = ['voice', 'melody', 'percussion']

/** A kind of source of the cocktail party. */
export type PartySourceKind = (typeof PARTY_SOURCE_KINDS)[number]

/** Seconds a melody holds each note. */
const NOTE_SECONDS = 0.06

/** A voice: six harmonics of a pitch with vibrato, gated by a syllable rhythm (about half of the time it is silent). */
function voice(k: Key, t: Value): Value {
  const [pitch, vibrato, rhythm, turn] = toFlat(uniform(k, [4]))
  const f0 = 90 + 170 * (pitch ?? 0)
  const phase = add(mul(t, 2 * Math.PI * f0), mul(sin(mul(t, 2 * Math.PI * (4.5 + 1.5 * (vibrato ?? 0)))), 0.5))
  const orders = arange(1, 7)
  const harmonics = sum(div(sin(mul(reshape(phase, [-1, 1]), reshape(orders, [1, -1]))), orders), 1)
  const syllables = maximum(sin(add(mul(t, 2 * Math.PI * (2.5 + 2 * (rhythm ?? 0))), 2 * Math.PI * (turn ?? 0))), 0)
  return mul(harmonics, square(syllables))
}

/** A melody: a sawtooth whose pitch steps through a pentatonic scale, one note every {@link NOTE_SECONDS}. */
function melody(k: Key, t: Value, seconds: number): Value {
  const [base] = toFlat(uniform(foldIn(k, 0), [1], { low: 180, high: 360 }))
  const notes = Math.ceil(seconds / NOTE_SECONDS) + 1
  const scale = tensor([1, 9 / 8, 5 / 4, 3 / 2, 5 / 3])
  const pitches = mul(take(scale, randint(foldIn(k, 1), [notes], 0, 5)), base ?? 220)
  const index = floor(div(t, NOTE_SECONDS))
  const hertz = take(pitches, cast(index, 'int32'))
  const cycles = mul(hertz, sub(t, mul(index, NOTE_SECONDS)))
  return sub(mul(sub(cycles, floor(cycles)), 2), 1)
}

/** Percussion: Gaussian noise under an envelope that jumps at every hit and decays within a few hundredths of a second. */
function percussion(k: Key, t: Value): Value {
  const [spacing] = toFlat(uniform(foldIn(k, 0), [1], { low: 0.12, high: 0.32 }))
  const every = spacing ?? 0.2
  const since = sub(t, mul(floor(div(t, every)), every))
  return mul(normal(foldIn(k, 1), t.shape), exp(mul(since, -40)))
}

/** Each column with zero mean and unit variance. */
function standardise(x: Value): Value {
  const centred = sub(x, mean(x, 0))
  return div(centred, sqrt(mean(square(centred), 0)))
}

/**
 * The sources of a cocktail party: voices, a melody and percussion in turn (source 0 is a voice, 1 a melody, 2
 * percussion, 3 another voice, and so on), each its own random pitch, rhythm and tempo, standardised to zero mean and unit
 * variance over the samples.
 *
 * @param key - The random key.
 * @param n - Samples.
 * @param count - Sources.
 * @param rate - Samples per second (default 8000).
 * @returns The sources `[n, count]` and the kind of each.
 * @example
 * ```ts
 * import { cocktailPartySources } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * const party = cocktailPartySources(key(0), 100, 3)
 * [party.sources.shape, party.kinds] // => [[100, 3], ['voice', 'melody', 'percussion']]
 * ```
 */
export function cocktailPartySources(
  key: Key,
  n: number,
  count: number,
  rate = 8000,
): { readonly sources: Tensor; readonly kinds: PartySourceKind[] } {
  const t = div(arange(n), rate)
  const kinds = toFlat(arange(count)).map((j) => PARTY_SOURCE_KINDS[j % PARTY_SOURCE_KINDS.length] as PartySourceKind)
  const columns = kinds.map((kind, j) => {
    const kj = foldIn(key, j)
    return kind === 'voice' ? voice(kj, t) : kind === 'melody' ? melody(kj, t, n / rate) : percussion(kj, t)
  })
  const sources = standardise(
    concat(
      columns.map((c) => reshape(c, [-1, 1])),
      1,
    ),
  ) as Tensor
  return { sources, kinds }
}

/** The truth of {@link cocktailParty}. */
export type CocktailPartyTruth = Truth<
  {
    readonly sources: Tensor
  },
  {
    readonly mixing: Tensor
    readonly unmixing: Value
    readonly speakers: Tensor<'float64'>
    readonly microphones: Value
    readonly kinds: ('melody' | 'percussion' | 'voice')[]
    readonly samplingRate: number
  }
>

/**
 * Sources heard in a room by microphones: speakers at random places in the unit square, a microphone near each of them and
 * `extraMicrophones` more anywhere, and the gain from a source to a microphone `1 / (distance + 0.1)`. The
 * data are the microphone signals `[n, microphones]` (the sources mixed, plus Gaussian noise if asked) and the targets the
 * sources `[n, sources]` ({@link cocktailPartySources}). The truth has the sources, the mixing matrix `[microphones,
 * sources]`, its pseudo-inverse, the places, the kind of each source and the sampling rate; with no noise the unmixing
 * recovers the sources exactly.
 *
 * @index dataset Voices, a melody and percussion heard by microphones, with the mixing as truth.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { cocktailParty } from 'omai-engine/datasets'
 * generate(cocktailParty, { knobs: { n: 50, sources: 3, extraMicrophones: 1 } }).data.x.shape // => [50, 4]
 * ```
 */
export const cocktailParty: DatasetGenerator<RegressionData, CocktailPartyTruth> = {
  name: 'cocktailParty',
  kind: 'regression',
  description: 'Voices, a melody and percussion heard at microphones with distance gains, the mixing as truth.',
  knobs: dict({
    n: int(2, 1_000_000, { label: 'samples', description: 'The number of samples per microphone.', default: 4000 }),
    sources: int(2, 12, { label: 'sources', description: 'The number of sources in the room.', default: 3 }),
    extraMicrophones: int(0, 8, {
      label: 'extra microphones',
      description: 'Microphones beyond one per source (each source has one near it, the extra ones stand anywhere).',
      default: 0,
    }),
    rate: real(1000, 48_000, { label: 'sampling rate', description: 'Samples per second.', default: 8000 }),
    noise: real(0, 5, {
      label: 'noise standard deviation',
      description: 'Gaussian noise added to every microphone.',
      default: 0,
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const count = knobs['sources'] as number
    const mics = count + (knobs['extraMicrophones'] as number)
    const rate = knobs['rate'] as number
    const { sources, kinds } = cocktailPartySources(foldIn(k, 0), n, count, rate)
    const speakers = uniform(foldIn(k, 1), [count, 2])
    const near = add(speakers, mul(normal(foldIn(k, 2), [count, 2]), 0.1))
    const anywhere = uniform(foldIn(k, 3), [mics - count, 2])
    const microphones = mics > count ? concat([near, anywhere], 0) : near
    const offsets = sub(reshape(microphones, [mics, 1, 2]), reshape(speakers, [1, count, 2]))
    const distance = sqrt(sum(square(offsets), 2))
    const mixing = div(1, add(distance, 0.1)) as Tensor
    const clean = matmul(sources, transpose(mixing))
    const noise = knobs['noise'] as number
    const x = add(clean, mul(normal(foldIn(k, 4), [n, mics]), noise)) as Tensor
    return {
      data: xy(x, sources, {
        ...stamp('cocktailParty', cocktailParty.description, knobs),
        featureNames: numbered('microphone', mics),
        targetNames: kinds.map((kind, j) => `${kind}${j}`),
      }),
      truth: {
        noiseScale: noise,
        latents: { sources },
        extra: {
          mixing,
          unmixing: pinv(mixing),
          speakers,
          microphones,
          kinds,
          samplingRate: rate,
        },
      },
    }
  },
}

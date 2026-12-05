// Dynamic time warping pinned bit for bit: the table fill chose each cell's step through an array of candidate steps and
// visited every column of a banded row; it now compares three costs held in locals over the band's columns only. Each pin is the
// hash of every state of a run (the cost and direction matrices row by row), of its tape, or of a result. The pins were taken
// from the code before the change; a failure lists them. Integer-valued series make many equal costs (the tie rule), and the
// last cases hold NaN, infinite samples and odd windows.
import { afterAll, describe, expect, it } from 'vitest'
import { bitExact, hashOf, tapePin, trajectoryPin } from '../../testing/pins.ts'
import { key, normal, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { type DtwOptions, dtw, dtwAlgorithm, dtwDistance } from './similarity.ts'

const PINS: Record<string, string> = {
  'levels/symmetric2/euclidean/states': '40 converged 8ea218a8d616b622',
  'levels/symmetric2/euclidean/tape': '40 converged d5797ec6a2f3f32a',
  'levels/symmetric2/euclidean/windows': 'c211a69fa4e75669',
  'levels/symmetric2/squared/states': '40 converged 7adf8d6f270d2061',
  'levels/symmetric2/squared/tape': '40 converged 7041430c20f3f284',
  'levels/symmetric2/squared/windows': '395d7449aec684d7',
  'levels/symmetric1/euclidean/states': '40 converged 218dd30adf00be6a',
  'levels/symmetric1/euclidean/tape': '40 converged 20c547413d68e911',
  'levels/symmetric1/euclidean/windows': '378f492d01a155a9',
  'levels/symmetric1/squared/states': '40 converged 1934c4f772039663',
  'levels/symmetric1/squared/tape': '40 converged 654c4c05e1fd7f5b',
  'levels/symmetric1/squared/windows': 'd72227c3bd3a1e8f',
  'levels/asymmetric/euclidean/states': '40 converged 919cb139f98df547',
  'levels/asymmetric/euclidean/tape': '40 converged b93a16124b7cf174',
  'levels/asymmetric/euclidean/windows': '4f64218956595bcb',
  'levels/asymmetric/squared/states': '40 converged 1e496ce482ebfd7e',
  'levels/asymmetric/squared/tape': '40 converged 034e8614da02f3e6',
  'levels/asymmetric/squared/windows': 'faa95257d25b0823',
  'reals/symmetric2/euclidean/states': '41 converged 6df1a347feacd85d',
  'reals/symmetric2/euclidean/tape': '41 converged e803612be56be625',
  'reals/symmetric2/euclidean/windows': '012a4187be05eb3b',
  'reals/symmetric2/squared/states': '41 converged 3d6264454123c6bb',
  'reals/symmetric2/squared/tape': '41 converged 846802e0624762dc',
  'reals/symmetric2/squared/windows': 'df88df0c40132d54',
  'reals/symmetric1/euclidean/states': '41 converged 55e89eefee1d775b',
  'reals/symmetric1/euclidean/tape': '41 converged 3a36b48b3cd62a6f',
  'reals/symmetric1/euclidean/windows': '39400d867eea0c3a',
  'reals/symmetric1/squared/states': '41 converged d0943ea98705a3f1',
  'reals/symmetric1/squared/tape': '41 converged 618350387f59f10e',
  'reals/symmetric1/squared/windows': '9480b132d14c11fe',
  'reals/asymmetric/euclidean/states': '41 converged 22f55790665c5b42',
  'reals/asymmetric/euclidean/tape': '41 converged f5af022cbaa7ba8c',
  'reals/asymmetric/euclidean/windows': '56591f6d1c54edd3',
  'reals/asymmetric/squared/states': '41 converged 39f2d04e7bd03dc4',
  'reals/asymmetric/squared/tape': '41 converged e182a3f1b4c4d049',
  'reals/asymmetric/squared/windows': 'bb1d2b6da2eb3a1d',
  'square/symmetric2/euclidean/states': '30 converged dd865fe8d68ed310',
  'square/symmetric2/euclidean/tape': '30 converged 94cc24da80d5530a',
  'square/symmetric2/euclidean/windows': '9ea19dc7279e0b67',
  'square/symmetric2/squared/states': '30 converged b42267d778cd51d7',
  'square/symmetric2/squared/tape': '30 converged 0dd7458ad35d5d00',
  'square/symmetric2/squared/windows': 'a7d409f8481defda',
  'square/symmetric1/euclidean/states': '30 converged ef32b5b4f3ac1bf2',
  'square/symmetric1/euclidean/tape': '30 converged b46fd752c0efabd6',
  'square/symmetric1/euclidean/windows': '70e556f29e912ce0',
  'square/symmetric1/squared/states': '30 converged 78e3e49888d1eebe',
  'square/symmetric1/squared/tape': '30 converged 3aae9eb099777a4e',
  'square/symmetric1/squared/windows': '3c4918fe05633fa4',
  'square/asymmetric/euclidean/states': '30 converged 394e75191f77e6a5',
  'square/asymmetric/euclidean/tape': '30 converged e2ca1e59b6bdc1f1',
  'square/asymmetric/euclidean/windows': 'c1998eb216dc32ce',
  'square/asymmetric/squared/states': '30 converged 51f1bfef1b4106d3',
  'square/asymmetric/squared/tape': '30 converged c7f4457d4af20897',
  'square/asymmetric/squared/windows': '1fe3d40fc94299eb',
  'vectors/symmetric2/euclidean/states': '25 converged 533aa2ad65b42609',
  'vectors/symmetric2/euclidean/tape': '25 converged 77606deac5a53860',
  'vectors/symmetric2/euclidean/windows': '7bb5f9f133c9600f',
  'vectors/symmetric2/squared/states': '25 converged c509a58a1023ea54',
  'vectors/symmetric2/squared/tape': '25 converged 2f81e819b03c3caf',
  'vectors/symmetric2/squared/windows': '78b7fee2e4a56638',
  'vectors/symmetric1/euclidean/states': '25 converged 6776beb5e35f152d',
  'vectors/symmetric1/euclidean/tape': '25 converged f481300b8ca4cfd3',
  'vectors/symmetric1/euclidean/windows': 'ad11e515c7af0155',
  'vectors/symmetric1/squared/states': '25 converged aa929fda596c5030',
  'vectors/symmetric1/squared/tape': '25 converged cc8248502694c8b4',
  'vectors/symmetric1/squared/windows': 'a3bef2cb8148fcf9',
  'vectors/asymmetric/euclidean/states': '25 converged a22e9d8ed94ecba4',
  'vectors/asymmetric/euclidean/tape': '25 converged 20d3ece603e21d42',
  'vectors/asymmetric/euclidean/windows': 'e94d1afa5033e5ec',
  'vectors/asymmetric/squared/states': '25 converged 29409b4e65a52dc2',
  'vectors/asymmetric/squared/tape': '25 converged 0506d5b0e15817b6',
  'vectors/asymmetric/squared/windows': 'c6d7a782af0a7416',
  'tall/symmetric2/euclidean/states': '36 converged 2832d21233f82a4e',
  'tall/symmetric2/euclidean/tape': '36 converged d7fda17ccd4f5222',
  'tall/symmetric2/euclidean/windows': '9968014506bafc9b',
  'tall/symmetric2/squared/states': '36 converged cb3037a532ddf7f7',
  'tall/symmetric2/squared/tape': '36 converged 9bd877055347af23',
  'tall/symmetric2/squared/windows': '68e2ae494763074b',
  'tall/symmetric1/euclidean/states': '36 converged 60274f09f73964c9',
  'tall/symmetric1/euclidean/tape': '36 converged 4ca2ac540bc6d382',
  'tall/symmetric1/euclidean/windows': '56920831693fa9fb',
  'tall/symmetric1/squared/states': '36 converged a172bfa4b82cd11e',
  'tall/symmetric1/squared/tape': '36 converged 4296b7b277bf5012',
  'tall/symmetric1/squared/windows': '88d18a5da2466643',
  'tall/asymmetric/euclidean/states': '36 converged e429b68efae5b76e',
  'tall/asymmetric/euclidean/tape': '36 converged 66f6f9d7a795ccab',
  'tall/asymmetric/euclidean/windows': 'f77b10ed1d5cab63',
  'tall/asymmetric/squared/states': '36 converged 3c99cb1c23c67568',
  'tall/asymmetric/squared/tape': '36 converged 9f505e799c015e73',
  'tall/asymmetric/squared/windows': '3b80c34b6c5badff',
  'wide/symmetric2/euclidean/states': '4 converged 0930f4da919a37f2',
  'wide/symmetric2/euclidean/tape': '4 converged 86022f274a7ab477',
  'wide/symmetric2/euclidean/windows': '6c72f88dfc47d08b',
  'wide/symmetric2/squared/states': '4 converged 530256eb1ca42097',
  'wide/symmetric2/squared/tape': '4 converged f38b8e083796c100',
  'wide/symmetric2/squared/windows': '5edd5f19bab0b4db',
  'wide/symmetric1/euclidean/states': '4 converged 28c925eacd86aec0',
  'wide/symmetric1/euclidean/tape': '4 converged fccbde1816bc11c4',
  'wide/symmetric1/euclidean/windows': '2173898785e09557',
  'wide/symmetric1/squared/states': '4 converged e59aff707e6bf27c',
  'wide/symmetric1/squared/tape': '4 converged 29abaf25d25bc669',
  'wide/symmetric1/squared/windows': '8eca7adb5b10b7cf',
  'wide/asymmetric/euclidean/states': '4 failed 88f89c03ffeeaee1',
  'wide/asymmetric/euclidean/tape': '4 failed 9646330586f5b0bb',
  'wide/asymmetric/euclidean/windows': 'a377dc45b270c363',
  'wide/asymmetric/squared/states': '4 failed 631b82ff9af5ba4d',
  'wide/asymmetric/squared/tape': '4 failed b927b86afe510608',
  'wide/asymmetric/squared/windows': 'a377dc45b270c363',
  'single/symmetric2/euclidean/states': '1 converged efc3362818b9838c',
  'single/symmetric2/euclidean/tape': '1 converged dd0192ef1f02be6d',
  'single/symmetric2/euclidean/windows': 'df2e61dd27f8144b',
  'single/symmetric2/squared/states': '1 converged aaecd20074c2d4bc',
  'single/symmetric2/squared/tape': '1 converged 6193e3c6c2a65b00',
  'single/symmetric2/squared/windows': 'df2e61dd27f8144b',
  'single/symmetric1/euclidean/states': '1 converged a566d8c455a5b124',
  'single/symmetric1/euclidean/tape': '1 converged 8e7f50e47d0f013e',
  'single/symmetric1/euclidean/windows': '8efffc45e906b4c3',
  'single/symmetric1/squared/states': '1 converged 317678e4cd0c38e4',
  'single/symmetric1/squared/tape': '1 converged 208b635d7dc7e603',
  'single/symmetric1/squared/windows': '8efffc45e906b4c3',
  'single/asymmetric/euclidean/states': '1 converged ebb08bd0746918d4',
  'single/asymmetric/euclidean/tape': '1 converged 29c22c7ca95c3ace',
  'single/asymmetric/euclidean/windows': 'df2e61dd27f8144b',
  'single/asymmetric/squared/states': '1 converged fa9807ccc030e2a4',
  'single/asymmetric/squared/tape': '1 converged 9cec2e65e6af3673',
  'single/asymmetric/squared/windows': 'df2e61dd27f8144b',
  'one/symmetric2/euclidean/states': '1 converged 7b6facaf8f238717',
  'one/symmetric2/euclidean/tape': '1 converged 09d146ce84b53bc2',
  'one/symmetric2/euclidean/windows': 'f0e5ac91ef617481',
  'one/symmetric2/squared/states': '1 converged 89640ad000a27762',
  'one/symmetric2/squared/tape': '1 converged 50d7a6dc0c547852',
  'one/symmetric2/squared/windows': '1408a6b6a3e23256',
  'one/symmetric1/euclidean/states': '1 converged 16d6c2b92e4c3793',
  'one/symmetric1/euclidean/tape': '1 converged 610c89f7e20ef12d',
  'one/symmetric1/euclidean/windows': '8e71a90da570c003',
  'one/symmetric1/squared/states': '1 converged 98e92352acf8c95e',
  'one/symmetric1/squared/tape': '1 converged ef745a5dee379a95',
  'one/symmetric1/squared/windows': 'e240635190dd811d',
  'one/asymmetric/euclidean/states': '1 failed 8ac7a0fd08143cbb',
  'one/asymmetric/euclidean/tape': '1 failed 4fe18fa2b7245ada',
  'one/asymmetric/euclidean/windows': 'a377dc45b270c363',
  'one/asymmetric/squared/states': '1 failed a6848125e27734bb',
  'one/asymmetric/squared/tape': '1 failed 7ae8e44ba497afd7',
  'one/asymmetric/squared/windows': 'a377dc45b270c363',
  'band/symmetric2/0': '30 converged a6abbb2720ddd539',
  'band-unequal/symmetric2/0': '40 failed 2eb3b560543bee6c',
  'band/symmetric2/2': '30 converged f965cfd83bb04c16',
  'band-unequal/symmetric2/2': '40 failed 9132c0a38689f533',
  'band/symmetric2/7': '30 converged 950d5e2323f64e43',
  'band-unequal/symmetric2/7': '40 converged 03aa6abd3cb125bb',
  'band/symmetric1/0': '30 converged 0a38915dc96eca95',
  'band-unequal/symmetric1/0': '40 failed 5255a9278d94ad67',
  'band/symmetric1/2': '30 converged 58c7282cec5f7ff6',
  'band-unequal/symmetric1/2': '40 failed 15d4024f117b7fa7',
  'band/symmetric1/7': '30 converged 5f5866e20d1c1630',
  'band-unequal/symmetric1/7': '40 converged c6958ff60a19bd92',
  'band/asymmetric/0': '30 converged 940bdf5d57665b65',
  'band-unequal/asymmetric/0': '40 failed c5b9847b96158387',
  'band/asymmetric/2': '30 converged 52dc117ab5a3b182',
  'band-unequal/asymmetric/2': '40 failed 1f0b97acc80bea60',
  'band/asymmetric/7': '30 converged 665f0d7925be8c95',
  'band-unequal/asymmetric/7': '40 converged ec996802e84cc0fa',
  'odd/symmetric2': '79a43b4587d7d403',
  'odd/symmetric1': '79a43b4587d7d403',
  'odd/asymmetric': '74206c7dc0215aa3',
  'odd/states-nan': '18 failed 947e22bbcf37957d',
  'odd/states-inf': '18 failed 7f00cdad22c9c36d',
  'odd/states-nan-window': '15 converged 959e7794a22584aa',
}

const unset: string[] = []

/** Compare a hash with the pin taken from the code before the speed fix (an unset pin fails at the end). */
function pin(name: string, actual: string): void {
  const want = PINS[name]
  if (want === undefined) unset.push(`  '${name}': '${actual}',`)
  else expect(actual, name).toBe(want)
}

afterAll(() => {
  if (unset.length > 0) throw new Error(`unset pins\n${unset.join('\n')}`)
})

/** A result as text with the sign of a zero and the non-finite numbers kept. */
function text(v: unknown): string {
  return JSON.stringify(v, (_, x: unknown) =>
    typeof x === 'number' && (!Number.isFinite(x) || Object.is(x, -0)) ? `#${x}` : x,
  )
}

/** The result of dtw as text, or the error's message. */
function result(x: unknown, y: unknown, options: DtwOptions): string {
  try {
    return text(dtw(x as never, y as never, options))
  } catch (e) {
    return `error ${(e as Error).message}`
  }
}

const levels = (seed: number, n: number): number[] =>
  Array.from(toFlat(uniform(key(seed), [n])), (v) => Math.floor(v * 6))
const reals = (seed: number, n: number): number[] => Array.from(toFlat(normal(key(seed), [n])))
const vectors = (seed: number, n: number, d: number): number[][] => {
  const flat = toFlat(normal(key(seed), [n * d]))
  return Array.from({ length: n }, (_, i) => Array.from({ length: d }, (_, k) => flat[i * d + k] ?? 0))
}

const SERIES: Record<string, [unknown, unknown]> = {
  levels: [levels(1, 40), levels(2, 33)],
  reals: [reals(3, 41), reals(4, 37)],
  square: [reals(5, 30), reals(6, 30)],
  vectors: [vectors(7, 25, 3), vectors(8, 31, 3)],
  tall: [reals(9, 36), reals(10, 5)],
  wide: [reals(11, 4), reals(12, 29)],
  single: [[2], [2]],
  one: [[1.5], reals(13, 6)],
}
const PATTERNS = ['symmetric2', 'symmetric1', 'asymmetric'] as const
const WINDOWS: readonly (number | undefined)[] = [undefined, 0, 1, 4, 9.5, 100]

describe.skipIf(!bitExact)('dtw before the speed fix', () => {
  for (const [name, [x, y]] of Object.entries(SERIES)) {
    for (const stepPattern of PATTERNS) {
      for (const cost of ['euclidean', 'squared'] as const) {
        it(`${name} ${stepPattern} ${cost}: every state, the tape and the results`, () => {
          const base: DtwOptions = { stepPattern, cost }
          const alg = dtwAlgorithm(x as never, y as never, base)
          pin(`${name}/${stepPattern}/${cost}/states`, trajectoryPin(alg, 200))
          pin(`${name}/${stepPattern}/${cost}/tape`, tapePin(alg, 200))
          const all = WINDOWS.map((w) => result(x, y, w === undefined ? base : { ...base, window: w }))
          pin(`${name}/${stepPattern}/${cost}/windows`, hashOf(all.join('\n')))
        })
      }
    }
  }

  it('bands: every state of a banded run', () => {
    for (const stepPattern of PATTERNS) {
      for (const window of [0, 2, 7]) {
        const [x, y] = SERIES['square'] as [unknown, unknown]
        pin(
          `band/${stepPattern}/${window}`,
          trajectoryPin(dtwAlgorithm(x as never, y as never, { stepPattern, window }), 100),
        )
        const [p, q] = SERIES['levels'] as [unknown, unknown]
        pin(
          `band-unequal/${stepPattern}/${window}`,
          trajectoryPin(dtwAlgorithm(p as never, q as never, { stepPattern, window }), 100),
        )
      }
    }
  })

  it('odd data and windows: NaN, infinite samples, a NaN window, a negative window, empty series', () => {
    const withNaN = reals(20, 18)
    withNaN[5] = Number.NaN
    const withInf = reals(21, 18)
    withInf[7] = Number.POSITIVE_INFINITY
    withInf[8] = Number.NEGATIVE_INFINITY
    const clean = reals(22, 15)
    for (const stepPattern of PATTERNS) {
      const group: string[] = []
      for (const [x, y] of [
        [withNaN, clean],
        [clean, withNaN],
        [withInf, clean],
        [withInf, withInf],
        [[], clean],
        [clean, []],
      ]) {
        for (const window of [undefined, Number.NaN, -1, Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY, 0.4, 3]) {
          group.push(result(x, y, window === undefined ? { stepPattern } : { stepPattern, window }))
        }
      }
      pin(`odd/${stepPattern}`, hashOf(group.join('\n')))
    }
    pin('odd/states-nan', trajectoryPin(dtwAlgorithm(withNaN, clean), 100))
    pin('odd/states-inf', trajectoryPin(dtwAlgorithm(withInf, clean, { window: 6 }), 100))
    pin('odd/states-nan-window', trajectoryPin(dtwAlgorithm(clean, reals(23, 15), { window: Number.NaN }), 100))
  })
})

describe('dtwDistance', () => {
  it('is the distance of dtw to the last bit for every pattern, cost, band and series, or fails as it does', () => {
    const outcome = (f: () => number): string => {
      try {
        return text(f())
      } catch (e) {
        return `error ${(e as Error).message}`
      }
    }
    for (const [name, [x, y]] of Object.entries(SERIES)) {
      for (const stepPattern of PATTERNS) {
        for (const cost of ['euclidean', 'squared'] as const) {
          for (const window of [...WINDOWS, Number.NaN, -1]) {
            const options: DtwOptions = window === undefined ? { stepPattern, cost } : { stepPattern, cost, window }
            const label = `${name} ${stepPattern} ${cost} ${window}`
            const full = outcome(() => dtw(x as never, y as never, options).distance)
            expect(
              outcome(() => dtwDistance(x as never, y as never, options)),
              label,
            ).toBe(full)
          }
        }
      }
    }
  })

  it('rejects series of different dimension', () => {
    expect(() => dtwDistance([[0, 1]], [0, 1])).toThrow(/dimension/)
  })
})

import { describe, expect, it, vi } from 'vitest'
import { rbfKernel } from '../kernels/index.ts'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { metricSeries } from '../trace/index.ts'
import { relevanceVectorMachine, tippingRvm } from './relevance-vector.ts'

const factorisations = vi.hoisted(() => ({ count: 0 }))

vi.mock('../numerics/linalg/index.ts', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../numerics/linalg/index.ts')>()
  return {
    ...actual,
    cholesky: (...args: Parameters<typeof actual.cholesky>): ReturnType<typeof actual.cholesky> => {
      factorisations.count += 1
      return actual.cholesky(...args)
    },
  }
})

const x = Array.from({ length: 30 }, (_, i) => [-3 + i / 5])
const y = x.map(([v], i) => Math.sin(v as number) + 0.04 * Math.sin(29 * i))
const data = { x, y }
const est = relevanceVectorMachine.with({ kernel: rbfKernel({ lengthScale: 1 }), tol: 1e-3 })

describe('relevanceVectorMachine', () => {
  it('runs as a session: the precisions diverge and basis functions are pruned, with the probe at an early step', () => {
    const s = est.session(data, { key: key(1), logs: 'all' })
    s.advance({ steps: 3 })
    const record = s.probe(3, 'model/relevance-vectors') as { kind: string; support: number[]; margins: number[] }
    expect(record.kind).toBe('margin')
    expect(record.margins).toHaveLength(30)
    expect(toFlat(s.fittedAt(3).predict([[0]])).length).toBe(1)
    s.advance()
    expect(s.status).toBe('converged')
    const relevant = metricSeries(s.run(), 'solver/relevant').values
    expect(relevant[0] as number).toBeLessThanOrEqual(30)
    expect(relevant[relevant.length - 1] as number).toBeLessThanOrEqual(relevant[0] as number)
    for (let t = 1; t < relevant.length; t++)
      expect(relevant[t] as number).toBeLessThanOrEqual(relevant[t - 1] as number)
    expect(metricSeries(s.run(), 'solver/logEvidence').values.length).toBeGreaterThan(2)
  })

  it('is sparse, fits the curve and is more uncertain away from the data', () => {
    const fitted = est.fit(data, { explain: false })
    expect(fitted.params.relevant.length).toBeLessThan(30)
    expect(fitted.score(data)).toBeGreaterThan(0.98)
    const { std } = fitted.predictWithStd([[0], [12]])
    expect(toFlat(std)[1] as number).toBeGreaterThanOrEqual(toFlat(std)[0] as number)
    expect(fitted.params.vectors).toHaveLength(fitted.params.relevant.length)
  })

  it('revives from JSON', () => {
    const fitted = est.fit(data, { explain: false })
    const again = est.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(again.predict([[1.1]]))).toEqual(toFlat(fitted.predict([[1.1]])))
  })

  it('rejects a non-positive threshold', () => {
    expect(() => est.with({ threshold: 0 }).fit(data)).toThrow()
  })
})

describe("relevanceVectorMachine with Tipping's flat hyperpriors", () => {
  it('keeps no more basis functions than the scikit-learn defaults and still fits', () => {
    const tipping = est.with(tippingRvm).fit(data, { key: key(1) })
    const plain = est.fit(data, { key: key(1) })
    expect(tipping.params.relevant.length).toBeGreaterThan(0)
    expect(tipping.params.relevant.length).toBeLessThanOrEqual(plain.params.relevant.length)
    const xs = Array.from({ length: 5 }, (_, i) => [i - 2])
    for (const v of toFlat(tipping.predict(xs))) expect(Number.isFinite(v)).toBe(true)
  })
})

describe('relevanceVectorMachine, pinned bit for bit', () => {
  // The values were taken when every step formed its posterior twice, each from the kept columns alone: the posterior is now
  // formed once per state from the products of all the columns, the same sums in the same order, so the same bits.
  it('keeps the evidence, the relevance vectors, the weights and the covariance of the old route', () => {
    const s = est.session(data, { key: key(1), logs: 'all' })
    s.advance()
    expect(s.t).toBe(16)
    expect(Array.from(metricSeries(s.run(), 'solver/logEvidence').values)).toEqual([
      37.12601046319368, 41.93771537732524, 42.62218282170919, 43.06670825849762, 43.52623226157068, 43.801446368584315,
      43.98769738409289, 44.07064114679721, 44.111552278442744, 44.1191189292814, 44.12905468606925, 44.12655339092184,
      44.13105583181402, 44.12742197502155, 44.13088467989863, 44.12788275457818,
    ])
    expect(Array.from(metricSeries(s.run(), 'solver/relevant').values)).toEqual([
      30, 30, 30, 28, 28, 28, 28, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26,
    ])
    const fitted = s.fittedAt(s.t)
    const { params } = fitted
    expect(params.relevant).toEqual([
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 19, 20, 21, 22, 23, 24, 25, 26, 28, 29,
    ])
    expect(params.coef).toEqual([
      0.49838525664909555, 0.0006732167817247462, 0.00020398365130699946, -0.00002307405024192748,
      -0.00014631463003311027, -0.0003766601415436629, -1.0622087861329237, -0.0011607277716546584,
      -0.0008478318550712632, -0.0007912377605959602, -0.0007568452971143765, -0.0006868701963288659,
      -0.0005551368467953169, -0.0003612291150194502, -0.00012045379328049818, 0.0004541583301073414,
      0.0012752697317694173, 0.0014500124912600267, 0.0017540280518460456, 0.39992159364196406, 0.7992846838749476,
      0.00036818105010833526, 0.00002036899456013402, -0.00004494994880701391, -0.00023574557530421685,
      -0.000351023847809533,
    ])
    expect(params.noise).toBe(694.2785095942289)
    expect(params.intercept).toBe(-0.17436823811305388)
    expect(params.covariance.map((row, i) => row[i])).toEqual([
      0.002919545889595209, 0.0006485687774740171, 0.0005838851360370448, 0.00039576253338943106, 0.0005145300791060933,
      0.000733744196965254, 0.0041055050442501025, 0.0006888211127622106, 0.00031185950185304507,
      0.00020587189891069026, 0.0001598318598514588, 0.0001361229332287965, 0.00012253866820687264,
      0.00011465908387313327, 0.00010878536144951151, 0.00013572577709957502, 0.0002356790034203689,
      0.00031705339605075136, 0.0005173089243765617, 0.02392543186740952, 0.02605562406214221, 0.0007093028258717411,
      0.0004364944270480206, 0.0001243044344950596, 0.00014758098753360935, 0.00013901562344199018,
    ])
    expect(params.covariance.flat().reduce((a, b) => a + b, 0)).toBe(0.01231637088741293)
    expect(toFlat(fitted.predict([[0], [1.5], [12]]))).toEqual([
      -0.006498436258839093, 1.0182207290982392, -0.17436823811305388,
    ])
    expect(toFlat(fitted.predictWithStd([[0], [1.5], [12]]).std)).toEqual([
      0.03994994778092739, 0.04031494406825584, 0.05407713624928523,
    ])
  })

  it('forms the posterior of a state once, for its evidence and for the step that starts from it', () => {
    const s = est.session(data, { key: key(1) })
    factorisations.count = 0
    s.advance()
    // The first step's own posterior, then one for the state each step produces.
    expect(factorisations.count).toBe(s.t + 1)
  })

  it('keeps a run that prunes hard, with two inputs and no intercept', () => {
    const x2 = Array.from({ length: 40 }, (_, i) => [-4 + i / 5, Math.cos(i)])
    const y2 = x2.map(
      ([v, w], i) => Math.sin(v as number) / ((v as number) || 1) + 0.1 * (w as number) + 0.05 * Math.sin(17 * i),
    )
    const hard = relevanceVectorMachine.with({
      kernel: rbfKernel({ lengthScale: 2 }),
      fitIntercept: false,
      threshold: 1e2,
      tol: 1e-4,
      maxIter: 60,
    })
    const s = hard.session({ x: x2, y: y2 }, { key: key(1), logs: 'all' })
    s.advance()
    expect(s.t).toBe(35)
    expect(Array.from(metricSeries(s.run(), 'solver/logEvidence').values)).toEqual([
      4.947480855366415, 5.627675161365815, 5.932978146935032, 6.064872288835513, 6.134198044107265, 6.196621459127147,
      6.288281997740576, 6.405986751787889, 6.566379509978933, 6.7799721071040295, 6.994724428520854, 7.161551464523292,
      7.175301416895039, 7.194990154338786, 7.205553723372848, 7.213257537635062, 7.227743594403442, 7.228359764788021,
      7.228547407528808, 7.228711929830645, 7.2288708741158665, 7.229024496981204, 7.229172390479128, 7.229314199983559,
      7.22944964472164, 7.229578514487297, 7.229700666234333, 7.229816020105822, 7.229924554597275, 7.231050511488771,
      7.231369830461691, 7.2313809005852505, 7.231381494253402, 7.231381526397936, 7.231381528025352,
    ])
    expect(Array.from(metricSeries(s.run(), 'solver/relevant').values)).toEqual([
      40, 27, 23, 19, 17, 16, 16, 15, 14, 13, 11, 10, 7, 7, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4,
      4, 4,
    ])
    const fitted = s.fittedAt(s.t)
    const { params } = fitted
    expect(params.relevant).toEqual([2, 19, 21, 35])
    expect(params.coef).toEqual([-0.3161819117983563, 0.582839283030184, 0.6372659603026725, -0.3116235604897312])
    expect(params.noise).toBe(34.91062855192203)
    expect(params.covariance.flat()).toEqual([
      0.0046076550267232065, -0.002921991285797326, 0.00002060579641669424, 0.0014264022077025524,
      -0.002921991285797326, 0.028829596764232916, -0.026588328774358967, 0.0035808225121115858, 0.00002060579641669424,
      -0.026588328774358967, 0.029704645286960724, -0.00730348261703065, 0.0014264022077025524, 0.0035808225121115858,
      -0.00730348261703065, 0.006446590060926758,
    ])
    expect(
      toFlat(
        fitted.predict([
          [0, 0],
          [1.5, 0.3],
        ]),
      ),
    ).toEqual([0.9713932210252816, 0.6465912816518063])
  })
})

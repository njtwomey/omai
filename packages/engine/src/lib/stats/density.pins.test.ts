// The Gaussian kernel density estimate and the cross-validated bandwidths pinned to the values of the implementation before the
// fused loops: the same bits for the evaluation and the log density (one dimension and several, weights, a zero weight,
// boundary corrections, points far from the data), the cross-validation criteria and the bandwidths they select.
import { describe, expect, it } from 'vitest'
import { bitExact } from '../../testing/pins.ts'
import { toFlat } from '../tensor/index.ts'
import { bandwidthCriterion, bandwidthCrossValidation, gaussianKde } from './density.ts'

/** A small deterministic generator of uniform numbers (the pins were taken with it). */
function lcg(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 4294967296
  }
}

function normalish(u: () => number): number {
  return (u() + u() + u() + u() - 2) * Math.sqrt(3)
}

describe('cross-validated bandwidths', () => {
  const draws: readonly (readonly [string, number, (u: () => number) => number])[] = [
    ['normal 60', 60, normalish],
    ['bimodal 80', 80, (u) => (u() < 0.5 ? -2 : 2) + 0.5 * normalish(u)],
    ['ties 30', 30, (u) => Math.floor(u() * 8)],
    ['skewed 45', 45, (u) => -Math.log(1 - u())],
    ['tiny 5', 5, normalish],
  ]
  const pins = [
    {
      name: 'normal 60',
      likelihood: 0.4823590020832383,
      likelihoodCriterion: [-94.79688847003207, -86.73675879448128, -90.60327375521825, -127.06884391072157],
      leastSquares: 0.37313328477584695,
      leastSquaresCriterion: [0.2419258249839946, 0.28790916412736556, 0.266951486107046, 0.15183146084965352],
    },
    {
      name: 'bimodal 80',
      likelihood: 0.24736959496843375,
      likelihoodCriterion: [-129.55504099600208, -124.3734214707468, -148.30729051286886, -190.46912197526993],
      leastSquares: 0.19793758501900782,
      leastSquaresCriterion: [0.2439901714815243, 0.24589500031725164, 0.18620597655951393, 0.10870305950797818],
    },
    {
      name: 'ties 30',
      likelihood: 0.18257592232065162,
      likelihoodCriterion: [-73.16346309758595, -65.30828934208334, -67.1269974616831, -73.0544738388101],
      leastSquares: 0.10137422884378941,
      leastSquaresCriterion: [0.5458586377681599, 0.12389026515436492, 0.11251444570379711, 0.10354559146076105],
    },
    {
      name: 'skewed 45',
      likelihood: 0.302700914820543,
      likelihoodCriterion: [-65.69631307211674, -57.019669551756245, -64.6525328035304, -94.70868444568069],
      leastSquares: 0.36599593087811716,
      leastSquaresCriterion: [0.30103812174493866, 0.3469744233158079, 0.2917879471359657, 0.15429233537785544],
    },
    {
      name: 'tiny 5',
      likelihood: 1.1314249856309861,
      likelihoodCriterion: [-82.89232486269077, -11.650012862856935, -8.670970226748612, -10.719636587833342],
      leastSquares: 1.4953369445452813,
      leastSquaresCriterion: [-0.5669758127744083, -0.0031486858972228082, 0.16755478732454418, 0.14536208528684066],
    },
  ]

  it.skipIf(!bitExact)(
    'select the bandwidths of the tensor expressions and their derivatives, and give their criteria, to the bit',
    () => {
      for (const [k, [name, n, draw]] of draws.entries()) {
        const u = lcg(500 + k)
        const x = Array.from({ length: n }, () => draw(u))
        const pin = pins[k]
        expect(pin?.name).toBe(name)
        expect(bandwidthCrossValidation(x, { method: 'likelihood' }), `${name}: likelihood`).toBe(pin?.likelihood)
        expect(bandwidthCrossValidation(x, { method: 'least-squares' }), `${name}: least squares`).toBe(
          pin?.leastSquares,
        )
        const levels = [0.1, 0.4, 1, 3]
        expect(
          levels.map((h) => bandwidthCriterion(x, h, { method: 'likelihood' })),
          `${name}`,
        ).toEqual(pin?.likelihoodCriterion)
        expect(
          levels.map((h) => bandwidthCriterion(x, h, { method: 'least-squares' })),
          `${name}`,
        ).toEqual(pin?.leastSquaresCriterion)
      }
    },
  )
})

describe('gaussianKde evaluation', () => {
  interface Case {
    readonly name: string
    readonly n: number
    readonly d: number
    readonly draw: (u: () => number) => number[]
    readonly options: Record<string, unknown>
  }
  const cases: readonly Case[] = [
    { name: '1d scott', n: 50, d: 1, draw: (u) => [normalish(u)], options: {} },
    {
      name: '1d silverman weights',
      n: 40,
      d: 1,
      draw: (u) => [normalish(u)],
      options: { bandwidth: 'silverman', weights: 'random' },
    },
    { name: '1d weights with a zero', n: 20, d: 1, draw: (u) => [normalish(u)], options: { weights: 'zero' } },
    { name: '1d factor', n: 30, d: 1, draw: (u) => [normalish(u)], options: { bandwidth: 0.2 } },
    { name: '1d reflection', n: 50, d: 1, draw: (u) => [-Math.log(1 - u())], options: { boundary: { lower: 0 } } },
    { name: '1d reflection both', n: 50, d: 1, draw: (u) => [u()], options: { boundary: { lower: 0, upper: 1 } } },
    {
      name: '1d renormalisation',
      n: 50,
      d: 1,
      draw: (u) => [u()],
      options: { boundary: { lower: 0, upper: 1, method: 'renormalisation' } },
    },
    { name: '1d cv-likelihood', n: 40, d: 1, draw: (u) => [normalish(u)], options: { bandwidth: 'cv-likelihood' } },
    {
      name: '1d cv-least-squares',
      n: 40,
      d: 1,
      draw: (u) => [normalish(u)],
      options: { bandwidth: 'cv-least-squares' },
    },
    { name: '2d scott', n: 40, d: 2, draw: (u) => [normalish(u), normalish(u) + 0.5], options: {} },
    {
      name: '3d weights',
      n: 30,
      d: 3,
      draw: (u) => [normalish(u), normalish(u), normalish(u)],
      options: { weights: 'random' },
    },
    {
      name: '4d silverman',
      n: 25,
      d: 4,
      draw: (u) => [normalish(u), normalish(u) * 2, normalish(u), u()],
      options: { bandwidth: 'silverman' },
    },
    { name: 'two points', n: 2, d: 1, draw: (u) => [u()], options: {} },
  ]
  const pins = [
    {
      name: '1d scott',
      factor: 0.45730505192732623,
      evaluate: [
        0.04051290633707942, 0.07083139545850645, 0.16603633284868147, 0.04956765376372773, 0.17485236731215584,
        0.014663285142373387, 0.16747312072788392, 0.0001556869474454483, 0.3083284197164233, 0.0005219068412700153,
        0.004635523176648543, 0.3144104742117749, 0, 0.31938183009932936, 0.3098297494635801,
      ],
      logpdf: [
        -3.2061346806461177,
        -2.6474529378928686,
        -1.7955486419922846,
        -3.004416799848581,
        -1.7438132764614263,
        -4.222408518789218,
        -1.7869324138605929,
        -8.767663314074158,
        -1.1765897663196452,
        -7.558021451008379,
        -5.374006211113418,
        -1.157055904059067,
        -Infinity,
        -1.141367932423239,
        -1.171732327644684,
      ],
    },
    {
      name: '1d silverman weights',
      factor: 0.5236027260168711,
      evaluate: [
        0.04295451058413989, 0.0000298405960082023, 0.3707795243283968, 0.09106956538914782, 0.0000201515149011381,
        0.000007987534190338995, 0.36549399645177083, 0.07410398655621962, 0.31538527370983915, 0.18416767540324125,
        0.3614026771169445, 0.0003124720182517284, 0, 0.3705845430333574, 0.3609769272117769,
      ],
      logpdf: [
        -3.147613616644841,
        -10.419640809362956,
        -0.9921476670729612,
        -2.396131609686249,
        -10.812231091199626,
        -11.737628457789157,
        -1.0065054255037555,
        -2.6022859484481695,
        -1.1539602963807924,
        -1.6919086569706718,
        -1.0177624932229326,
        -8.070995634391375,
        -Infinity,
        -0.9926736739516837,
        -1.0189412362325978,
      ],
    },
    {
      name: '1d weights with a zero',
      factor: 0.571902400614278,
      evaluate: [
        0.005093138332793564, 0.06814177711623132, 0.1696502291261945, 0.007710502989578592, 0.269519704049007,
        0.21293158367733997, 0.19746149433197782, 0.03806269952576358, 0.006725340913433657, 0.25826555994110134,
        0.044633353404439975, 0.05784122314718669, 0, 0.26827279637372814, 0.26960132997721525,
      ],
      logpdf: [
        -5.279861070091068,
        -2.686164786722052,
        -1.7740164371710563,
        -4.865171854938398,
        -1.3111137779513504,
        -1.5467843682623408,
        -1.6222116790568935,
        -3.268520491469575,
        -5.00187266133172,
        -1.3537669213314094,
        -3.1092738652644987,
        -2.85005355427385,
        -Infinity,
        -1.3157509192601669,
        -1.3108109668062449,
      ],
    },
    {
      name: '1d factor',
      factor: 0.2,
      evaluate: [
        0.43769011323169443, 0.006529506168461116, 0.350459411144452, 1.0032956355655782e-10, 0.07646235171826046,
        0.301234420543953, 0.25743294321386206, 0.07634736761554456, 0.01891704133929866, 8.161847188672493e-9,
        0.2575569388496255, 0.17003182563332614, 0, 0.3142509906530087, 0.3598076025275809,
      ],
      logpdf: [
        -0.8262441230420121,
        -5.031423963597755,
        -1.0485103819393882,
        -23.02256071307965,
        -2.5709567936893514,
        -1.1998665115512632,
        -1.3569960074955913,
        -2.5724617257698332,
        -3.967692105002132,
        -18.623795322427636,
        -1.3565144615760378,
        -1.7717696498456064,
        -Infinity,
        -1.1575632790807628,
        -1.0221858278179505,
      ],
    },
    {
      name: '1d reflection',
      factor: 0.45730505192732623,
      evaluate: [
        0.023775525394093642, 0, 0, 0, 0.2008530261834963, 0, 0.06000826379876971, 0.047842211646020406, 0,
        0.16719369044420282, 0, 0.06633441962623782, 0, 0.9115920669351862, 0,
      ],
      logpdf: [
        -3.739098572199958,
        -Infinity,
        -Infinity,
        -Infinity,
        -1.6051818514071226,
        -Infinity,
        -2.813272996264444,
        -3.039846940349382,
        -Infinity,
        -1.7886023156213127,
        -Infinity,
        -2.7130463667849023,
        -Infinity,
        -0.09256268400127496,
        -Infinity,
      ],
    },
    {
      name: '1d reflection both',
      factor: 0.45730505192732623,
      evaluate: [0, 0, 1.1230966469558592, 0, 0, 0, 0, 0, 1.186327723654953, 0, 0, 0, 0, 1.102804022115962, 0],
      logpdf: [
        -Infinity,
        -Infinity,
        0.11608973345649444,
        -Infinity,
        -Infinity,
        -Infinity,
        -Infinity,
        -Infinity,
        0.17086258926344974,
        -Infinity,
        -Infinity,
        -Infinity,
        -Infinity,
        0.09785604734616565,
        -Infinity,
      ],
    },
    {
      name: '1d renormalisation',
      factor: 0.45730505192732623,
      evaluate: [0, 0, 0.9731040512890448, 0.8929996023950729, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.09863367278688, 0],
      logpdf: [
        -Infinity,
        -Infinity,
        -0.02726426388154812,
        -0.11316914335201606,
        -Infinity,
        -Infinity,
        -Infinity,
        -Infinity,
        -Infinity,
        -Infinity,
        -Infinity,
        -Infinity,
        -Infinity,
        0.09406729209099644,
        -Infinity,
      ],
    },
    {
      name: '1d cv-likelihood',
      factor: 0.4659060120987255,
      evaluate: [
        0.15825631385171815, 0.0010106277126994989, 0.00014160095151251749, 0.1600877814949933, 0.2906610138057225,
        0.006588870707818383, 0.28521796253244597, 0.11123679500771332, 0.000005287937834349141, 0.1543430733973719,
        0.004287723071746629, 0.0806436126577408, 0, 0.34119857636071754, 0.3332289958035238,
      ],
      logpdf: [
        -1.843539320796609,
        -6.89718364345642,
        -8.862497657006063,
        -1.8320329798494,
        -1.2355975918464726,
        -5.0223733096715115,
        -1.2545016101937159,
        -2.196094061540662,
        -12.150082211469403,
        -1.868577404989276,
        -5.4519994394477935,
        -2.517715675839386,
        -Infinity,
        -1.0752906358213905,
        -1.098925350256204,
      ],
    },
    {
      name: '1d cv-least-squares',
      factor: 0.6001558730666047,
      evaluate: [
        0.23810304650171826, 0.20552382545099487, 0.03764212923304966, 0.3602588829084953, 0.0066103348630438576,
        0.06488124390655617, 0.1584297795185935, 0.010017836348675825, 0.16095787010542645, 0.0016547938268028362,
        0.030301827290586444, 0.03799316063137343, 0, 0.3828162458465522, 0.3479209134724403,
      ],
      logpdf: [
        -1.4350517305198602,
        -1.582193312831965,
        -3.2796313975054385,
        -1.0209323867840285,
        -5.019120966334571,
        -2.7351966969395916,
        -1.8424438152606526,
        -4.603388139908248,
        -1.8266126246047185,
        -6.404078853863287,
        -3.49654726166517,
        -3.270349118839614,
        -Infinity,
        -0.9602001807883195,
        -1.0557800851718264,
      ],
    },
    {
      name: '2d scott',
      factor: 0.5407418735600994,
      evaluate: [
        0.00009901905964979775, 2.3947506285638367e-7, 0.000046570140435003466, 0.039299760693866245,
        9.476172046368468e-8, 0.0000498645154905304, 0.006034319588097827, 0.009106012495941538, 0.07419372941067687,
        0.0000016086915832299682, 0.06585312208885, 0.0040898712880306515, 0, 0.08662447631797164, 0.07528015203923583,
      ],
      logpdf: [
        -9.220198204644483,
        -15.244816547201726,
        -9.974550985406498,
        -3.23653684934006,
        -16.171900301808776,
        -9.906200920581384,
        -5.110292175097322,
        -4.6988203697948965,
        -2.6010756416699827,
        -13.340089390595931,
        -2.7203284397854075,
        -5.499241779341771,
        -Infinity,
        -2.446172866881724,
        -2.5865387640572672,
      ],
    },
    {
      name: '3d weights',
      factor: 0.6314580215308006,
      evaluate: [
        2.842054354014334e-11, 0.0000010672167750595372, 0.000010683255501357463, 6.681963033768352e-13,
        3.986050649213203e-14, 0.00021197001873120335, 0.0000036480981799585657, 0.00021814445125473955,
        4.4518223914086735e-11, 9.744790287199113e-13, 2.1969186824763248e-14, 0.0007613648515714408, 0,
        0.04388128922436613, 0.03572980096309406,
      ],
      logpdf: [
        -24.283908868173537,
        -13.750456443149654,
        -11.4468329486566,
        -28.034194397213994,
        -30.853390373429747,
        -8.459065714372395,
        -12.521304572748512,
        -8.43035309417659,
        -23.83512248443005,
        -27.656873396235767,
        -31.449135522182175,
        -7.1803978779768185,
        -Infinity,
        -3.1262672633238004,
        -3.3317701775446444,
      ],
    },
    {
      name: '4d silverman',
      factor: 0.6356910420442659,
      evaluate: [
        2.0826054249140367e-94, 8.16083706358131e-29, 3.61793682922288e-132, 2.1327155070945253e-103,
        2.0928197114937064e-55, 2.998956100102763e-107, 1.4568533838143195e-168, 5.3268653716876034e-14,
        1.5422569036990528e-8, 2.2554611116939331e-128, 1.042912496324075e-100, 4.376729127223457e-50, 0,
        0.00396418733226345, 0.000014448477966940987,
      ],
      logpdf: [
        -215.70937902345437,
        -64.67562095179117,
        -302.65532834853076,
        -236.40886852468256,
        -125.9036678137178,
        -245.27834068888163,
        -386.45801672966655,
        -30.56342834712119,
        -17.987433878473478,
        -293.91753746706576,
        -230.21649202304724,
        -113.6529529788955,
        -Infinity,
        -5.530454405239653,
        -11.144921479961077,
      ],
    },
    {
      name: 'two points',
      factor: 0.8705505632961241,
      evaluate: [
        0.0000020681288720255675, 0.1519145902526361, 2.036750275497318e-10, 0.7904870615316091, 0.3082637382265653,
        2.166453325614181e-12, 0.3617811037386564, 5.447937622677096e-18, 0.5576622649765551, 0.0000081397265864071,
        0.746624041775853, 2.2069157767473485e-15, 0, 0.6967940470696896, 0.4174578489698388,
      ],
      logpdf: [
        -13.088866286032665,
        -1.8844368222969885,
        -22.314495394468654,
        -0.23510598991550336,
        -1.1767995694748168,
        -26.85792969764422,
        -1.0167159358573774,
        -39.75129455469319,
        -0.584001759743189,
        -11.718753967407421,
        -0.2921935113380205,
        -33.74718043023679,
        -Infinity,
        -0.36126539672131125,
        -0.8735717003393707,
      ],
    },
  ]

  it('gives the evaluation and the log density of the implementation it replaced, to the bit', () => {
    for (const [k, c] of cases.entries()) {
      const u = lcg(900 + k)
      const rows = Array.from({ length: c.n }, () => c.draw(u))
      const options: Record<string, unknown> = { ...c.options }
      if (c.options['weights'] === 'random') options['weights'] = Array.from({ length: c.n }, () => 0.1 + u())
      if (c.options['weights'] === 'zero')
        options['weights'] = Array.from({ length: c.n }, (_, i) => (i === 3 ? 0 : 0.1 + u()))
      const kde = gaussianKde(c.d === 1 ? rows.map((r) => r[0] ?? 0) : rows, options)
      const points = Array.from({ length: 12 }, () => Array.from({ length: c.d }, () => (u() - 0.5) * 8))
      points.push(
        Array.from({ length: c.d }, () => 60),
        Array.from({ length: c.d }, () => 0),
        Array.from({ length: c.d }, () => -0.3),
      )
      const at = c.d === 1 ? points.map((p) => p[0] ?? 0) : points
      const pin = pins[k]
      expect(pin?.name).toBe(c.name)
      expect(kde.factor, `${c.name}: factor`).toBe(pin?.factor)
      expect(toFlat(kde.evaluate(at)), `${c.name}: evaluate`).toEqual(pin?.evaluate)
      expect(toFlat(kde.logpdf(at)), `${c.name}: logpdf`).toEqual(pin?.logpdf)
    }
  })
})

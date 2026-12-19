import { gaussianNB, learnGolden, leastSquares, num, str } from '../../testing/learn.ts'
import { takeData } from '../estimator/validation.ts'
import { add, exp, mul, type Tensor, take, toFlat } from '../tensor/index.ts'
import {
  adaptiveConformalInference,
  type ClassificationScore,
  conformalizedQuantileRegressor,
  crossConformalRegressor,
  mondrianConformalRegressor,
  splitConformalClassifier,
  splitConformalRegressor,
  tuneRaps,
  weightedConformalRegressor,
} from './conformal.ts'
import { kFold, leaveOneOut } from './model-selection/splitters.ts'

const interval = (r: { readonly lower: Tensor; readonly upper: Tensor }) => ({ lower: r.lower, upper: r.upper })

learnGolden('conformal prediction against MAPIE', 'learn/conformal', {
  splitAbsolute: ([xt, yt, xc, yc, z], p) => {
    const f = leastSquares().fit({ x: xt as Tensor, y: yt as Tensor })
    return interval(
      splitConformalRegressor(f, { x: xc as Tensor, y: yc as Tensor }, { alpha: num(p, 'alpha') }).predictInterval(
        z as Tensor,
      ),
    )
  },
  splitGamma: ([xt, yt, xc, yc, z], p) => {
    const f = leastSquares().fit({ x: xt as Tensor, y: yt as Tensor })
    return interval(
      splitConformalRegressor(
        f,
        { x: xc as Tensor, y: yc as Tensor },
        { alpha: num(p, 'alpha'), score: 'gamma' },
      ).predictInterval(z as Tensor),
    )
  },
  cqr: ([xt, yt, xc, yc, z], p) => {
    const lower = leastSquares().fit({ x: xt as Tensor, y: add(yt as Tensor, -1) as Tensor })
    const upper = leastSquares().fit({ x: xt as Tensor, y: add(yt as Tensor, 1) as Tensor })
    const c = conformalizedQuantileRegressor(
      { lower, upper },
      { x: xc as Tensor, y: yc as Tensor },
      {
        alpha: num(p, 'alpha'),
        symmetric: p['symmetric'] === true,
      },
    )
    return interval(c.predictInterval(z as Tensor))
  },
  cross: ([x, y, z], p) => {
    const c = crossConformalRegressor(
      leastSquares(),
      { x: x as Tensor, y: y as Tensor },
      {
        alpha: num(p, 'alpha'),
        method: str(p, 'method') as 'plus' | 'minmax',
        cv: p['loo'] === true ? leaveOneOut() : kFold(5),
      },
    )
    return interval(c.predictInterval(z as Tensor))
  },
  mondrian: ([xt, yt, xc, yc, z, gc, gz], p) => {
    const f = leastSquares().fit({ x: xt as Tensor, y: yt as Tensor })
    const c = mondrianConformalRegressor(f, { x: xc as Tensor, y: yc as Tensor }, toFlat(gc as Tensor), {
      alpha: num(p, 'alpha'),
    })
    return interval(c.predictInterval(z as Tensor, toFlat(gz as Tensor)))
  },
  classifier: ([xt, yt, xc, yc, z, u], p) => {
    const f = gaussianNB().fit({ x: xt as Tensor, y: yt as Tensor })
    const score = str(p, 'score') as ClassificationScore
    const c = splitConformalClassifier(
      f,
      { x: xc as Tensor, y: yc as Tensor },
      {
        alpha: num(p, 'alpha'),
        score,
        ...(u === undefined ? {} : { randomized: true, uniforms: toFlat(u) }),
      },
    )
    return { sets: c.predictSet(z as Tensor) }
  },
  raps: ([xt, yt, xc, yc, z, tuned, u], p) => {
    const f = gaussianNB().fit({ x: xt as Tensor, y: yt as Tensor })
    const calibration = { x: xc as Tensor, y: yc as Tensor }
    const alpha = num(p, 'alpha')
    const t = tuneRaps(f, calibration, { alpha, rows: toFlat(tuned as Tensor) })
    // MAPIE's penalty is given (see the case: its search differs from the paper's); kReg is tuned here.
    const c = splitConformalClassifier(f, takeData(calibration, t.calibrationRows), {
      alpha,
      score: 'raps',
      lambda: num(p, 'penalty'),
      kReg: t.kReg,
      randomized: true,
      uniforms: toFlat(u as Tensor),
    })
    return { sets: c.predictSet(z as Tensor), kReg: [t.kReg] }
  },
  aci: ([yhat, y, initial], p) => {
    const r = adaptiveConformalInference(toFlat(yhat as Tensor), toFlat(y as Tensor), {
      alpha: num(p, 'alpha'),
      gamma: num(p, 'gamma'),
      window: num(p, 'window'),
      initialScores: toFlat(initial as Tensor),
    })
    return { lower: r.lower, upper: r.upper }
  },
  weighted: ([xt, yt, xc, yc, z], p) => {
    const f = leastSquares().fit({ x: xt as Tensor, y: yt as Tensor })
    // The density ratio exp(x0 / 2) of the shifted test inputs.
    const ratio = (x: unknown): Tensor => exp(mul(take(x as Tensor, [0], 1), 0.5)) as Tensor
    const c = weightedConformalRegressor(f, { x: xc as Tensor, y: yc as Tensor }, { alpha: num(p, 'alpha'), ratio })
    return interval(c.predictInterval(z as Tensor))
  },
})

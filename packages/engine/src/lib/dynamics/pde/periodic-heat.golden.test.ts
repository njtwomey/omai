import { learnGolden, num } from '../../../testing/learn.ts'
import { type Tensor, zeros } from '../../tensor/index.ts'
import { evaluateSeries, fitPhysicsInformedMultiplier, fourierSeries, heatSeriesSolution } from './periodic-heat.ts'

const series = (cosines: Tensor, sines: Tensor) => fourierSeries(zeros([cosines.shape[0] ?? 0]), cosines, sines)

learnGolden('The periodic heat equation in the Fourier basis against numpy', 'dynamics/pde/periodic_heat', {
  grid: ([mean, cosines, sines], p) => ({
    values: evaluateSeries(fourierSeries(mean as Tensor, cosines as Tensor, sines as Tensor), num(p, 'n')),
  }),
  points: ([mean, cosines, sines, points]) => ({
    values: evaluateSeries(fourierSeries(mean as Tensor, cosines as Tensor, sines as Tensor), points as Tensor),
  }),
  solution: ([mean, cosines, sines], p) => {
    const start = fourierSeries(mean as Tensor, cosines as Tensor, sines as Tensor)
    const later = heatSeriesSolution(start, num(p, 'diffusivity'), num(p, 'time'))
    return { values: evaluateSeries(later, num(p, 'n')) }
  },
  informed: ([inCos, inSin, outCos, outSin, virtualCos, virtualSin], p) => {
    const fit = fitPhysicsInformedMultiplier({
      ...(p['useTrain'] === true
        ? {
            train: {
              input: series(inCos as Tensor, inSin as Tensor),
              output: series(outCos as Tensor, outSin as Tensor),
            },
          }
        : {}),
      virtual: series(virtualCos as Tensor, virtualSin as Tensor),
      diffusivity: num(p, 'diffusivity'),
      time: num(p, 'time'),
      levels: num(p, 'levels'),
      weight: num(p, 'weight'),
    })
    return { multipliers: fit.multipliers, final: fit.final }
  },
})

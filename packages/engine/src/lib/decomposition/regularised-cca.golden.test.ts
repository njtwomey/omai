import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { regularisedCca } from './cross-decomposition.ts'

learnGolden('regularised CCA against scipy generalised eigenvectors', 'decomposition/regularised_cca', {
  fit: ([x, y], p) => {
    const fitted = regularisedCca({ nComponents: 2, reg: num(p, 'reg') }).fit({ x: x as Tensor, y: y as Tensor })
    const { xRotations, yRotations, regularised, correlations } = fitted.params
    return { a: xRotations, b: yRotations, regularised, correlations }
  },
})

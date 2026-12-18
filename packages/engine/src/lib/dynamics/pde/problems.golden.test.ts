import { learnGolden, num } from '../../../testing/learn.ts'
import type { Tensor } from '../../tensor/index.ts'
import { burgersProblem } from './problems.ts'

learnGolden("Burgers' solution against scipy quadrature of the Cole-Hopf integrals", 'dynamics/pde/problems', {
  burgers: ([points], p) => ({ u: burgersProblem({ nu: num(p, 'nu') }).solution(points as Tensor) }),
})

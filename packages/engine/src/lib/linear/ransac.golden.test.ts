import { learnGolden } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { ransacRegressor } from './ransac.ts'

// Both sides draw their minimal samples at random; with the outliers far off the plane every clean sample finds the same
// consensus set, so the refit on the inliers matches scikit-learn's.
learnGolden("RANSAC regression against scikit-learn's RANSACRegressor", 'linear/ransac', {
  ransac: ([x, y]) => {
    const f = ransacRegressor().fit({ x: x as Tensor, y: y as Tensor }, { key: key(0) })
    return {
      coef: f.params.coef ?? [],
      intercept: f.params.intercept ?? Number.NaN,
      inliers: f.params.inliers.map(Number),
      threshold: f.params.threshold,
    }
  },
})

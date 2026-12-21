import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { multiTaskRidge, taskData } from './multi-task-ridge.ts'

learnGolden(
  "soft-sharing multi-task ridge against scikit-learn's Ridge on the stacked design",
  'linear/multi_task_ridge',
  {
    mtr: (inputs, p) => {
      const [x, y, task] = inputs as [Tensor, Tensor, Tensor]
      const f = multiTaskRidge({
        lambdaTask: num(p, 'lambdaTask'),
        lambdaShared: num(p, 'lambdaShared'),
        fitIntercept: p['fitIntercept'] === true,
      }).fit(taskData(x, y, task))
      return {
        shared: f.params.shared,
        deviations: f.params.deviations,
        coef: f.params.coef,
        intercepts: f.params.intercepts,
      }
    },
  },
)

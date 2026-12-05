/**
 * The autodiff and optimisation workloads: the gradient of scalar functions of 14 and 175 operations, a network step, a logistic
 * loss, Hessians, Jacobians, per-example gradients, a gradient through a Hessian, two quasi-Newton and Newton minimisations and two
 * Hamiltonian samplers on a 10-dimensional target with a hand-written gradient.
 */
import type { Value } from '../../../packages/engine/src/lib/tensor/index.ts'
import type { Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'autodiff'

/** A scalar function of `blocks` blocks of seven operations each. */
const chain =
  (
    sin: (x: Value) => Value,
    tanh: (x: Value) => Value,
    mul: (a: Value | number, b: Value | number) => Value,
    add: (a: Value | number, b: Value | number) => Value,
    blocks: number,
  ) =>
  (x: Value): Value => {
    let y = x
    for (let i = 0; i < blocks; i++) {
      const a = sin(y)
      const b = mul(a, 0.9)
      const c = add(b, 0.1)
      const d = tanh(c)
      const e = mul(d, d)
      const h = add(e, y)
      y = mul(h, 0.5)
    }
    return y
  }

export const autodiffWorkloads: readonly Workload[] = [
  {
    id: 'autodiff/grad-14-ops',
    group: g,
    title: 'gradient of a scalar function of 14 operations, x 2,000',
    setup: async (use) => {
      const { grad } = await use('autodiff')
      const { sin, tanh, mul, add, tensor } = await use('tensor')
      const f = chain(sin, tanh, mul, add, 2)
      const df = grad(f)
      const x = tensor(0.3)
      return () => repeat(2000, () => df(x))
    },
  },
  {
    id: 'autodiff/grad-175-ops',
    group: g,
    title: 'gradient of a scalar function of 175 operations, x 100',
    setup: async (use) => {
      const { grad } = await use('autodiff')
      const { sin, tanh, mul, add, tensor } = await use('tensor')
      const f = chain(sin, tanh, mul, add, 25)
      const df = grad(f)
      const x = tensor(0.3)
      return () => repeat(100, () => df(x))
    },
  },
  {
    id: 'autodiff/mlp-step',
    group: g,
    title: 'loss and gradient of an 8-32-32-1 network on 64 rows, x 50',
    changes: 'the mean of the 64 squared errors adds in the pairwise order of the tensor sums (last bits)',
    setup: async (use) => {
      const { valueAndGrad } = await use('autodiff')
      const { add, matmul, mean, square, sub, tanh } = await use('tensor')
      const { key, normal, split } = await use('random')
      const [k1, k2, k3, k4, k5] = split(key(7), 5)
      const params = {
        w1: normal(k1 as never, [8, 32], { scale: 0.4 }),
        b1: normal(k2 as never, [32], { scale: 0.1 }),
        w2: normal(k3 as never, [32, 32], { scale: 0.2 }),
        b2: normal(k4 as never, [32], { scale: 0.1 }),
        w3: normal(k5 as never, [32, 1], { scale: 0.2 }),
      }
      const x = normal(key(8), [64, 8])
      const y = normal(key(9), [64, 1])
      const loss = (p: typeof params): Value => {
        const h1 = tanh(add(matmul(x, p.w1), p.b1))
        const h2 = tanh(add(matmul(h1, p.w2), p.b2))
        return mean(square(sub(matmul(h2, p.w3), y)))
      }
      const vg = valueAndGrad(loss)
      return () => repeat(50, () => vg(params))
    },
  },
  {
    id: 'autodiff/logistic-grad',
    group: g,
    title: 'gradient of the logistic loss, 300 rows and 6 features, x 100',
    changes: 'the softplus gradient is the sigmoid now (last bits)',
    setup: async (use) => {
      const { grad } = await use('autodiff')
      const { cast, greater, matmul, mul, softplus, sub, sum } = await use('tensor')
      const { key, normal, uniform } = await use('random')
      const x = normal(key(1), [300, 6])
      const y = cast(greater(uniform(key(2), [300]), 0.5), 'float64')
      const loss = (w: Value): Value => {
        const z = matmul(x, w)
        return sub(sum(softplus(z)), sum(mul(y, z)))
      }
      const dloss = grad(loss)
      const w0 = normal(key(3), [6], { scale: 0.3 })
      return () => repeat(100, () => dloss(w0))
    },
  },
  {
    id: 'autodiff/hessian-6d',
    group: g,
    title: 'Hessian of the logistic loss, 300 rows and 6 features, x 50',
    changes: 'the softplus gradient is the sigmoid now (last bits)',
    setup: async (use) => {
      const { hessian } = await use('autodiff')
      const { cast, greater, matmul, mul, softplus, sub, sum } = await use('tensor')
      const { key, normal, uniform } = await use('random')
      const x = normal(key(1), [300, 6])
      const y = cast(greater(uniform(key(2), [300]), 0.5), 'float64')
      const loss = (w: Value): Value => {
        const z = matmul(x, w)
        return sub(sum(softplus(z)), sum(mul(y, z)))
      }
      const h = hessian(loss)
      const w0 = normal(key(3), [6], { scale: 0.3 })
      return () => repeat(50, () => h(w0))
    },
  },
  {
    id: 'autodiff/hessian-30d',
    group: g,
    title: 'Hessian of the logistic loss, 300 rows and 30 features, x 10',
    changes: 'the softplus gradient is the sigmoid now (last bits)',
    setup: async (use) => {
      const { hessian } = await use('autodiff')
      const { cast, greater, matmul, mul, softplus, sub, sum } = await use('tensor')
      const { key, normal, uniform } = await use('random')
      const x = normal(key(1), [300, 30])
      const y = cast(greater(uniform(key(2), [300]), 0.5), 'float64')
      const loss = (w: Value): Value => {
        const z = matmul(x, w)
        return sub(sum(softplus(z)), sum(mul(y, z)))
      }
      const h = hessian(loss)
      const w0 = normal(key(3), [30], { scale: 0.3 })
      return () => repeat(10, () => h(w0))
    },
  },
  {
    id: 'autodiff/jacrev-20',
    group: g,
    title: 'jacrev of tanh(W x) for a 20 x 20 matrix, x 20',
    setup: async (use) => {
      const { jacrev } = await use('autodiff')
      const { matmul, tanh } = await use('tensor')
      const { key, normal } = await use('random')
      const w = normal(key(1), [20, 20], { scale: 0.3 })
      const x0 = normal(key(2), [20])
      const jac = jacrev((x: Value): Value => tanh(matmul(w, x)))
      return () => repeat(20, () => jac(x0))
    },
  },
  {
    id: 'autodiff/vmap-grad',
    group: g,
    title: 'vmap of the gradient of sum tanh(W x), 256 rows of 20, x 50',
    setup: async (use) => {
      const { grad, vmap } = await use('autodiff')
      const { matmul, sum, tanh } = await use('tensor')
      const { key, normal } = await use('random')
      const w = normal(key(1), [20, 20], { scale: 0.3 })
      const xs = normal(key(2), [256, 20])
      const perExample = vmap(grad((x: Value): Value => sum(tanh(matmul(w, x)))))
      return () => repeat(50, () => perExample(xs))
    },
  },
  {
    id: 'autodiff/grad-through-hessian',
    group: g,
    title: 'gradient of the sum of the Hessian of the logistic loss, 6 features, x 5',
    setup: async (use) => {
      const { grad, hessian } = await use('autodiff')
      const { matmul, softplus, sum } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [300, 6])
      const loss = (w: Value): Value => sum(softplus(matmul(x, w)))
      const trace = (w: Value): Value => sum(hessian(loss)(w))
      const dtrace = grad(trace)
      const w0 = normal(key(3), [6], { scale: 0.3 })
      return () => repeat(5, () => dtrace(w0))
    },
    changes: 'gradients through a Hessian are batched, and the softplus gradient is the sigmoid (last bits)',
  },
  {
    id: 'autodiff/lbfgs-rosenbrock-20',
    group: g,
    title: 'L-BFGS on the Rosenbrock function in 20 dimensions, x 3',
    changes:
      'the 19 terms of the objective add in the pairwise order of the tensor sums, and L-BFGS follows the last bits to a stopping point 6e-9 away',
    setup: async (use) => {
      const { lbfgs } = await use('optim')
      const { rosenbrock } = await use('datasets')
      const { zeros } = await use('tensor')
      const f = rosenbrock(20).f
      const x0 = zeros([20])
      return () =>
        repeat(3, () => {
          const r = lbfgs(f, x0)
          return { x: r.x, fun: r.fun, steps: r.steps, nfev: r.nfev }
        })
    },
  },
  {
    id: 'autodiff/newton-logistic',
    group: g,
    title: 'Newton on a ridge logistic regression, 300 rows and 6 features, x 5',
    setup: async (use) => {
      const { newton } = await use('optim')
      const { cast, greater, matmul, mul, softplus, square, sub, sum, zeros } = await use('tensor')
      const { key, normal, uniform } = await use('random')
      const x = normal(key(1), [300, 6])
      const y = cast(greater(uniform(key(2), [300]), 0.5), 'float64')
      const loss = (w: Value): Value => {
        const z = matmul(x, w)
        return sub(sum(softplus(z)), sum(mul(y, z)))
      }
      const ridge = (w: Value): Value => sum(mul(square(w), 0.5))
      const objective = (w: Value): Value => sub(loss(w), mul(ridge(w), -1))
      const w0 = zeros([6])
      return () =>
        repeat(5, () => {
          const r = newton(objective, w0)
          return { x: r.x, fun: r.fun, steps: r.steps, nfev: r.nfev }
        })
    },
    changes: 'the Hessian is batched and the softplus gradient is the sigmoid (last bits)',
  },
  {
    id: 'autodiff/nuts-10d',
    group: g,
    title: 'NUTS on a 10-dimensional Gaussian with a hand-written gradient, 100 warm-up and 100 draws',
    setup: async (use) => {
      const { nuts, numericTarget } = await use('sampling')
      const { add, arange, mul, toFlat } = await use('tensor')
      const { key } = await use('random')
      const scales = toFlat(add(mul(arange(10), 0.25), 0.5))
      const target = numericTarget(
        (x) => {
          let s = 0
          for (let i = 0; i < 10; i++) s -= 0.5 * ((x[i] as number) / (scales[i] as number)) ** 2
          return s
        },
        10,
        {
          grad: (x) => {
            const out = new Float64Array(10)
            for (let i = 0; i < 10; i++) out[i] = -(x[i] as number) / (scales[i] as number) ** 2
            return out
          },
        },
      )
      return () => nuts(target, { key: key(0), numChains: 1, numWarmup: 100, numDraws: 100 }).draws
    },
  },
  {
    id: 'autodiff/hmc-10d',
    group: g,
    title:
      'HMC (10 leapfrog steps) on a 10-dimensional Gaussian with a hand-written gradient, 100 warm-up and 100 draws',
    setup: async (use) => {
      const { hmc, numericTarget } = await use('sampling')
      const { add, arange, mul, toFlat } = await use('tensor')
      const { key } = await use('random')
      const scales = toFlat(add(mul(arange(10), 0.25), 0.5))
      const target = numericTarget(
        (x) => {
          let s = 0
          for (let i = 0; i < 10; i++) s -= 0.5 * ((x[i] as number) / (scales[i] as number)) ** 2
          return s
        },
        10,
        {
          grad: (x) => {
            const out = new Float64Array(10)
            for (let i = 0; i < 10; i++) out[i] = -(x[i] as number) / (scales[i] as number) ** 2
            return out
          },
        },
      )
      return () =>
        hmc(target, { key: key(0), numIntegrationSteps: 10, numChains: 1, numWarmup: 100, numDraws: 100 }).draws
    },
  },
]

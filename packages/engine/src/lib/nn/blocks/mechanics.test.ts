import { describe, expect, it } from 'vitest'
import { expectClose } from '../../../testing/close.ts'
import { minimise } from '../../../testing/optimise.ts'
import { checkPrimitive, grad, jacobian } from '../../autodiff/index.ts'
import { odeSolver } from '../../dynamics/ode/index.ts'
import { solve } from '../../numerics/linalg/index.ts'
import { key, normal, uniform } from '../../random/index.ts'
import {
  add,
  cos,
  div,
  matmul,
  mean,
  mul,
  oneHot,
  reshape,
  sliceAxis,
  square,
  stack,
  sub,
  sum,
  tensor,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import { Softplus } from '../module/activations.ts'
import { Lambda, mlp } from '../module/containers.ts'
import { HamiltonianNet, LagrangianNet, MechanicalLagrangian } from './mechanics.ts'

const q = (x: Value): Value => sliceAxis(x, -1, 0, 1)
const p = (x: Value): Value => sliceAxis(x, -1, 1, 2)
const rk4 = odeSolver('RK4', { dt: 0.02 })

/** H = p^2 / 2 - cos q, the pendulum. */
const pendulum = new Lambda(
  (x) => sub(mul(square(p(x)), 0.5), cos(q(x))),
  (s) => [...s.slice(0, -1), 1],
)

describe('Hamiltonian network', () => {
  it('the field is the symplectic gradient: (dH/dp, -dH/dq)', () => {
    const net = new HamiltonianNet(1, { energy: pendulum })
    const state = tensor([
      [0.7, -0.4],
      [1.3, 0.9],
    ])
    // dH/dq = sin q, dH/dp = p.
    expectClose(
      net.forward(state),
      tensor([
        [-0.4, -Math.sin(0.7)],
        [0.9, -Math.sin(1.3)],
      ]),
      1e-12,
    )
    const learned = new HamiltonianNet(2, { hidden: [6], key: key(0) })
    const s = normal(key(1), [3, 4])
    const field = toFlat(learned.forward(s))
    const h = 1e-6
    const energy = (row: number[]): number => toFlat(learned.energy(learned.params, [row]))[0] as number
    const rows = toFlat(s)
    for (let r = 0; r < 3; r++) {
      const x = rows.slice(r * 4, r * 4 + 4)
      const dH = x.map(
        (_, i) =>
          (energy(x.map((v, j) => (j === i ? v + h : v))) - energy(x.map((v, j) => (j === i ? v - h : v)))) / (2 * h),
      )
      expect(field[r * 4]).toBeCloseTo(dH[2] as number, 6)
      expect(field[r * 4 + 1]).toBeCloseTo(dH[3] as number, 6)
      expect(field[r * 4 + 2]).toBeCloseTo(-(dH[0] as number), 6)
      expect(field[r * 4 + 3]).toBeCloseTo(-(dH[1] as number), 6)
    }
  })

  it('conserves the learned energy along the flow, where a plain neural ODE does not', () => {
    const net = new HamiltonianNet(1, { hidden: [16, 16], key: key(2) })
    const start = tensor([[0.8, 0.3]])
    const times = Array.from({ length: 51 }, (_, i) => i * 0.1)
    const states = net.flow(net.params, start, times, rk4)
    const energies = states.map((s) => toFlat(net.energy(net.params, s))[0] as number)
    const spread = Math.max(...energies) - Math.min(...energies)
    expect(spread).toBeLessThan(1e-7)
    // The same network used directly as a field is not conservative: its "energy" changes.
    const free = mlp([2, 16, 16, 2], { activation: () => new Softplus(), key: key(2) })
    const path = rk4((_t, y) => free.forward(y), start, times)
    const e2 = path.map((s) => toFlat(net.energy(net.params, s))[0] as number)
    expect(Math.max(...e2) - Math.min(...e2)).toBeGreaterThan(1e-3)
  })

  it('learns the pendulum energy from observed derivatives, up to a constant', () => {
    const states = mul(sub(uniform(key(3), [96, 2]), 0.5), 4)
    const target = tensor(
      toFlat(states).reduce<number[][]>((rows, v, i) => {
        if (i % 2 === 0) rows.push([toFlat(states)[i + 1] as number, -Math.sin(v)])
        return rows
      }, []),
    )
    const net = new HamiltonianNet(1, { hidden: [24, 24], key: key(4) })
    const fit = minimise(net.params, (params) => mean(square(sub(net.apply(params, states), target))), 250, 0.02)
    expect(fit.losses[0] as number).toBeGreaterThan(0.2)
    expect(fit.losses.at(-1) as number).toBeLessThan(0.02)
    // H_learned - H_true is nearly constant over fresh states.
    const test = mul(sub(uniform(key(5), [40, 2]), 0.5), 3)
    const truth = toFlat(pendulum.forward(test))
    const learned = toFlat(net.energy(fit.params, test))
    const meanOf = (xs: number[]): number => xs.reduce((t, v) => t + v, 0) / xs.length
    const spreadOf = (xs: number[]): number => Math.sqrt(meanOf(xs.map((v) => (v - meanOf(xs)) ** 2)))
    const sd = spreadOf(learned.map((v, i) => v - (truth[i] as number)))
    const spread = spreadOf(truth)
    expect(sd).toBeLessThan(0.15 * spread)
  })
})

describe('Lagrangian network', () => {
  it('recovers the equations of motion from analytic Lagrangians', () => {
    // L = (qdot^2 - q^2) / 2: qddot = -q.
    const sho = new LagrangianNet(1, {
      lagrangian: new Lambda(
        (x) => mul(sub(square(p(x)), square(q(x))), 0.5),
        (s) => [...s.slice(0, -1), 1],
      ),
    })
    expectClose(
      sho.accelerations({}, [
        [0.6, 1.1],
        [-2, 0.3],
      ]),
      tensor([[-0.6], [2]]),
      1e-10,
    )
    // The pendulum L = qdot^2 / 2 + cos q: qddot = -sin q.
    const pend = new LagrangianNet(1, {
      lagrangian: new Lambda(
        (x) => sub(mul(square(p(x)), 0.5), mul(cos(q(x)), -1)),
        (s) => [...s.slice(0, -1), 1],
      ),
    })
    expectClose(pend.accelerations({}, [[0.9, 0.2]]), tensor([[-Math.sin(0.9)]]), 1e-10)
    // A position-dependent mass m(q) = 1 + q^2 gives the coupling term -m'(q) qdot^2 / (2 m) - V'(q) / m.
    const heavy = new LagrangianNet(1, {
      lagrangian: new Lambda(
        (x) => sub(mul(mul(add1(square(q(x))), square(p(x))), 0.5), mul(square(q(x)), 0.5)),
        (s) => [...s.slice(0, -1), 1],
      ),
    })
    const [qq, vv] = [0.5, 0.8]
    const m = 1 + qq * qq
    expect(toFlat(heavy.accelerations({}, [[qq, vv]]))[0]).toBeCloseTo((-qq - qq * vv * vv) / m, 10)
  })

  it('the learned Lagrangian flow follows the harmonic oscillator when given its Lagrangian', () => {
    const sho = new LagrangianNet(1, {
      lagrangian: new Lambda(
        (x) => mul(sub(square(p(x)), square(q(x))), 0.5),
        (s) => [...s.slice(0, -1), 1],
      ),
    })
    const times = [0, 1, 2, 3]
    const path = sho.flow({}, [[1, 0]], times, odeSolver('RK4', { dt: 0.01 }))
    for (const [i, t] of times.entries()) expect(toFlat(path[i] as Value)[0]).toBeCloseTo(Math.cos(t), 6)
  })

  it('has gradients through the Euler-Lagrange solve', () => {
    const net = new LagrangianNet(1, { hidden: [4], key: key(6) })
    const state = tensor([[0.3, 0.4]])
    expect(checkPrimitive((s: Value) => net.accelerations(net.params, s), [state], { rtol: 1e-4 }).failures).toEqual([])
    const layer = (net.params['lagrangian'] as Record<string, Record<string, Value>>)['2'] as Record<string, Value>
    const f = (w: Value): Value =>
      net.accelerations(
        { lagrangian: { ...(net.params['lagrangian'] as object), '2': { ...layer, weight: w } } },
        state,
      )
    expect(checkPrimitive(f, [layer['weight'] as Value], { rtol: 1e-4 }).failures).toEqual([])
  })
})

/** The accelerations as they were computed before batching: a gradient, a Jacobian of it and a solve for each row. */
function accelerationsRowByRow(net: LagrangianNet, params: Record<string, unknown>, state: Value): Value {
  const n = net.freedom
  const out: Value[] = []
  for (let r = 0; r < (state.shape[0] ?? 1); r++) {
    const x = reshape(sliceAxis(state, 0, r, r + 1), [2 * n])
    const single = (z: Value): Value => sum(net.lagrangian(params, reshape(z, [1, 2 * n])))
    const dL = (z: Value): Value => grad(single)(z) as Value
    const H = jacobian(dL)(x)
    const dLdq = sliceAxis(dL(x), 0, 0, n)
    const mixed = sliceAxis(sliceAxis(H, 0, n, 2 * n), 1, 0, n)
    const mass = sliceAxis(sliceAxis(H, 0, n, 2 * n), 1, n, 2 * n)
    const rhs = reshape(sub(dLdq, reshape(matmul(mixed, reshape(sliceAxis(x, 0, n, 2 * n), [n, 1])), [n])), [n, 1])
    out.push(reshape(solve(mass, rhs), [n]))
  }
  return stack(out, 0)
}

const col = (x: Value, i: number): Value => sliceAxis(x, -1, i, i + 1)

describe('Lagrangian network, batched', () => {
  const rows = 24
  const state = normal(key(11), [rows, 4])

  it('gives the accelerations the row-by-row computation gave, for a learned network of two degrees of freedom', () => {
    const net = new LagrangianNet(2, { hidden: [8, 8], key: key(4) })
    expectClose(net.accelerations(net.params, state), accelerationsRowByRow(net, net.params, state), 1e-8)
  })

  it('agrees with the closed form on a two-coordinate Lagrangian with a coupled, position-dependent mass', () => {
    // L = (1 + q2^2) qd1^2 / 2 + qd2^2 / 2 + qd1 qd2 / 2 - (q1^2 + q2^2) / 2: M = [[1 + q2^2, 1/2], [1/2, 1]].
    const L = new Lambda(
      (x) =>
        sub(
          add(
            add(mul(mul(add(square(col(x, 1)), 1), square(col(x, 2))), 0.5), mul(square(col(x, 3)), 0.5)),
            mul(mul(col(x, 2), col(x, 3)), 0.5),
          ),
          mul(add(square(col(x, 0)), square(col(x, 1))), 0.5),
        ),
      (s) => [...s.slice(0, -1), 1],
    )
    const net = new LagrangianNet(2, { lagrangian: L })
    const q1 = reshape(col(state, 0), [-1])
    const q2 = reshape(col(state, 1), [-1])
    const v1 = reshape(col(state, 2), [-1])
    const v2 = reshape(col(state, 3), [-1])
    // Euler-Lagrange: d/dt dL/dqd - dL/dq = 0 with dL/dqd = [(1 + q2^2) v1 + v2 / 2, v2 + v1 / 2] and
    // dL/dq = [-q1, q2 v1^2 - q2], so M qdd = b with the right-hand side below and M = [[a, 1/2], [1/2, 1]].
    const b1 = sub(mul(q1, -1), mul(mul(mul(q2, v2), v1), 2))
    const b2 = sub(mul(square(v1), q2), q2)
    const a = add(square(q2), 1)
    const det = sub(a, 0.25)
    const a1 = div(sub(b1, mul(b2, 0.5)), det)
    const a2 = div(sub(mul(a, b2), mul(b1, 0.5)), det)
    expectClose(net.accelerations({}, state), stack([a1, a2], 1), 1e-9)
  })

  it('needs a number of network evaluations that does not grow with the batch (against one set of passes per row)', () => {
    const evaluations = (batch: number, batched: boolean): number => {
      let calls = 0
      const inner = mlp([2, 6, 1], { activation: () => new Softplus(), key: key(2) })
      const counting = new Lambda(
        (x) => {
          calls += 1
          return inner.apply(inner.params, x, {})
        },
        (s) => [...s.slice(0, -1), 1],
      )
      const net = new LagrangianNet(1, { lagrangian: counting })
      const s = normal(key(3), [batch, 2])
      if (batched) net.accelerations({}, s)
      else accelerationsRowByRow(net, {}, s)
      return calls
    }
    const batched = [1, 8, 32].map((b) => evaluations(b, true))
    const rowByRow = [1, 8, 32].map((b) => evaluations(b, false))
    // Batched: the same count for any batch size (one value-and-gradient pass, then one per velocity row).
    expect(new Set(batched).size).toBe(1)
    // Row by row: proportional to the batch.
    expect(rowByRow[2]).toBe(32 * (rowByRow[0] as number))
    expect(rowByRow[1]).toBe(8 * (rowByRow[0] as number))
    // At a batch of 32 the batched computation evaluates the network a small fraction as often.
    expect((rowByRow[2] as number) / (batched[2] as number)).toBeGreaterThan(30)
  })

  it('has the energy of every row equal to the kinetic plus the potential energy of the oscillator', () => {
    const sho = new LagrangianNet(1, {
      lagrangian: new Lambda(
        (x) => mul(sub(square(p(x)), square(q(x))), 0.5),
        (s) => [...s.slice(0, -1), 1],
      ),
    })
    expectClose(
      sho.energies({}, [
        [2, 3],
        [0, 1],
      ]),
      tensor([6.5, 0.5]),
      1e-12,
    )
  })

  it('refuses a state of the wrong width or without a batch axis', () => {
    const net = new LagrangianNet(2, { hidden: [4], key: key(1) })
    expect(() => net.accelerations(net.params, normal(key(0), [3, 3]))).toThrow(/needs shape/)
    expect(() => net.accelerations(net.params, normal(key(0), [4]))).toThrow(/needs shape/)
  })
})

const add1 = (x: Value): Value => sub(x, -1)

describe('the structured mechanical Lagrangian', () => {
  const net = new MechanicalLagrangian(2, { hidden: [8], key: key(3) })
  const states = mul(normal(key(4), [5, 4]), 0.7)

  it('has a symmetric positive definite mass matrix for any input, and the Lagrangian of its definition', () => {
    const q = sliceAxis(states, -1, 0, 2)
    const v = sliceAxis(states, -1, 2, 4)
    const mass = net.massMatrix(net.params, q)
    expect(mass.shape).toEqual([5, 2, 2])
    const m = toFlat(mass)
    for (let b = 0; b < 5; b++) {
      const [a, c, d, e] = [m[b * 4], m[b * 4 + 1], m[b * 4 + 2], m[b * 4 + 3]] as number[]
      expect(Math.abs((c as number) - (d as number))).toBeLessThan(1e-14)
      // A 2 x 2 symmetric matrix is positive definite when its trace and determinant are, and its eigenvalues exceed minMass.
      const trace = (a as number) + (e as number)
      const det = (a as number) * (e as number) - (c as number) * (d as number)
      expect(det).toBeGreaterThan(net.minMass * net.minMass)
      expect(trace).toBeGreaterThan(2 * net.minMass)
    }
    const kinetic = mul(sum(mul(v, reshape(matmul(mass, reshape(v, [5, 2, 1])), [5, 2])), -1), 0.5)
    const want = sub(kinetic, net.potential(net.params, q))
    expectClose(reshape(net.forward(states), [-1]), want, 1e-12)
  })

  it('has the accelerations of the one-dimensional closed form: -(m q-derivative v^2 / 2 + dV/dq) / m', () => {
    const one = new MechanicalLagrangian(1, { hidden: [6], key: key(5) })
    const lag = new LagrangianNet(1, { lagrangian: one })
    const s = tensor([
      [0.4, 0.9],
      [-0.3, -0.5],
      [1.1, 0.2],
    ])
    const got = toFlat(lag.accelerations({ lagrangian: one.params }, s))
    const mass = (qq: Value): Value => reshape(one.massMatrix(one.params, qq), [-1])
    const potential = (qq: Value): Value => one.potential(one.params, qq)
    for (let b = 0; b < 3; b++) {
      const q0 = tensor([[toFlat(s)[2 * b] as number]])
      const v0 = toFlat(s)[2 * b + 1] as number
      const m = toFlat(mass(q0))[0] as number
      const dm = toFlat(grad((x: Value) => sum(mass(x)))(q0))[0] as number
      const dv = toFlat(grad((x: Value) => sum(potential(x)))(q0))[0] as number
      expect(got[b]).toBeCloseTo(-(0.5 * dm * v0 * v0 + dv) / m, 9)
    }
  })

  it('is selected by the mechanical option of LagrangianNet, whose energy is kinetic plus potential and is conserved along the flow', () => {
    const lag = new LagrangianNet(2, { mechanical: { hidden: [8], minMass: 0.05 }, key: key(6) })
    const inner = lag.part<MechanicalLagrangian>('lagrangian')
    expect(inner).toBeInstanceOf(MechanicalLagrangian)
    expect(inner.minMass).toBe(0.05)
    const start = tensor([[0.3, -0.2, 0.4, 0.1]])
    const energy = (s: Value): number => toFlat(lag.energies(lag.params, s))[0] as number
    const q = sliceAxis(start, -1, 0, 2)
    const v = sliceAxis(start, -1, 2, 4)
    const kinetic = sum(mul(v, reshape(matmul(inner.massMatrix(inner.params, q), reshape(v, [1, 2, 1])), [1, 2])))
    expect(energy(start)).toBeCloseTo(
      0.5 * (toFlat(kinetic)[0] as number) + (toFlat(inner.potential(inner.params, q))[0] as number),
      10,
    )
    const path = lag.flow(lag.params, start, [0, 0.25, 0.5, 0.75, 1], odeSolver('RK4', { dt: 0.01 }))
    for (const s of path) expect(Math.abs(energy(s) - energy(start))).toBeLessThan(1e-5)
    // The state moved: the check is not satisfied by a field that is zero.
    expect(Math.abs((toFlat(path[4] as Value)[0] as number) - 0.3)).toBeGreaterThan(1e-3)
  })

  it('has gradients in its parameters through the second derivatives, equal to finite differences', () => {
    const lag = new LagrangianNet(2, { mechanical: { hidden: [4] }, key: key(7) })
    type Top = { potential: { '0': { weight: Value } } }
    const top = lag.params['lagrangian'] as unknown as Top
    const w0 = top.potential['0'].weight
    const loss = (w: Value): Value => {
      const potential = { ...top.potential, '0': { ...top.potential['0'], weight: w } }
      return sum(square(lag.accelerations({ lagrangian: { ...top, potential } }, states)))
    }
    const g = toFlat(grad(loss)(w0))
    const step = 1e-6
    const e0 = reshape(oneHot(tensor([0]), toFlat(w0).length), w0.shape)
    const bumped = (sign: number): Value => add(w0, mul(e0, sign * step))
    const fd = (toFlat(loss(bumped(1)))[0] as number) - (toFlat(loss(bumped(-1)))[0] as number)
    expect(g[0]).toBeCloseTo(fd / (2 * step), 4)
    expect(g.some((v) => Math.abs(v) > 1e-8)).toBe(true)
  })
})

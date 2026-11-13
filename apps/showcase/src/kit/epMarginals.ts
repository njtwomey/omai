import { epRoute } from 'omai-engine/probprog/inference'
import { session } from 'omai-engine/trace'

/** Run the declared model through omai's EP engine and expose its actual posterior marginals. */
export function epMarginals(bound: Parameters<typeof epRoute>[0]) {
  const route = epRoute(bound)
  if (route.via !== 'ep') throw new Error(`No EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 200, config: { tol: 1e-9 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no posterior')
  return { posterior, converged: run.status === 'converged', sweeps: run.t }
}

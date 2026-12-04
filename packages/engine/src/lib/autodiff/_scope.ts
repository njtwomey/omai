// The arena scope of the transforms that finish before they return. A transform opens an arena (`tensor/arena.ts`) only when
// no other transform is running: one called inside a `vjp` or a `linearize`, whose pullback or tangent function runs
// later, computes on the heap, because its result flows on into a trace that is still live. A transform inside an open
// arena shares it (`hessian` is a `jvp` over a `grad`; `vmap(grad(f))` is two scopes), and only the outermost call copies out.
import { type ArenaOptions, inArena } from '../tensor/index.ts'
import { transformDepth } from './_level.ts'

/** Run `fn`, a whole transform call, inside an arena when none of the transforms is running. */
export function scoped<T>(fn: () => T, options?: ArenaOptions): T {
  return transformDepth() === 0 ? inArena(fn, options) : fn()
}

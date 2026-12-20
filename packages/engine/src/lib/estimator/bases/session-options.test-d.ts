// The session options of every base are trace's, less what the base sets itself: when trace's `session` gains an
// option, a base that neither takes it (to pass it on) nor lists it as its own fails here.
import { describe, expectTypeOf, it } from 'vitest'
import type { AgentMethod, AgentPath } from '../../agents/agent-base.ts'
import type { Json } from '../../base/index.ts'
import type { TrainerEstimator } from '../../nn/trainer/trainer.ts'
import type { Config, SessionOptions } from '../../trace/index.ts'
import type { FitOptions, FittedFacts, Verbs } from '../estimator.ts'
import type { oneCallSession } from './_one-call.ts'
import type { IterativeEstimator, IterativeSessionOptions } from './iterative.ts'
import {
  type BaseOwnedSessionOption,
  type FitOnlyOption,
  type PassedSessionOptions,
  passedSessionOptions,
} from './session-verbs.ts'

type TraceOption = keyof SessionOptions<unknown, Config>

/** The options of trace's session that options of a base neither take nor list as the base's own. */
type Dropped<O> = Exclude<TraceOption, keyof O | BaseOwnedSessionOption>

/** The options of a base's `session(data, options)`, from its signature. */
type OptionsOf<F extends (...args: never[]) => unknown> = NonNullable<Parameters<F>[1]>

/** The options of an agent method's `session(options)`. */
type AgentOptions = NonNullable<Parameters<AgentMethod<object, unknown, unknown, unknown>['session']>[0]>

describe('the session options of every base', () => {
  it('take every option of trace session but the configuration and the data card', () => {
    expectTypeOf<BaseOwnedSessionOption>().toEqualTypeOf<'config' | 'data'>()
    // Options listed by hand, as the bases had them, drop the rest (checkpointEvery, start, timing, ...).
    expectTypeOf<Dropped<{ readonly steps?: number; readonly past?: boolean }>>().not.toEqualTypeOf<never>()
    expectTypeOf<Dropped<IterativeSessionOptions>>().toEqualTypeOf<never>()
    expectTypeOf<
      Dropped<OptionsOf<IterativeEstimator<object, unknown, Json, Verbs & FittedFacts>['session']>>
    >().toEqualTypeOf<never>()
    expectTypeOf<Dropped<OptionsOf<TrainerEstimator<object>['session']>>>().toEqualTypeOf<never>()
    expectTypeOf<Dropped<AgentOptions>>().toEqualTypeOf<never>()
    expectTypeOf<Dropped<Parameters<typeof oneCallSession>[2]>>().toEqualTypeOf<never>()
  })

  it("take them with trace's own types", () => {
    type Passed = Exclude<TraceOption, BaseOwnedSessionOption>
    expectTypeOf<Pick<IterativeSessionOptions, Passed>>().toEqualTypeOf<PassedSessionOptions>()
    expectTypeOf<Pick<AgentOptions, Passed>>().toEqualTypeOf<PassedSessionOptions<unknown, AgentPath>>()
  })

  it('refuse what a base sets itself', () => {
    // @ts-expect-error the configuration is the estimator's hyperparameters
    const configured: IterativeSessionOptions = { config: {} }
    expectTypeOf(configured).not.toBeAny()
  })

  it('pass on all but the fit options a base reads itself', () => {
    expectTypeOf<FitOnlyOption>().toEqualTypeOf<'ctx' | 'explain' | 'member' | 'members' | 'validation'>()
    expectTypeOf<Exclude<keyof FitOptions, FitOnlyOption | TraceOption>>().toEqualTypeOf<never>()
    expectTypeOf(passedSessionOptions<unknown, string>).returns.toEqualTypeOf<PassedSessionOptions>()
  })
})

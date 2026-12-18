/**
 * What a typed channel holds, described at run time and as a TypeScript type: a tensor with its dtype and a name for
 * every axis, a number, a flag, a string, a list, a map from any names, a record of these, one of two records, plain
 * data of any shape, a value that may be `null`, or the enclosing record again (the children of a tree node). `ValueTypeFor<T>` is the description a type `T` requires, so a
 * description that does not fit its type does not compile, and `valueProblem` checks a value against a description
 * at run time (a value read back from a saved tape, for one).
 *
 * A model writes its channels once, as an interface from name to type and a `ChannelTable` of it. A channel written
 * at most once per step is a `Stepped` series when it is read back.
 *
 * @index structure Value types of typed channels, and the check of a value.
 */

import type { Json, MetricDirection } from '../base/index.ts'
import { type DType, isTensor, type Tensor } from '../tensor/index.ts'
import type { TensorRole } from './events.ts'
import type { MetricQuantity } from './schema.ts'

/** A tensor of one dtype, with a name (or a fixed size) for every axis. */
export interface TensorType<D extends DType = DType> {
  readonly kind: 'tensor'
  readonly dtype: D
  /** One per axis: a name, the same size wherever it appears in one record, or a fixed size. `['...']`: any shape. */
  readonly dims: readonly (string | number)[]
  readonly description: string
}

/** A lone number. */
export interface NumberType<D extends 'int32' | 'float64' = 'int32' | 'float64'> {
  readonly kind: 'number'
  readonly dtype: D
  readonly description: string
}

/** A lone boolean. */
export interface BooleanType {
  readonly kind: 'boolean'
  readonly description: string
}

/** A lone string: a name from a small set (what happened), not free text. */
export interface TextType {
  readonly kind: 'text'
  readonly description: string
}

declare const fieldNames: unique symbol

/** A record with a type per field, whatever the fields. */
export interface AnyRecordType {
  readonly kind: 'record'
  readonly fields: Readonly<Record<string, ValueType>>
  readonly description: string
}

/** A record with a type per field. The second parameter is the names of the fields, compared exactly. */
export interface RecordType<F = Readonly<Record<string, ValueType>>, N = keyof F> {
  readonly kind: 'record'
  readonly fields: F
  readonly description: string
  /** Never set: it makes a description with a field too many, or one too few, a compile error. */
  readonly [fieldNames]?: (name: N) => N
}

/** One of two records, told apart by a boolean field. */
export interface EitherType<G extends string = string, A = AnyRecordType, B = AnyRecordType> {
  readonly kind: 'either'
  /** The boolean field that says which record it is. */
  readonly tag: G
  readonly whenTrue: A
  readonly whenFalse: B
  readonly description: string
}

/** A plain array of one type, of any length (what a tape holds as a list, not as a tensor). */
export interface ListType<V = ValueType> {
  readonly kind: 'list'
  readonly of: V
  readonly description: string
}

/** A value of one type under each of any number of names (one per latent site, one per parameter). */
export interface MapType<V = ValueType> {
  readonly kind: 'map'
  readonly of: V
  readonly description: string
}

/** Plain data of any shape: a payload whose fields differ from one value to the next. */
export interface JsonType {
  readonly kind: 'json'
  readonly description: string
}

/** A value that may be `null`. */
export interface NullableType<V = ValueType> {
  readonly kind: 'nullable'
  readonly of: V
  readonly description: string
}

/** A record field that may be absent. */
export interface OptionalType<V = ValueType> {
  readonly kind: 'optional'
  readonly of: V
}

/** The whole value again: the children of a tree node, inside its record. */
export interface SelfType {
  readonly kind: 'self'
}

/** The run-time description of a value: what a channel holds, as plain data. */
export type ValueType =
  | TensorType
  | NumberType
  | BooleanType
  | TextType
  | AnyRecordType
  | EitherType
  | ListType
  | MapType
  | JsonType
  | NullableType
  | OptionalType
  | SelfType

/**
 * A channel written at many steps, as it is read back: the steps, and the values in the same order (a tensor `[steps]`
 * for a number or a flag per step, a list otherwise). What an algorithm writes is one value.
 */
export interface Stepped<V> {
  readonly kind: 'series'
  readonly steps: Tensor<'int32'>
  readonly values: V
}

/** What an algorithm writes to a channel read as `T`: one value of a `Stepped` series, otherwise `T` itself. */
export type Written<T> =
  T extends Stepped<infer V>
    ? V extends Tensor<'bool'>
      ? boolean
      : V extends Tensor<'int32' | 'float64'>
        ? number
        : V extends readonly (infer W)[]
          ? W
          : never
    : T

type IsUnion<T, U = T> = T extends unknown ? ([U] extends [T] ? false : true) : never

/** The boolean field that tells the two members of a union of records apart. */
type TagOf<T, F = keyof T> = F extends keyof T & string
  ? [T[F]] extends [boolean]
    ? boolean extends T[F]
      ? F
      : never
    : never
  : never

type RecordFor<T, R> = RecordType<{
  readonly [F in keyof T]-?: Record<never, never> extends Pick<T, F>
    ? OptionalType<NullableFor<Exclude<T[F], undefined>, R>>
    : NullableFor<T[F], R>
}>

type NullableFor<T, R> = null extends T ? NullableType<InnerFor<Exclude<T, null>, R>> : InnerFor<T, R>

type InnerFor<T, R> = [T] extends [R] ? ([R] extends [T] ? SelfType : BodyFor<T, R>) : BodyFor<T, R>

type BodyFor<T, R> = [T] extends [boolean]
  ? BooleanType
  : [T] extends [number]
    ? NumberType
    : [T] extends [string]
      ? TextType
      : [T] extends [Tensor<infer D>]
        ? TensorType<D>
        : [T] extends [readonly (infer W)[]]
          ? ListType<NullableFor<W, R>>
          : string extends keyof T
            ? MapType<ValueTypeFor<T[keyof T]>>
            : IsUnion<T> extends true
              ? EitherType<
                  TagOf<T>,
                  RecordFor<Extract<T, Readonly<Record<TagOf<T>, true>>>, R>,
                  RecordFor<Extract<T, Readonly<Record<TagOf<T>, false>>>, R>
                >
              : RecordFor<T, R>

/**
 * The description a written type `T` requires: a tensor of its dtype, a number, a record with every field (and no
 * other), and `self` where a field has the type of the whole.
 */
export type ValueTypeFor<T> = [Json] extends [T]
  ? JsonType
  : null extends T
    ? NullableType<BodyFor<Exclude<T, null>, Exclude<T, null>>>
    : BodyFor<T, T>

/**
 * The description a series needs: that of one written value. A flag per step is read back as a boolean tensor, so it is
 * declared {@link FlagSteps} and no description fits a list of booleans.
 */
export type ChannelTypeFor<T> =
  // Asked of `T` whole: a union (a value that may be `null`) is one type, not one channel per member.
  [T] extends [Stepped<infer V>]
    ? V extends Tensor<'bool'>
      ? BooleanType
      : V extends Tensor<infer D extends 'int32' | 'float64'>
        ? NumberType<D>
        : V extends readonly (infer W)[]
          ? [W] extends [boolean]
            ? never
            : ValueTypeFor<W>
          : never
    : ValueTypeFor<T>

/** The builders of {@link ValueType}s. */
export interface ValueTypeBuilders {
  /** A tensor of indices or counts. */
  int32(dims: readonly (string | number)[], description?: string): TensorType<'int32'>
  /** A tensor of distances, probabilities or thresholds. */
  float64(dims: readonly (string | number)[], description?: string): TensorType<'float64'>
  /** A tensor of yes and no. */
  bool(dims: readonly (string | number)[], description?: string): TensorType<'bool'>
  /** A lone whole number. */
  integer(description?: string): NumberType<'int32'>
  /** A lone real number. */
  real(description?: string): NumberType<'float64'>
  /** A lone boolean. */
  flag(description?: string): BooleanType
  /** A lone string. */
  text(description?: string): TextType
  /** A plain array of one type. */
  list<V extends ValueType>(of: V, description?: string): ListType<V>
  /** One type under each of any names. */
  map<V extends ValueType>(of: V, description?: string): MapType<V>
  /** Plain data of any shape. */
  json(description?: string): JsonType
  /** A record with a type per field. */
  record<F extends Readonly<Record<string, ValueType>>>(fields: F, description?: string): RecordType<F>
  /** One of two records, told apart by the boolean field `tag`. */
  either<G extends string, A extends AnyRecordType, B extends AnyRecordType>(
    tag: G,
    whenTrue: A,
    whenFalse: B,
    description?: string,
  ): EitherType<G, A, B>
  /** A value that may be `null`. */
  nullable<V extends ValueType>(of: V, description?: string): NullableType<V>
  /** A record field that may be absent. */
  optional<V extends ValueType>(of: V): OptionalType<V>
  /** The whole value again, from inside its record. */
  self(): SelfType
}

const tensorType = <D extends DType>(
  dtype: D,
  dims: readonly (string | number)[],
  description: string,
): TensorType<D> => ({ kind: 'tensor', dtype, dims, description })

/**
 * The builders of value types.
 *
 * @index table Builders of the value types of channels.
 * @example
 * ```ts
 * import { valueTypes } from 'omai-engine/trace'
 * valueTypes.int32(['queries', 'k']).dims // => ['queries', 'k']
 * valueTypes.record({ node: valueTypes.integer() }).kind // => 'record'
 * ```
 */
export const valueTypes: ValueTypeBuilders = {
  int32: (dims, description = '') => tensorType('int32', dims, description),
  float64: (dims, description = '') => tensorType('float64', dims, description),
  bool: (dims, description = '') => tensorType('bool', dims, description),
  integer: (description = '') => ({ kind: 'number', dtype: 'int32', description }),
  real: (description = '') => ({ kind: 'number', dtype: 'float64', description }),
  flag: (description = '') => ({ kind: 'boolean', description }),
  text: (description = '') => ({ kind: 'text', description }),
  list: (of, description = '') => ({ kind: 'list', of, description }),
  map: (of, description = '') => ({ kind: 'map', of, description }),
  json: (description = '') => ({ kind: 'json', description }),
  record: (fields, description = '') => ({ kind: 'record', fields, description }),
  either: (tag, whenTrue, whenFalse, description = '') => ({ kind: 'either', tag, whenTrue, whenFalse, description }),
  nullable: (of, description) => ({
    kind: 'nullable',
    of,
    description: description ?? ('description' in of ? of.description : ''),
  }),
  optional: (of) => ({ kind: 'optional', of }),
  self: () => ({ kind: 'self' }),
}

declare const declares: unique symbol

/** One channel of a model: what it holds, and whether it is written once or at many steps. */
export interface ChannelDecl<T = unknown> {
  readonly written: 'once' | 'perStep'
  readonly description: string
  /** The description of one written value. */
  readonly type: ValueType
  /** For a number per step: whether lower or higher is better. */
  readonly direction?: MetricDirection
  /** When only some configurations write it: which. Otherwise every run that switches it on has it. */
  readonly when?: string
  /** For a number per step: what it is, where it is exactly one of the {@link MetricQuantity} set. */
  readonly quantity?: MetricQuantity
  /** For a number per step: its unit. */
  readonly unit?: string
  /** For a tensor: its role on the tape (default `output`). */
  readonly role?: TensorRole
  /** Never set: it carries the type the channel is read as. */
  readonly [declares]?: T
}

/** The declaration a channel read as `T` requires. */
export type ChannelFor<T> = ChannelDecl<T> & {
  readonly written: T extends Stepped<unknown> ? 'perStep' : 'once'
  readonly type: ChannelTypeFor<T>
}

/** The channels of a model, from the interface `V` of what each is read as. */
export type ChannelTable<V> = { readonly [N in keyof V]: ChannelFor<V[N]> }

/**
 * A channel written once (once per fit, or once per query).
 *
 * @param description - What it holds.
 * @param type - The type of its value.
 * @returns The declaration.
 * @example
 * ```ts
 * import { onceChannel, valueTypes } from 'omai-engine/trace'
 * onceChannel('votes per class', valueTypes.float64(['queries', 'classes'])).written // => 'once'
 * ```
 */
export function onceChannel<W extends ValueType>(
  description: string,
  type: W,
): { readonly written: 'once'; readonly description: string; readonly type: W } {
  return { written: 'once', description, type }
}

/**
 * A channel written at many steps, read back as a `Stepped` series.
 *
 * @param description - What one value holds.
 * @param type - The type of one value.
 * @param direction - For a number: whether lower or higher is better.
 * @param quantity - For a number: what it is, where it is exactly one of the {@link MetricQuantity} set.
 * @returns The declaration.
 * @example
 * ```ts
 * import { stepChannel, valueTypes } from 'omai-engine/trace'
 * stepChannel('leaves so far', valueTypes.integer()).written // => 'perStep'
 * stepChannel('the loss', valueTypes.real(), 'lower', 'objective').quantity // => 'objective'
 * ```
 */
export function stepChannel<W extends ValueType>(
  description: string,
  type: W,
  direction?: MetricDirection,
  quantity?: MetricQuantity,
): {
  readonly written: 'perStep'
  readonly description: string
  readonly type: W
  readonly direction?: MetricDirection
  readonly quantity?: MetricQuantity
} {
  return {
    written: 'perStep',
    description,
    type,
    ...(direction === undefined ? {} : { direction }),
    ...(quantity === undefined ? {} : { quantity }),
  }
}

/**
 * A channel that only some configurations write (a solver with a learning rate, one variant of a model). Its series is
 * empty under the others, the listing says when it is written, and the audit of declared against emitted knows.
 *
 * @param when - Which configurations write it, as the listing shows it.
 * @param channel - The channel.
 * @returns The declaration with its condition.
 * @example
 * ```ts
 * import { onlyWhen, stepChannel, valueTypes } from 'omai-engine/trace'
 * onlyWhen('the gradient solver', stepChannel('learning rate', valueTypes.real())).when // => 'the gradient solver'
 * ```
 */
export function onlyWhen<C extends ChannelDecl>(when: string, channel: C): C & { readonly when: string } {
  return { ...channel, when }
}

/**
 * A tensor channel with its role on the tape: a parameter, a gradient, a state, an activation (the default is an output).
 *
 * @param role - The role.
 * @param channel - The channel.
 * @returns The declaration with its role.
 * @example
 * ```ts
 * import { stepChannels, withRole } from 'omai-engine/trace'
 * withRole('param', stepChannels.float64('the weights', 'features')).role // => 'param'
 * ```
 */
export function withRole<C extends ChannelDecl>(role: TensorRole, channel: C): C & { readonly role: TensorRole } {
  return { ...channel, role }
}

/**
 * A number channel with its unit.
 *
 * @param unit - The unit.
 * @param channel - The channel.
 * @returns The declaration with its unit.
 * @example
 * ```ts
 * import { stepChannels, withUnit } from 'omai-engine/trace'
 * withUnit('s', stepChannels.real('the time')).unit // => 's'
 * ```
 */
export function withUnit<C extends ChannelDecl>(unit: string, channel: C): C & { readonly unit: string } {
  return { ...channel, unit }
}

/** A real number written at each step. */
export type RealSteps = Stepped<Tensor<'float64'>>

/** A whole number written at each step. */
export type CountSteps = Stepped<Tensor<'int32'>>

/** A flag written at each step. */
export type FlagSteps = Stepped<Tensor<'bool'>>

/** A tensor written at each step. */
export type TensorSteps<D extends DType = 'float64'> = Stepped<readonly Tensor<D>[]>

/** The declaration of a channel written at every step, with values of type `W`. */
export type StepDecl<W extends ValueType> = ReturnType<typeof stepChannel<W>>

/** The builders of {@link stepChannels}. */
export interface StepChannelBuilders {
  /** A real number at each step ({@link RealSteps}); the quantity it is, where it is exactly one. */
  real(description: string, direction?: MetricDirection, quantity?: MetricQuantity): StepDecl<NumberType<'float64'>>
  /** A whole number at each step ({@link CountSteps}); the quantity it is, where it is exactly one. */
  integer(description: string, direction?: MetricDirection, quantity?: MetricQuantity): StepDecl<NumberType<'int32'>>
  /** A yes or no at each step ({@link FlagSteps}). */
  flag(description: string): StepDecl<BooleanType>
  /** A float64 tensor with the named axes at each step ({@link TensorSteps}). */
  float64(description: string, ...axes: string[]): StepDecl<TensorType<'float64'>>
  /** An int32 tensor (indices, labels, counts) with the named axes at each step. */
  int32(description: string, ...axes: string[]): StepDecl<TensorType<'int32'>>
  /** A boolean tensor with the named axes at each step. */
  bool(description: string, ...axes: string[]): StepDecl<TensorType<'bool'>>
}

/**
 * The declarations of what a fit writes at every step, one builder per kind of value: {@link stepChannel} with its
 * value type filled in.
 *
 * @example
 * ```ts
 * import { stepChannels } from 'omai-engine/trace'
 * stepChannels.int32('the cluster of each row', 'rows').type.dtype // => 'int32'
 * stepChannels.real('the loss', 'lower').direction // => 'lower'
 * ```
 */
export const stepChannels: StepChannelBuilders = {
  real: (description, direction, quantity) => stepChannel(description, valueTypes.real(), direction, quantity),
  integer: (description, direction, quantity) => stepChannel(description, valueTypes.integer(), direction, quantity),
  flag: (description) => stepChannel(description, valueTypes.flag()),
  float64: (description, ...axes) => stepChannel(description, valueTypes.float64(axes)),
  int32: (description, ...axes) => stepChannel(description, valueTypes.int32(axes)),
  bool: (description, ...axes) => stepChannel(description, valueTypes.bool(axes)),
}

/**
 * Whether a value type holds a tensor anywhere, so a value of it needs the tensor codec to go on a tape.
 *
 * @param type - The value type.
 * @returns `true` when a tensor is part of it.
 * @example
 * ```ts
 * import { holdsTensors, valueTypes } from 'omai-engine/trace'
 * holdsTensors(valueTypes.nullable(valueTypes.int32(['n']))) // => true
 * ```
 */
export function holdsTensors(type: ValueType): boolean {
  switch (type.kind) {
    case 'tensor':
      return true
    case 'record':
      return Object.values(type.fields).some(holdsTensors)
    case 'either':
      return holdsTensors(type.whenTrue) || holdsTensors(type.whenFalse)
    case 'list':
    case 'map':
    case 'nullable':
    case 'optional':
      return holdsTensors(type.of)
    default:
      return false
  }
}

const describe = (value: unknown): string =>
  value === null ? 'null' : Array.isArray(value) ? 'an array' : isTensor(value) ? 'a tensor' : typeof value

interface Scope {
  readonly record: AnyRecordType | EitherType | undefined
  readonly sizes: Map<string, number>
}

function check(type: ValueType, value: unknown, at: string, scope: Scope): string | undefined {
  switch (type.kind) {
    case 'tensor': {
      if (!isTensor(value)) return `${at}: expected a ${type.dtype} tensor, got ${describe(value)}`
      if (value.dtype !== type.dtype) return `${at}: expected dtype ${type.dtype}, got ${value.dtype}`
      if (type.dims.length === 1 && type.dims[0] === '...') return undefined
      if (value.shape.length !== type.dims.length)
        return `${at}: expected rank ${type.dims.length} [${type.dims.join(', ')}], got shape [${value.shape.join(', ')}]`
      for (const [axis, dim] of type.dims.entries()) {
        const size = value.shape[axis] as number
        if (typeof dim === 'number') {
          if (size !== dim) return `${at}: expected size ${dim} on axis ${axis}, got ${size}`
          continue
        }
        const seen = scope.sizes.get(dim)
        if (seen === undefined) scope.sizes.set(dim, size)
        else if (seen !== size) return `${at}: dimension '${dim}' is ${size} here and ${seen} elsewhere in the record`
      }
      return undefined
    }
    case 'json':
      return value === undefined || typeof value === 'function'
        ? `${at}: expected data, got ${describe(value)}`
        : undefined
    case 'number':
      if (typeof value !== 'number') return `${at}: expected a number, got ${describe(value)}`
      return type.dtype === 'int32' && !Number.isInteger(value)
        ? `${at}: expected a whole number, got ${value}`
        : undefined
    case 'boolean':
      return typeof value === 'boolean' ? undefined : `${at}: expected a boolean, got ${describe(value)}`
    case 'text':
      return typeof value === 'string' ? undefined : `${at}: expected a string, got ${describe(value)}`
    case 'list': {
      if (!Array.isArray(value)) return `${at}: expected a list, got ${describe(value)}`
      for (const [i, item] of value.entries()) {
        // Each item is its own scope for named sizes, as a nested record of the same type is.
        const problem = check(type.of, item, `${at}[${i}]`, { record: scope.record, sizes: new Map(scope.sizes) })
        if (problem !== undefined) return problem
      }
      return undefined
    }
    case 'map': {
      if (typeof value !== 'object' || value === null || Array.isArray(value) || isTensor(value))
        return `${at}: expected a map, got ${describe(value)}`
      for (const [name, item] of Object.entries(value)) {
        const problem = check(type.of, item, `${at}.${name}`, { record: scope.record, sizes: new Map(scope.sizes) })
        if (problem !== undefined) return problem
      }
      return undefined
    }
    case 'nullable':
      return value === null ? undefined : check(type.of, value, at, scope)
    case 'optional':
      return value === undefined ? undefined : check(type.of, value, at, scope)
    case 'self':
      return scope.record === undefined
        ? `${at}: 'self' outside a record`
        : check(scope.record, value, at, { record: scope.record, sizes: new Map() })
    case 'either': {
      if (typeof value !== 'object' || value === null) return `${at}: expected a record, got ${describe(value)}`
      const tag = (value as Readonly<Record<string, unknown>>)[type.tag]
      if (typeof tag !== 'boolean') return `${at}.${type.tag}: expected a boolean, got ${describe(tag)}`
      return checkFields(tag ? type.whenTrue : type.whenFalse, value, at, { record: type, sizes: scope.sizes })
    }
    case 'record':
      return checkFields(type, value, at, { record: scope.record ?? type, sizes: scope.sizes })
  }
}

function checkFields(type: AnyRecordType, value: unknown, at: string, scope: Scope): string | undefined {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || isTensor(value))
    return `${at}: expected a record, got ${describe(value)}`
  const given = value as Readonly<Record<string, unknown>>
  for (const [field, of] of Object.entries(type.fields)) {
    if (of.kind !== 'optional' && !(field in given)) return `${at}: the field '${field}' is missing`
    const problem = check(of, given[field], `${at}.${field}`, scope)
    if (problem !== undefined) return problem
  }
  const extra = Object.keys(given).find((field) => !(field in type.fields))
  return extra === undefined ? undefined : `${at}: the field '${extra}' is not declared`
}

/**
 * What is wrong with a value for a value type, or `undefined` when it fits: dtype, rank, fixed sizes, named dimensions
 * (one size within a record; a nested record of the same type starts afresh), every field and no other.
 *
 * @param type - The value type.
 * @param value - The value.
 * @param at - How to name the value in the message.
 * @returns The first problem, in words.
 * @example
 * ```ts
 * import { valueProblem, valueTypes } from 'omai-engine/trace'
 * import { tensor } from 'omai-engine/tensor'
 * valueProblem(valueTypes.int32(['n']), tensor([0.5]), 'rows') // => 'rows: expected dtype int32, got float64'
 * ```
 */
export function valueProblem(type: ValueType, value: unknown, at = 'value'): string | undefined {
  return check(type, value, at, { record: undefined, sizes: new Map() })
}

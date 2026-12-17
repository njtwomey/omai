// Reading a flat `[states * actions]` table: shared by the tables of `rl` and the tabular agents of `agents`.

/** Row `s` of a flat `[nStates * nActions]` table (a view). */
export function row(table: Float64Array, s: number, nA: number): Float64Array {
  return table.subarray(s * nA, (s + 1) * nA)
}

/** A flat `[rows * cols]` table as nested rows. */
export function nested(table: ArrayLike<number>, rows: number, cols: number): number[][] {
  return Array.from({ length: rows }, (_, i) => Array.from({ length: cols }, (_, j) => table[i * cols + j] ?? 0))
}

// The sequences the edit-distance family compares: a string (by code point) or an array of tokens. Shared by
// `similarity.ts` and `dp-tables.ts`; not re-exported (the type is re-exported by `similarity.ts`). They live in
// base/edit-distance.ts with the Levenshtein distance.

export { type Sequence, sequenceElements as elements } from '../base/edit-distance.ts'

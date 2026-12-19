// Private: the solver slot of the estimators of this folder whose fit minimises a smooth objective, with the closed
// form as one more way to reach the same optimum. The helper lives in `optim/slot.ts`, shared by every folder; this file
// re-exports the parts the folder's estimators import.
export { infNorm } from '../optim/minimize/objective.ts'
export {
  newtonAt,
  problemOf,
  type SlotState,
  type SlottedSpec,
  type Smooth,
  type SolverChoice,
  slotted,
} from '../optim/slot.ts'

export const knots = [-1, 0, 1] as const
export const splineFeatures = (value: number) => [1, value, ...knots.map(knot => .35 * Math.max(0, value - knot))]

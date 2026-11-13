import * as React from 'react'
import { RadioGroup as RadioGroupPrimitive } from 'radix-ui'
import { clsx } from 'clsx'

export function RadioGroup({ className, ...props }: React.ComponentProps<typeof RadioGroupPrimitive.Root>) {
  return <RadioGroupPrimitive.Root data-slot="radio-group" className={clsx('shadcn-radio-group', className)} {...props} />
}
export function RadioGroupItem({ className, ...props }: React.ComponentProps<typeof RadioGroupPrimitive.Item>) {
  return <RadioGroupPrimitive.Item data-slot="radio-group-item" className={clsx('shadcn-radio-item', className)} {...props} />
}

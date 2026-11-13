import * as React from 'react'
import { Dialog as Primitive } from 'radix-ui'

const Dialog = Primitive.Root
const DialogTrigger = Primitive.Trigger
const DialogTitle = Primitive.Title
const DialogDescription = Primitive.Description

function DialogContent({ className = '', children, ...props }: React.ComponentProps<typeof Primitive.Content>) {
  return <Primitive.Portal><Primitive.Overlay className="shadcn-dialog-overlay"/><Primitive.Content className={`shadcn-dialog-content ${className}`} {...props}>{children}</Primitive.Content></Primitive.Portal>
}

function DialogClose({ children, ...props }: React.ComponentProps<typeof Primitive.Close>) {
  return <Primitive.Close className="shadcn-dialog-close" {...props}>{children ?? 'Close ×'}</Primitive.Close>
}

export { Dialog, DialogTrigger, DialogTitle, DialogDescription, DialogContent, DialogClose }

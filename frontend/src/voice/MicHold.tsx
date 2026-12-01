// vendored voice module — canonical: speech/client/frontend/MicHold.tsx (agent-standard/voice.md); re-copy, never edit
import { useEffect, useRef, type ReactNode } from 'react'

/** How long a still press must last to count as a hold. */
export const MIC_HOLD_MS = 500
/** How far the pointer may drift before the press stops being a hold. */
const MIC_HOLD_SLOP_PX = 6

export interface MicHoldProps {
  /** A MIC_HOLD_MS still hold on the mic: the host flips spoken replies. */
  onHold: () => void
  /** Spoken replies are off. Adds `<className>--muted`, which the host styles
   * as a small muted mark on the mic. */
  muted: boolean
  /** The host's class for the wrapper; style it `display: contents` so the
   * mic and its error line stay direct children of the host's layout. */
  className: string
  /** The vendored `MicButton`, which this wraps rather than edits. */
  children: ReactNode
}

/**
 * Hold the mic to flip spoken replies — the mute a long hands-free session
 * wants without opening a menu. The host's menu switch stays the accessible
 * path to the same setting.
 *
 * The gesture lives on this wrapper, not in `MicButton`: pointer events bubble
 * up to it, and a capture-phase click handler swallows the click a hold's
 * release produces before it reaches the mic's own tap (start/stop a voice
 * session). A short tap, and any keyboard activation (`detail === 0`), passes
 * through untouched.
 */
export function MicHold({ onHold, muted, className, children }: MicHoldProps) {
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const origin = useRef<{ x: number; y: number } | null>(null)
  // Set when the hold fires; cleared by the swallowed click or the next press
  // (a touch hold may never produce a click at all).
  const fired = useRef(false)

  const clear = (): void => {
    if (timer.current) clearTimeout(timer.current)
    timer.current = null
    origin.current = null
  }

  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current)
    },
    [],
  )

  return (
    <span
      className={muted ? `${className} ${className}--muted` : className}
      onPointerDown={(event) => {
        fired.current = false
        if (event.button !== 0) return
        clear()
        origin.current = { x: event.clientX, y: event.clientY }
        timer.current = setTimeout(() => {
          timer.current = null
          origin.current = null
          fired.current = true
          navigator.vibrate?.(12)
          onHold()
        }, MIC_HOLD_MS)
      }}
      onPointerMove={(event) => {
        const start = origin.current
        if (!start) return
        if (Math.hypot(event.clientX - start.x, event.clientY - start.y) > MIC_HOLD_SLOP_PX) clear()
      }}
      onPointerUp={clear}
      onPointerCancel={clear}
      onPointerLeave={clear}
      onClickCapture={(event) => {
        if (!fired.current || event.detail === 0) return
        fired.current = false
        event.preventDefault()
        event.stopPropagation()
      }}
      // A held touch would otherwise open the browser's context menu.
      onContextMenu={(event) => event.preventDefault()}
    >
      {children}
    </span>
  )
}

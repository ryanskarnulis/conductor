import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MicHold } from './MicHold'

// Canonical tests for the hold-the-mic mute. They run inside a consumer's
// vitest setup (jsdom + Testing Library) next to its vendored copy of
// MicHold.tsx — this repo has no JS tooling of its own. A plain button stands
// in for the MicButton the host wraps.

const onHold = vi.fn()
const tap = vi.fn()

function renderHold(muted = false) {
  return render(
    <MicHold onHold={onHold} muted={muted} className="host-mic">
      <button type="button" onClick={tap}>
        mic
      </button>
    </MicHold>,
  )
}

async function press(element: Element, ms: number, moveTo?: { x: number; y: number }) {
  fireEvent.pointerDown(element, { button: 0, clientX: 10, clientY: 10, pointerId: 1 })
  if (moveTo) fireEvent.pointerMove(element, { clientX: moveTo.x, clientY: moveTo.y, pointerId: 1 })
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
  fireEvent.pointerUp(element, { clientX: 10, clientY: 10, pointerId: 1 })
  // The release's click (detail 1 — a pointer click, not a keyboard one).
  fireEvent.click(element, { detail: 1 })
}

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  onHold.mockReset()
  tap.mockReset()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('MicHold', () => {
  it('a hold calls onHold and swallows the release click', async () => {
    renderHold()
    await press(screen.getByRole('button', { name: 'mic' }), 600)
    expect(onHold).toHaveBeenCalledTimes(1)
    expect(tap).not.toHaveBeenCalled()
  })

  it('a short tap reaches the mic', async () => {
    renderHold()
    await press(screen.getByRole('button', { name: 'mic' }), 100)
    expect(onHold).not.toHaveBeenCalled()
    expect(tap).toHaveBeenCalledTimes(1)
  })

  it('a press that drifts past the slop is not a hold', async () => {
    renderHold()
    await press(screen.getByRole('button', { name: 'mic' }), 600, { x: 40, y: 10 })
    expect(onHold).not.toHaveBeenCalled()
    expect(tap).toHaveBeenCalledTimes(1)
  })

  it('a keyboard activation always reaches the mic', () => {
    renderHold()
    fireEvent.click(screen.getByRole('button', { name: 'mic' }), { detail: 0 })
    expect(tap).toHaveBeenCalledTimes(1)
  })

  it('marks the wrapper muted with the host class', () => {
    const { container, rerender } = renderHold(true)
    expect(container.firstElementChild).toHaveClass('host-mic', 'host-mic--muted')
    rerender(
      <MicHold onHold={onHold} muted={false} className="host-mic">
        <button type="button">mic</button>
      </MicHold>,
    )
    expect(container.firstElementChild).not.toHaveClass('host-mic--muted')
  })
})

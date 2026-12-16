import { act, render, renderHook, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { writePageLine, type PageSituation } from '../../api/pageLine'
import { ApiError } from '../../api/client'
import { PageLine } from './PageLine'
import { LINE_RETRY_MS, usePageLine } from './usePageLine'

const mockWrite = vi.mocked(writePageLine)
const SEARCH: PageSituation = { situation: 'search_failed', details: {} }
const STOPPING: PageSituation = { situation: 'stop_outcome', details: { outcome: 'stopping' } }

beforeEach(() => {
  mockWrite.mockReset()
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('usePageLine', () => {
  it('is null while the model writes, then the model’s line', async () => {
    let finish: (line: string) => void = () => {}
    mockWrite.mockReturnValue(new Promise((resolve) => (finish = resolve)))
    const { result } = renderHook(() => usePageLine(SEARCH))
    expect(result.current).toBeNull()
    expect(mockWrite).toHaveBeenCalledWith(SEARCH, expect.any(AbortSignal))
    await act(async () => finish('The search didn’t come back.'))
    expect(result.current).toBe('The search didn’t come back.')
  })

  it('asks again with backoff after a failed call, and never words the line itself', async () => {
    mockWrite.mockRejectedValueOnce(new ApiError(502, null)).mockRejectedValueOnce(new TypeError('Failed to fetch')).mockResolvedValue('Stopping it now.')
    const { result } = renderHook(() => usePageLine(STOPPING))
    await act(async () => {})
    expect(mockWrite).toHaveBeenCalledTimes(1)
    expect(result.current).toBeNull()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(LINE_RETRY_MS[0])
    })
    expect(mockWrite).toHaveBeenCalledTimes(2)
    expect(result.current).toBeNull()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(LINE_RETRY_MS[1] - 1)
    })
    expect(mockWrite).toHaveBeenCalledTimes(2)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
    })
    expect(mockWrite).toHaveBeenCalledTimes(3)
    expect(result.current).toBe('Stopping it now.')
  })

  it('stops asking once the situation is gone, and cancels the call in flight', async () => {
    mockWrite.mockRejectedValueOnce(new ApiError(502, null)).mockReturnValue(new Promise(() => {}))
    const { result, rerender } = renderHook(({ situation }) => usePageLine(situation), { initialProps: { situation: SEARCH as PageSituation | null } })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(LINE_RETRY_MS[0])
    })
    expect(mockWrite).toHaveBeenCalledTimes(2)
    const signal = mockWrite.mock.calls[1][1]
    rerender({ situation: null })
    expect(signal.aborted).toBe(true)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(LINE_RETRY_MS[LINE_RETRY_MS.length - 1] * 3)
    })
    expect(mockWrite).toHaveBeenCalledTimes(2)
    expect(result.current).toBeNull()
  })

  it('a situation that comes back gets a line of its own', async () => {
    mockWrite.mockResolvedValueOnce('First line.').mockReturnValue(new Promise(() => {}))
    const { result, rerender } = renderHook(({ situation }) => usePageLine(situation), { initialProps: { situation: SEARCH as PageSituation | null } })
    await act(async () => {})
    expect(result.current).toBe('First line.')
    rerender({ situation: null })
    rerender({ situation: { situation: 'search_failed', details: {} } })
    expect(result.current).toBeNull()
    expect(mockWrite).toHaveBeenCalledTimes(2)
  })
})

describe('PageLine', () => {
  it('shows a wordless spinner while the line is written, then only the model’s words', async () => {
    let finish: (line: string) => void = () => {}
    mockWrite.mockReturnValue(new Promise((resolve) => (finish = resolve)))
    render(<PageLine situation={SEARCH} />)
    const status = screen.getByRole('status')
    expect(status).toHaveAttribute('aria-busy', 'true')
    expect(status.textContent).toBe('')
    await act(async () => finish('Nothing came back from that search.'))
    expect(status).toHaveAttribute('aria-busy', 'false')
    expect(status.textContent).toBe('Nothing came back from that search.')
  })

  it('is a spinner while the situation itself isn’t known yet', () => {
    render(<PageLine situation={null} />)
    expect(screen.getByRole('status').textContent).toBe('')
    expect(mockWrite).not.toHaveBeenCalled()
  })
})

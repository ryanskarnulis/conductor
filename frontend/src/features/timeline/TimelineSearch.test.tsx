import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError } from '../../api/client'
import { writePageLine } from '../../api/pageLine'
import type { TimelineHit } from '../../types/agent'
import TimelineSearch from './TimelineSearch'
import { searchTimeline } from './timelineApi'

// Search results belong to the words that found them (#317): a wordless
// searching state while a search runs, the hits cleared on a failure, and
// the model's line with a retry in place of a raw error.

vi.mock('./timelineApi', () => ({ searchTimeline: vi.fn() }))

const mockSearch = vi.mocked(searchTimeline)
const mockWrite = vi.mocked(writePageLine)
const LINE = 'That search didn’t come back.'

const hit = (said: string, turn = 1): TimelineHit => ({
  turn_id: turn,
  message_id: turn,
  at: new Date().toISOString(),
  surface: null,
  kind: 'message',
  said,
  reply: null,
  titles: [],
  matched: ['words'],
})

/** A search the test settles. */
function pending() {
  let settle: { resolve: (hits: TimelineHit[]) => void; reject: (e: unknown) => void } = { resolve: () => {}, reject: () => {} }
  const promise = new Promise<TimelineHit[]>((resolve, reject) => (settle = { resolve, reject }))
  return { promise, ...settle }
}

beforeEach(() => {
  mockSearch.mockReset()
  mockWrite.mockReset()
  mockWrite.mockResolvedValue(LINE)
  vi.useFakeTimers()
})
afterEach(() => vi.useRealTimers())

const box = () => screen.getByRole('searchbox', { name: 'Search the timeline' })

async function type(words: string) {
  fireEvent.change(box(), { target: { value: words } })
  await act(async () => {
    await vi.advanceTimersByTimeAsync(300)
  })
}

describe('TimelineSearch', () => {
  it('shows a wordless searching state while a search runs', async () => {
    mockSearch.mockReturnValue(new Promise(() => {}))
    render(<TimelineSearch onClose={vi.fn()} onOpen={vi.fn()} />)
    await type('odessa')
    const searching = screen.getByRole('status', { name: 'Searching' })
    expect(searching.textContent).toBe('')
    expect(screen.queryByText(/Nothing on the timeline matches/)).toBeNull()
  })

  it('never shows the last words’ hits, or their “nothing matches”, against new words', async () => {
    const second = pending()
    mockSearch.mockResolvedValueOnce([hit('grab Odessa')]).mockReturnValueOnce(second.promise)
    render(<TimelineSearch onClose={vi.fn()} onOpen={vi.fn()} />)
    await type('odessa')
    expect(screen.getByRole('button', { name: /grab Odessa/ })).toBeInTheDocument()

    await type('caribou')
    expect(screen.queryByRole('button', { name: /grab Odessa/ })).toBeNull()
    expect(screen.getByRole('status', { name: 'Searching' })).toBeInTheDocument()
    await act(async () => second.resolve([]))
    expect(screen.getByText(/Nothing on the timeline matches “caribou”/)).toBeInTheDocument()

    mockSearch.mockReturnValueOnce(new Promise(() => {}))
    await type('caribou s')
    expect(screen.queryByText(/Nothing on the timeline matches/)).toBeNull()
  })

  it('clears the hits on a failure and shows the model’s line with a retry', async () => {
    mockSearch.mockResolvedValueOnce([hit('grab Odessa')]).mockRejectedValueOnce(new ApiError(502, null))
    render(<TimelineSearch onClose={vi.fn()} onOpen={vi.fn()} />)
    await type('odessa')
    await type('odessa by')
    expect(screen.queryByRole('button', { name: /grab Odessa/ })).toBeNull()
    await act(async () => {})
    expect(screen.getByText(LINE)).toBeInTheDocument()
    expect(mockWrite).toHaveBeenCalledWith({ situation: 'search_failed', details: {} }, expect.any(AbortSignal))
    expect(screen.queryByText(/Couldn’t search|API error/)).toBeNull()

    const retry = pending()
    mockSearch.mockReturnValueOnce(retry.promise)
    fireEvent.click(screen.getByRole('button', { name: 'Search again' }))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300)
    })
    expect(mockSearch).toHaveBeenCalledTimes(3)
    expect(mockSearch.mock.calls[2][0]).toBe('odessa by')
    expect(screen.queryByText(LINE)).toBeNull()
    expect(screen.getByRole('status', { name: 'Searching' })).toBeInTheDocument()
    await act(async () => retry.resolve([hit('grab Odessa by Caribou', 2)]))
    expect(screen.getByRole('button', { name: /grab Odessa by Caribou/ })).toBeInTheDocument()
  })

  it('a failure for words since changed shows nothing for the new words', async () => {
    const first = pending()
    mockSearch.mockReturnValueOnce(first.promise).mockReturnValueOnce(new Promise(() => {}))
    render(<TimelineSearch onClose={vi.fn()} onOpen={vi.fn()} />)
    await type('odessa')
    const signal = mockSearch.mock.calls[0][1]!
    await type('caribou')
    // Editing cancels the search for the old words.
    expect(signal.aborted).toBe(true)
    await act(async () => first.reject(new ApiError(502, null)))
    expect(mockWrite).not.toHaveBeenCalled()
    expect(screen.getByRole('status', { name: 'Searching' })).toBeInTheDocument()
  })

  it('closing cancels the search in flight', async () => {
    mockSearch.mockReturnValue(new Promise(() => {}))
    const { unmount } = render(<TimelineSearch onClose={vi.fn()} onOpen={vi.fn()} />)
    await type('odessa')
    const signal = mockSearch.mock.calls[0][1]!
    unmount()
    expect(signal.aborted).toBe(true)
  })
})

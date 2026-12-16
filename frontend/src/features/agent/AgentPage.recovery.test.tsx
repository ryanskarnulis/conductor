import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { getConversation, getTimeline, getTurnActivity, postMessage } from '../../api/agent'
import { ApiError, ApiTimeoutError } from '../../api/client'
import type { AgentMessage, ConversationDetail } from '../../types/agent'
import { AgentPage } from './AgentPage'
import { FOLLOW_MAX_MS, FOLLOW_POLL_MS } from './followTurn'
import { STILL_WORKING } from './useConversation'

// A turn the browser stopped waiting for (#279): the POST ends in a client
// time-out or a gateway 502/504 while the server keeps running the turn. The
// page keeps it shown as working and follows it into the thread.

const playText = vi.hoisted(() => vi.fn())
vi.mock('../../voice/tts', async () => ({
  ...(await vi.importActual<typeof import('../../voice/tts')>('../../voice/tts')),
  playText,
}))
vi.mock('../../voice/MicButton', () => ({
  MicButton: ({ onTranscript }: { onTranscript: (text: string) => void }) => (
    <button type="button" onClick={() => onTranscript('how long is the long thing')}>
      Say it
    </button>
  ),
}))
vi.mock('../../api/sort', () => ({ getWorklist: vi.fn(), openGroup: vi.fn(), fileSongs: vi.fn() }))
vi.mock('../memory/memoryApi', () => ({
  listFacts: vi.fn().mockResolvedValue([]),
  editFact: vi.fn(),
  forgetFact: vi.fn(),
}))
vi.mock('../../api/agent', () => ({
  listThreads: vi.fn(() => Promise.resolve([])),
  getCards: vi.fn(() => Promise.resolve([])),
  cancelTurn: vi.fn(),
  answerCards: vi.fn(),
  getConversation: vi.fn(),
  getTimeline: vi.fn(),
  getTurnActivity: vi.fn(),
  postMessage: vi.fn(),
  turnEventsUrl: (id: number) => `/api/agent/conversations/${id}/events`,
}))

const mockTimeline = vi.mocked(getTimeline)
const mockGet = vi.mocked(getConversation)
const mockPost = vi.mocked(postMessage)
const mockActivity = vi.mocked(getTurnActivity)

const WORDS = 'how long is the long thing'
const ANSWER = 'It took ten minutes, and it is done.'

function message(overrides: Partial<AgentMessage>): AgentMessage {
  return {
    id: 1,
    conversation_id: 1,
    role: 'user',
    content: 'hello',
    tool_calls: null,
    stop_reason: null,
    created_at: new Date().toISOString(),
    ...overrides,
  }
}

const earlier = [
  message({ id: 1, content: WORDS }),
  message({ id: 2, role: 'assistant', content: 'Earlier answer to the same words.', stop_reason: 'completed' }),
]
const detail: ConversationDetail = {
  id: 1,
  title: 'a long turn',
  created_at: new Date().toISOString(),
  updated_at: new Date().toISOString(),
  messages: earlier,
}
const sent = message({ id: 3, content: WORDS })
const answered = message({ id: 4, role: 'assistant', content: ANSWER, stop_reason: 'completed' })

/** The running activity beat: the turn is still on the server. */
const running = { active: true, kind: 'tool', tool: 'ask_tasks', iteration: 1, elapsed_seconds: 361 } as const
const idle = { active: false, kind: null, tool: null, iteration: null, elapsed_seconds: null }

function renderPage() {
  return render(
    <MemoryRouter initialEntries={['/c/1']}>
      <Routes>
        <Route path="/c/:conversationId" element={<AgentPage />} />
      </Routes>
    </MemoryRouter>,
  )
}

/** The thread as the server has it: the sent words, and the answer once it lands. */
let landed = false
let posted = false
let reads = 0
beforeEach(() => {
  vi.clearAllMocks()
  localStorage.clear()
  vi.useFakeTimers({ shouldAdvanceTime: true })
  landed = false
  posted = false
  reads = 0
  mockTimeline.mockResolvedValue({ ...detail, quiet_gap_seconds: 10_800, incognito_notice: 'Incognito.' })
  mockGet.mockImplementation(async () => {
    reads += 1
    return { ...detail, messages: !posted ? earlier : landed ? [...earlier, sent, answered] : [...earlier, sent] }
  })
  mockActivity.mockResolvedValue(running)
  playText.mockResolvedValue('ended')
})

afterEach(() => {
  vi.useRealTimers()
})

/** The POST reaches the server (the user turn is committed), then fails. */
function failsWith(failure: Error) {
  mockPost.mockImplementation(async () => {
    posted = true
    throw failure
  })
}

async function type() {
  renderPage()
  await screen.findByText('Earlier answer to the same words.')
  // The page's own read of the thread, before anything was sent.
  mockGet.mockClear()
  fireEvent.change(screen.getByLabelText('Message conductor'), { target: { value: WORDS } })
  fireEvent.click(screen.getByRole('button', { name: 'Send message' }))
}

describe('a turn the browser stopped waiting for', () => {
  it.each([
    ['a client time-out', () => new ApiTimeoutError(360_000)],
    ['a gateway 504', () => new ApiError(504, null)],
    ['a gateway 502', () => new ApiError(502, null)],
    ['a dropped connection (Failed to fetch)', () => new TypeError('Failed to fetch')],
    ['a dropped connection (Load failed)', () => new TypeError('Load failed')],
  ])('follows it to its answer after %s, without an error or a second send', async (_name, failure) => {
    failsWith(failure())
    await type()

    // Still working: no error, the composer waits.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(FOLLOW_POLL_MS * 2)
    })
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByLabelText('Message conductor')).toBeDisabled()
    expect(screen.queryByText(ANSWER)).not.toBeInTheDocument()

    // The turn finishes into the thread; the next read shows it as any reply.
    landed = true
    await act(async () => {
      await vi.advanceTimersByTimeAsync(FOLLOW_POLL_MS)
    })
    expect(await screen.findByText(ANSWER)).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByLabelText('Message conductor')).toBeEnabled()
    expect(mockPost).toHaveBeenCalledTimes(1)
    // The server took it: the words are not put back to be sent twice (#322).
    expect(screen.getByLabelText('Message conductor')).toHaveValue('')
  })

  it('does not take an earlier identical message for its own turn', async () => {
    // The thread already holds the same words and an answer: neither is it.
    failsWith(new ApiTimeoutError(360_000))
    landed = false
    await type()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(FOLLOW_POLL_MS * 2)
    })
    // Still following (not satisfied by the earlier turn): the composer waits.
    expect(screen.getByLabelText('Message conductor')).toBeDisabled()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(reads).toBeGreaterThan(1)
  })

  it('speaks a recovered reply on a voice turn', async () => {
    failsWith(new ApiTimeoutError(360_000))
    renderPage()
    await screen.findByText('Earlier answer to the same words.')
    fireEvent.click(screen.getByRole('button', { name: 'Say it' }))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(FOLLOW_POLL_MS)
    })
    expect(playText).not.toHaveBeenCalledWith(ANSWER)

    landed = true
    await act(async () => {
      await vi.advanceTimersByTimeAsync(FOLLOW_POLL_MS)
    })
    await waitFor(() => expect(playText).toHaveBeenCalledWith(ANSWER))
    expect(mockPost).toHaveBeenCalledTimes(1)
  })

  it('says the answer will be in the thread when it is still running past the bound', async () => {
    failsWith(new ApiTimeoutError(360_000))
    await type()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(FOLLOW_MAX_MS + FOLLOW_POLL_MS)
    })

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(STILL_WORKING)
    expect(alert).not.toHaveTextContent(/is the backend running/)
    expect(mockPost).toHaveBeenCalledTimes(1)
  })

  it('reports the failure when the turn is not running and nothing answered', async () => {
    failsWith(new ApiError(502, null))
    mockActivity.mockResolvedValue(idle)
    await type()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(FOLLOW_POLL_MS * 4)
    })

    expect(await screen.findByRole('alert')).toHaveTextContent('API error 502')
    expect(mockPost).toHaveBeenCalledTimes(1)
  })
})

describe('a dropped connection with nothing behind it', () => {
  it('reports the failure when the turn never ran', async () => {
    failsWith(new TypeError('Failed to fetch'))
    mockActivity.mockResolvedValue(idle)
    await type()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(FOLLOW_POLL_MS * 4)
    })

    expect(await screen.findByRole('alert')).toHaveTextContent('Failed to fetch')
    expect(mockPost).toHaveBeenCalledTimes(1)
  })
})

describe('a real failure', () => {
  it.each([
    ['an error the backend gave', () => new ApiError(502, { detail: 'The model provider is down.' }), 'The model provider is down.'],
    ['a server error', () => new ApiError(500, { detail: 'conductor run failed' }), 'conductor run failed'],
    ['a rate limit', () => new ApiError(429, { detail: 'rate limit exceeded' }), /Rate limited/],
  ])('still shows as an error: %s', async (_name, failure, text) => {
    failsWith(failure())
    await type()

    expect(await screen.findByRole('alert')).toHaveTextContent(text)
    // Nothing is followed: no polling of the thread beyond the page's own refresh.
    const after = reads
    await act(async () => {
      await vi.advanceTimersByTimeAsync(FOLLOW_POLL_MS * 3)
    })
    expect(reads).toBe(after)
    expect(mockPost).toHaveBeenCalledTimes(1)
  })
})

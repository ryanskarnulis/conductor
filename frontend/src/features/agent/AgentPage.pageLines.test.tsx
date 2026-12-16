import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { answerCards, cancelTurn, getCards, getConversation, getTimeline, postMessage } from '../../api/agent'
import { ApiError, ApiTimeoutError } from '../../api/client'
import { writePageLine, type PageSituation } from '../../api/pageLine'
import type { AgentMessage, ConversationDetail, JobEvent, WaitingCard } from '../../types/agent'
import { AgentPage } from './AgentPage'
import { TIMELINE_RETRY_MS } from './useTimeline'

// The page's own lines are the model's (#314, #316, #323): a wordless spinner
// while one is written, never code's words, never a raw error.

vi.mock('../../api/sort', () => ({ getWorklist: vi.fn(), openGroup: vi.fn(), fileSongs: vi.fn() }))
vi.mock('../../api/agent', () => ({
  listThreads: vi.fn(() => Promise.resolve([])),
  getCards: vi.fn(() => Promise.resolve([])),
  answerCards: vi.fn(),
  cancelJob: vi.fn(),
  cancelTurn: vi.fn(),
  getConversation: vi.fn(),
  getTurnActivity: vi.fn(() => Promise.resolve({ active: true, kind: 'model', tool: null, iteration: 1, elapsed_seconds: 1 })),
  getTimeline: vi.fn(),
  postMessage: vi.fn(),
  turnEventsUrl: (id: number) => `/api/agent/conversations/${id}/events`,
}))

const mockGet = vi.mocked(getConversation)
const mockPost = vi.mocked(postMessage)
const mockTimeline = vi.mocked(getTimeline)
const mockCancel = vi.mocked(cancelTurn)
const mockWrite = vi.mocked(writePageLine)

const message = (over: Partial<AgentMessage>): AgentMessage => ({
  id: 1,
  conversation_id: 1,
  role: 'user',
  content: 'what is due today?',
  tool_calls: null,
  stop_reason: null,
  created_at: new Date().toISOString(),
  ...over,
})
const OLD_REPLY = 'Nothing is due today.'
const detail = (...more: AgentMessage[]): ConversationDetail => ({
  id: 1,
  title: 'timeline',
  created_at: new Date().toISOString(),
  updated_at: new Date().toISOString(),
  messages: [message({}), message({ id: 2, role: 'assistant', content: OLD_REPLY, stop_reason: 'completed' }), ...more],
})
const NEW_REPLY = 'Added “Water the plants”.'
const fresh = detail(message({ id: 3, content: 'add water the plants' }), message({ id: 4, role: 'assistant', content: NEW_REPLY, stop_reason: 'completed' }))
const job = (over: Partial<JobEvent> = {}): JobEvent => ({ app: 'music', ref: '118', status: 'working', done: 1, total: 4, title: 'Road trip', untrusted: false, ended: false, ...over })

/** A stand-in for the browser's EventSource: the test plays the server. */
class FakeEventSource {
  static readonly CONNECTING = 0
  static readonly OPEN = 1
  static readonly CLOSED = 2
  static instances: FakeEventSource[] = []
  readonly url: string
  readyState = FakeEventSource.CONNECTING
  onerror: ((event: Event) => void) | null = null
  private listeners = new Map<string, ((event: MessageEvent<string>) => void)[]>()
  constructor(url: string) {
    this.url = url
    FakeEventSource.instances.push(this)
  }
  addEventListener(name: string, listener: (event: MessageEvent<string>) => void) {
    this.listeners.set(name, [...(this.listeners.get(name) ?? []), listener])
  }
  close() {
    this.readyState = FakeEventSource.CLOSED
  }
  emit(name: string, data: unknown, id: number) {
    this.readyState = FakeEventSource.OPEN
    const event = new MessageEvent(name, { data: JSON.stringify(data), lastEventId: String(id) })
    for (const listener of this.listeners.get(name) ?? []) listener(event)
  }
}
const stream = () => FakeEventSource.instances.filter((es) => es.readyState !== FakeEventSource.CLOSED).at(-1)!

/** The model writes a line per situation, named so a test can find it. */
function lineFor(situation: PageSituation): string {
  const detailWord = 'after' in situation.details ? situation.details.after : 'outcome' in situation.details ? situation.details.outcome : ''
  return `Model line: ${situation.situation} ${detailWord}`.trim()
}

beforeEach(() => {
  vi.clearAllMocks()
  FakeEventSource.instances = []
  vi.stubGlobal('EventSource', FakeEventSource)
  mockTimeline.mockResolvedValue({ ...detail(), quiet_gap_seconds: 10_800, incognito_notice: 'Incognito.' })
  mockGet.mockResolvedValue(detail())
  mockWrite.mockImplementation(async (situation) => lineFor(situation))
})
afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

function renderPage() {
  return render(
    <MemoryRouter initialEntries={['/']}>
      <Routes>
        <Route path="/" element={<AgentPage />} />
      </Routes>
    </MemoryRouter>,
  )
}

async function send(words = 'add water the plants') {
  fireEvent.change(screen.getByLabelText('Message conductor'), { target: { value: words } })
  fireEvent.click(screen.getByRole('button', { name: 'Send message' }))
}

describe('a re-read that fails (#314)', () => {
  it('keeps the old thread, shows the model’s line and a retry that only reads again', async () => {
    renderPage()
    await screen.findByText(OLD_REPLY)
    mockPost.mockResolvedValue({ user_message: fresh.messages[2], assistant_message: fresh.messages[3] })
    mockGet.mockRejectedValue(new ApiError(502, null))
    await send()

    expect(await screen.findByText('Model line: refresh_failed send')).toBeInTheDocument()
    expect(mockWrite).toHaveBeenCalledWith({ situation: 'refresh_failed', details: { after: 'send' } }, expect.any(AbortSignal))
    expect(screen.getByText(OLD_REPLY)).toBeInTheDocument()
    expect(screen.queryByText(/API error/)).toBeNull()

    mockGet.mockResolvedValue(fresh)
    fireEvent.click(screen.getByRole('button', { name: 'Read again' }))
    expect(await screen.findByText(NEW_REPLY)).toBeInTheDocument()
    expect(screen.queryByText('Model line: refresh_failed send')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Read again' })).toBeNull()
    expect(mockPost).toHaveBeenCalledTimes(1)
  })

  it('a retry that fails again asks for a line about the retry', async () => {
    renderPage()
    await screen.findByText(OLD_REPLY)
    mockPost.mockResolvedValue({ user_message: fresh.messages[2], assistant_message: fresh.messages[3] })
    mockGet.mockRejectedValue(new ApiTimeoutError(30_000))
    await send()
    fireEvent.click(await screen.findByRole('button', { name: 'Read again' }))
    expect(await screen.findByText('Model line: refresh_failed retry')).toBeInTheDocument()
    expect(screen.queryByText(/timed out/)).toBeNull()
    expect(mockPost).toHaveBeenCalledTimes(1)
  })

  it('says so after a tap whose re-read failed', async () => {
    const asked: WaitingCard = { id: 'confirm:tok', kind: 'app_confirm', question: 'Trash it?', asked_at: new Date().toISOString(), group: 2, app: 'tasks', options: [], expires_at: null, latest: true }
    vi.mocked(getCards).mockResolvedValue([asked])
    vi.mocked(answerCards).mockResolvedValue({ answers: [], exchanges: [], cards: [] })
    renderPage()
    await screen.findByText(OLD_REPLY)
    const waiting = await screen.findByRole('region', { name: /Waiting on you/ })
    mockGet.mockRejectedValue(new TypeError('Failed to fetch'))
    fireEvent.click(within(waiting).getByRole('button', { name: /^Approve/ }))
    expect(await screen.findByText('Model line: refresh_failed tap')).toBeInTheDocument()
    expect(screen.getByText(OLD_REPLY)).toBeInTheDocument()
  })

  it('says so after a job’s note whose re-read failed', async () => {
    renderPage()
    await screen.findByText(OLD_REPLY)
    act(() => stream().emit('snapshot', { active: false, jobs: [job()] }, 5))
    mockGet.mockRejectedValue(new ApiError(503, null))
    act(() => stream().emit('job', job({ status: 'completed', done: 4, ended: true, how: 'ended', note_message_id: 9 }), 6))
    expect(await screen.findByText('Model line: refresh_failed job')).toBeInTheDocument()
    expect(screen.getByText(OLD_REPLY)).toBeInTheDocument()
  })

  it('shows a wordless spinner while the line is written', async () => {
    mockWrite.mockReturnValue(new Promise(() => {}))
    renderPage()
    await screen.findByText(OLD_REPLY)
    mockPost.mockResolvedValue({ user_message: fresh.messages[2], assistant_message: fresh.messages[3] })
    mockGet.mockRejectedValue(new ApiError(502, null))
    await send()
    const retry = await screen.findByRole('button', { name: 'Read again' })
    const line = retry.closest('.page-notice')!.querySelector('.page-line')!
    expect(line).toHaveAttribute('aria-busy', 'true')
    expect(line.textContent).toBe('')
  })
})

describe('a first timeline read that fails (#316)', () => {
  it('shows a wordless offline state, retries on its own with backoff, and opens when it answers', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    mockTimeline.mockRejectedValue(new ApiError(502, null))
    renderPage()
    const offline = await screen.findByRole('status', { name: 'Offline' })
    expect(offline.textContent).toBe('')
    expect(screen.queryByText(/API error|timed out|Failed/)).toBeNull()
    expect(screen.queryByRole('alert')).toBeNull()
    expect(mockTimeline).toHaveBeenCalledTimes(1)
    expect(mockWrite).not.toHaveBeenCalled()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(TIMELINE_RETRY_MS[0])
    })
    expect(mockTimeline).toHaveBeenCalledTimes(2)

    mockTimeline.mockResolvedValue({ ...detail(), quiet_gap_seconds: 10_800, incognito_notice: 'Incognito.' })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(TIMELINE_RETRY_MS[1])
    })
    expect(mockTimeline).toHaveBeenCalledTimes(3)
    expect(await screen.findByText(OLD_REPLY)).toBeInTheDocument()
    expect(screen.queryByRole('status', { name: 'Offline' })).toBeNull()
  })

  it('Try again reads the timeline at once', async () => {
    mockTimeline.mockRejectedValue(new TypeError('Failed to fetch'))
    renderPage()
    const again = await screen.findByRole('button', { name: 'Try again' })
    expect(again.textContent).toBe('')
    mockTimeline.mockResolvedValue({ ...detail(), quiet_gap_seconds: 10_800, incognito_notice: 'Incognito.' })
    fireEvent.click(again)
    expect(await screen.findByText(OLD_REPLY)).toBeInTheDocument()
    expect(mockTimeline).toHaveBeenCalledTimes(2)
  })
})

describe('Stop (#323)', () => {
  async function stopWith(answer: () => Promise<{ cancel_requested: boolean }>) {
    mockCancel.mockImplementation(answer)
    renderPage()
    await screen.findByText(OLD_REPLY)
    mockPost.mockReturnValue(new Promise(() => {}))
    await send('sort my whole library')
    fireEvent.click(await screen.findByRole('button', { name: 'Stop' }))
  }

  it('says the turn is stopping, in the model’s words', async () => {
    await stopWith(async () => ({ cancel_requested: true }))
    expect(await screen.findByText('Model line: stop_outcome stopping')).toBeInTheDocument()
    expect(mockCancel).toHaveBeenCalledWith(1)
  })

  it('says nothing was running', async () => {
    await stopWith(async () => ({ cancel_requested: false }))
    expect(await screen.findByText('Model line: stop_outcome nothing_running')).toBeInTheDocument()
  })

  it('says the Stop failed, never the raw error', async () => {
    await stopWith(async () => Promise.reject(new ApiError(500, null)))
    expect(await screen.findByText('Model line: stop_outcome failed')).toBeInTheDocument()
    expect(screen.queryByText(/API error/)).toBeNull()
  })

  it('shows a wordless spinner while the Stop is answered', async () => {
    await stopWith(() => new Promise(() => {}))
    const line = document.querySelector('.agent-stop-line')!
    expect(line).toHaveAttribute('aria-busy', 'true')
    expect(line.textContent).toBe('')
    expect(mockWrite).not.toHaveBeenCalled()
  })

  it('shows Stop for a turn the live channel reports running that this page didn’t send', async () => {
    mockCancel.mockResolvedValue({ cancel_requested: true })
    renderPage()
    await screen.findByText(OLD_REPLY)
    expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull()

    act(() => stream().emit('snapshot', { active: true }, 5))
    // The person can still type; Stop stands beside Send.
    expect(screen.getByRole('button', { name: 'Send message' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }))
    expect(mockCancel).toHaveBeenCalledWith(1)
    expect(await screen.findByText('Model line: stop_outcome stopping')).toBeInTheDocument()

    // The turn ends: Stop goes, so does the line, and the thread is read again.
    mockGet.mockResolvedValue(fresh)
    act(() => stream().emit('turn_ended', {}, 6))
    expect(await screen.findByText(NEW_REPLY)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull()
    expect(screen.queryByText('Model line: stop_outcome stopping')).toBeNull()
  })

  it('a turn started elsewhere while the page sits idle shows Stop', async () => {
    renderPage()
    await screen.findByText(OLD_REPLY)
    act(() => stream().emit('snapshot', { active: false }, 5))
    expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull()
    act(() => stream().emit('turn_started', { kind: 'model' }, 6))
    expect(screen.getByRole('button', { name: 'Stop' })).toBeInTheDocument()
  })

  it('a line that isn’t about a running turn stays until the next send', async () => {
    mockCancel.mockResolvedValue({ cancel_requested: false })
    renderPage()
    await screen.findByText(OLD_REPLY)
    act(() => stream().emit('snapshot', { active: true }, 5))
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }))
    expect(await screen.findByText('Model line: stop_outcome nothing_running')).toBeInTheDocument()
    act(() => stream().emit('turn_ended', {}, 6))
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull())
    expect(screen.getByText('Model line: stop_outcome nothing_running')).toBeInTheDocument()

    mockPost.mockResolvedValue({ user_message: fresh.messages[2], assistant_message: fresh.messages[3] })
    mockGet.mockResolvedValue(fresh)
    await send()
    expect(await screen.findByText(NEW_REPLY)).toBeInTheDocument()
    expect(screen.queryByText('Model line: stop_outcome nothing_running')).toBeNull()
  })
})

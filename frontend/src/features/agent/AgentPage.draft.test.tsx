import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { closeThread, getConversation, getTimeline, getTurnActivity, listThreads, postMessage, startThread } from '../../api/agent'
import { ApiError } from '../../api/client'
import type { AgentMessage, ConversationDetail, ThreadClosed, ThreadInfo } from '../../types/agent'
import { AgentPage } from './AgentPage'

// The composer's draft (#322): put back when a send the server refused, held
// while a thread closes, and kept per conversation.

vi.mock('../../api/sort', () => ({ getWorklist: vi.fn(), openGroup: vi.fn(), fileSongs: vi.fn() }))
vi.mock('../../api/agent', () => ({
  cancelTurn: vi.fn(),
  closeThread: vi.fn(),
  getConversation: vi.fn(),
  getThread: vi.fn(),
  getTimeline: vi.fn(),
  getTurnActivity: vi.fn(),
  listThreads: vi.fn(),
  getCards: vi.fn(() => Promise.resolve([])),
  postMessage: vi.fn(),
  startThread: vi.fn(),
  turnEventsUrl: (id: number) => `/api/agent/conversations/${id}/events`,
}))

const now = new Date().toISOString()
const message = (over: Partial<AgentMessage>): AgentMessage => ({
  id: 1,
  conversation_id: 1,
  role: 'user',
  content: 'hello',
  tool_calls: null,
  stop_reason: null,
  created_at: now,
  ...over,
})
const detail = (id: number, title: string, ...messages: AgentMessage[]): ConversationDetail => ({ id, title, created_at: now, updated_at: now, messages })

const timeline = detail(
  1,
  'Timeline',
  message({ id: 1, content: 'add a task to measure the garage wall' }),
  message({ id: 2, role: 'assistant', content: 'Added “measure the garage wall”.', stop_reason: 'completed' }),
)
const garage: ThreadInfo = { id: 7, title: 'Garage shelves', created_at: now, updated_at: now, closed_at: null, result: null, carries: [] }
const WORDS = 'add a task to order the shelf brackets'

function renderPage() {
  return render(
    <MemoryRouter>
      <AgentPage />
    </MemoryRouter>,
  )
}

const box = () => screen.getByLabelText('Message conductor')
const type = (text: string) => fireEvent.change(box(), { target: { value: text } })
const sendButton = () => screen.getByRole('button', { name: 'Send message' })

beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(getTimeline).mockResolvedValue({ ...timeline, quiet_gap_seconds: 10_800, incognito_notice: 'Incognito.' })
  vi.mocked(getConversation).mockImplementation((id: number) => Promise.resolve(id === 7 ? detail(7, 'Garage shelves') : timeline))
  vi.mocked(getTurnActivity).mockResolvedValue({ active: false, kind: null, tool: null, iteration: null, elapsed_seconds: null })
  vi.mocked(listThreads).mockResolvedValue([])
  vi.mocked(startThread).mockResolvedValue(garage)
})

async function open() {
  renderPage()
  await screen.findByText('Added “measure the garage wall”.')
}

async function startGarage() {
  fireEvent.click(screen.getByRole('button', { name: 'Side thread' }))
  fireEvent.change(screen.getByLabelText('Name (optional)'), { target: { value: 'Garage shelves' } })
  fireEvent.click(screen.getByRole('button', { name: 'Start' }))
  await screen.findByRole('region', { name: 'Side thread: Garage shelves' })
}

describe('a draft after a send that failed', () => {
  it.each([
    ['a rate limit', () => new ApiError(429, { detail: 'rate limit exceeded' })],
    ['a message too long', () => new ApiError(422, { detail: 'That message is too long.' })],
    ['a server error', () => new ApiError(500, { detail: 'conductor run failed' })],
    ['a model error behind the gateway', () => new ApiError(502, { detail: 'The model provider is down.' })],
  ])('comes back to the box after %s', async (_name, failure) => {
    vi.mocked(postMessage).mockRejectedValue(failure())
    await open()
    type(WORDS)
    fireEvent.click(sendButton())

    expect(await screen.findByRole('alert')).toBeInTheDocument()
    await waitFor(() => expect(box()).toHaveValue(WORDS))
    expect(box()).toBeEnabled()
    expect(postMessage).toHaveBeenCalledTimes(1)
  })

  it('does not come back when the server took the send and it is followed', async () => {
    vi.mocked(postMessage).mockRejectedValue(new TypeError('Failed to fetch'))
    vi.mocked(getConversation).mockImplementation(async () => detail(1, 'Timeline', ...timeline.messages, message({ id: 3, content: WORDS })))
    vi.mocked(getTurnActivity).mockResolvedValue({ active: true, kind: 'tool', tool: 'ask_tasks', iteration: 1, elapsed_seconds: 5 })
    await open()
    type(WORDS)
    fireEvent.click(sendButton())

    await waitFor(() => expect(postMessage).toHaveBeenCalledTimes(1))
    // Followed, still working: the box stays empty and waiting.
    await act(async () => {})
    expect(box()).toHaveValue('')
    expect(box()).toBeDisabled()
  })

  it('does not overwrite words typed in the meantime', async () => {
    let fail: (e: Error) => void = () => {}
    vi.mocked(postMessage).mockReturnValue(new Promise((_resolve, reject) => (fail = reject)))
    await open()
    type(WORDS)
    fireEvent.click(sendButton())
    await waitFor(() => expect(box()).toBeDisabled())
    await act(async () => fail(new ApiError(429, { detail: 'rate limit exceeded' })))
    await waitFor(() => expect(box()).toHaveValue(WORDS))
  })
})

describe('submit while a side thread closes', () => {
  async function closing() {
    await open()
    await startGarage()
    type(WORDS)
    let finish: (closed: ThreadClosed) => void = () => {}
    vi.mocked(closeThread).mockReturnValue(new Promise((resolve) => (finish = resolve)))
    fireEvent.click(screen.getByRole('button', { name: 'Done · back to the timeline' }))
    expect(screen.getByRole('button', { name: 'Closing…' })).toBeDisabled()
    return finish
  }

  it('disables Send, and a submit that gets through is ignored', async () => {
    await closing()
    expect(sendButton()).toBeDisabled()
    fireEvent.submit(box().closest('form') as HTMLFormElement)
    await act(async () => {})
    expect(postMessage).not.toHaveBeenCalled()
    expect(box()).toHaveValue(WORDS)
  })
})

describe('a draft per conversation', () => {
  it('stays in the conversation it was typed in', async () => {
    await open()
    type('for the timeline')
    await startGarage()
    // The thread starts with an empty box, not the timeline's words.
    expect(box()).toHaveValue('')
    type('for the garage')

    fireEvent.click(screen.getByRole('button', { name: 'Timeline' }))
    await screen.findByText('Added “measure the garage wall”.')
    expect(box()).toHaveValue('for the timeline')

    fireEvent.click(screen.getByRole('button', { name: 'Garage shelves' }))
    await screen.findByRole('region', { name: 'Side thread: Garage shelves' })
    expect(box()).toHaveValue('for the garage')
  })

  it('sends a draft to the conversation it belongs to and clears only that one', async () => {
    const said = message({ id: 3, content: WORDS })
    const answered = message({ id: 4, role: 'assistant', content: 'Done.', stop_reason: 'completed' })
    vi.mocked(postMessage).mockResolvedValue({ user_message: said, assistant_message: answered })
    await open()
    await startGarage()
    type('for the garage')
    fireEvent.click(screen.getByRole('button', { name: 'Timeline' }))
    await screen.findByText('Added “measure the garage wall”.')
    type(WORDS)
    fireEvent.click(sendButton())
    await waitFor(() => expect(postMessage).toHaveBeenCalledWith(1, WORDS))
    await waitFor(() => expect(box()).toHaveValue(''))

    fireEvent.click(screen.getByRole('button', { name: 'Garage shelves' }))
    await screen.findByRole('region', { name: 'Side thread: Garage shelves' })
    expect(box()).toHaveValue('for the garage')
  })
})

import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { getConversation, getTimeline, getTurnActivity, listThreads } from '../../api/agent'
import type { AgentMessage, ConversationDetail, ThreadInfo, TimelineHit } from '../../types/agent'
import { searchTimeline } from '../timeline/timelineApi'
import { AgentPage } from './AgentPage'

// A picked search hit (#313): it lands on the timeline even from a side
// thread, and a job's note or a side thread's result is something search can
// scroll to, opening the group of job notes that holds it.

vi.mock('../../api/sort', () => ({ getWorklist: vi.fn(), openGroup: vi.fn(), fileSongs: vi.fn() }))
vi.mock('../timeline/timelineApi', () => ({ searchTimeline: vi.fn() }))
vi.mock('../../api/agent', () => ({
  cancelTurn: vi.fn(),
  getConversation: vi.fn(),
  getTimeline: vi.fn(),
  getTurnActivity: vi.fn(),
  listThreads: vi.fn(),
  getCards: vi.fn(() => Promise.resolve([])),
  postMessage: vi.fn(),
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
const jobNote = (id: number, content: string) => message({ id, role: 'assistant', content, stop_reason: 'job_note' })

const garage: ThreadInfo = { id: 7, title: 'Garage shelves', created_at: now, updated_at: now, closed_at: null, result: null, carries: [] }

const timelineMessages = [
  message({ id: 1, content: 'what’s due today?' }),
  message({ id: 2, role: 'assistant', content: 'Nothing is due.', stop_reason: 'completed' }),
  jobNote(10, 'Playlist “Road trip” is in: 38 of 40.'),
  jobNote(11, 'Library sorted: 1,480 songs.'),
  message({ id: 12, role: 'assistant', content: 'Side thread “Garage”: added “brackets”.', stop_reason: 'thread_note', thread: { id: 8, title: 'Garage' } }),
  message({ id: 13, content: 'and tomorrow?' }),
  message({ id: 14, role: 'assistant', content: 'Only the dentist.', stop_reason: 'completed' }),
]

const hit = (message_id: number, said: string): TimelineHit => ({ turn_id: message_id, message_id, at: now, surface: null, kind: 'message', said, reply: null, titles: [], matched: ['words'] })

// jsdom has no scrollIntoView: record which element each call was made on.
const scrolled: string[] = []

function renderPage() {
  return render(
    <MemoryRouter>
      <AgentPage />
    </MemoryRouter>,
  )
}

async function pick(said: string) {
  fireEvent.click(screen.getByRole('button', { name: 'Search the timeline' }))
  fireEvent.change(await screen.findByRole('searchbox', { name: 'Search the timeline' }), { target: { value: 'words' } })
  fireEvent.click(await screen.findByRole('button', { name: new RegExp(said) }))
}

beforeEach(() => {
  vi.clearAllMocks()
  scrolled.length = 0
  Element.prototype.scrollIntoView = function (this: Element) {
    scrolled.push(this.id)
  }
  vi.mocked(getTimeline).mockResolvedValue({ ...detail(1, 'Timeline', ...timelineMessages), quiet_gap_seconds: 10_800, incognito_notice: '' })
  vi.mocked(getConversation).mockImplementation((id: number) =>
    Promise.resolve(id === 7 ? detail(7, 'Garage shelves', message({ id: 30, conversation_id: 7, content: 'measure the wall' })) : detail(1, 'Timeline', ...timelineMessages)),
  )
  vi.mocked(getTurnActivity).mockResolvedValue({ active: false, kind: null, tool: null, iteration: null, elapsed_seconds: null })
  vi.mocked(listThreads).mockResolvedValue([garage])
})

afterEach(() => {
  // @ts-expect-error jsdom defines no scrollIntoView; put it back as it was.
  delete Element.prototype.scrollIntoView
})

describe('AgentPage: picking a search hit (#313)', () => {
  it('while a side thread is shown, goes back to the timeline and lands on the turn', async () => {
    vi.mocked(searchTimeline).mockResolvedValue([hit(13, 'and tomorrow')])
    renderPage()
    await screen.findByText('Only the dentist.')
    fireEvent.click(await screen.findByRole('button', { name: 'Garage shelves' }))
    await screen.findByRole('region', { name: 'Side thread: Garage shelves' })
    await screen.findByText('measure the wall')
    scrolled.length = 0

    await pick('and tomorrow')
    // Not the thread's turns: the timeline, with the hit centered.
    await waitFor(() => expect(scrolled.filter((id) => id.startsWith('turn-'))).toEqual(['turn-m13']))
    expect(screen.queryByRole('region', { name: 'Side thread: Garage shelves' })).not.toBeInTheDocument()
    expect(screen.queryByText('measure the wall')).not.toBeInTheDocument()
    expect(screen.queryByRole('searchbox')).not.toBeInTheDocument()
  })

  it('waits for the timeline’s messages before it unfolds to the hit', async () => {
    vi.mocked(searchTimeline).mockResolvedValue([hit(13, 'and tomorrow')])
    renderPage()
    await screen.findByText('Only the dentist.')
    fireEvent.click(await screen.findByRole('button', { name: 'Garage shelves' }))
    await screen.findByText('measure the wall')
    scrolled.length = 0

    let finish: (value: ConversationDetail) => void = () => {}
    vi.mocked(getConversation).mockImplementation(() => new Promise((resolve) => (finish = resolve)))
    await pick('and tomorrow')
    expect(scrolled.filter((id) => id.startsWith('turn-'))).toEqual([])
    finish(detail(1, 'Timeline', ...timelineMessages))
    await waitFor(() => expect(scrolled.filter((id) => id.startsWith('turn-'))).toEqual(['turn-m13']))
  })

  it('scrolls to a job note and to a side thread’s result note', async () => {
    vi.mocked(searchTimeline).mockResolvedValue([{ ...hit(12, 'garage'), kind: 'note' }])
    renderPage()
    await screen.findByText('Only the dentist.')
    await pick('garage')
    await waitFor(() => expect(scrolled.filter((id) => id.startsWith('turn-'))).toEqual(['turn-m12']))
    expect(document.getElementById('turn-m12')).toBe(screen.getByRole('group', { name: 'Side thread result: Garage' }))
  })

  it('scrolls to a lone job note', async () => {
    vi.mocked(getTimeline).mockResolvedValue({ ...detail(1, 'Timeline', ...timelineMessages.filter((m) => m.id !== 11)), quiet_gap_seconds: 10_800, incognito_notice: '' })
    vi.mocked(getConversation).mockResolvedValue(detail(1, 'Timeline', ...timelineMessages.filter((m) => m.id !== 11)))
    vi.mocked(searchTimeline).mockResolvedValue([{ ...hit(10, 'road trip'), kind: 'job' }])
    renderPage()
    await screen.findByText('Only the dentist.')
    await pick('road trip')
    await waitFor(() => expect(scrolled.filter((id) => id.startsWith('turn-'))).toEqual(['turn-m10']))
    expect(document.getElementById('turn-m10')).toBe(screen.getByRole('complementary', { name: 'Job note' }))
  })

  it('opens the collapsed group of job notes that holds the hit', async () => {
    vi.mocked(searchTimeline).mockResolvedValue([{ ...hit(11, 'library sorted'), kind: 'job' }])
    renderPage()
    await screen.findByText('Only the dentist.')
    const before = screen.getByRole('complementary', { name: 'Job notes' }).querySelectorAll('details')
    expect(before).toHaveLength(2)
    expect(before[1]).not.toHaveAttribute('open')
    await pick('library sorted')
    await waitFor(() => expect(scrolled.filter((id) => id.startsWith('turn-'))).toEqual(['turn-m11']))
    const notes = screen.getByRole('complementary', { name: 'Job notes' }).querySelectorAll('details')
    expect(document.getElementById('turn-m11')).toBe(notes[1])
    expect(notes[1]).toHaveAttribute('open')
    // Only the note that matched opens.
    expect(notes[0]).not.toHaveAttribute('open')
    expect(within(notes[1] as HTMLElement).getByText(/1,480 songs/, { selector: 'p' })).toBeVisible()
  })
})

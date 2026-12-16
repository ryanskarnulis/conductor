import { describe, expect, it } from 'vitest'
import { ApiError, ApiTimeoutError } from '../../api/client'
import type { AgentMessage } from '../../types/agent'
import { answerTo, turnMayStillRun } from './followTurn'

function message(overrides: Partial<AgentMessage>): AgentMessage {
  return {
    id: 1,
    conversation_id: 1,
    role: 'user',
    content: 'hello',
    tool_calls: null,
    stop_reason: null,
    created_at: '2026-12-02T00:00:00Z',
    ...overrides,
  }
}

describe('turnMayStillRun', () => {
  it('is true for a client time-out and a gateway 502/504', () => {
    expect(turnMayStillRun(new ApiTimeoutError(360_000))).toBe(true)
    expect(turnMayStillRun(new ApiError(504, null))).toBe(true)
    expect(turnMayStillRun(new ApiError(502, null))).toBe(true)
    expect(turnMayStillRun(new ApiError(504, { detail: { not: 'a string' } }))).toBe(true)
  })

  it('is true for a dropped connection: the browser rejects with a plain network error (#321)', () => {
    expect(turnMayStillRun(new TypeError('Failed to fetch'))).toBe(true)
    expect(turnMayStillRun(new TypeError('Load failed'))).toBe(true)
    expect(turnMayStillRun(new TypeError('NetworkError when attempting to fetch resource.'))).toBe(true)
  })

  it('is false for an error the backend itself gave, and for anything else', () => {
    expect(turnMayStillRun(new ApiError(502, { detail: 'The model provider is down.' }))).toBe(false)
    expect(turnMayStillRun(new ApiError(500, null))).toBe(false)
    expect(turnMayStillRun(new ApiError(429, { detail: 'slow down' }))).toBe(false)
    expect(turnMayStillRun(new ApiError(404, null))).toBe(false)
    expect(turnMayStillRun(new Error('something else'))).toBe(false)
  })
})

describe('answerTo', () => {
  const earlier = [message({ id: 1, content: 'yes' }), message({ id: 2, role: 'assistant', content: 'old', stop_reason: 'completed' })]

  it('is null until an answer follows the sent words', () => {
    expect(answerTo(earlier, 'yes', 2)).toBeNull()
    expect(answerTo([...earlier, message({ id: 3, content: 'yes' })], 'yes', 2)).toBeNull()
  })

  it('finds the answer after the new user turn, not an older identical one', () => {
    const answer = message({ id: 4, role: 'assistant', content: 'new', stop_reason: 'completed' })
    expect(answerTo([...earlier, message({ id: 3, content: ' yes ' }), answer], 'yes', 2)).toBe(answer)
  })

  it('skips a job or thread note that landed first', () => {
    const answer = message({ id: 5, role: 'assistant', content: 'new', stop_reason: 'completed' })
    const messages = [
      ...earlier,
      message({ id: 3, content: 'yes' }),
      message({ id: 4, role: 'assistant', content: 'job done', stop_reason: 'job_note' }),
      answer,
    ]
    expect(answerTo(messages, 'yes', 2)).toBe(answer)
  })

  it('matches an incognito turn, whose words were never written', () => {
    const answer = message({ id: 4, role: 'assistant', content: '(incognito)', stop_reason: 'completed', incognito: true })
    expect(answerTo([...earlier, message({ id: 3, content: '(incognito)', incognito: true }), answer], 'secret', 2)).toBe(answer)
  })
})

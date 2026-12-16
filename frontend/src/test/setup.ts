import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach, vi } from 'vitest'

// globals: true isn't set, so Testing Library's auto-cleanup never registers.
// Unmount between tests so rendered DOM doesn't leak across cases.
afterEach(cleanup)

// No test reaches a real model: a page line (#314, #317, #323) stays a
// spinner unless the test scripts `writePageLine`.
vi.mock('../api/pageLine', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../api/pageLine')>()),
  writePageLine: vi.fn(() => new Promise<string>(() => {})),
}))

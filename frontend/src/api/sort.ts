import { apiClient } from './client'
import type { Filing, SortStatus } from '../types/sort'

// Music's sorting routes, reached through conductor's fleet action proxy
// (`/api/fleet/{app}/actions/…`, backend `app/api/routes_fleet.py`). The page
// never dials music directly: that would need CORS on music and would make it
// the first app in the fleet a foreign page can write to.
const ACTIONS = '/api/fleet/music/actions'

// No limit of its own. The proxy's read timeout (`_READ_TIMEOUT`, 30 s) decides
// when music has not answered and says so with a 504; a shorter page limit gave
// up while the filing could still land, and the person's retry was then refused.
// `null` also keeps apiClient's own 30 s default from becoming that limit.
const NO_PAGE_DEADLINE = null

export async function getWorklist(signal?: AbortSignal): Promise<SortStatus> {
  const res = await apiClient(`${ACTIONS}/`, { signal, timeoutMs: NO_PAGE_DEADLINE })
  return (await res.json()) as SortStatus
}

export async function openGroup(artist: string, signal?: AbortSignal): Promise<SortStatus> {
  const res = await apiClient(`${ACTIONS}/artists/${encodeURIComponent(artist)}`, {
    signal,
    timeoutMs: NO_PAGE_DEADLINE,
  })
  return (await res.json()) as SortStatus
}

export async function fileSongs(filing: Filing, signal?: AbortSignal): Promise<SortStatus> {
  const res = await apiClient(`${ACTIONS}/filings`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(filing),
    signal,
    timeoutMs: NO_PAGE_DEADLINE,
  })
  return (await res.json()) as SortStatus
}

/**
 * Cordis plugin: BM25 ``search`` + grounded ``submit_report`` for native_ma Sub.
 * Talks to the Python BM25 HTTP sidecar (NATIVE_MA_BM25_URL).
 */
import { defineTool } from '@deepseek-ai/dsh-tools'

export const name = 'native-ma-bm25-search'
export const inject = ['tools']

async function postJson(path, body, signal) {
  const base = (process.env.NATIVE_MA_BM25_URL || '').replace(/\/$/, '')
  if (!base) {
    throw new Error('NATIVE_MA_BM25_URL is not set (BM25 sidecar not started)')
  }
  const res = await fetch(`${base}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  const text = await res.text()
  let payload
  try {
    payload = JSON.parse(text)
  } catch {
    throw new Error(`BM25 sidecar returned non-JSON (HTTP ${res.status}): ${text.slice(0, 200)}`)
  }
  return { res, payload }
}

async function callSearch(query, signal) {
  const { res, payload } = await postJson('/search', { query }, signal)
  if (!res.ok) {
    if (payload?.error === 'budget_exhausted') {
      return payload
    }
    throw new Error(payload?.error || `BM25 sidecar HTTP ${res.status}`)
  }
  return payload
}

async function callSubmitReport(report, signal) {
  const { res, payload } = await postJson('/submit_report', { report }, signal)
  if (!res.ok) {
    const errs = Array.isArray(payload?.errors) ? payload.errors.join('; ') : ''
    throw new Error(
      (payload?.message || 'submit_report rejected') + (errs ? ` | ${errs}` : ''),
    )
  }
  return payload
}

function parseMaybeJson(value, fallback) {
  if (value == null || value === '') return fallback
  if (typeof value !== 'string') return value
  try {
    return JSON.parse(value)
  } catch {
    return value
  }
}

export function apply(ctx) {
  // eslint-disable-next-line no-console
  console.error(
    '[native-ma-bm25-search] registering search+submit_report; sidecar=',
    process.env.NATIVE_MA_BM25_URL || '',
  )

  ctx.tools.register(
    defineTool({
      name: 'search',
      description:
        'BrowseComp-Plus BM25 corpus search. Pass a short 3-8 keyword query. ' +
        'Returns top-k hits with docid, score, title, and snippet. ' +
        'Do not paste the full subgoal. When budget is exhausted, call submit_report.',
      parameters: {
        query: {
          type: 'string',
          required: true,
          description: '3-8 keyword search query (exact string sent to BM25)',
        },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: true,
        },
        render: (_args, value) => [
          {
            type: 'text',
            text: typeof value === 'string' ? value : JSON.stringify(value, null, 2),
          },
        ],
      },
      timeoutMs: 120000,
      async execute(args, exec) {
        const query = String(args?.query ?? '').trim()
        if (!query) {
          throw new Error('search.query must be a non-empty string')
        }
        // eslint-disable-next-line no-console
        console.error('[native-ma-bm25-search] execute search q=', query)
        const payload = await callSearch(query, exec?.signal)
        if (payload?.error === 'budget_exhausted') {
          throw new Error(payload.message || 'search budget exhausted')
        }
        return payload
      },
    }),
  )

  ctx.tools.register(
    defineTool({
      name: 'submit_report',
      description:
        'Submit the final grounded Sub REPORT. Required after searching. ' +
        'answer_or_finding must be a short span that appears in search snippets; ' +
        'evidence quotes must be copied verbatim from snippets; claims required. ' +
        'Rejected reports must be fixed and resubmitted — do not invent quotes.',
      parameters: {
        subgoal: {
          type: 'string',
          required: true,
          description: 'The Main subgoal being answered',
        },
        status: {
          type: 'string',
          required: true,
          description: 'SUPPORTED | PARTIAL | FAILED',
        },
        answer_or_finding: {
          type: 'string',
          required: true,
          description: 'Short Exact-Answer span present in search snippets',
        },
        claims: {
          type: 'string',
          required: true,
          description: 'JSON array of short fact strings, e.g. ["Nickname is Psycho Sally"]',
        },
        evidence: {
          type: 'string',
          required: true,
          description:
            'JSON array of {doc_id, quote_or_snippet, source_rank} with verbatim snippet quotes',
        },
        // Optional fields: omit ``required`` (dsh-tools forbids required:false).
        sources: {
          type: 'string',
          description: 'Optional JSON array of docids',
        },
        remaining_uncertainty: {
          type: 'string',
          description: 'Optional remaining uncertainty',
        },
        suggested_next_hop: {
          type: 'string',
          description: 'Optional next-hop suggestion for Main',
        },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: true,
        },
        render: (_args, value) => [
          {
            type: 'text',
            text: typeof value === 'string' ? value : JSON.stringify(value, null, 2),
          },
        ],
      },
      timeoutMs: 30000,
      async execute(args, exec) {
        const report = {
          subgoal: String(args?.subgoal ?? ''),
          status: String(args?.status ?? 'PARTIAL'),
          answer_or_finding: String(args?.answer_or_finding ?? '').trim(),
          claims: parseMaybeJson(args?.claims, []),
          evidence: parseMaybeJson(args?.evidence, []),
          sources: parseMaybeJson(args?.sources, []),
          remaining_uncertainty: String(args?.remaining_uncertainty ?? ''),
          suggested_next_hop: String(args?.suggested_next_hop ?? ''),
        }
        // eslint-disable-next-line no-console
        console.error(
          '[native-ma-bm25-search] submit_report finding=',
          report.answer_or_finding.slice(0, 80),
        )
        return callSubmitReport(report, exec?.signal)
      },
    }),
  )
}

# AI Insights controls

Snwolley explains numbers the app already computed. It is not the source of truth.

Context includes KPIs, grouped SQL findings, model metrics, top drivers and risk summaries. We don't intentionally send customer-level feature rows or contact columns.

## Keys and logging
- Key comes from `SNWOLLEY_API_KEY` in the request header only
- Prompt text lives in `prompts/`
- Email/phone-like strings are scrubbed from prompts and audit logs (common patterns only)
- Cache entries are scoped to workspace + dataset

## Review
The system prompt tells the model to stay inside CONTEXT and admit gaps. A simple number check flags values that never appeared in the context — useful warning, not a proof of truth.

AI text is labelled in the UI and exports. Compare it to the SQL/ML numbers before sharing. If the API is down or the key is missing, the app says so instead of inventing an answer.

# ClaudeSdk

Claude Agent SDK tool-use examples plus a small set of **Claude Certified Architect —
Foundations** study and best-practices guides.

## Layout

```
.
├── examples/          # Runnable TypeScript SDK examples
├── docs/              # HTML guides (served via GitHub Pages)
├── study-materials/   # Official exam guide PDF
├── .env.example       # Template for required environment variables
└── package.json
```

## Examples

| # | File | Focus |
|---|------|-------|
| 01 | `examples/01-basic-tool.ts` | Defining and calling a single tool |
| 02 | `examples/02-tool-response.ts` | Returning tool results to the model |
| 03 | `examples/03-multi-tool.ts` | Coordinating multiple tools |
| 04 | `examples/04-streaming-tools.ts` | Streaming tool calls |
| 05 | `examples/05-multi-agent-research.ts` | Multi-agent research workflow |
| 06 | `examples/06-structured-extraction.ts` | Structured extraction with schemas |

## Getting started

Requires Node.js 20+.

1. Install dependencies:
   ```bash
   npm install
   ```
2. Create your local env file and add your API key:
   ```bash
   cp .env.example .env
   ```
3. Run an example (each script loads `.env` via `tsx --env-file=.env`):
   ```bash
   npm run example:01
   ```

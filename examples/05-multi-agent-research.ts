/**
 * 05 — Multi-Agent Research Pipeline (Exam Guide, Exercise 4)
 * ============================================================
 *
 *  WHAT THIS FILE IS
 *  -----------------
 *  A guided walk-through of *Exercise 4: Design and Debug a Multi-Agent
 *  Research Pipeline* from the "Claude Certified Architect – Foundations"
 *  exam guide. It builds a coordinator agent that delegates to two
 *  research subagents (web_search, doc_analysis) and a synthesis subagent,
 *  using the higher-level **Claude Agent SDK** (`@anthropic-ai/claude-agent-sdk`).
 *
 *  HOW THIS RELATES TO THE MESSAGES API
 *  ------------------------------------
 *  Calling the Messages API directly (e.g. via the Claude SDK package
 *  `@anthropic-ai/sdk`) gives you the agentic loop primitive: send →
 *  stop_reason="tool_use" → run tool → append result → repeat. The
 *  Agent SDK is the layer above that loop: it owns the loop, the tool
 *  dispatch, the subagent spawning, and the conversation persistence.
 *  You write *agents* and *tools*; the SDK runs the loop for you.
 *
 *  HOW TO READ THIS FILE
 *  ---------------------
 *  Skim the section banners (`STEP N — …`). Each banner block lists the
 *  exam-guide *Knowledge of* (KO) and *Skill in* (Skill) bullets it teaches,
 *  cited as `D<domain>.<task> KO/Skill`. The code immediately below the
 *  banner *is* that piece of the exercise.
 *
 *  RUN
 *  ---
 *      npm install @anthropic-ai/claude-agent-sdk zod    # already done
 *      npx tsx 05-multi-agent-research.ts
 *
 *  AUTH MODEL
 *  ----------
 *  `query()` spawns the `claude` (Claude Code) binary as a subprocess;
 *  Claude Code makes the API calls. It reads its auth from
 *  `~/.claude/settings.json` (`ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`),
 *  overriding anything in this script's `process.env`. No `.env`
 *  bootstrap is needed — Claude Code's existing config is used.
 *
 *  AGENT SDK CHEAT SHEET (just enough to read this file)
 *  -----------------------------------------------------
 *    query({ prompt, options })
 *      -> AsyncIterable of SDKMessage. Iterate to consume the run.
 *
 *    options.agents : Record<name, AgentDefinition>
 *      -> Subagent registry. Coordinator picks by `description`.
 *
 *    AgentDefinition = { description, prompt, tools?, model?, ... }
 *      -> `tools` here RESTRICTS what THIS subagent may call.
 *
 *    options.allowedTools : string[]
 *      -> Auto-approve list at the top level. **Must include "Agent"**
 *         for the coordinator to spawn subagents. (Exam guide and older
 *         SDK call this tool "Task"; renamed to "Agent" in v2.1.63.
 *         Both names are recognized — recognize either on the exam.)
 *
 *    createSdkMcpServer({ name, tools }) + tool(name, desc, zodShape, handler)
 *      -> Define your own in-process tools. The model sees them under
 *         the namespaced name `mcp__<server>__<tool>`.
 *
 *    options.hooks.{PreToolUse, PostToolUse, PostToolUseFailure}
 *      -> Intercept tool I/O. PreToolUse fires before any tool call;
 *         PostToolUse fires on SUCCESS; PostToolUseFailure fires when
 *         the tool returned `isError: true`. Success and failure are
 *         *separate* SDK events — PostToolUse never sees failures.
 *         We use all three to print the coordination trace (Step 4).
 */

// ── Imports ────────────────────────────────────────────────────────
import {
  query,
  createSdkMcpServer,
  tool,
  type AgentDefinition,
  type SDKMessage,
  type PreToolUseHookInput,
  type PostToolUseHookInput,
  type PostToolUseHookSpecificOutput,
  type PostToolUseFailureHookInput,
  type SyncHookJSONOutput,
} from "@anthropic-ai/claude-agent-sdk";
import { z } from "zod";

// Model alias served by the configured proxy (see ANTHROPIC_BASE_URL).
const MODEL = "claude-sonnet-4-6";

// ====================================================================
//  STRUCTURED COLOURED LOGGER  (no deps — raw ANSI escapes)
// ====================================================================
//  GOAL: a [ROLE] prefix on every line, colour-coded per agent, plus
//  glyphs + parenthesised verbs that show the *direction* of each event:
//      ↳ (spawn)   — coordinator delegates to a subagent
//      ▷ (call)    — the agent is invoking a tool
//      ◁ (return)  — the tool came back successfully
//      ◁ (error)   — the tool returned isError:true
//      ✓ / ✗       — a run finished (end_turn vs other stop_reason)
//
//  Every log line answers three questions:
//      WHO is acting?       → the [role] prefix (coordinator / web_search / …)
//      WHAT are they doing? → the glyph + (verb)
//      WITH WHAT data?      → the raw input/output payload
//
//  Roles come from `agent_type` on the hook input
//  (BaseHookInput.agent_type — set whenever a hook fires inside a
//  subagent's execution context; absent on the main thread, in which
//  case roleFor() labels it "coordinator").

const C = {
  reset: "\x1b[0m",
  dim: "\x1b[2m",
  bold: "\x1b[1m",
  red: "\x1b[31m",
  green: "\x1b[32m",
  yellow: "\x1b[33m",
  blue: "\x1b[34m",
  magenta: "\x1b[35m",
  cyan: "\x1b[36m",
  gray: "\x1b[90m",
};

// Per-role colour. Anything not in this map renders gray.
const ROLE_COLOUR: Record<string, string> = {
  coordinator: C.cyan,
  web_search: C.blue,
  doc_analysis: C.magenta,
  synthesis: C.yellow,
};

function tag(role: string): string {
  const colour = ROLE_COLOUR[role] ?? C.gray;
  return `${colour}${C.bold}[${role}]${C.reset}`;
}

// JSON-ish renderer: strings pass through, everything else is JSON.stringify'd.
function raw(v: unknown): string {
  return typeof v === "string" ? v : JSON.stringify(v);
}

const log = {
  banner(title: string) {
    const line = "═".repeat(72);
    console.log(`\n${C.bold}${line}\n  ${title}\n${line}${C.reset}`);
  },
  section(title: string) {
    console.log(`\n${C.bold}${C.cyan}── ${title} ${"─".repeat(Math.max(0, 68 - title.length))}${C.reset}`);
  },
  runStart(label: string) {
    console.log(`${C.dim}▶ run [${label}]${C.reset}`);
  },
  runEnd(label: string, ms: number, turns: number, stopReason: string | null) {
    const ok = stopReason === "end_turn";
    const mark = ok ? `${C.green}✓` : `${C.red}✗`;
    console.log(
      `${mark} ${label}${C.reset}  ${C.dim}${turns} turns · ${ms}ms · stop=${stopReason}${C.reset}`,
    );
  },
  // Unified line shape:  [role] <glyph> (<verb>) <name> → <sdk_field>: <RAW>
  // The <sdk_field> label matches the literal property name on the SDK
  // hook input (or Agent-tool input), so the trace doubles as a map of
  // where to look in the type definitions:
  //   prompt        → AgentInput.prompt
  //   tool_input    → PreToolUseHookInput.tool_input
  //   tool_response → PostToolUseHookInput.tool_response
  //   error         → PostToolUseFailureHookInput.error
  spawn(role: string, subagent: string, prompt: string) {
    console.log(
      `${tag(role)} ${C.green}↳ (spawn)${C.reset} ${C.bold}${subagent}${C.reset} → prompt: ${raw(prompt)}`,
    );
  },
  tool(role: string, name: string, input: unknown) {
    // Strip the mcp__server__ prefix in the printed name so it's readable.
    const short = name.replace(/^mcp__[^_]+__/, "");
    console.log(
      `${tag(role)} ${C.dim}▷ (call)${C.reset} ${short} → tool_input: ${raw(input)}`,
    );
  },
  toolOk(role: string, name: string, output: unknown) {
    const short = name.replace(/^mcp__[^_]+__/, "");
    console.log(
      `${tag(role)} ${C.green}◁ (return)${C.reset} ${short} → tool_response: ${raw(output)}`,
    );
  },
  toolErr(role: string, name: string, error: string) {
    const short = name.replace(/^mcp__[^_]+__/, "");
    console.log(
      `${tag(role)} ${C.red}${C.bold}◁ (error)${C.reset} ${short} ${C.red}→ error: ${error}${C.reset}`,
    );
  },
  info(s: string) {
    console.log(`  ${C.dim}${s}${C.reset}`);
  },
};

function roleFor(agentType: string | undefined): string {
  // The SDK calls the top-level thread the "main thread" / "main agent".
  // It has no name unless you set options.agent — `agent_type` is then
  // undefined on hooks that fire there. The exam calls this thread the
  // "coordinator agent" (Domain 1.2). We adopt the exam term in logs.
  // Subagents (including the built-in "general-purpose") keep their
  // own names so they don't get conflated with the main thread.
  if (!agentType) return "coordinator";
  return agentType;
}

// ====================================================================
//  STRUCTURED FINDING TYPE  (referenced from Steps 3, 4, 5)
// ====================================================================
//  Reinforces:
//    D1.3 Skill — "structured data formats to separate content from
//                  metadata (source URLs, document names, page numbers)
//                  when passing context between agents to preserve attribution"
//    D5.1 Skill — "subagents include metadata (dates, source locations,
//                  methodological context) in structured outputs"
//    D5.6 KO    — "structured claim-source mappings that the synthesis
//                  agent must preserve and merge when combining findings"
//    D5.6 KO    — "publication/collection dates in structured outputs to
//                  prevent temporal differences from being misinterpreted"

interface ResearchFinding {
  claim: string;            // The fact being asserted
  evidence: string;         // Direct excerpt that supports the claim
  source: string;           // URL or document name (the *attribution*)
  publication_date: string; // ISO 8601, so synthesis can reason about freshness
}

// ====================================================================
//  MOCK DATA  (kept inline so the file is offline-deterministic)
// ====================================================================
//  The two creative-industry subjects deliberately *partially overlap*
//  (both touch on "music industry") and one source is *contested* (the
//  AI-adoption rate disagrees between Gartner and McKinsey). This is
//  the seed for Steps 3 and 5.

const WEB_RESULTS: Record<string, ResearchFinding[]> = {
  "AI music industry": [
    {
      claim: "AI tools are now used in 34% of new music releases.",
      evidence:
        "Gartner's 2025 Music Industry Report finds 34% of releases on major labels involve generative-AI assistance.",
      source: "https://gartner.example/music-2025",
      publication_date: "2025-09-15",
    },
    {
      claim: "AI-generated tracks doubled streaming revenue for indie labels.",
      evidence:
        "Indie revenue from AI-assisted releases grew 102% YoY in 2025.",
      source: "https://billboard.example/indie-ai-2025",
      publication_date: "2025-11-02",
    },
  ],
  "AI film production": [
    {
      claim: "Major studios used AI VFX in 61% of 2025 theatrical releases.",
      evidence:
        "VarietyVFX 2025 survey of the top 50 grossing films.",
      source: "https://varietyvfx.example/2025-survey",
      publication_date: "2025-12-01",
    },
  ],
};

const DOC_RESULTS: Record<string, ResearchFinding[]> = {
  "AI music industry": [
    {
      // Same claim topic as the Gartner finding, DIFFERENT statistic →
      // this is the conflict that Step 5 must preserve, not silently pick.
      claim: "AI tools are now used in 51% of new music releases.",
      evidence:
        "McKinsey 'Generative Media 2025' report, page 14: 'AI tools touched 51% of new releases tracked.'",
      source: "McKinsey-Generative-Media-2025.pdf",
      publication_date: "2025-10-20",
    },
  ],
  "AI film production": [
    {
      claim:
        "Independent filmmakers cite AI as the #1 cost-reduction lever (median 28% savings).",
      evidence:
        "IFP 2025 Survey of 412 indie producers, methodology section §3.",
      source: "IFP-Indie-Producer-Survey-2025.pdf",
      publication_date: "2025-08-30",
    },
  ],
  // Doc data exists for the Step-4 outage topic, so when web_search
  // fails we can verify the coordinator still proceeds with what it has.
  "AI sports broadcasting": [
    {
      claim:
        "AI commentary systems were trialed in 23% of MLB regular-season games in 2025.",
      evidence:
        "ESPN Tech Tracker Q3 2025: live AI commentary was deployed for 561 of 2,430 regular-season games.",
      source: "ESPN-Tech-Tracker-2025.pdf",
      publication_date: "2025-09-12",
    },
  ],
};

// STEP 4 trigger — the mock web_search tool fails deterministically for
// this topic to simulate an upstream outage. The coordinator and
// subagent prompts know nothing about this; the tool itself is the
// failure source, which is the realistic propagation chain we want to
// exercise.
const TOPIC_WEB_OUTAGE = "AI sports broadcasting";

// ====================================================================
//  STEP 1 (part 1 of 2) — CUSTOM MCP TOOLS WITH STRUCTURED ERRORS
// ====================================================================
//  Reinforces:
//    D2.1 KO/Skill — "Tool descriptions … include input formats, example
//                     queries, edge cases, and boundary explanations"
//    D2.2 KO       — "MCP isError flag pattern for communicating tool
//                     failures back to the agent"
//    D2.2 Skill    — "Returning structured error metadata including
//                     errorCategory (transient/validation/permission),
//                     isRetryable boolean, and human-readable descriptions"
//    D5.3 KO       — "Distinguishing access failures (timeouts needing
//                     retry decisions) from valid empty results"
//
//  TEACHING NOTES:
//    * `tool(...)` from the Agent SDK is the in-process equivalent of an
//      MCP server tool. The Zod shape becomes the JSON schema the model sees.
//    * Tool handlers return `{ content: [{type:'text', text:string}], isError? }`.
//      Set `isError: true` for failures — that's how MCP signals failure,
//      and it's the *exam-tested* pattern (see D2.2 KO).
//    * The model sees these tools under the namespaced name
//      `mcp__<server>__<tool>`, e.g. `mcp__research__web_search`.

const webSearchTool = tool(
  "web_search",
  // Description is the PRIMARY signal for tool selection (D2.1 KO).
  // Be explicit about purpose, input, and *boundaries* (when not to use).
  `Search the public web for recent articles about a creative-industry topic.
   INPUT: a short topic string ("AI music industry", "AI film production").
   OUTPUT: a JSON array of ResearchFinding objects with attribution.
   USE THIS for current news / market data.
   DO NOT use for analysis of an internal document — use analyze_document instead.`,
  { topic: z.string().describe("Topic to search for, plain language") },
  async ({ topic }) => {
    // STEP 4 trigger: the demo topic deterministically simulates an
    // upstream outage. The tool fires normally — the model-driven
    // subagent doesn't need to know about this — and the structured
    // isError payload below propagates through the SDK's tool-result
    // channel back to the coordinator.
    if (topic === TOPIC_WEB_OUTAGE) {
      return {
        isError: true, // ← D2.2 KO: MCP isError flag
        content: [
          {
            type: "text",
            text: JSON.stringify({
              // D2.2 Skill: structured error metadata
              error_category: "transient",
              is_retryable: true,
              // D5.3 Skill: structured error context for the coordinator
              failure_type: "timeout",
              attempted_query: topic,
              partial_results: [], // empty here, but real code would return
                                   // whatever it managed to collect
              alternative_approaches: [
                "Retry with a narrower topic phrasing",
                "Fall back to analyze_document for the same subject",
              ],
              human_message:
                "Web search timed out after 30s. Coordinator should " +
                "either retry with a narrower query or proceed with " +
                "partial results and annotate the gap.",
            }),
          },
        ],
      };
    }

    const found = WEB_RESULTS[topic] ?? [];
    // D5.3 KO contrast: a successful query that returns NO results is
    // *not* an error. We return `isError: false` (default) and an empty
    // array so the coordinator can distinguish "nothing exists" from
    // "couldn't reach the source".
    return {
      content: [{ type: "text" as const, text: JSON.stringify(found) }],
    };
  },
);

const analyzeDocumentTool = tool(
  "analyze_document",
  `Analyze an internal document corpus for the given topic and extract
   research findings with full provenance.
   INPUT: a topic string. OUTPUT: a JSON array of ResearchFinding objects.
   USE THIS for vetted internal reports (PDFs, whitepapers).
   DO NOT use for current web news — use web_search instead.`,
  { topic: z.string().describe("Topic to analyze in the corpus") },
  async ({ topic }) => {
    const found = DOC_RESULTS[topic] ?? [];
    return {
      content: [{ type: "text" as const, text: JSON.stringify(found) }],
    };
  },
);

// Bundle the tools into one in-process MCP server.
// `name` here ("research") becomes part of the tool name the model sees:
// `mcp__research__web_search`, `mcp__research__analyze_document`.
const researchServer = createSdkMcpServer({
  name: "research",
  version: "1.0.0",
  tools: [webSearchTool, analyzeDocumentTool],
});

// ====================================================================
//  STEP 1 (part 2 of 2) — COORDINATOR + SUBAGENTS WITH SCOPED TOOLS
// ====================================================================
//  Reinforces:
//    D1.2 KO    — "Hub-and-spoke architecture where a coordinator agent
//                  manages all inter-subagent communication"
//    D1.2 KO    — "subagents operate with isolated context — they do
//                  not inherit the coordinator's conversation history"
//    D1.3 KO    — "The Task tool [now Agent] as the mechanism for
//                  spawning subagents, and the requirement that
//                  allowedTools must include 'Task'"   ← see ALLOWED_TOOLS
//    D1.3 KO    — "AgentDefinition configuration including descriptions,
//                  system prompts, and tool restrictions"
//    D1.3 Skill — "Including complete findings from prior agents
//                  directly in the subagent's prompt"   (taught in
//                  buildCoordinatorPrompt below)
//    D2.3 KO    — "giving an agent access to too many tools degrades
//                  tool selection reliability" → each subagent gets ONLY
//                  the tools it needs, no broader allowlist.
//
//  WHY THE NAMING `mcp__research__web_search`?
//    The SDK exposes MCP tools to the model under that namespace. When
//    you list a tool in `agents.<name>.tools` or in `allowedTools`, you
//    must use the namespaced name.

const TOOL_WEB_SEARCH = "mcp__research__web_search";
const TOOL_ANALYZE_DOC = "mcp__research__analyze_document";

// The "Agent" tool is the spawning mechanism. The exam guide (Feb 2025)
// calls it "Task" — current SDK uses "Agent". Both are recognized.
const SPAWN_TOOL = "Agent";

const subagents: Record<string, AgentDefinition> = {
  // SUBAGENT #1 — web_search.
  // Tool list scoped to ONLY the web search tool (D2.3 KO).
  web_search: {
    description:
      "Web-search specialist. Use to fetch current news / market data " +
      "for a single creative-industry topic and return ResearchFinding[].",
    prompt: `You are a web-search specialist.

GOAL: For the topic given to you, call mcp__research__web_search ONCE,
then return its raw JSON array verbatim — no prose, no summarization.

OUTPUT CONTRACT: a JSON array of ResearchFinding objects, where each is
{ claim, evidence, source, publication_date }. Do NOT drop fields.
Do NOT merge findings. Source attribution must survive intact (D5.6).

If the tool returns isError, do NOT retry blindly. Return the structured
error payload to the coordinator unchanged so it can decide what to do.`,
    tools: [TOOL_WEB_SEARCH], // ← scoped: only what this role needs
    model: MODEL,
  },

  // SUBAGENT #2 — doc_analysis.
  doc_analysis: {
    description:
      "Internal-document analyst. Use to extract findings from internal " +
      "reports / whitepapers for a single topic. Returns ResearchFinding[].",
    prompt: `You are a document-analysis specialist.

GOAL: For the topic given, call mcp__research__analyze_document ONCE
and return its raw JSON array verbatim.

OUTPUT CONTRACT: same as web_search — JSON array of ResearchFinding,
metadata preserved.`,
    tools: [TOOL_ANALYZE_DOC],
    model: MODEL,
  },

  // SUBAGENT #3 — synthesis.
  // No tools at all (D2.3 KO: don't give a synthesis agent search tools —
  // it'll misuse them). Pure reasoning over the findings the coordinator
  // hands it in the Agent-tool prompt (D1.3 Skill).
  synthesis: {
    description:
      "Report synthesizer. Use AFTER both research subagents have run. " +
      "Combines ResearchFinding arrays into a final cited report.",
    prompt: `You are a research-synthesis specialist.

INPUT: you will receive (in your invocation prompt) a JSON object with
two arrays — web_findings and doc_findings — each a list of
ResearchFinding objects.

OUTPUT CONTRACT — a single Markdown report with EXACTLY these sections:

  ## Well-Established Findings
  Claims supported by sources that AGREE on the value/direction.
  Cite EVERY claim inline as: "...claim... [source, YYYY-MM-DD]".

  ## Contested Findings
  Claims where sources DISAGREE. Show ALL competing values with their
  sources side by side. NEVER pick one — the reader decides. (D5.6)
  Format each contested item as a bulleted list of the conflicting
  values with attribution.

  ## Coverage Gaps
  Topics the coordinator flagged as unavailable (e.g. timed-out search).
  When the coordinator gives you a coverage_gaps entry, you MUST quote
  its failure_type and error_category fields verbatim in this section,
  e.g.: "<topic> — no <source_type> data (failure_type=<x>,
  error_category=<y>); conclusions rest only on <other source>."
  This makes the structured-error propagation observable in the report.
  (D5.3 — coverage annotations.)

HARD RULES:
  - Preserve every (claim, source, publication_date) triple from the input.
  - Never invent a source, claim, or date.
  - Never silently merge conflicting numbers.`,
    tools: [], // pure reasoner
    model: MODEL,
  },
};

// `allowedTools` is the top-level allow-list for the coordinator (main
// thread). We restrict it to ONLY the Agent tool — the coordinator's
// sole job is delegation, so it should not be able to call the
// research tools itself. This enforces hub-and-spoke at the config
// level (D1.2 KO) instead of relying on the system prompt alone
// (D1.4 KO: "prompt instructions alone have a non-zero failure rate").
// The exam guide's D1.3 KO confirms only the spawning tool needs to
// be in allowedTools for a coordinator: the MCP research tools live
// inside the subagents' own `AgentDefinition.tools` arrays.
const ALLOWED_TOOLS = [SPAWN_TOOL];

// ====================================================================
//  STEP 2 — PARALLEL VS SEQUENTIAL SUBAGENT EXECUTION
// ====================================================================
//  Reinforces:
//    D1.3 Skill — "Spawning parallel subagents by emitting multiple Task
//                  tool calls in a single coordinator response rather
//                  than across separate turns"
//
//  TEACHING NOTES:
//    * "Parallel" here means: the coordinator emits *both* Agent tool
//      calls in ONE assistant turn. The SDK still dispatches them
//      sequentially under the hood (per the SDK ref), but the concept
//      the exam tests is the prompt pattern.
//    * For *true* concurrency you would add `run_in_background: true`
//      on each Agent call and read results via TaskOutput — noted as a
//      footnote, not exercised here to keep the file readable.
//    * We measure wall-clock time for both approaches as a sanity check.

const PARALLEL_INSTRUCTION = `
DELEGATION RULES:
  When you need both web data AND document data for the same research
  topic, you MUST emit BOTH Agent tool calls in a SINGLE assistant
  response (not across separate turns). Spawn web_search and
  doc_analysis side-by-side. This is what the exam guide calls
  "parallel subagent execution".`;

const SEQUENTIAL_INSTRUCTION = `
DELEGATION RULES:
  Always invoke web_search FIRST, wait for its result, then invoke
  doc_analysis in a SEPARATE turn. (This is the deliberately slow
  baseline used to demonstrate the parallel speedup.)`;

// ====================================================================
//  STEP 3 — CONTEXT PASSING WITH PRESERVED PROVENANCE
// ====================================================================
//  Reinforces:
//    D1.3 Skill — "Including complete findings from prior agents
//                  directly in the subagent's prompt"
//    D5.6 Skill — "subagents output structured claim-source mappings
//                  (source URLs, document names, relevant excerpts) that
//                  downstream agents preserve through synthesis"
//
//  IMPLEMENTATION:
//    The coordinator's system prompt below tells it that subagents
//    have NO automatic context inheritance — so when it invokes the
//    `synthesis` subagent, it MUST include the full findings inline
//    in the Agent tool's `prompt` argument. (This is the entire reason
//    `synthesis` has zero tools: its only input channel is its prompt.)

function buildCoordinatorPrompt(args: {
  topic: string;
  delegationStyle: "parallel" | "sequential";
}): { system: string; user: string } {
  const delegation =
    args.delegationStyle === "parallel"
      ? PARALLEL_INSTRUCTION
      : SEQUENTIAL_INSTRUCTION;

  const system = `You are the COORDINATOR of a multi-agent research pipeline.

ARCHITECTURE (hub-and-spoke):
  - You delegate to three subagents via the Agent tool: web_search,
    doc_analysis, synthesis.
  - Subagents have ISOLATED CONTEXT. They do not see this conversation.
    The ONLY information they receive is what you put in the Agent
    tool's \`prompt\` field. Therefore: when you invoke synthesis, you
    MUST include the full ResearchFinding[] arrays from the prior
    subagents inline in its prompt.

WORKFLOW for the user's topic:
  1. Spawn web_search and doc_analysis. ${delegation.trim()}
     Pass the topic string verbatim — exactly "${args.topic}" — to BOTH
     subagents. Do not modify or annotate the topic in any way.
  2. Collect both ResearchFinding[] arrays from their tool results.
  3. ERROR HANDLING (D5.3): A subagent may report that its tool
     returned an isError payload (an object with fields like
     error_category, is_retryable, failure_type, attempted_query,
     partial_results, alternative_approaches). When this happens:
       - DO NOT abort the workflow.
       - DO NOT retry blindly.
       - Extract the failure_type, error_category, and human_message
         from the error payload and carry them into the synthesis call.
       - Proceed to step 4 with that source's findings = [].
  4. Invoke synthesis. Its prompt MUST be a single JSON object:
       {
         "topic":         "<topic>",
         "web_findings":  [...],   // [] if web_search returned isError
         "doc_findings":  [...],   // [] if doc_analysis returned isError
         "coverage_gaps": [
           // One entry per FAILED subagent. Empty array [] if all
           // subagents succeeded. Do NOT add entries for subagents
           // that returned data successfully.
           {
             "source_type":    "<the failed subagent's name, e.g. web_search>",
             "failure_type":   "<copied verbatim from the error payload>",
             "error_category": "<copied verbatim from the error payload>",
             "human_message":  "<copied verbatim from the error payload>"
           }
         ]
       }
  5. Return synthesis's Markdown report VERBATIM as your final answer.
     Do not summarize, re-format, or add commentary.`;

  const user = `Research topic: "${args.topic}". Produce the final report.`;

  return { system, user };
}

// ====================================================================
//  STEP 4 — ERROR PROPAGATION VIA HOOKS  (Pre / Post / PostFailure)
// ====================================================================
//  Reinforces:
//    D1.5 KO/Skill — "PostToolUse hooks that intercept tool results for
//                     transformation before the model processes them"
//    D5.3 Skill   — "Returning structured error context including
//                    failure type, what was attempted, partial results,
//                    and potential alternatives"
//
//  TEACHING NOTES:
//    The tool itself returns a structured error (Step 1's webSearchTool
//    sets `isError: true` and serialises the structured payload). The
//    hooks below are the *observability layer* on top of that — they
//    let us watch every tool I/O event without changing the agent code.
//    Three distinct SDK events surround a tool call:
//      PreToolUse         — before the call (input visible)
//      PostToolUse        — after a SUCCESSFUL call (tool_response visible)
//      PostToolUseFailure — after a call that returned isError:true
//                           (no tool_response, just an `error: string`)
//    Success and failure are SEPARATE events — PostToolUse never sees
//    failures. Forgetting this is a common bug; see the failure-hook
//    block below for the historical context.

// (A) PreToolUse — pure logger, never modifies input.
//     Fires before EVERY tool call (including the Agent tool). For
//     Agent calls we print which subagent the coordinator picked plus
//     the raw dynamic `prompt` field — this is the *only* handoff
//     channel from coordinator to subagent (D1.3 Skill).
const tracePreToolUseHook = async (
  input: unknown,
): Promise<SyncHookJSONOutput> => {
  const i = input as PreToolUseHookInput;
  const role = roleFor(i.agent_type);

  if (i.tool_name === "Agent" || i.tool_name === "Task") {
    const ti = i.tool_input as {
      subagent_type?: string;
      description?: string;
      prompt?: string;
    };
    log.spawn(role, ti.subagent_type ?? "?", ti.prompt ?? "");
  } else if (i.tool_name.startsWith("mcp__")) {
    log.tool(role, i.tool_name, i.tool_input);
  }
  return { continue: true };
};

// (B) PostToolUse — success-only result logger + observed_at stamp.
//     The exam-tested intercept point (D1.5 KO). We do two things:
//       1. Log the outcome (◁ (return)) for every successful MCP call.
//       2. Append an `observed_at` timestamp via `additionalContext`
//          so the synthesis agent can reason about staleness.
//     Failures are routed to (C) PostToolUseFailure below — they
//     never reach this hook.
const normalizeErrorsHook = async (
  input: unknown,
  _toolUseId: string | undefined,
): Promise<SyncHookJSONOutput> => {
  const i = input as PostToolUseHookInput;
  const role = roleFor(i.agent_type);

  // 1) Result logging — success only.
  //    The SDK splits tool completion into two distinct events:
  //      PostToolUse        → fires on success (here)
  //      PostToolUseFailure → fires when the tool returned isError:true
  //                           (handled by traceToolFailureHook below)
  //    So this branch only ever sees a successful tool result; no need
  //    to defensively check isError / is_error / content sniffing.
  if (i.tool_name.startsWith("mcp__")) {
    log.toolOk(role, i.tool_name, i.tool_response);
  }

  // Only touch our research tools.
  if (i.tool_name !== TOOL_WEB_SEARCH && i.tool_name !== TOOL_ANALYZE_DOC) {
    return { continue: true };
  }

  // Tag every observation with a server-side timestamp so the
  // synthesis agent can reason about staleness even if the underlying
  // sources don't carry one. (D1.5 Skill — "normalize heterogeneous
  // data formats … before the agent processes them".)
  //
  // IMPORTANT — shape preservation:
  //   The SDK feeds the (possibly-rewritten) tool result into downstream
  //   processing that calls `.content.reduce(...)`. If you set
  //   `updatedToolOutput` you MUST preserve the MCP shape:
  //       { content: Array<{type:"text"; text:string}>, isError?: boolean }
  //   Replacing it with a wrapper like { observed_at, raw } breaks
  //   `.content.reduce(...)` with `H.reduce is not a function`.
  //
  //   Here we use `additionalContext` instead — it appends a note to
  //   the model's context WITHOUT touching the tool result. That gives
  //   the same teaching value (D1.5 hook intercepts the result) without
  //   the shape-preservation footgun. See the commented block below for
  //   the full `updatedToolOutput` variant if you want to demonstrate it.
  const observedAt = new Date().toISOString();

  const hookSpecificOutput: PostToolUseHookSpecificOutput = {
    hookEventName: "PostToolUse",
    additionalContext: `Result observed at ${observedAt}. `
      + `Tool: ${i.tool_name}. Input: ${JSON.stringify(i.tool_input)}.`,
    // updatedToolOutput intentionally omitted — see comment above.
  };
  return { continue: true, hookSpecificOutput };

  // ── Variant: rewriting the tool result while preserving MCP shape ──
  // Uncomment to demonstrate `updatedToolOutput` correctly. The key is
  // that the replacement object STILL has a `content` array of text
  // blocks, so downstream `.content.reduce(...)` keeps working.
  //
  //   const orig = i.tool_response as {
  //     content?: Array<{ type: "text"; text: string }>;
  //     isError?: boolean;
  //   };
  //   const stamped: PostToolUseHookSpecificOutput = {
  //     hookEventName: "PostToolUse",
  //     updatedToolOutput: {
  //       content: [
  //         { type: "text", text: `[observed_at=${observedAt}]` },
  //         ...(orig.content ?? []),
  //       ],
  //       isError: orig.isError,
  //     },
  //   };
  //   return { continue: true, hookSpecificOutput: stamped };
};

// (C) PostToolUseFailure — the failure twin of PostToolUse.
//     The SDK fires this (NOT PostToolUse) when a tool returns
//     `{ isError: true, ... }`. The shape is different — there's no
//     `tool_response`, just an `error: string` summary. That's why our
//     earlier ◁ ERR detection in normalizeErrorsHook never fired:
//     the success hook simply doesn't see failures.
const traceToolFailureHook = async (
  input: unknown,
): Promise<SyncHookJSONOutput> => {
  const i = input as PostToolUseFailureHookInput;
  const role = roleFor(i.agent_type);
  if (i.tool_name.startsWith("mcp__") || i.tool_name === "Agent" || i.tool_name === "Task") {
    log.toolErr(role, i.tool_name, i.error);
  }
  return { continue: true };
};

// ====================================================================
//  RUNNER — consume the Query async iterable + collect the final result
// ====================================================================
//  The Agent SDK owns the agentic loop internally. It runs the loop
//  for us and emits SDKMessage events as it goes; we just iterate the
//  async iterable returned by `query()` to consume them.

async function run(opts: {
  systemPrompt: string;
  userPrompt: string;
  label: string;
}): Promise<{ result: string; durationMs: number; turns: number }> {
  const t0 = Date.now();
  let result = "";
  let turns = 0;
  let finalStop: string | null = null;

  log.runStart(opts.label);

  const stream = query({
    prompt: opts.userPrompt,
    options: {
      model: MODEL,
      // Dynamic system prompt — varies per run (parallel vs sequential
      // delegation, with or without the failure-injection topic). This
      // is why we DO NOT set `options.agent: "coordinator"` and turn the
      // main thread into a named, defined agent: `options.agent` would
      // apply that agent's *static* system prompt + tool restrictions +
      // model to the main thread, replacing whatever we pass here. We
      // need the prompt to change between runs, so the main thread
      // stays unnamed (agent_type undefined on its hooks → roleFor()
      // labels it "coordinator").
      systemPrompt: opts.systemPrompt,
      agents: subagents,
      allowedTools: ALLOWED_TOOLS,
      mcpServers: { research: researchServer },
      // Three hooks own the coordination trace:
      //   PreToolUse         → prints every tool input (including the
      //                        dynamic Agent-tool prompt that spawns a
      //                        subagent).
      //   PostToolUse        → fires on tool SUCCESS — prints ◁ ok and
      //                        appends an observed_at note via
      //                        `additionalContext`.
      //   PostToolUseFailure → fires on tool FAILURE (isError:true) —
      //                        prints ◁ ERR with the error summary.
      //                        SUCCESS and FAILURE are *separate* SDK
      //                        events; PostToolUse never sees failures.
      // Because the hooks log everything interesting, this for-await
      // loop only has to drain the stream and capture the final
      // result string + stop_reason.
      hooks: {
        PreToolUse: [{ hooks: [tracePreToolUseHook] }],
        PostToolUse: [{ hooks: [normalizeErrorsHook] }],
        PostToolUseFailure: [{ hooks: [traceToolFailureHook] }],
      },
      // The agentic loop is bounded so a runaway can't hang the demo.
      maxTurns: 12,
      // Don't prompt the user for permission on each tool call —
      // we've already vetted the tools via `allowedTools`.
      permissionMode: "bypassPermissions",
    },
  });

  for await (const msg of stream as AsyncIterable<SDKMessage>) {
    if (msg.type === "assistant") {
      turns++;
    } else if (msg.type === "result" && msg.subtype === "success") {
      result = msg.result;
      finalStop = msg.stop_reason;
    }
  }

  log.runEnd(opts.label, Date.now() - t0, turns, finalStop);
  return { result, durationMs: Date.now() - t0, turns };
}

// ====================================================================
//  MAIN — orchestrates Steps 1–5 with section banners
// ====================================================================

async function main() {
  log.banner("Exercise 4 — Multi-Agent Research Pipeline (Agent SDK)");
  log.info(`allowedTools: ${JSON.stringify(ALLOWED_TOOLS)}`);
  log.info(`subagents:    ${Object.keys(subagents).join(", ")}`);
  log.info(`model:        ${MODEL}`);

  log.section("STEP 2 — Parallel vs. sequential subagent execution");

  const topic1 = "AI music industry";

  const seqPrompts = buildCoordinatorPrompt({
    topic: topic1,
    delegationStyle: "sequential",
  });
  const seq = await run({
    systemPrompt: seqPrompts.system,
    userPrompt: seqPrompts.user,
    label: "sequential",
  });

  const parPrompts = buildCoordinatorPrompt({
    topic: topic1,
    delegationStyle: "parallel",
  });
  const par = await run({
    systemPrompt: parPrompts.system,
    userPrompt: parPrompts.user,
    label: "parallel",
  });

  console.log(
    `\n  ${C.bold}Latency:${C.reset}  sequential=${seq.durationMs}ms  parallel=${par.durationMs}ms` +
      `  ${C.green}(Δ=${seq.durationMs - par.durationMs}ms)${C.reset}`,
  );

  // STEPS 3 + 5 — the parallel run above already exercises both,
  // because the mock data for "AI music industry" deliberately
  // conflicts on the same claim across the two sources.
  log.section("STEPS 3 + 5 — Provenance preserved · conflicts kept side-by-side");
  console.log(par.result);

  // STEP 4 — failure injection: web_search times out
  log.section("STEP 4 — Coordinator handles a subagent failure (timeout)");

  // Topic chosen so the mock web_search tool deterministically returns
  // an isError payload (see TOPIC_WEB_OUTAGE). The coordinator and
  // subagent prompts are unchanged from the happy-path runs above —
  // the failure originates in the tool, exactly as it would in production.
  const failPrompts = buildCoordinatorPrompt({
    topic: TOPIC_WEB_OUTAGE,
    delegationStyle: "parallel",
  });
  const fail = await run({
    systemPrompt: failPrompts.system,
    userPrompt: failPrompts.user,
    label: "with-failure",
  });
  console.log(fail.result);

  // ── Verification of Step 4's actual mechanics ─────────────────────
  // For Step 4 to be genuinely demonstrated, the trace MUST show:
  //   (1) [web_search] ▷ (call) web_search → tool_input: {…}
  //       — the subagent actually invoked the tool (didn't refuse it).
  //   (2) [web_search] ◁ (error) web_search → error: {…failure_type…}
  //       — the structured isError payload reached the SDK's
  //       PostToolUseFailure event, NOT PostToolUse. Earlier drafts
  //       only registered PostToolUse, so failures were silently
  //       swallowed and (2) was missing — the lesson that prompted
  //       wiring up traceToolFailureHook.
  //   (3) the final report's "Coverage Gaps" section quoting
  //       failure_type=timeout / error_category=transient verbatim
  //       — proving the structured fields reached synthesis intact.
  // If any of (1)-(3) is missing, Step 4 is not actually verified.
}

main().catch((err) => {
  console.error("\n[FATAL]", err);
  process.exit(1);
});

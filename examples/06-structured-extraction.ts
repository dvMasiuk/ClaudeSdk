/**
 * 06 — Structured Data Extraction Pipeline (Exam Guide, Exercise 3)
 * ==================================================================
 *
 *  WHAT THIS FILE IS
 *  -----------------
 *  A guided walk-through of *Exercise 3: Build a Structured Data
 *  Extraction Pipeline* from the "Claude Certified Architect –
 *  Foundations" exam guide. It builds an invoice-extraction pipeline
 *  that uses tool_use as a *structured-output mechanism*, validates each
 *  extraction with Zod, retries on fixable failures, runs the same
 *  pipeline as a batch via the Message Batches API, and routes
 *  low-confidence extractions to human review.
 *
 *  WHY THE MESSAGES API (and NOT the Agent SDK)
 *  --------------------------------------------
 *  Exercise 3 lives in Domains 4 + 5. Every pattern it teaches —
 *      tool_choice: forced / "any"             (D4.3)
 *      validation-retry around messages.create (D4.4)
 *      Message Batches API                     (D4.5)
 *      field-level confidence scoring          (D5.5)
 *  — is a Messages API primitive. The Agent SDK runs an *internal*
 *  agentic loop and does not expose `tool_choice` or `messages.batches`,
 *  so it cannot host these patterns. (Exercise 4 — coordinator-subagent
 *  orchestration — IS an Agent SDK fit; see 05-multi-agent-research.ts.)
 *
 *  HOW THIS RELATES TO 01–04
 *  -------------------------
 *  Files 01–04 introduce the Messages-API tool-use loop. This file
 *  reuses the same `client.messages.create({ tools, tool_choice, … })`
 *  surface, but treats the tool as a *schema-binding mechanism* rather
 *  than as an action the model takes mid-loop:
 *      tool_choice: { type:"tool", name:"extract_invoice" }
 *  forces a single tool_use response whose `input` IS the extraction.
 *  We never execute a tool here — we just read its input and validate.
 *
 *  HOW TO READ THIS FILE
 *  ---------------------
 *  Skim the section banners (`STEP N — …`). Each banner block lists
 *  the exam-guide *Knowledge of* (KO) and *Skill in* (Skill) bullets it
 *  teaches, cited as `D<domain>.<task> KO/Skill`. The code immediately
 *  below the banner *is* that piece of the exercise.
 *
 *  RUN
 *  ---
 *      npm install @anthropic-ai/sdk zod    # already installed
 *      npx tsx 06-structured-extraction.ts
 *
 *  Optional env flags:
 *      MOCK_BATCH=1  -> Step 4 simulates the batch API by running
 *                       requests synchronously and synthesising the
 *                       same batch-result shape. Use this when you
 *                       want offline-deterministic output.
 *
 *  AUTH MODEL
 *  ----------
 *  Uses `@anthropic-ai/sdk` directly. Reads ANTHROPIC_API_KEY and
 *  ANTHROPIC_BASE_URL from process.env (same as 01–04). The Agent
 *  SDK's "spawn the claude binary" auth model does NOT apply here.
 *
 *  MESSAGES API CHEAT SHEET (just enough to read this file)
 *  --------------------------------------------------------
 *    client.messages.create({ model, tools, tool_choice, messages, system })
 *      -> ONE turn. We loop EXTERNALLY for retries (D4.4) — there is
 *         no internal agentic loop on this surface.
 *
 *    tool_choice options:
 *      "auto"                       model may answer in text instead
 *      "any"                        must call SOME tool, model picks
 *      { type:"tool", name:"X" }    must call THIS tool          (D4.3)
 *
 *    Response shape on a forced tool call:
 *      stop_reason:  "tool_use"
 *      content[i]:   { type:"tool_use", name:"extract_invoice",
 *                       input:{ …structured extraction… } }
 *
 *    client.messages.batches.create({ requests: [{ custom_id, params }] })
 *      -> async. Up to 24h, 50% cost, NO multi-turn tool calling.  (D4.5)
 *      -> Poll batches.retrieve() until processing_status === "ended",
 *         then iterate batches.results() — each item has a custom_id and
 *         a tagged-union `result` (succeeded | errored | canceled | expired).
 */

// ── Imports ────────────────────────────────────────────────────────
import Anthropic from "@anthropic-ai/sdk";
import { z } from "zod";

const client = new Anthropic();

// Model alias served by the configured proxy (matches 01-05).
const MODEL = "claude-sonnet-4-6";

// ====================================================================
//  STRUCTURED COLOURED LOGGER  (no deps — raw ANSI escapes)
// ====================================================================
//  Same colour discipline as 05: a [ROLE] prefix on every line so the
//  pipeline stages are visually distinct in the trace.
//      [extractor]  – the live messages.create call for one document
//      [validator]  – Zod validation of the model's tool_use input
//      [retry]      – the retry-with-error-feedback turn  (D4.4)
//      [batch]      – the Message Batches API path        (D4.5)
//      [router]     – the confidence-based human-review router (D5.5)

const C = {
  reset: "\x1b[0m",
  dim:   "\x1b[2m",
  bold:  "\x1b[1m",
  red:   "\x1b[31m",
  green: "\x1b[32m",
  yellow:"\x1b[33m",
  blue:  "\x1b[34m",
  magenta:"\x1b[35m",
  cyan:  "\x1b[36m",
  gray:  "\x1b[90m",
};

const ROLE_COLOUR: Record<string, string> = {
  extractor: C.cyan,
  validator: C.magenta,
  retry:     C.yellow,
  batch:     C.blue,
  router:    C.green,
};

function tag(role: string): string {
  const colour = ROLE_COLOUR[role] ?? C.gray;
  return `${colour}${C.bold}[${role}]${C.reset}`;
}

const log = {
  banner(title: string) {
    const line = "═".repeat(72);
    console.log(`\n${C.bold}${line}\n  ${title}\n${line}${C.reset}`);
  },
  section(title: string) {
    console.log(`\n${C.bold}${C.cyan}── ${title} ${"─".repeat(Math.max(0, 68 - title.length))}${C.reset}`);
  },
  info(s: string) {
    console.log(`  ${C.dim}${s}${C.reset}`);
  },
  call(role: string, msg: string) {
    console.log(`${tag(role)} ${C.dim}▷${C.reset} ${msg}`);
  },
  ok(role: string, msg: string) {
    console.log(`${tag(role)} ${C.green}◁${C.reset} ${msg}`);
  },
  warn(role: string, msg: string) {
    console.log(`${tag(role)} ${C.yellow}⚠${C.reset} ${msg}`);
  },
  err(role: string, msg: string) {
    console.log(`${tag(role)} ${C.red}${C.bold}✗${C.reset} ${C.red}${msg}${C.reset}`);
  },
  json(obj: unknown) {
    console.log(`  ${C.dim}${JSON.stringify(obj, null, 2).replace(/\n/g, "\n  ")}${C.reset}`);
  },
};

// ====================================================================
//  STEP 1 — EXTRACTION TOOL WITH RICH JSON SCHEMA
// ====================================================================
//  Reinforces:
//    D4.3 KO    — "Tool use (tool_use) with JSON schemas as the most
//                  reliable approach for guaranteed schema-compliant
//                  structured output"
//    D4.3 KO    — "Schema design considerations: required vs optional
//                  fields, enum fields with 'other' + detail string
//                  patterns for extensible categories"
//    D4.3 Skill — "Designing schema fields as optional (nullable) when
//                  source documents may not contain the information,
//                  preventing the model from fabricating values to
//                  satisfy required fields"
//    D4.3 Skill — "Adding enum values like 'unclear' for ambiguous
//                  cases and 'other' + detail fields for extensible
//                  categorization"
//    D4.3 Skill — "Forcing a specific tool with tool_choice: {type:'tool',
//                  name:'extract_metadata'} to ensure a particular
//                  extraction runs before enrichment steps"
//    D4.4 Skill — "extracting 'calculated_total' alongside
//                  'stated_total' to flag discrepancies, adding
//                  'conflict_detected' booleans for inconsistent
//                  source data"
//    D5.5 Skill — "Having models output field-level confidence scores"
//
//  TEACHING NOTES:
//    * The tool's JSON Schema is sent verbatim to the API. The model
//      uses it both to *constrain* its output and to *interpret* what
//      we want extracted. Field descriptions matter: they're prompt
//      surface, not just docs.
//    * Three exam-tested schema patterns are all present below:
//        1. NULLABLE  — fields the source may legitimately not contain.
//                       Returning null is the *correct* behaviour, not
//                       a failure. (D4.3 Skill, D4.4 KO contrast.)
//        2. ENUM + "other" + detail — extensible categorisation. The
//                       enum guarantees a closed value set; the paired
//                       _other detail field absorbs anything outside it
//                       without forcing the model to lie. (D4.3 Skill.)
//        3. ENUM + "unclear" — ambiguity escape valve. Different from
//                       null: "unclear" means the source mentions it
//                       but it's hard to map; null means the source
//                       doesn't mention it at all.
//    * `calculated_total` vs `stated_total` is the self-check pair
//      from D4.4 Skill — having the model emit BOTH lets the validator
//      detect arithmetic disagreement that the schema alone cannot.

const VENDOR_ENUM = ["acme_corp", "globex", "initech", "other"] as const;
const TERMS_ENUM  = ["net_30", "net_60", "due_on_receipt", "unclear"] as const;
const CCY_ENUM    = ["USD", "EUR", "GBP", "other"] as const;

const EXTRACT_TOOL: Anthropic.Tool = {
  name: "extract_invoice",
  // The description is read by the model before tool selection. With
  // tool_choice forced (below) the model has no other choice, but we
  // still write a precise description because it shapes the *content*
  // of the extraction — the model uses it as an instruction.
  description:
    "Extract structured fields from a single invoice document. Return " +
    "exactly one tool_use call. For fields the document does not " +
    "mention, return null rather than guessing. Use 'unclear' for " +
    "fields the document mentions but does not unambiguously specify. " +
    "Use 'other' enum values plus the matching _other detail field for " +
    "vendors / currencies outside the closed enum.",
  input_schema: {
    type: "object" as const,
    properties: {
      // ── Identity ────────────────────────────────────────────────
      invoice_id: {
        type: "string",
        description: "The invoice number / reference exactly as printed.",
      },
      invoice_date: {
        type: "string",
        description:
          "Issue date in ISO 8601 (YYYY-MM-DD). Convert from any " +
          "natural-language phrasing in the source. If the source " +
          "gives only a month and year, use the first of the month.",
      },

      // ── Vendor (enum + "other" + detail pattern, D4.3 Skill) ────
      vendor_name: {
        type: "string",
        enum: [...VENDOR_ENUM],
        description:
          "Closed vendor enum. Use 'other' when the vendor is not " +
          "in this list, and put the actual vendor name in " +
          "vendor_name_other.",
      },
      vendor_name_other: {
        type: ["string", "null"],
        description:
          "Required (non-null) when vendor_name == 'other'. " +
          "Must be null otherwise.",
      },

      // ── Payment terms (enum with 'unclear', D4.3 Skill) ─────────
      payment_terms: {
        type: "string",
        enum: [...TERMS_ENUM],
        description:
          "Closed enum. Use 'unclear' if the document mentions terms " +
          "ambiguously or not at all. Do NOT guess.",
      },

      // ── Currency (enum + 'other' + detail) ──────────────────────
      currency: {
        type: "string",
        enum: [...CCY_ENUM],
        description:
          "ISO 4217 currency code. Use 'other' for codes outside USD/" +
          "EUR/GBP and put the literal code in currency_other.",
      },
      currency_other: {
        type: ["string", "null"],
        description: "Non-null only when currency == 'other'.",
      },

      // ── Line items + totals (self-check pair, D4.4 Skill) ───────
      line_items: {
        type: "array",
        description: "Each line item the document lists, in order.",
        items: {
          type: "object",
          properties: {
            description: { type: "string" },
            amount:      { type: "number" },
          },
          required: ["description", "amount"],
        },
      },
      stated_total: {
        type: "number",
        description:
          "The total exactly as the document states it. This is the " +
          "RAW value from the source, even if it disagrees with the " +
          "sum of line_items.",
      },
      calculated_total: {
        type: "number",
        description:
          "The sum of line_items[].amount. The model computes this " +
          "independently so the validator can detect arithmetic " +
          "discrepancies between the source's stated total and the " +
          "actual line items.",
      },
      conflict_detected: {
        type: "boolean",
        description:
          "True when stated_total and calculated_total disagree by " +
          "more than 0.01. False otherwise.",
      },

      // ── Optional / nullable (D4.3 Skill — return null, don't guess) ─
      notes: {
        type: ["string", "null"],
        description:
          "Free-text notes copied verbatim from the document, or null " +
          "if no relevant notes exist. Do NOT summarise.",
      },

      // ── Field-level confidence (D5.5 Skill) ─────────────────────
      // Note: these are MODEL-REPORTED confidences, which D5.2 KO
      // warns are unreliable as a STANDALONE escalation signal. We
      // use them as ONE input to a layered router (Step 5), not as
      // the sole gate.
      field_confidence: {
        type: "object",
        description:
          "Per-field self-reported confidence in [0, 1]. Lower this " +
          "deliberately for fields you had to disambiguate or compute.",
        properties: {
          invoice_id:   { type: "number", minimum: 0, maximum: 1 },
          invoice_date: { type: "number", minimum: 0, maximum: 1 },
          vendor:       { type: "number", minimum: 0, maximum: 1 },
          total:        { type: "number", minimum: 0, maximum: 1 },
        },
        required: ["invoice_id", "invoice_date", "vendor", "total"],
      },
    },
    // Required at the SCHEMA level. Nullable fields above are still in
    // the object (the model must emit them) but their value MAY be
    // null — that's the difference between "absent from output" and
    // "present-but-null". Anthropic's schema enforcement only checks
    // the former; D4.3 Skill's "design fields as nullable" idea is
    // implemented via `type: ["string","null"]` above.
    required: [
      "invoice_id",
      "invoice_date",
      "vendor_name",
      "vendor_name_other",
      "payment_terms",
      "currency",
      "currency_other",
      "line_items",
      "stated_total",
      "calculated_total",
      "conflict_detected",
      "notes",
      "field_confidence",
    ],
  },
};

// ── Forcing the tool ─────────────────────────────────────────────
//  D4.3 Skill: "Forcing a specific tool with tool_choice:
//  {type:'tool', name:'extract_metadata'}". Forcing is what turns a
//  tool from "an action the model might take" into "the schema the
//  model must fill in". The model can no longer reply in plain text.
const FORCED_TOOL_CHOICE: Anthropic.MessageCreateParams["tool_choice"] = {
  type: "tool",
  name: "extract_invoice",
};

// ====================================================================
//  ZOD MIRROR + SEMANTIC VALIDATION
// ====================================================================
//  Reinforces:
//    D4.3 KO    — "strict JSON schemas via tool use eliminate syntax
//                  errors but do not prevent semantic errors (e.g.,
//                  line items that don't sum to total, values in
//                  wrong fields)"
//    D4.4 KO    — "The difference between semantic validation errors
//                  (values don't sum, wrong field placement) and schema
//                  syntax errors (eliminated by tool use)"
//    D4.4 Skill — "Designing self-correction validation flows:
//                  extracting 'calculated_total' alongside 'stated_total'
//                  to flag discrepancies, adding 'conflict_detected'
//                  booleans for inconsistent source data"
//
//  TEACHING NOTES:
//    * The tool's JSON schema is *enforced by Anthropic's serialiser*:
//      the model cannot emit malformed JSON or wrong primitive types.
//      But it CAN still emit a valid-shape object that is *semantically*
//      wrong (date string in the wrong format, math that doesn't add
//      up, "other" enum chosen with a null detail field).
//    * That gap is exactly what the Zod schema below covers. Each
//      `.refine(...)` is a SEMANTIC check — the kind of error the
//      tool-use schema cannot catch on its own.

const FieldConfidence = z.object({
  invoice_id:   z.number().min(0).max(1),
  invoice_date: z.number().min(0).max(1),
  vendor:       z.number().min(0).max(1),
  total:        z.number().min(0).max(1),
});

const ISO_DATE = /^\d{4}-\d{2}-\d{2}$/;

const Extraction = z
  .object({
    invoice_id:    z.string().min(1),
    invoice_date:  z.string().regex(ISO_DATE, "invoice_date must be ISO 8601 YYYY-MM-DD"),
    vendor_name:        z.enum(VENDOR_ENUM),
    vendor_name_other:  z.string().nullable(),
    payment_terms:      z.enum(TERMS_ENUM),
    currency:           z.enum(CCY_ENUM),
    currency_other:     z.string().nullable(),
    line_items: z
      .array(z.object({ description: z.string(), amount: z.number() }))
      .min(1, "line_items must contain at least one entry"),
    stated_total:      z.number(),
    calculated_total:  z.number(),
    conflict_detected: z.boolean(),
    notes:             z.string().nullable(),
    field_confidence:  FieldConfidence,
  })
  // ── Cross-field semantic refinements ────────────────────────────
  // Each refine() encodes a rule the JSON schema can't express.
  .refine(
    (e) => (e.vendor_name === "other") === (e.vendor_name_other !== null),
    {
      message:
        "vendor_name_other must be non-null iff vendor_name == 'other' " +
        "(D4.3 Skill — 'other'+detail pairing)",
      path: ["vendor_name_other"],
    },
  )
  .refine(
    (e) => (e.currency === "other") === (e.currency_other !== null),
    {
      message:
        "currency_other must be non-null iff currency == 'other'",
      path: ["currency_other"],
    },
  )
  .refine(
    (e) => {
      const sum = e.line_items.reduce((a, li) => a + li.amount, 0);
      return Math.abs(sum - e.calculated_total) < 0.01;
    },
    {
      message:
        "calculated_total must equal the sum of line_items.amount " +
        "(D4.4 Skill — calculated_total self-check)",
      path: ["calculated_total"],
    },
  )
  .refine(
    (e) =>
      e.conflict_detected ===
      Math.abs(e.stated_total - e.calculated_total) >= 0.01,
    {
      message:
        "conflict_detected must reflect whether stated_total and " +
        "calculated_total disagree (D4.4 Skill — conflict_detected boolean)",
      path: ["conflict_detected"],
    },
  );

type Extraction = z.infer<typeof Extraction>;

// ── Classifying validation errors (D4.4 KO) ─────────────────────────
//  D4.4 KO/Skill insists you distinguish "format/structural errors"
//  (retries help) from "info absent from source" (retries don't help).
//  The classifier below tags every Zod issue with `retryable: boolean`
//  so Step 3's controller can decide whether to spend another turn.
//
//  Heuristic, not exhaustive — but it captures the cases the exam
//  guide actually names.

interface ClassifiedError {
  path: string;
  message: string;
  retryable: boolean;
  reason: "format_or_structural" | "source_inconsistency" | "info_absent";
}

function classifyZodErrors(zerr: z.ZodError, raw: unknown): ClassifiedError[] {
  const draft = (raw ?? {}) as Partial<Extraction>;
  return zerr.issues.map((iss) => {
    const path = iss.path.join(".");
    // Date format: format/structural — model can fix with feedback.
    if (path === "invoice_date") {
      return { path, message: iss.message, retryable: true, reason: "format_or_structural" as const };
    }
    // calculated_total ≠ Σ line_items: model can recompute → retryable.
    if (path === "calculated_total") {
      return { path, message: iss.message, retryable: true, reason: "format_or_structural" as const };
    }
    // conflict_detected wrong: model can re-check → retryable.
    if (path === "conflict_detected") {
      return { path, message: iss.message, retryable: true, reason: "format_or_structural" as const };
    }
    // 'other' detail mispairing: format/structural → retryable.
    if (path === "vendor_name_other" || path === "currency_other") {
      return { path, message: iss.message, retryable: true, reason: "format_or_structural" as const };
    }
    // Stated-vs-calculated mismatch is the source's fault, not ours.
    // The model already flagged it via conflict_detected; retry will
    // not change the fact that the document itself disagrees with
    // its own arithmetic. Mark NOT retryable.
    if (
      typeof draft.stated_total === "number" &&
      typeof draft.calculated_total === "number" &&
      Math.abs(draft.stated_total - draft.calculated_total) >= 0.01
    ) {
      return { path, message: iss.message, retryable: false, reason: "source_inconsistency" as const };
    }
    // Default: assume info absent → retry won't help.
    return { path, message: iss.message, retryable: false, reason: "info_absent" as const };
  });
}

// ====================================================================
//  STEP 2 — FEW-SHOT EXAMPLES IN THE SYSTEM PROMPT
// ====================================================================
//  Reinforces:
//    D4.2 KO    — "Few-shot examples as the most effective technique
//                  for achieving consistently formatted, actionable
//                  output when detailed instructions alone produce
//                  inconsistent results"
//    D4.2 Skill — "Using few-shot examples to demonstrate correct
//                  handling of varied document structures (inline
//                  citations vs bibliographies, methodology sections
//                  vs embedded details)"
//    D4.2 Skill — "Adding few-shot examples showing correct extraction
//                  from documents with varied formats to address
//                  empty/null extraction of required fields"
//
//  TEACHING NOTES:
//    * Two examples, deliberately CONTRASTIVE in shape:
//        Example A — clean structured-table layout, all fields present
//        Example B — narrative prose, missing field → returns null,
//                    novel vendor → uses 'other' + detail
//    * Each example shows the FULL extraction object the model should
//      emit. They are placed in `system` rather than as a multi-turn
//      messages history because batch requests cannot replay multi-turn
//      tool-use exchanges (D4.5 KO — "no multi-turn tool calling
//      within a single request").
//    * Format normalization rules (D4.3 Skill — "Including format
//      normalization rules in prompts alongside strict output schemas")
//      are folded into the same system prompt.

const FEW_SHOT_EXAMPLE_A = `
EXAMPLE A — clean table layout, all fields present:

DOCUMENT:
  INVOICE #DEMO-001
  Date: 2026-01-05
  Vendor: Acme Corp     Terms: Net 30     Currency: USD
  | Description     | Amount |
  | Widget A        | 100.00 |
  | Shipping        |  20.00 |
  TOTAL: 120.00

CORRECT extraction (the tool_use input you should emit):
{
  "invoice_id": "DEMO-001",
  "invoice_date": "2026-01-05",
  "vendor_name": "acme_corp",
  "vendor_name_other": null,
  "payment_terms": "net_30",
  "currency": "USD",
  "currency_other": null,
  "line_items": [
    { "description": "Widget A", "amount": 100.00 },
    { "description": "Shipping", "amount":  20.00 }
  ],
  "stated_total": 120.00,
  "calculated_total": 120.00,
  "conflict_detected": false,
  "notes": null,
  "field_confidence": {
    "invoice_id": 0.99, "invoice_date": 0.99,
    "vendor": 0.99,    "total": 0.99
  }
}
`.trim();

const FEW_SHOT_EXAMPLE_B = `
EXAMPLE B — narrative prose + novel vendor + absent field:

DOCUMENT:
  Memo: On the third of February 2026, Wayne Enterprises billed our
  office for two items: "Security audit" at $800 and "Travel" at $200.
  Reference number BAT-2026-77. Currency was US dollars. (Payment
  terms were not stated in the memo.)

CORRECT extraction:
{
  "invoice_id": "BAT-2026-77",
  "invoice_date": "2026-02-03",
  "vendor_name": "other",
  "vendor_name_other": "Wayne Enterprises",
  "payment_terms": "unclear",
  "currency": "USD",
  "currency_other": null,
  "line_items": [
    { "description": "Security audit", "amount": 800.00 },
    { "description": "Travel",         "amount": 200.00 }
  ],
  "stated_total": 1000.00,
  "calculated_total": 1000.00,
  "conflict_detected": false,
  "notes": null,
  "field_confidence": {
    "invoice_id": 0.95, "invoice_date": 0.92,
    "vendor": 0.97,    "total": 0.99
  }
}

Notes on this example:
  - "third of February 2026" → ISO 8601 "2026-02-03" (format normalisation).
  - Vendor not in the closed enum → vendor_name="other", vendor_name_other
    holds the literal name. (D4.3 Skill — 'other' + detail pairing.)
  - Payment terms not stated → "unclear" (NOT a guess like "net_30").
  - Stated total absent in the source → calculated_total used as the
    stated_total value AND conflict_detected=false because the document
    contains no contradictory figure.
`.trim();

const SYSTEM_PROMPT = `
You are an invoice-extraction specialist. Your only output is a single
tool_use call to extract_invoice. Do not produce text.

EXTRACTION RULES:
  1. NULLABILITY: if the document does not mention a field, return null
     (or "unclear" for enum-bound fields). Never fabricate.
  2. ENUM EXTENSIBILITY: vendors and currencies outside the closed
     enum take the value "other" with the literal name placed in the
     paired _other detail field.
  3. FORMAT NORMALISATION: dates -> ISO 8601 YYYY-MM-DD. Currency
     amounts -> numeric (drop "$", "€", commas).
  4. SELF-CHECK: compute calculated_total as the sum of line_items.
     Set conflict_detected=true iff |stated_total - calculated_total|
     >= 0.01. Do NOT silently reconcile — surface the disagreement.
  5. CONFIDENCE: lower field_confidence deliberately for fields you
     had to disambiguate, infer, or compute against fuzzy source text.

${FEW_SHOT_EXAMPLE_A}

${FEW_SHOT_EXAMPLE_B}
`.trim();

// ====================================================================
//  MOCK DOCUMENT CORPUS  (kept inline so the file is offline-deterministic)
// ====================================================================
//  Five documents chosen to cover the exam's named scenarios:
//
//    DOC-001  clean table        — happy-path baseline
//    DOC-002  narrative prose    — date format challenge (retry-fixable)
//    DOC-003  math conflict      — line items != stated total
//                                  (NOT retry-fixable; conflict_detected)
//    DOC-004  novel vendor       — exercises 'other' + detail
//    DOC-005  field absent       — exercises 'unclear' / null
//
//  `format` and `gold` are demo metadata — `gold` lets Step 5 compute
//  per-document-type accuracy without any external evaluation harness.

interface MockDoc {
  id: string;
  format: "table" | "narrative" | "mixed";
  text: string;
  // Gold labels for a handful of fields, used by Step 5's accuracy
  // analysis. Only fields with a known correct value are included.
  gold: Partial<Pick<Extraction,
    "invoice_id" | "invoice_date" | "vendor_name" |
    "payment_terms" | "currency" | "stated_total" | "conflict_detected"
  >>;
}

const DOCS: MockDoc[] = [
  {
    id: "DOC-001",
    format: "table",
    text: `
INVOICE #INV-2026-001
Date: 2026-03-12
Vendor: Acme Corp
Terms: Net 30
Currency: USD

| Description           | Amount  |
|-----------------------|---------|
| Widget assembly       | 200.00  |
| Shipping              |  50.00  |
| Tax                   |  25.00  |
|-----------------------|---------|
| TOTAL                 | 275.00  |
`.trim(),
    gold: {
      invoice_id: "INV-2026-001",
      invoice_date: "2026-03-12",
      vendor_name: "acme_corp",
      payment_terms: "net_30",
      currency: "USD",
      stated_total: 275.00,
      conflict_detected: false,
    },
  },
  {
    id: "DOC-002",
    format: "narrative",
    text: `
On the fifteenth of March, 2026, Globex delivered consulting services
to our office. The total invoice was for $1,200 USD, due within sixty
days. The single line item was for "Q1 strategic review."
Reference: GBX-INV-7741.
`.trim(),
    gold: {
      invoice_id: "GBX-INV-7741",
      invoice_date: "2026-03-15",
      vendor_name: "globex",
      payment_terms: "net_60",
      currency: "USD",
      stated_total: 1200.00,
      conflict_detected: false,
    },
  },
  {
    id: "DOC-003",
    format: "table",
    text: `
Initech — Invoice INI-555
Issued: 2026-04-01
Currency: EUR
Payment: due on receipt

Line 1: License renewal   €400.00
Line 2: Onboarding fee    €150.00

TOTAL: €600.00
`.trim(),
    // Note: line items sum to €550 but stated total is €600. The
    // extraction MUST set conflict_detected=true and surface BOTH
    // values. Retry will not change this — it's a source defect.
    gold: {
      invoice_id: "INI-555",
      invoice_date: "2026-04-01",
      vendor_name: "initech",
      payment_terms: "due_on_receipt",
      currency: "EUR",
      stated_total: 600.00,
      conflict_detected: true,
    },
  },
  {
    id: "DOC-004",
    format: "mixed",
    text: `
STARK INDUSTRIES — Invoice 9001
Date: 2026-02-28
Currency: USD
Net 30

- Arc reactor coil:    $5,000.00
- Calibration:         $1,000.00
TOTAL: $6,000.00
`.trim(),
    gold: {
      invoice_id: "9001",
      invoice_date: "2026-02-28",
      vendor_name: "other", // novel vendor → exercise 'other'+detail
      payment_terms: "net_30",
      currency: "USD",
      stated_total: 6000.00,
      conflict_detected: false,
    },
  },
  {
    id: "DOC-005",
    format: "mixed",
    text: `
INVOICE
Vendor: Acme Corp
Date: 2026-05-10
ID: ACM-2026-44

Service A: $300.00
Service B: $200.00
Total: $500.00
`.trim(),
    // Payment terms NOT mentioned anywhere in source → "unclear".
    // Currency only via "$" → reasonable inference to USD; we'll
    // accept either USD with high confidence or "unclear" via notes.
    gold: {
      invoice_id: "ACM-2026-44",
      invoice_date: "2026-05-10",
      vendor_name: "acme_corp",
      payment_terms: "unclear",
      currency: "USD",
      stated_total: 500.00,
      conflict_detected: false,
    },
  },
];

// ====================================================================
//  STEP 3 — VALIDATION-RETRY LOOP
// ====================================================================
//  Reinforces:
//    D4.4 KO    — "Retry-with-error-feedback: appending specific
//                  validation errors to the prompt on retry to guide
//                  the model toward correction"
//    D4.4 KO    — "The limits of retry: retries are ineffective when
//                  the required information is simply absent from
//                  the source document"
//    D4.4 Skill — "Implementing follow-up requests that include the
//                  original document, the failed extraction, and
//                  specific validation errors for model self-correction"
//    D4.4 Skill — "Identifying when retries will be ineffective …
//                  versus when they will succeed"
//    D5.1 Skill — "Extracting transactional facts (amounts, dates,
//                  order numbers, statuses) into a persistent 'case
//                  facts' block included in each prompt"  (here: the
//                  document text is re-supplied verbatim on retry).
//
//  TEACHING NOTES:
//    * A "turn" here is a single client.messages.create call. There is
//      no internal agentic loop on this surface — we own the loop.
//    * On retry, the messages array is APPENDED to with:
//        (assistant) the prior tool_use block (so the model sees its
//                    own failed extraction)
//        (user)      a tool_result whose content is the validator's
//                    rejection — phrased as concrete, actionable bullet
//                    points naming each failed path and why
//      This is the D4.4 KO retry-with-error-feedback pattern verbatim.
//    * If every error in the rejection is classified as NOT retryable
//      (info absent / source inconsistency), we SKIP the retry — D4.4
//      Skill explicitly tells us not to spend tokens on un-fixable
//      errors. The validator's verdict becomes the final extraction
//      with `conflict_detected` carrying the source defect downstream.

const MAX_RETRIES = 1;
// One retry is the value the exam guide implicitly endorses (every
// example talks about "the retry" singular; multi-retry loops have
// rapidly diminishing returns and risk runaway cost). Tune for prod.

interface ExtractAttempt {
  ok: boolean;
  extraction?: Extraction;
  errors: ClassifiedError[];
  rawInput: unknown;     // model's tool_use.input pre-validation
  toolUseId: string;
  attempts: number;      // how many model turns this took (1 or 2)
}

function buildRetryFeedback(errors: ClassifiedError[]): string {
  const fixable = errors.filter((e) => e.retryable);
  const lines = fixable.map(
    (e) => `  - path "${e.path}" (${e.reason}): ${e.message}`,
  );
  return [
    "Your previous extraction failed validation. Please re-read the",
    "document and emit a corrected extract_invoice tool call. Issues:",
    ...lines,
    "",
    "Fix only the listed paths. Keep all other fields unchanged.",
  ].join("\n");
}

async function extractOne(
  doc: MockDoc,
  opts: { trace?: boolean } = {},
): Promise<ExtractAttempt> {
  const trace = opts.trace ?? true;
  const messages: Anthropic.MessageParam[] = [
    {
      role: "user",
      content:
        `Extract structured fields from the following invoice document. ` +
        `Document id: ${doc.id}\n\n---\n${doc.text}\n---`,
    },
  ];

  let attempts = 0;
  let lastRaw: unknown = undefined;
  let lastToolUseId = "";
  let lastErrors: ClassifiedError[] = [];

  for (let i = 0; i <= MAX_RETRIES; i++) {
    attempts++;
    if (trace) log.call("extractor", `${doc.id} — turn ${i + 1}`);

    // ── The actual API call ────────────────────────────────────
    const resp = await client.messages.create({
      model: MODEL,
      max_tokens: 2048,
      system: SYSTEM_PROMPT,
      tools: [EXTRACT_TOOL],
      tool_choice: FORCED_TOOL_CHOICE,
      messages,
    });

    // With tool_choice forced, stop_reason MUST be "tool_use" and
    // there MUST be exactly one tool_use block. Defensive read anyway.
    const toolUse = resp.content.find(
      (b): b is Anthropic.ToolUseBlock => b.type === "tool_use",
    );
    if (!toolUse) {
      // The schema is forced, so this should not happen. If it does,
      // there's nothing to retry on (we have no candidate to feed back).
      log.err("extractor", `${doc.id} — no tool_use block returned (stop=${resp.stop_reason})`);
      return {
        ok: false,
        errors: [{
          path: "(none)",
          message: `No tool_use block (stop_reason=${resp.stop_reason})`,
          retryable: false,
          reason: "info_absent",
        }],
        rawInput: undefined,
        toolUseId: "",
        attempts,
      };
    }

    lastRaw = toolUse.input;
    lastToolUseId = toolUse.id;

    // ── Validate the model's output ────────────────────────────
    const parsed = Extraction.safeParse(toolUse.input);
    if (parsed.success) {
      if (trace) log.ok("validator", `${doc.id} — PASS on turn ${i + 1}`);
      return {
        ok: true,
        extraction: parsed.data,
        errors: [],
        rawInput: toolUse.input,
        toolUseId: toolUse.id,
        attempts,
      };
    }

    lastErrors = classifyZodErrors(parsed.error, toolUse.input);
    if (trace) {
      log.warn(
        "validator",
        `${doc.id} — ${lastErrors.length} issue(s); ` +
          `retryable=${lastErrors.filter((e) => e.retryable).length}`,
      );
      lastErrors.forEach((e) =>
        log.info(`${e.path} [${e.reason}, retryable=${e.retryable}] ${e.message}`),
      );
    }

    // ── Decide whether to retry ────────────────────────────────
    const anyRetryable = lastErrors.some((e) => e.retryable);
    const lastTurn = i === MAX_RETRIES;

    if (!anyRetryable) {
      // D4.4 KO: "retries are ineffective when the required information
      // is simply absent from the source document". Don't spend tokens
      // on un-fixable errors. Return what we have — Step 5 will route
      // it to human review based on the un-fixed issues.
      if (trace) log.warn("retry", `${doc.id} — no retryable errors, giving up early`);
      break;
    }
    if (lastTurn) {
      if (trace) log.warn("retry", `${doc.id} — retry budget exhausted`);
      break;
    }

    // ── Append the failed extraction + feedback for the next turn ─
    // Replay the assistant's tool_use as-is so the model sees its
    // own answer, then push a tool_result whose content explains
    // exactly which paths failed and why. This is the
    // D4.4-KO-mandated shape.
    messages.push({ role: "assistant", content: resp.content });
    messages.push({
      role: "user",
      content: [
        {
          type: "tool_result",
          tool_use_id: toolUse.id,
          content: buildRetryFeedback(lastErrors),
          is_error: true, // ← signals the previous call failed
        },
      ],
    });
    if (trace) log.call("retry", `${doc.id} — re-prompting with validator feedback`);
  }

  return {
    ok: false,
    errors: lastErrors,
    rawInput: lastRaw,
    toolUseId: lastToolUseId,
    attempts,
  };
}

// ====================================================================
//  STEP 4 — BATCH PROCESSING WITH custom_id CORRELATION
// ====================================================================
//  Reinforces:
//    D4.5 KO    — "The Message Batches API: 50% cost savings, up to
//                  24-hour processing window, no guaranteed latency SLA"
//    D4.5 KO    — "The batch API does not support multi-turn tool
//                  calling within a single request"
//    D4.5 KO    — "custom_id fields for correlating batch
//                  request/response pairs"
//    D4.5 Skill — "Matching API approach to workflow latency
//                  requirements: synchronous API for blocking
//                  pre-merge checks, batch API for overnight/weekly
//                  analysis"
//    D4.5 Skill — "Handling batch failures: resubmitting only failed
//                  documents (identified by custom_id) with appropriate
//                  modifications"
//    D4.5 Skill — "Calculating batch submission frequency based on SLA
//                  constraints (e.g., 4-hour windows to guarantee
//                  30-hour SLA with 24-hour batch processing)"
//
//  TEACHING NOTES:
//    * Each batch *request* is ONE turn. Because of D4.5 KO ("no
//      multi-turn tool calling"), we cannot run our Step-3 retry loop
//      INSIDE a single batch request. The exam-correct pattern is:
//        Batch 1 — submit all N docs as single-turn extractions
//        Filter — Zod-validate each result, partition pass/fail
//        Batch 2 — resubmit ONLY the failed custom_ids with feedback,
//                  again as single-turn requests
//      That's the D4.5-Skill "resubmit failed documents with
//      appropriate modifications" workflow modelled exactly.
//    * The MOCK_BATCH=1 env flag lets the demo run without a real
//      batch API round-trip (the batch API has up to 24h latency, not
//      practical for a teaching script). When mocked, we run each
//      request synchronously and synthesise the same MessageBatch
//      result shape the SDK would emit.
//    * SLA arithmetic (the "4-hour windows for 30-hour SLA" Skill
//      bullet) is computed and printed at the end of the step.

interface BatchResultItem {
  custom_id: string;
  // We project the SDK's tagged-union into a flat, easy-to-iterate
  // shape so Step 4 reads cleanly. Real SDK type:
  //   { type: "succeeded", message: Message } | { type: "errored", … }
  //   | { type: "canceled" } | { type: "expired" }
  status: "succeeded" | "errored" | "canceled" | "expired";
  toolUseInput?: unknown;
  errorMessage?: string;
}

function buildBatchRequests(
  docs: MockDoc[],
  retryFeedback?: Map<string, string>,
): Anthropic.Messages.Batches.BatchCreateParams.Request[] {
  return docs.map((doc) => {
    const userText =
      `Extract structured fields from the following invoice document. ` +
      `Document id: ${doc.id}\n\n---\n${doc.text}\n---`;

    const messages: Anthropic.MessageParam[] = retryFeedback?.has(doc.id)
      ? [
          { role: "user", content: userText },
          // The previous attempt's tool_use cannot be re-supplied as an
          // assistant turn within a *single-turn* batch request — but
          // the validator's feedback CAN be embedded directly into the
          // user turn. This is the "appropriate modification" of D4.5
          // Skill's resubmit pattern.
          {
            role: "user",
            content:
              `NOTE: a prior extraction of this document failed ` +
              `validation. Please correct it.\n\n${retryFeedback.get(doc.id)}`,
          },
        ]
      : [{ role: "user", content: userText }];

    return {
      // custom_id is the only tie between request and response in the
      // batch results stream. D4.5 KO: design IDs that survive a 24h
      // round-trip and identify the source row uniquely.
      custom_id: doc.id,
      params: {
        model: MODEL,
        max_tokens: 2048,
        system: SYSTEM_PROMPT,
        tools: [EXTRACT_TOOL],
        tool_choice: FORCED_TOOL_CHOICE,
        messages,
      },
    };
  });
}

function projectBatchItem(
  raw: Anthropic.Messages.MessageBatchIndividualResponse,
): BatchResultItem {
  if (raw.result.type === "succeeded") {
    const toolUse = raw.result.message.content.find(
      (b): b is Anthropic.ToolUseBlock => b.type === "tool_use",
    );
    return {
      custom_id: raw.custom_id,
      status: "succeeded",
      toolUseInput: toolUse?.input,
    };
  }
  if (raw.result.type === "errored") {
    return {
      custom_id: raw.custom_id,
      status: "errored",
      errorMessage: JSON.stringify(raw.result.error),
    };
  }
  return { custom_id: raw.custom_id, status: raw.result.type };
}

async function runBatch(
  requests: Anthropic.Messages.Batches.BatchCreateParams.Request[],
): Promise<BatchResultItem[]> {
  const useMock = process.env.MOCK_BATCH === "1";

  if (useMock) {
    log.warn("batch", `MOCK_BATCH=1 — simulating batch via synchronous calls`);
    const out: BatchResultItem[] = [];
    for (const req of requests) {
      try {
        const msg = await client.messages.create(req.params);
        const toolUse = msg.content.find(
          (b): b is Anthropic.ToolUseBlock => b.type === "tool_use",
        );
        out.push({
          custom_id: req.custom_id,
          status: "succeeded",
          toolUseInput: toolUse?.input,
        });
      } catch (err) {
        out.push({
          custom_id: req.custom_id,
          status: "errored",
          errorMessage: err instanceof Error ? err.message : String(err),
        });
      }
    }
    return out;
  }

  // ── Real Message Batches API path ──────────────────────────────
  log.call("batch", `creating batch with ${requests.length} requests`);
  const batch = await client.messages.batches.create({ requests });
  log.info(`batch_id=${batch.id} processing_status=${batch.processing_status}`);

  // Poll. D4.5 Skill: real SLA budgeting goes here in production —
  // for the demo we cap polls and back off gently.
  const POLL_MS = 5_000;
  const MAX_POLLS = 24; // 2 minutes — enough for a tiny batch in practice
  let polls = 0;
  let current = batch;
  while (current.processing_status !== "ended") {
    if (++polls > MAX_POLLS) {
      log.err("batch", `polling timeout after ${MAX_POLLS} polls`);
      break;
    }
    await new Promise((r) => setTimeout(r, POLL_MS));
    current = await client.messages.batches.retrieve(batch.id);
    log.info(`poll ${polls}: status=${current.processing_status} ` +
      `counts=${JSON.stringify(current.request_counts)}`);
  }

  if (current.processing_status !== "ended") {
    return requests.map((r) => ({
      custom_id: r.custom_id,
      status: "errored",
      errorMessage: "batch did not end before poll timeout",
    }));
  }

  const out: BatchResultItem[] = [];
  for await (const item of await client.messages.batches.results(batch.id)) {
    out.push(projectBatchItem(item));
  }
  return out;
}

interface BatchPipelineResult {
  pass: Map<string, Extraction>;     // custom_id -> validated extraction
  fail: Map<string, ClassifiedError[]>; // custom_id -> classified errors
  raw:  Map<string, unknown>;        // custom_id -> raw model input
  elapsedMs: number;
  batch1Count: number;
  batch2Count: number;
}

async function runBatchPipeline(docs: MockDoc[]): Promise<BatchPipelineResult> {
  const t0 = Date.now();

  // ── Batch 1 — initial submission ───────────────────────────────
  const batch1Requests = buildBatchRequests(docs);
  const batch1 = await runBatch(batch1Requests);
  log.ok("batch", `batch 1 returned ${batch1.length} items`);

  const pass = new Map<string, Extraction>();
  const fail = new Map<string, ClassifiedError[]>();
  const raw  = new Map<string, unknown>();
  const failedDocs: MockDoc[] = [];
  const retryFeedback = new Map<string, string>();

  for (const item of batch1) {
    const doc = docs.find((d) => d.id === item.custom_id)!;
    if (item.status !== "succeeded") {
      const errs: ClassifiedError[] = [{
        path: "(transport)",
        message: item.errorMessage ?? `status=${item.status}`,
        // Transport-layer batch errors (rate limit, transient API
        // failure) are retryable with the same payload. D5.3 KO calls
        // these "access failures" — distinct from validation failures.
        retryable: true,
        reason: "format_or_structural",
      }];
      fail.set(item.custom_id, errs);
      raw.set(item.custom_id, undefined);
      failedDocs.push(doc);
      retryFeedback.set(item.custom_id, errs[0].message);
      continue;
    }
    raw.set(item.custom_id, item.toolUseInput);
    const parsed = Extraction.safeParse(item.toolUseInput);
    if (parsed.success) {
      pass.set(item.custom_id, parsed.data);
    } else {
      const errs = classifyZodErrors(parsed.error, item.toolUseInput);
      fail.set(item.custom_id, errs);
      const retryable = errs.filter((e) => e.retryable);
      // Same gate as Step 3: only resubmit if SOME error is retryable.
      if (retryable.length > 0) {
        failedDocs.push(doc);
        retryFeedback.set(item.custom_id, buildRetryFeedback(errs));
      }
    }
  }

  let batch2Count = 0;

  // ── Batch 2 — resubmit failures with modifications ─────────────
  if (failedDocs.length > 0) {
    log.call("batch", `batch 2 — resubmitting ${failedDocs.length} failures`);
    const batch2Requests = buildBatchRequests(failedDocs, retryFeedback);
    batch2Count = batch2Requests.length;
    const batch2 = await runBatch(batch2Requests);
    log.ok("batch", `batch 2 returned ${batch2.length} items`);

    for (const item of batch2) {
      if (item.status !== "succeeded") continue;
      const parsed = Extraction.safeParse(item.toolUseInput);
      raw.set(item.custom_id, item.toolUseInput);
      if (parsed.success) {
        pass.set(item.custom_id, parsed.data);
        fail.delete(item.custom_id); // promote from fail to pass
      } else {
        // Still failing after retry — leave the existing fail entry.
        fail.set(item.custom_id, classifyZodErrors(parsed.error, item.toolUseInput));
      }
    }
  } else {
    log.info("no failures from batch 1 — skipping batch 2");
  }

  return {
    pass, fail, raw,
    elapsedMs: Date.now() - t0,
    batch1Count: batch1Requests.length,
    batch2Count,
  };
}

// SLA arithmetic helper (D4.5 Skill — submission-frequency math).
function explainSlaBudget(opts: {
  slaHours: number;
  worstBatchHours: number;
  retries: number;
}): string {
  const { slaHours, worstBatchHours, retries } = opts;
  // Each retry costs up to one full batch window in worst case.
  const totalBatchHours = worstBatchHours * (1 + retries);
  const submissionWindowHours = Math.max(0, slaHours - totalBatchHours);
  return [
    `SLA budget breakdown:`,
    `  total SLA            = ${slaHours}h`,
    `  worst-case batch     = ${worstBatchHours}h × (1 initial + ${retries} retry) = ${totalBatchHours}h`,
    `  submission window    = ${submissionWindowHours}h ` +
      `(must submit at least every ${submissionWindowHours}h to honour SLA)`,
  ].join("\n  ");
}

// ====================================================================
//  STEP 5 — CONFIDENCE-BASED HUMAN REVIEW ROUTING
// ====================================================================
//  Reinforces:
//    D5.5 KO    — "Field-level confidence scores calibrated using
//                  labeled validation sets for routing review attention"
//    D5.5 KO    — "The risk that aggregate accuracy metrics may mask
//                  poor performance on specific document types or fields"
//    D5.5 Skill — "Routing extractions with low model confidence or
//                  ambiguous/contradictory source documents to human
//                  review"
//    D5.5 Skill — "Implementing stratified random sampling of
//                  high-confidence extractions for ongoing error rate
//                  measurement and novel pattern detection"
//    D5.5 Skill — "Analyzing accuracy by document type and field to
//                  verify consistent performance across all segments"
//
//  TEACHING NOTES:
//    * Routing is LAYERED: confidence is one signal but D5.2 KO warns
//      that LLM-self-reported confidence is unreliable on its own.
//      So the router escalates on ANY of:
//         (a) any field_confidence < threshold
//         (b) conflict_detected === true        (D5.6 — surfaced source
//                                                conflict requires human)
//         (c) "unclear" or "other" enum values  (extensible categories
//                                                deserve a human eye)
//    * Stratified sampling implements D5.5 Skill verbatim: even fully
//      auto-processed Tier-1 extractions get a small random spot-check
//      population for ongoing error-rate measurement.
//    * Per-document-type accuracy uses the inline `gold` labels we
//      attached to each MockDoc above. Real systems reach for a
//      labelled validation set; the PRINCIPLE is identical.

const CONF_THRESHOLD = 0.85;

type RouteDecision = "auto" | "human";

interface RouteRecord {
  docId: string;
  docType: MockDoc["format"];
  decision: RouteDecision;
  reasons: string[];
  minConfidence: number;
}

function routeExtractions(
  pass: Map<string, Extraction>,
  fail: Map<string, ClassifiedError[]>,
  docs: MockDoc[],
): RouteRecord[] {
  const out: RouteRecord[] = [];

  for (const doc of docs) {
    // Anything that didn't pass validation is automatically routed to
    // human review — that's just D4.4's escape valve for un-fixable
    // errors (info absent, source inconsistency).
    if (fail.has(doc.id) && !pass.has(doc.id)) {
      const reasons = fail.get(doc.id)!.map(
        (e) => `validation: ${e.path} (${e.reason})`,
      );
      out.push({
        docId: doc.id,
        docType: doc.format,
        decision: "human",
        reasons,
        minConfidence: 0,
      });
      continue;
    }

    const ex = pass.get(doc.id);
    if (!ex) continue;

    const reasons: string[] = [];
    const conf = ex.field_confidence;
    const minConf = Math.min(conf.invoice_id, conf.invoice_date, conf.vendor, conf.total);

    if (minConf < CONF_THRESHOLD) {
      reasons.push(`min_confidence=${minConf.toFixed(2)} < ${CONF_THRESHOLD}`);
    }
    if (ex.conflict_detected) {
      reasons.push("conflict_detected (stated_total ≠ calculated_total)");
    }
    if (ex.payment_terms === "unclear") {
      reasons.push("payment_terms=unclear");
    }
    if (ex.vendor_name === "other") {
      reasons.push("vendor_name=other (novel vendor)");
    }
    if (ex.currency === "other") {
      reasons.push("currency=other (novel currency)");
    }

    out.push({
      docId: doc.id,
      docType: doc.format,
      decision: reasons.length > 0 ? "human" : "auto",
      reasons,
      minConfidence: minConf,
    });
  }

  return out;
}

// D5.5 Skill: "Stratified random sampling of high-confidence
// extractions for ongoing error rate measurement". We stratify by
// docType so a low-volume type doesn't get zero coverage just because
// uniform sampling skipped it.
function stratifiedSample(
  records: RouteRecord[],
  fractionPerStratum: number,
): RouteRecord[] {
  const auto = records.filter((r) => r.decision === "auto");
  const byType = new Map<string, RouteRecord[]>();
  for (const r of auto) {
    if (!byType.has(r.docType)) byType.set(r.docType, []);
    byType.get(r.docType)!.push(r);
  }
  const out: RouteRecord[] = [];
  for (const [, group] of byType) {
    const k = Math.max(1, Math.ceil(group.length * fractionPerStratum));
    // Deterministic for the demo — Math.random would produce noise
    // across runs that obscures the teaching value. In production
    // this is a real PRNG seeded per audit window.
    const picked = group.slice(0, k);
    out.push(...picked);
  }
  return out;
}

// D5.5 KO: "aggregate accuracy metrics may mask poor performance on
// specific document types or fields" — so we report accuracy split
// per-document-type AND per-field, never just an overall number.
function accuracyByTypeAndField(
  pass: Map<string, Extraction>,
  docs: MockDoc[],
): { perType: Record<string, number>; perField: Record<string, number> } {
  const goldFields: Array<keyof MockDoc["gold"]> = [
    "invoice_id", "invoice_date", "vendor_name",
    "payment_terms", "currency", "stated_total", "conflict_detected",
  ];
  const perTypeHits   = new Map<string, { hit: number; total: number }>();
  const perFieldHits  = new Map<string, { hit: number; total: number }>();

  for (const doc of docs) {
    const ex = pass.get(doc.id);
    if (!ex) continue;
    for (const f of goldFields) {
      const expected = doc.gold[f];
      if (expected === undefined) continue;
      const actual = ex[f as keyof Extraction];
      const hit = JSON.stringify(actual) === JSON.stringify(expected);

      const t = perTypeHits.get(doc.format) ?? { hit: 0, total: 0 };
      t.total++; if (hit) t.hit++;
      perTypeHits.set(doc.format, t);

      const fStat = perFieldHits.get(f) ?? { hit: 0, total: 0 };
      fStat.total++; if (hit) fStat.hit++;
      perFieldHits.set(f, fStat);
    }
  }

  const ratio = (m: Map<string, { hit: number; total: number }>) => {
    const out: Record<string, number> = {};
    for (const [k, v] of m) out[k] = v.total === 0 ? 0 : v.hit / v.total;
    return out;
  };
  return { perType: ratio(perTypeHits), perField: ratio(perFieldHits) };
}

// ====================================================================
//  MAIN — orchestrates Steps 1–5 with section banners
// ====================================================================

async function main() {
  log.banner("Exercise 3 — Structured Data Extraction Pipeline (Messages API)");
  log.info(`model:           ${MODEL}`);
  log.info(`tool:            ${EXTRACT_TOOL.name}`);
  log.info(`tool_choice:     forced (${JSON.stringify(FORCED_TOOL_CHOICE)})`);
  log.info(`docs:            ${DOCS.map((d) => d.id).join(", ")}`);
  log.info(`MOCK_BATCH:      ${process.env.MOCK_BATCH === "1" ? "yes" : "no"}`);

  // ── STEPS 1-3 — single-document pipeline with retry ──────────────
  log.section("STEPS 1–3 — Per-document extract → validate → retry");
  const single = new Map<string, ExtractAttempt>();
  for (const doc of DOCS) {
    const attempt = await extractOne(doc);
    single.set(doc.id, attempt);
    if (attempt.ok) {
      log.ok("extractor", `${doc.id} OK in ${attempt.attempts} turn(s)`);
    } else {
      log.err(
        "extractor",
        `${doc.id} unresolved after ${attempt.attempts} turn(s): ` +
          attempt.errors.map((e) => `${e.path}(${e.reason})`).join(", "),
      );
    }
  }

  // ── STEP 4 — batch pipeline ──────────────────────────────────────
  log.section("STEP 4 — Batch pipeline (Message Batches API)");
  const batchResult = await runBatchPipeline(DOCS);
  log.ok("batch",
    `pass=${batchResult.pass.size} fail=${batchResult.fail.size} ` +
    `requests=${batchResult.batch1Count}+${batchResult.batch2Count} ` +
    `elapsed=${batchResult.elapsedMs}ms`);
  log.info(explainSlaBudget({ slaHours: 30, worstBatchHours: 24, retries: 0 }));
  log.info(explainSlaBudget({ slaHours: 30, worstBatchHours: 24, retries: 1 }));

  // ── STEP 5 — confidence-based routing & accuracy analysis ────────
  log.section("STEP 5 — Confidence-based routing + accuracy analysis");

  const routes = routeExtractions(batchResult.pass, batchResult.fail, DOCS);
  for (const r of routes) {
    const line =
      `${r.docId} [${r.docType}] -> ${r.decision} ` +
      `(min_conf=${r.minConfidence.toFixed(2)})` +
      (r.reasons.length ? ` :: ${r.reasons.join(" | ")}` : "");
    if (r.decision === "human") log.warn("router", line);
    else log.ok("router", line);
  }

  const sample = stratifiedSample(routes, 0.5);
  log.info(`stratified spot-check sample: ${sample.map((s) => s.docId).join(", ") || "(none)"}`);

  const acc = accuracyByTypeAndField(batchResult.pass, DOCS);
  log.info(`accuracy by document type:  ${JSON.stringify(acc.perType)}`);
  log.info(`accuracy by field:          ${JSON.stringify(acc.perField)}`);

  // ── Exam-bullet recap (mirrors 05's verification block) ─────────
  log.section("Verification — what this run demonstrates");
  console.log(`
  D4.3  enum + 'other' + detail   -> see DOC-004 (vendor_name="other",
                                                    vendor_name_other="Stark Industries")
  D4.3  'unclear' enum value     -> see DOC-005 (payment_terms="unclear")
  D4.3  forced tool_choice        -> stop_reason=tool_use on every call
  D4.4  retry on format error     -> DOC-002 may take 2 turns to fix the date
  D4.4  retry skipped when info   -> DOC-003 keeps conflict_detected=true with
        is absent / inconsistent     no retry attempted
  D4.4  calculated vs stated total-> DOC-003 surfaces the €600/€550 conflict
  D4.5  custom_id correlation     -> batch results trace back to DOC-* IDs
  D4.5  resubmit-with-modification-> Batch 2 only contains failed custom_ids
  D4.5  SLA budget arithmetic     -> printed above for {0,1} retries
  D5.5  layered routing           -> human-review reasons explicitly listed
  D5.5  per-type / per-field acc  -> two separate ratios printed
  D5.5  stratified spot-check     -> at least one sample per docType
`);
}

main().catch((err) => {
  console.error("\n[FATAL]", err);
  process.exit(1);
});

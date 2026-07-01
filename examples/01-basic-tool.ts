/**
 * 01 — Basic Tool Definition
 *
 * This example shows:
 *  - How to define a tool using JSON Schema
 *  - How to send a message that triggers tool use
 *  - What the tool_use response looks like
 *
 * Run:  npx tsx 01-basic-tool.ts
 */

import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic(); // reads ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL from .env

// ── Step 1: Define a tool ──────────────────────────────────────────
// Tools are described with a name, description, and a JSON Schema
// for the input parameters. Claude uses the description + schema
// to decide WHEN to call the tool and WHAT arguments to pass.

const tools: Anthropic.Tool[] = [
  {
    name: "get_weather",
    description:
      "Get the current weather for a given city. Returns temperature in Celsius and a short description.",
    input_schema: {
      type: "object" as const,
      properties: {
        city: {
          type: "string",
          description: "City name, e.g. 'London' or 'New York'",
        },
      },
      required: ["city"],
    },
  },
];

// ── Step 2: Send a message that will trigger tool use ──────────────
async function main() {
  const response = await client.messages.create({
    model: "claude-sonnet-4-6",
    max_tokens: 1024,
    tools,
    messages: [{ role: "user", content: "What's the weather in Tokyo?" }],
  });

  // ── Step 3: Inspect the response ──────────────────────────────────
  // When Claude decides to use a tool, the response has:
  //   stop_reason: "tool_use"   (not "end_of_turn")
  //   content: [ ...may include text blocks AND tool_use blocks ]

  console.log("stop_reason:", response.stop_reason);
  console.log("\nFull content blocks:\n");

  for (const block of response.content) {
    if (block.type === "text") {
      console.log("[text]", block.text);
    }

    if (block.type === "tool_use") {
      console.log("[tool_use]");
      console.log("  id:   ", block.id);      // unique ID — you'll need this in 02
      console.log("  name: ", block.name);     // "get_weather"
      console.log("  input:", block.input);    // { city: "Tokyo" }
    }
  }
}

main();

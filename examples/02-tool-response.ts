/**
 * 02 — Completing the Tool Loop
 *
 * This example shows the full cycle:
 *   1. You send a message → Claude responds with tool_use
 *   2. You execute the tool locally and send back a tool_result
 *   3. Claude uses the result to produce a final natural-language answer
 *
 * This is the core pattern for ALL tool use with Claude.
 *
 * Run:  npx tsx 02-tool-response.ts
 */

import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic();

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

// ── This is your "tool implementation" ─────────────────────────────
// In real life this would call a weather API. Here we just return
// fake data so we can focus on the SDK mechanics.

function getWeather(city: string) {
  const fakeData: Record<string, { temp: number; description: string }> = {
    tokyo: { temp: 22, description: "Partly cloudy" },
    london: { temp: 15, description: "Rainy" },
    "new york": { temp: 28, description: "Sunny" },
  };
  return fakeData[city.toLowerCase()] ?? { temp: 20, description: "Unknown city — clear skies assumed" };
}

async function main() {
  // ── Turn 1: User asks a question ─────────────────────────────────
  const messages: Anthropic.MessageParam[] = [
    { role: "user", content: "What's the weather like in London right now?" },
  ];

  console.log(">>> Sending user message...\n");

  const response = await client.messages.create({
    model: "claude-sonnet-4-6",
    max_tokens: 1024,
    tools,
    messages,
  });

  console.log("stop_reason:", response.stop_reason); // "tool_use"

  // ── Extract the tool_use block ───────────────────────────────────
  const toolUseBlock = response.content.find(
    (block): block is Anthropic.ContentBlockParam & { type: "tool_use"; id: string; name: string; input: Record<string, string> } =>
      block.type === "tool_use"
  );

  if (!toolUseBlock) {
    console.log("Claude didn't request a tool. Response:", response.content);
    return;
  }

  console.log(`\nClaude wants to call: ${toolUseBlock.name}(${JSON.stringify(toolUseBlock.input)})`);

  // ── Execute the tool locally ─────────────────────────────────────
  const weatherResult = getWeather(toolUseBlock.input.city);
  console.log("Tool result:", weatherResult);

  // ── Turn 2: Send the tool result back ────────────────────────────
  // Two messages get appended:
  //   1. assistant message — echo back Claude's response (including the tool_use block)
  //   2. user message with role "user" containing a tool_result block
  //
  // The tool_result MUST reference the tool_use id so Claude can
  // match the result to the request.

  messages.push({ role: "assistant", content: response.content });
  messages.push({
    role: "user",
    content: [
      {
        type: "tool_result",
        tool_use_id: toolUseBlock.id,
        content: JSON.stringify(weatherResult),
      },
    ],
  });

  console.log("\n>>> Sending tool result back to Claude...\n");

  const finalResponse = await client.messages.create({
    model: "claude-sonnet-4-6",
    max_tokens: 1024,
    tools,
    messages,
  });

  // ── Final answer ─────────────────────────────────────────────────
  console.log("stop_reason:", finalResponse.stop_reason); // "end_of_turn"

  for (const block of finalResponse.content) {
    if (block.type === "text") {
      console.log("\nClaude says:", block.text);
    }
  }
}

main();

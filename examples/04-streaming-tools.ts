/**
 * 04 — Streaming with Tool Use
 *
 * This example shows:
 *  - Using client.messages.stream() with tools
 *  - How tool inputs arrive incrementally as input_json_delta events
 *  - Using the high-level stream helpers to simplify collection
 *
 * Run:  npx tsx 04-streaming-tools.ts
 */

import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic();

const tools: Anthropic.Tool[] = [
  {
    name: "get_weather",
    description: "Get current weather for a city.",
    input_schema: {
      type: "object" as const,
      properties: {
        city: { type: "string", description: "City name" },
      },
      required: ["city"],
    },
  },
];

function getWeather(city: string): string {
  const data: Record<string, { temp: number; conditions: string }> = {
    tokyo: { temp: 22, conditions: "Partly cloudy" },
    london: { temp: 8, conditions: "Rainy" },
  };
  return JSON.stringify(data[city.toLowerCase()] ?? { temp: 20, conditions: "Clear" });
}

async function main() {
  const messages: Anthropic.MessageParam[] = [
    { role: "user", content: "What's the weather in Tokyo?" },
  ];

  // ── Pass 1: Stream the initial response ──────────────────────────
  // .stream() returns a Stream object. We can iterate over raw events
  // or use the high-level .finalMessage() / .on() helpers.

  console.log("--- Pass 1: Streaming Claude's response ---\n");

  const stream = client.messages.stream({
    model: "claude-sonnet-4-6",
    max_tokens: 1024,
    tools,
    messages,
  });

  // Listen to raw server-sent events to see what arrives:
  //   content_block_start  → a new text or tool_use block begins
  //   content_block_delta  → incremental text or input_json_delta
  //   content_block_stop   → block is complete

  stream.on("contentBlockStart", (event) => {
    if (event.content_block.type === "tool_use") {
      console.log(`[block start] tool_use: ${event.content_block.name}`);
    }
  });

  stream.on("contentBlockDelta", (event) => {
    if (event.delta.type === "text_delta") {
      process.stdout.write(event.delta.text); // stream text as it arrives
    }
    if (event.delta.type === "input_json_delta") {
      // Tool input JSON arrives in small fragments
      process.stdout.write(`  [input_json_delta] ${event.delta.partial_json}\n`);
    }
  });

  // .finalMessage() waits for the stream to complete and gives us
  // the fully-assembled Message object — same shape as the non-streaming API.
  const response = await stream.finalMessage();

  console.log(`\nstop_reason: ${response.stop_reason}`);

  // ── Execute the tool ─────────────────────────────────────────────
  const toolBlock = response.content.find(
    (b): b is Anthropic.ToolUseBlock => b.type === "tool_use"
  );

  if (!toolBlock) {
    console.log("No tool call — done.");
    return;
  }

  const input = toolBlock.input as { city: string };
  const result = getWeather(input.city);
  console.log(`\nExecuted ${toolBlock.name}(${JSON.stringify(input)}) → ${result}`);

  // ── Pass 2: Stream the final answer ──────────────────────────────
  messages.push({ role: "assistant", content: response.content });
  messages.push({
    role: "user",
    content: [{ type: "tool_result", tool_use_id: toolBlock.id, content: result }],
  });

  console.log("\n--- Pass 2: Streaming final answer ---\n");

  const finalStream = client.messages.stream({
    model: "claude-sonnet-4-6",
    max_tokens: 1024,
    tools,
    messages,
  });

  // For the final answer we just want the text:
  finalStream.on("text", (text) => {
    process.stdout.write(text);
  });

  await finalStream.finalMessage();
  console.log("\n\n--- Done ---");
}

main();

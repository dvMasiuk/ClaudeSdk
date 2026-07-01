/**
 * 03 — Multiple Tools + Agentic Loop
 *
 * This example shows:
 *  - Defining multiple tools
 *  - A dispatch loop: keep going until Claude stops requesting tools
 *  - Claude may call multiple tools in one turn, or chain them across turns
 *
 * Run:  npx tsx 03-multi-tool.ts
 */

import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic();

// ── Define several tools ───────────────────────────────────────────

const tools: Anthropic.Tool[] = [
  {
    name: "get_weather",
    description: "Get current weather for a city. Returns temp (Celsius) and conditions.",
    input_schema: {
      type: "object" as const,
      properties: {
        city: { type: "string", description: "City name" },
      },
      required: ["city"],
    },
  },
  {
    name: "get_time",
    description: "Get the current local time for a city.",
    input_schema: {
      type: "object" as const,
      properties: {
        city: { type: "string", description: "City name" },
      },
      required: ["city"],
    },
  },
  {
    name: "convert_temperature",
    description: "Convert a temperature between Celsius and Fahrenheit.",
    input_schema: {
      type: "object" as const,
      properties: {
        value: { type: "number", description: "Temperature value" },
        from_unit: {
          type: "string",
          enum: ["celsius", "fahrenheit"],
          description: "Source unit",
        },
      },
      required: ["value", "from_unit"],
    },
  },
];

// ── Tool implementations (fake) ────────────────────────────────────

function dispatchTool(name: string, input: Record<string, unknown>): string {
  switch (name) {
    case "get_weather": {
      const data: Record<string, { temp: number; conditions: string }> = {
        tokyo: { temp: 22, conditions: "Partly cloudy" },
        london: { temp: 8, conditions: "Rainy" },
        "new york": { temp: 30, conditions: "Sunny and humid" },
      };
      const city = (input.city as string).toLowerCase();
      return JSON.stringify(data[city] ?? { temp: 20, conditions: "Clear" });
    }
    case "get_time": {
      const offsets: Record<string, number> = {
        tokyo: 9, london: 0, "new york": -5,
      };
      const city = (input.city as string).toLowerCase();
      const offset = offsets[city] ?? 0;
      const now = new Date(Date.now() + offset * 3600_000);
      return JSON.stringify({ local_time: now.toISOString(), timezone_offset: offset });
    }
    case "convert_temperature": {
      const value = input.value as number;
      if (input.from_unit === "celsius") {
        return JSON.stringify({ result: value * 9 / 5 + 32, unit: "fahrenheit" });
      }
      return JSON.stringify({ result: (value - 32) * 5 / 9, unit: "celsius" });
    }
    default:
      return JSON.stringify({ error: `Unknown tool: ${name}` });
  }
}

// ── The agentic loop ───────────────────────────────────────────────
// Keep sending messages until Claude's stop_reason is "end_of_turn"
// (meaning it has no more tools to call).

async function main() {
  const messages: Anthropic.MessageParam[] = [
    {
      role: "user",
      content:
        "What's the weather in Tokyo and New York right now? Give me the temperatures in Fahrenheit. Also, what time is it in both cities?",
    },
  ];

  console.log("User:", messages[0].content);
  console.log("\n--- Starting agentic loop ---\n");

  let turn = 0;

  while (true) {
    turn++;
    const response = await client.messages.create({
      model: "claude-sonnet-4-6",
      max_tokens: 4096,
      tools,
      messages,
    });

    console.log(`Turn ${turn} | stop_reason: ${response.stop_reason}`);

    // Collect any text Claude produced this turn
    for (const block of response.content) {
      if (block.type === "text") {
        console.log(`  [text] ${block.text}`);
      }
    }

    // If Claude is done, break out
    if (response.stop_reason === "end_of_turn") {
      break;
    }

    // Otherwise, find all tool_use blocks and execute them
    const toolUseBlocks = response.content.filter(
      (b): b is Anthropic.ToolUseBlock => b.type === "tool_use"
    );

    // Build tool_result blocks for every tool call
    const toolResults: Anthropic.ToolResultBlockParam[] = toolUseBlocks.map(
      (block) => {
        console.log(`  [tool_use] ${block.name}(${JSON.stringify(block.input)})`);
        const result = dispatchTool(block.name, block.input as Record<string, unknown>);
        console.log(`  [tool_result] ${result}`);
        return {
          type: "tool_result" as const,
          tool_use_id: block.id,
          content: result,
        };
      }
    );

    // Append assistant turn + all tool results
    messages.push({ role: "assistant", content: response.content });
    messages.push({ role: "user", content: toolResults });
  }

  console.log("\n--- Loop complete ---");
}

main();

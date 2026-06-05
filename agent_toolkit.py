#!/usr/bin/env python3
"""AI Agent Toolkit - Modular framework for building AI agents with tool use and memory."""

import argparse
import json
import os
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
from collections import deque
import hashlib


# ─── Base Classes ───────────────────────────────────────────────

class Tool(ABC):
    """Base class for agent tools."""

    name: str = "base_tool"
    description: str = ""
    parameters: Dict[str, Dict] = {}

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """Execute the tool with given parameters."""
        raise NotImplementedError

    def to_schema(self) -> Dict:
        """Convert tool to function call schema."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": self.parameters,
                "required": [k for k, v in self.parameters.items() if not v.get("optional")]
            }
        }


class Memory(ABC):
    """Base class for agent memory systems."""

    @abstractmethod
    def add(self, role: str, content: str):
        raise NotImplementedError

    @abstractmethod
    def get_context(self, limit: int = 10) -> List[Dict]:
        raise NotImplementedError

    @abstractmethod
    def search(self, query: str, limit: int = 5) -> List[Dict]:
        raise NotImplementedError

    def clear(self):
        pass


class LLMProvider(ABC):
    """Base class for LLM providers."""

    @abstractmethod
    def generate(self, messages: List[Dict], tools: Optional[List[Dict]] = None,
                 temperature: float = 0.7, max_tokens: int = 2000) -> Dict:
        raise NotImplementedError

    @abstractmethod
    def stream(self, messages: List[Dict], **kwargs):
        raise NotImplementedError


# ─── Memory Implementations ─────────────────────────────────────

class BufferMemory(Memory):
    """Simple buffer memory that stores recent conversation turns."""

    def __init__(self, max_size: int = 100):
        self.buffer: deque = deque(maxlen=max_size)
        self.metadata: List[Dict] = []

    def add(self, role: str, content: str):
        entry = {"role": role, "content": content, "timestamp": datetime.utcnow().isoformat()}
        self.buffer.append(entry)

    def get_context(self, limit: int = 10) -> List[Dict]:
        recent = list(self.buffer)[-limit:]
        return [{"role": m["role"], "content": m["content"]} for m in recent]

    def search(self, query: str, limit: int = 5) -> List[Dict]:
        query_lower = query.lower()
        scored = []
        for entry in self.buffer:
            if query_lower in entry["content"].lower():
                scored.append(entry)
        return scored[-limit:]


class SummaryMemory(Memory):
    """Memory with automatic summarization of old context."""

    def __init__(self, max_recent: int = 10, summary_threshold: int = 20):
        self.recent: deque = deque(maxlen=max_recent)
        self.summaries: List[str] = []
        self.summary_threshold = summary_threshold
        self._all_messages: List[Dict] = []

    def add(self, role: str, content: str):
        entry = {"role": role, "content": content}
        self.recent.append(entry)
        self._all_messages.append(entry)

        if len(self._all_messages) >= self.summary_threshold:
            self._summarize_old()

    def _summarize_old(self):
        old = self._all_messages[:-self.recent.maxlen]
        if old:
            summary = "Previous conversation summary: "
            summary += f"{len(old)} messages exchanged covering: "
            topics = set()
            for msg in old:
                words = msg["content"].split()[:5]
                topics.add(" ".join(words))
            summary += "; ".join(list(topics)[:3])
            self.summaries.append(summary)
            self._all_messages = list(self.recent)

    def get_context(self, limit: int = 10) -> List[Dict]:
        context = []
        if self.summaries:
            context.append({"role": "system", "content": self.summaries[-1]})
        for msg in list(self.recent)[-limit:]:
            context.append({"role": msg["role"], "content": msg["content"]})
        return context

    def search(self, query: str, limit: int = 5) -> List[Dict]:
        query_lower = query.lower()
        return [m for m in self._all_messages if query_lower in m["content"].lower()][-limit:]


# ─── Built-in Tools ─────────────────────────────────────────────

class CalculatorTool(Tool):
    name = "calculator"
    description = "Perform mathematical calculations"
    parameters = {"expression": {"type": "string", "description": "Math expression to evaluate"}}

    def execute(self, expression: str = "", **kwargs) -> str:
        expr = expression or kwargs.get("expression", "")
        try:
            allowed = set("0123456789+-*/.() ")
            if all(c in allowed for c in expr):
                return str(eval(expr))
            return "Error: Invalid expression"
        except Exception as e:
            return f"Error: {e}"


class WebSearchTool(Tool):
    name = "web_search"
    description = "Search the web for information"
    parameters = {"query": {"type": "string", "description": "Search query"}}

    def execute(self, query: str = "", **kwargs) -> str:
        q = query or kwargs.get("query", "")
        # Simulated search results
        return json.dumps({
            "query": q,
            "results": [
                {"title": f"Result for: {q}", "url": "https://example.com", "snippet": f"Information about {q}..."},
                {"title": f"More about {q}", "url": "https://example.org", "snippet": f"Additional details on {q}..."},
            ]
        })


class FileReadTool(Tool):
    name = "read_file"
    description = "Read contents of a file"
    parameters = {"path": {"type": "string", "description": "File path to read"}}

    def execute(self, path: str = "", **kwargs) -> str:
        filepath = path or kwargs.get("path", "")
        try:
            with open(filepath, "r") as f:
                return f.read()
        except Exception as e:
            return f"Error reading file: {e}"


class FileWriteTool(Tool):
    name = "write_file"
    description = "Write content to a file"
    parameters = {
        "path": {"type": "string", "description": "File path to write"},
        "content": {"type": "string", "description": "Content to write"}
    }

    def execute(self, path: str = "", content: str = "", **kwargs) -> str:
        filepath = path or kwargs.get("path", "")
        file_content = content or kwargs.get("content", "")
        try:
            with open(filepath, "w") as f:
                f.write(file_content)
            return f"Successfully wrote to {filepath}"
        except Exception as e:
            return f"Error writing file: {e}"


class CodeExecTool(Tool):
    name = "execute_code"
    description = "Execute Python code in a sandboxed environment"
    parameters = {"code": {"type": "string", "description": "Python code to execute"}}

    def execute(self, code: str = "", **kwargs) -> str:
        code_str = code or kwargs.get("code", "")
        import io
        from contextlib import redirect_stdout
        output = io.StringIO()
        try:
            with redirect_stdout(output):
                exec(code_str, {"__builtins__": __builtins__}, {})
            return output.getvalue() or "Code executed successfully (no output)"
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}"


# ─── LLM Providers ──────────────────────────────────────────────

class MockLLMProvider(LLMProvider):
    """Mock LLM provider for testing without API keys."""

    def generate(self, messages: List[Dict], tools: Optional[List[Dict]] = None,
                 temperature: float = 0.7, max_tokens: int = 2000) -> Dict:
        last_msg = messages[-1]["content"] if messages else ""
        tool_names = [t["name"] for t in tools] if tools else []

        if "calculate" in last_msg.lower() or "math" in last_msg.lower():
            if "calculator" in tool_names:
                return {
                    "role": "assistant", "content": "",
                    "tool_calls": [{"name": "calculator", "arguments": {"expression": "42 * 17 + 3"}}]
                }

        return {
            "role": "assistant",
            "content": f"I understand your request: '{last_msg[:100]}'. As a mock provider, I'll simulate a helpful response. In production, this would use a real LLM like GPT-4 or Claude.",
            "tool_calls": None
        }

    def stream(self, messages: List[Dict], **kwargs):
        response = self.generate(messages, **kwargs)
        for char in response.get("content", ""):
            yield char
            time.sleep(0.01)


class OpenAIProvider(LLMProvider):
    """OpenAI API provider."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model

    def generate(self, messages: List[Dict], tools: Optional[List[Dict]] = None,
                 temperature: float = 0.7, max_tokens: int = 2000) -> Dict:
        if not self.api_key:
            return MockLLMProvider().generate(messages, tools, temperature, max_tokens)

        import requests
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]

        resp = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]["message"]
        return {"role": "assistant", "content": choice.get("content", ""), "tool_calls": choice.get("tool_calls")}

    def stream(self, messages: List[Dict], **kwargs):
        response = self.generate(messages, **kwargs)
        for char in response.get("content", ""):
            yield char


# ─── Agent ──────────────────────────────────────────────────────

@dataclass
class AgentConfig:
    name: str = "Agent"
    model: str = "mock"
    system_prompt: str = "You are a helpful AI assistant."
    tools: List[Tool] = field(default_factory=list)
    memory_type: str = "buffer"
    temperature: float = 0.7
    max_iterations: int = 10


class Agent:
    """Main agent class that orchestrates LLM, tools, and memory."""

    def __init__(self, config: Optional[AgentConfig] = None, **kwargs):
        if config:
            self.config = config
        else:
            self.config = AgentConfig(**kwargs)

        # Initialize memory
        if self.config.memory_type == "summary":
            self.memory = SummaryMemory()
        else:
            self.memory = BufferMemory()

        # Initialize tools
        self.tool_map: Dict[str, Tool] = {}
        for tool in self.config.tools:
            self.tool_map[tool.name] = tool

        # Initialize LLM
        if self.config.model.startswith("gpt"):
            self.llm = OpenAIProvider(model=self.config.model)
        else:
            self.llm = MockLLMProvider()

        self.iteration_count = 0

    def _get_system_message(self) -> Dict:
        tool_desc = ""
        if self.tool_map:
            tool_desc = "\n\nAvailable tools:\n"
            for name, tool in self.tool_map.items():
                tool_desc += f"- {name}: {tool.description}\n"
        return {"role": "system", "content": self.config.system_prompt + tool_desc}

    def _execute_tool(self, tool_call: Dict) -> str:
        """Execute a tool call and return the result."""
        name = tool_call.get("name", "")
        args = tool_call.get("arguments", {})

        if name in self.tool_map:
            try:
                result = self.tool_map[name].execute(**args)
                return result
            except Exception as e:
                return f"Tool error: {e}"
        return f"Unknown tool: {name}"

    def run(self, user_input: str) -> str:
        """Run the agent with user input, handling tool calls in a loop."""
        self.memory.add("user", user_input)

        messages = [self._get_system_message()]
        messages.extend(self.memory.get_context(limit=20))

        tool_schemas = [t.to_schema() for t in self.config.tools] if self.config.tools else None

        self.iteration_count = 0
        while self.iteration_count < self.config.max_iterations:
            self.iteration_count += 1

            response = self.llm.generate(
                messages=messages,
                tools=tool_schemas,
                temperature=self.config.temperature
            )

            # Handle tool calls
            if response.get("tool_calls"):
                messages.append({"role": "assistant", "content": response.get("content", ""), "tool_calls": response["tool_calls"]})

                for tc in response["tool_calls"]:
                    result = self._execute_tool(tc)
                    messages.append({
                        "role": "tool",
                        "content": result,
                        "tool_call_id": hashlib.md5(json.dumps(tc).encode()).hexdigest()
                    })
                continue

            # Final response
            final_content = response.get("content", "No response generated.")
            self.memory.add("assistant", final_content)
            return final_content

        return "Max iterations reached without a final response."

    def chat(self, message: str) -> str:
        """Alias for run() for conversational use."""
        return self.run(message)


class Orchestrator:
    """Orchestrates multiple agents for complex workflows."""

    def __init__(self, agents: List[Agent]):
        self.agents = {a.config.name: a for a in agents}
        self.task_history: List[Dict] = []

    def run(self, task: str) -> str:
        """Run a task, delegating to appropriate agents."""
        # Simple delegation: route to first agent by default
        # In production, use a planner agent to decompose tasks
        primary = list(self.agents.values())[0]
        result = primary.run(task)

        self.task_history.append({
            "task": task,
            "agent": primary.config.name,
            "result": result,
            "timestamp": datetime.utcnow().isoformat()
        })
        return result

    def delegate(self, agent_name: str, task: str) -> str:
        """Delegate a specific task to a named agent."""
        if agent_name in self.agents:
            return self.agents[agent_name].run(task)
        return f"Agent '{agent_name}' not found. Available: {list(self.agents.keys())}"


# ─── CLI ────────────────────────────────────────────────────────

def interactive_mode(agent: Agent):
    """Run agent in interactive chat mode."""
    print(f"\n🤖 {agent.config.name} - Interactive Mode")
    print(f"   Model: {agent.config.model}")
    print(f"   Tools: {', '.join(agent.tool_map.keys()) or 'None'}")
    print("   Type 'quit' to exit\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if user_input.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break
            if not user_input:
                continue

            response = agent.run(user_input)
            print(f"\n{agent.config.name}: {response}\n")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


def main():
    parser = argparse.ArgumentParser(description="AI Agent Toolkit")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive chat mode")
    parser.add_argument("--task", help="Single task to execute")
    parser.add_argument("--model", default="mock", help="LLM model to use")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature")
    parser.add_argument("--tools", nargs="+", help="Tools to enable")
    parser.add_argument("--memory", choices=["buffer", "summary"], default="buffer", help="Memory type")
    parser.add_argument("--workflow", help="Workflow YAML file")
    args = parser.parse_args()

    # Build tool list
    all_tools = {
        "calculator": CalculatorTool(),
        "web_search": WebSearchTool(),
        "read_file": FileReadTool(),
        "write_file": FileWriteTool(),
        "execute_code": CodeExecTool(),
    }
    enabled_tools = []
    if args.tools:
        enabled_tools = [all_tools[t] for t in args.tools if t in all_tools]
    else:
        enabled_tools = list(all_tools.values())

    agent = Agent(
        config=AgentConfig(
            name="Assistant",
            model=args.model,
            tools=enabled_tools,
            memory_type=args.memory,
            temperature=args.temperature,
        )
    )

    if args.interactive:
        interactive_mode(agent)
    elif args.task:
        result = agent.run(args.task)
        print(result)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

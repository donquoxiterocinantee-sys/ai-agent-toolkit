# AI Agent Toolkit

A modular framework for building, orchestrating, and deploying AI agents. Supports tool use, memory, multi-step reasoning, and multi-agent collaboration. Compatible with OpenAI, Anthropic, and local models.

## Features

- **Modular Architecture** - Pluggable tools, memory backends, and LLM providers
- **Tool System** - Built-in tools for web search, file operations, code execution, and API calls
- **Memory** - Short-term (conversation) and long-term (vector DB) memory support
- **Multi-Agent** - Agent-to-agent communication and task delegation
- **Chain of Thought** - Built-in reasoning and planning capabilities
- **Streaming** - Real-time token streaming with progress indicators
- **Extensible** - Easy to add custom tools and agents

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from ai_agent_toolkit import Agent, Tool, AgentConfig

# Define a custom tool
class CalculatorTool(Tool):
    name = "calculator"
    description = "Perform mathematical calculations"

    def execute(self, expression: str) -> str:
        return str(eval(expression))

# Create an agent
agent = Agent(
    config=AgentConfig(
        name="Assistant",
        model="gpt-4",
        system_prompt="You are a helpful assistant.",
        tools=[CalculatorTool()],
        memory_type="buffer"
    )
)

# Run the agent
response = agent.run("What is 42 * 17 + 3?")
print(response)
```

## Multi-Agent System

```python
from ai_agent_toolkit import Agent, Orchestrator

researcher = Agent(name="Researcher", model="gpt-4", tools=[WebSearchTool()])
writer = Agent(name="Writer", model="gpt-4", tools=[FileWriteTool()])
coder = Agent(name="Coder", model="gpt-4", tools=[CodeExecTool()])

orchestrator = Orchestrator(agents=[researcher, writer, coder])
result = orchestrator.run("Research the latest AI papers and write a summary")
```

## Built-in Tools

- `WebSearchTool` - Search the web for information
- `FileReadTool` / `FileWriteTool` - File system operations
- `CodeExecTool` - Execute Python code safely
- `APICallTool` - Make HTTP API requests
- `CalculatorTool` - Mathematical computations
- `DatabaseTool` - Query SQL databases

## CLI Usage

```bash
# Interactive mode
python agent_toolkit.py --interactive

# Single task
python agent_toolkit.py --task "Summarize the latest AI news"

# With specific model
python agent_toolkit.py --task "..." --model gpt-4 --temperature 0.7

# Multi-agent workflow
python agent_toolkit.py --workflow research_and_write.yaml
```

## License

MIT License

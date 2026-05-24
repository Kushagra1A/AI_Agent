# Closira AI Agent Workflow

A deterministic, zero-dependency AI state machine built in vanilla Python for SMB customer support. This agent routes inbound queries between standard FAQ retrieval, structured lead generation, and human escalation using the Groq API for ultra-low latency inference.

## 🚀 Setup & Execution

### Dependencies
This project requires Python 3.8+ and the official OpenAI Python SDK.
`pip install openai`

### Environment Configuration
The agent requires a Groq API key to run. Set this securely in your terminal environment before execution:
* **Windows (PowerShell):** `$env:GROQ_API_KEY="your_api_key_here"`
* **Mac/Linux:** `export GROQ_API_KEY="your_api_key_here"`

### How to Run
Execute the script from your terminal:
`python closira_agent.py`

## 🏗️ Architecture & Trade-Offs

**Why Vanilla Python over LangChain/LangGraph?**
To prioritize execution speed, token efficiency, and absolute control over the routing logic for this MVP, I architected a deterministic state machine rather than utilizing a heavy abstraction framework. 

**Trade-offs / Known Limitations:**
* **Hardcoded Keyword Nets:** The transition from `FAQ` to `LEAD_GEN` currently relies on a widened Python array of booking intents. While highly performant, it is slightly more brittle than a semantic LLM-driven edge router. In a scaled production environment handling multiple agentic workflows, I would migrate this routing logic to a LangGraph implementation.
* **Context Window Slicing:** Instead of a complex memory buffer, the agent slices the `conversation_history` array to inject only the immediate short-term context. This saves tokens but limits long-term conversational recall outside of the structured JSON extraction loop.
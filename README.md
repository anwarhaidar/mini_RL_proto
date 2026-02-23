# RL-Style Reward Agent — LangGraph Mini-Prototype

A proof-of-concept adaptive agent that demonstrates reinforcement learning principles within a LangGraph state-machine framework. The agent generates responses to user queries, receives reward feedback from a critic node, and refines its policy prompt across iterations — mirroring the explore–evaluate–update loop of policy gradient methods.

## Architecture

The graph consists of three nodes wired in a conditional cycle:

```
respond_node  →  critic_node  →  update_policy_node  →  (loop or exit)
```

| Node | Role | RL Analogy |
|------|------|------------|
| `respond_node` | Generates an answer using the current policy prompt | Agent selecting an action |
| `critic_node` | Scores the response (1–5) with textual feedback | Environment returning a reward signal |
| `update_policy_node` | Rewrites the policy prompt to incorporate feedback | Policy gradient update step |

### Graph Visualization

![LangGraph Mermaid Diagram](graph.png)

<details>
<summary>Mermaid source</summary>

See `graph.mermaid` for the raw Mermaid markup, or paste it into [mermaid.live](https://mermaid.live) to render interactively.

</details>

## Stopping Criteria and Convergence

The agent's refinement loop terminates under three conditions:

1. **Threshold reached** — the critic's reward meets or exceeds the maximum threshold, indicating response quality has converged.
2. **Plateau detected** — two consecutive iterations produce identical rewards, signaling that further policy rewrites yield no measurable improvement.
3. **Iteration cap** — a hard limit on iterations is reached, preventing unbounded compute.

These conditions mirror standard RL practices: early stopping on convergence, patience-based termination on stagnation, and episode length limits, respectively.

## Agent–Critic Separation

A notable limitation of this prototype is that the agent and critic share the same LLM instance and execute within a single LangGraph state machine. The critic has implicit access to the agent's execution context, and both operate within the same process boundary. In a canonical RL architecture, the critic (or more precisely, the environment) is an independent entity that observes only the agent's actions — not its internal policy — and returns a scalar reward through a well-defined interface. A more faithful implementation would deploy the critic as a separate service or graph with an isolated LLM, communicating with the agent exclusively through a reward channel. The current design accurately demonstrates the RL loop structure — act, evaluate, update — but collapses the agent-environment boundary, which is an important distinction to acknowledge when drawing parallels to formal reinforcement learning.

## Example Run

```
Query: Explain the exploration-exploitation tradeoff using a real-world SDR spectrum sensing analogy.

Reward history:
  Iter reward=3.0 | The explanation is clear but could benefit from more specific examples
                    and deeper insights into real-world implications of the tradeoff.
  Iter reward=4.0 | The response effectively addresses the previous feedback by providing
                    clear examples and insights, but a more detailed discussion on the
                    real-world implications would elevate the quality further.
  Iter reward=5.0 | The response thoroughly explains the exploration-exploitation tradeoff
                    in the context of SDR with clear real-world analogies, specific examples,
                    and a comprehensive discussion on the implications.
```

The policy prompt evolved from a single generic line (`"You are a helpful AI tutor."`) to a detailed, domain-specific instruction set — the "policy gradient" analogy made concrete as literal text accumulating across iterations.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install langgraph langchain-openai python-dotenv grandalf
```

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-proj-your-key-here
ANTHROPIC_API_KEY=sk-proj-your-key-here
```

## Usage

```bash
python main.py
```

## Project Structure

```
mini_RL_proto/
├── .venv/                    # Python virtual environment
├── .env                      # API keys (not committed)
├── .gitignore
├── main.py                   # Main agent script
├── graph.mermaid             # LangGraph topology (Mermaid markup)
├── graph.png                 # Rendered graph diagram
└── README.md
```

## Dependencies

- [LangGraph](https://github.com/langchain-ai/langgraph) — state machine orchestration
- [langchain-openai](https://github.com/langchain-ai/langchain) — OpenAI LLM wrapper
- [python-dotenv](https://github.com/theskumar/python-dotenv) — environment variable loading
- [grandalf](https://github.com/bdcht/grandalf) — graph layout for PNG export

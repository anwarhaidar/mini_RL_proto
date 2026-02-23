"""
RL-Style Reward Agent using LangGraph
======================================
A proof-of-concept adaptive agent that demonstrates reinforcement learning
principles within a LangGraph state-machine framework.

Architecture:
    respond_node  -->  critic_node  -->  update_policy_node  --+
         ^                                                     |
         +-----------------------------------------------------+

The agent generates responses, receives reward feedback from a critic,
and refines its policy prompt (analogous to a policy gradient update)
based on the critic's evaluation.

"""

from __future__ import annotations

import json
import re
from typing import TypedDict
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv


__DEBUG__ = False


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    user_query: str
    policy_prompt: str          # The evolving "policy" — a system prompt string
    response: str               # Agent's current response
    reward: float               # Scalar reward from critic (1–5)
    feedback: str               # Textual feedback from critic
    history: list[dict]         # Accumulated (query, response, reward) tuples
    iteration: int              # Current refinement iteration


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------
load_dotenv()

llm_anthropic = ChatAnthropic(model="claude-sonnet-4-20250514", max_tokens=1024)
llm_openai = ChatOpenAI(model="gpt-4o-mini", max_tokens=1024)

llm = llm_anthropic  # set llm to llm_openai or llm_anthropic (make sure the respective  keys are in .env)


# ---------------------------------------------------------------------------
# Node 1: Respond — generate an answer using the current policy
# ---------------------------------------------------------------------------
def respond_node(state: AgentState) -> dict:
    system = (
        f"{state['policy_prompt']}\n\n"
        "You are answering a user's question. Be concise, accurate, and helpful."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": state["user_query"]},
    ]
    result = llm.invoke(messages)
    return {"response": result.content}


# ---------------------------------------------------------------------------
# Node 2: Critic — evaluate the response and assign a reward
# ---------------------------------------------------------------------------
def critic_node(state: AgentState) -> dict:
    history = state.get("history", [])
    prior_feedback = ""
    if history:
        prior_feedback = "\n\nPrevious iterations and feedback:\n"
        for i, entry in enumerate(history, 1):
            prior_feedback += f"  Iter {i}: reward={entry['reward']}, feedback={entry['feedback']}\n"
        prior_feedback += ("\nIf the current response has addressed prior feedback, the reward MUST increase. "
                           "Do NOT repeat the same score if improvements were made.")

    system = (
        "You are a HARSH response evaluator. You rarely give scores above 3. "
        "A 5 means publishable quality with zero flaws. A 4 means only minor "
        "style issues. Most responses deserve a 2 or 3. Given a user query "
        "and an agent's response, output ONLY valid JSON with two keys:\n"
        '  "reward": an integer from 1.0 (terrible) to 5.0 (excellent),\n'
        '  "feedback": a single sentence explaining what must be improved.'
        + prior_feedback
    )
    user_msg = (
        f"Query: {state['user_query']}\n\n"
        f"Agent response: {state['response']}"
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    result = llm.invoke(messages)

    if __DEBUG__:
        print(f"  [DEBUG critic raw]: {result.content[:300]}")

    reward = 1.0
    feedback = "No specific feedback."

    try:
        text = result.content
        text = re.sub(r"```json\s*", "", text)
        text = re.sub(r"```", "", text).strip()
        parsed = json.loads(text)
        reward = float(parsed.get("reward", 3))
        feedback = parsed.get("feedback", "No specific feedback.")
    except (json.JSONDecodeError, ValueError):
        reward_match = re.search(r'"reward"\s*:\s*(\d+)', result.content)
        feedback_match = re.search(r'"feedback"\s*:\s*"?(.+?)(?:"\s*}|$)', result.content, re.DOTALL)
        if reward_match:
            reward = float(reward_match.group(1))
        if feedback_match:
            feedback = feedback_match.group(1).strip().rstrip('"}.').strip()

    return {"reward": reward, "feedback": feedback}


# ---------------------------------------------------------------------------
# Node 3: Update Policy — refine the policy prompt based on feedback
# ---------------------------------------------------------------------------
REWARD_THRESHOLD = 5.0  # Only update if reward is below this


def update_policy_node(state: AgentState) -> dict:
    history = state.get("history", [])
    history.append({
        "query": state["user_query"],
        "response": state["response"],
        "reward": state["reward"],
        "feedback": state["feedback"],
    })
    iteration = state.get("iteration", 0) + 1

    policy = state["policy_prompt"]

    if state["reward"] < REWARD_THRESHOLD:
        rewrite_messages = [
            {"role": "system",
             "content": "Rewrite the following system prompt to incorporate the feedback. "
                        "Output ONLY the new prompt, nothing else."},
            {"role": "user", "content": f"Current prompt:\n{policy}\n\nFeedback to incorporate:\n{state['feedback']}"}
        ]
        result = llm.invoke(rewrite_messages)
        policy = result.content

    return {
        "policy_prompt": policy,
        "history": history,
        "iteration": iteration,
    }


# ---------------------------------------------------------------------------
# Conditional edge: continue refining or stop
# ---------------------------------------------------------------------------
MAX_ITERATIONS = 5


def should_continue(state: AgentState) -> str:
    if state.get("iteration", 0) >= MAX_ITERATIONS:
        return "done"
    if state["reward"] >= REWARD_THRESHOLD:
        return "done"
    history = state.get("history", [])
    if len(history) >= 2 and history[-1]["reward"] == history[-2]["reward"]:
        return "done"
    return "refine"


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------
graph_builder = StateGraph(AgentState)

graph_builder.add_node("respond", respond_node)
graph_builder.add_node("critic", critic_node)
graph_builder.add_node("update_policy", update_policy_node)

graph_builder.set_entry_point("respond")
graph_builder.add_edge("respond", "critic")
graph_builder.add_edge("critic", "update_policy")
graph_builder.add_conditional_edges(
    "update_policy",
    should_continue,
    {"refine": "respond", "done": END},
)

graph = graph_builder.compile()
# Save Mermaid text
with open("graph.mermaid", "w") as f:
    f.write(graph.get_graph().draw_mermaid())

# Save PNG image
graph.get_graph().draw_mermaid_png(output_file_path="graph.png")


# ---------------------------------------------------------------------------
# Run demo
# ---------------------------------------------------------------------------
def run_demo():
    initial_state: AgentState = {
        "user_query": "Explain the exploration-exploitation tradeoff using a real-world SDR spectrum sensing analogy.",
        # "user_query": "Explain the difference between Q-learning and SARSA in two sentences.",
        "policy_prompt": "You are a helpful AI tutor.",
        "response": "",
        "reward": 0.0,
        "feedback": "",
        "history": [],
        "iteration": 0,
    }

    print("\nRL-Style LangGraph Agent Demo")
    print("-" * 29, '\n')
    print(f"Query: {initial_state['user_query']}\n")

    final_state = graph.invoke(initial_state)

    print(f"\nFinal response (after {final_state['iteration']} iteration(s)):")
    clean_response = final_state['response'].replace("\n\n", "\n").replace("\n\n\n", "\n")
    print(f"  {clean_response}")
    # print(f"  {final_state['response']}")
    print(f"\nFinal reward: {final_state['reward']}/5.0")
    print(f"Final policy prompt:\n  {final_state['policy_prompt']}")
    print("\nReward history:")
    for entry in final_state["history"]:
        print(f"  Iter reward={entry['reward']} | {entry['feedback']}")


if __name__ == "__main__":
    run_demo()

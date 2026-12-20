"""ReAct-граф у LangGraph із захисними механізмами і JSON-траєкторією."""
import json
import time
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

MAX_STEPS = 10      # максимум викликів LLM за один запит
TIMEOUT_SEC = 120   # загальний час на один запит
MAX_REPEATS = 2     # скільки разів можна виконати той самий tool з тими самими аргументами
MAX_HISTORY = 30    # скільки останніх повідомлень потрапляє в LLM


class GuardedState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    step_count: int           # викликів LLM у поточному запиті
    start_time: float         # time.time() на старті запиту
    trajectory: list[dict]    # кроки поточного запиту
    tool_history: list[str]   # підписи виконаних викликів для детекції повторів
    stop_reason: str          # final_answer, max_steps, timeout або repeat


def new_run_state(query: str) -> dict:
    """Вхід для одного запиту: нове повідомлення і скинуті лічильники (історія в checkpointer зберігається)."""
    return {"messages": [HumanMessage(content=query)], "step_count": 0, "start_time": time.time(),
            "trajectory": [], "tool_history": [], "stop_reason": ""}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def signature(tool_call: dict) -> str:
    return f"{tool_call['name']}:{json.dumps(tool_call['args'], sort_keys=True, ensure_ascii=False)}"


def tool_status(content: Any) -> str:
    try:
        return json.loads(content).get("status", "unknown")
    except (TypeError, ValueError, AttributeError):
        return "error"  # ToolNode повертає помилку валідації звичайним текстом


def usage(message: AIMessage) -> dict:
    u = getattr(message, "usage_metadata", None) or {}
    return {"input": u.get("input_tokens", 0), "output": u.get("output_tokens", 0)}


def last_human_index(messages: list[AnyMessage]) -> int:
    return max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)


def recent_history(messages: list[AnyMessage], max_len: int = MAX_HISTORY) -> list[AnyMessage]:
    """Обрізає історію, не розриваючи пару tool_call/ToolMessage: зріз починається з HumanMessage."""
    if len(messages) <= max_len:
        return messages
    tail = messages[-max_len:]
    starts = [i for i, m in enumerate(tail) if isinstance(m, HumanMessage)]
    return tail[starts[0]:] if starts else messages[last_human_index(messages):]


def collected_results(messages: list[AnyMessage]) -> str:
    """Успішні результати tools поточного запиту: з них складається відповідь при аварійній зупинці."""
    results = [f"- {m.name}: {m.content[:300]}" for m in messages[last_human_index(messages):]
               if isinstance(m, ToolMessage) and tool_status(m.content) == "ok"]
    return "Зібрані дані:\n" + "\n".join(results) if results else "Даних зібрати не встиг."


def build_react_graph(model, tools: list, system_prompt: str, model_name: str = "",
                      max_steps: int = MAX_STEPS, timeout_sec: float = TIMEOUT_SEC,
                      max_repeats: int = MAX_REPEATS) -> StateGraph:
    """Граф agent <-> tools. model: будь-який об'єкт з .invoke(messages) -> AIMessage."""
    tool_node = ToolNode(tools, handle_tool_errors=True)  # помилка валідації повертається моделі як ToolMessage

    def stop(state: dict, step: int, reason: str, text: str, entry: dict = None) -> dict:
        guard = {"timestamp": now(), "step": step, "node": "guard", "reason": reason, "message": text}
        return {"messages": [AIMessage(content=f"{text}\n{collected_results(state['messages'])}")],
                "step_count": step, "stop_reason": reason,
                "trajectory": state.get("trajectory", []) + ([entry] if entry else []) + [guard]}

    def agent_node(state: GuardedState) -> dict:
        step = state.get("step_count", 0) + 1
        elapsed = time.time() - state.get("start_time", time.time())
        if step > max_steps:
            return stop(state, step, "max_steps", f"Досягнуто ліміт у {max_steps} кроків, зупиняю агента.")
        if elapsed > timeout_sec:
            return stop(state, step, "timeout", f"Перевищено таймаут {timeout_sec} с (минуло {elapsed:.1f} с), зупиняю агента.")

        t0 = time.time()
        response = model.invoke([SystemMessage(content=system_prompt)] + recent_history(state["messages"]))
        calls = response.tool_calls or []
        entry = {"timestamp": now(), "step": step, "node": "agent", "model": model_name,
                 "duration_sec": round(time.time() - t0, 3), "tokens": usage(response),
                 "tool_calls": [{"name": c["name"], "args": c["args"]} for c in calls]}
        if not calls:
            entry["answer"] = response.text[:1500]

        # Повтор блокується до виконання: такий самий виклик уже був max_repeats разів
        history = state.get("tool_history", [])
        repeated = [c for c in calls if history.count(signature(c)) >= max_repeats]
        if repeated:
            entry["blocked"] = signature(repeated[0])
            return stop(state, step, "repeat", f"Виявлено повтор: {repeated[0]['name']} з тими самими аргументами "
                        f"вже виконано {max_repeats} рази, зупиняю цикл.", entry)

        return {"messages": [response], "step_count": step, "stop_reason": "" if calls else "final_answer",
                "trajectory": state.get("trajectory", []) + [entry],
                "tool_history": history + [signature(c) for c in calls]}

    def tools_node(state: GuardedState) -> dict:
        t0 = time.time()
        result = tool_node.invoke(state)
        duration = round(time.time() - t0, 3)
        entries = [{"timestamp": now(), "step": state["step_count"], "node": "tools", "tool": m.name,
                    "status": tool_status(m.content), "output": str(m.content)[:800], "duration_sec": duration}
                   for m in result["messages"]]
        return {"messages": result["messages"], "trajectory": state.get("trajectory", []) + entries}

    graph = StateGraph(GuardedState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph


def flatten(steps: list[dict]):
    for s in steps:
        yield s
        yield from flatten(s.get("inner_steps", []))


def summarize(steps: list[dict], elapsed_sec: float) -> dict:
    """Підсумок запуску: виклики LLM і tools, токени по моделях, час."""
    flat = list(flatten(steps))
    llm_steps = [s for s in flat if "tokens" in s]
    tool_steps = [s for s in flat if s["node"] == "tools"]
    by_model = {}
    for s in llm_steps:
        t = by_model.setdefault(s.get("model") or "?", {"input": 0, "output": 0})
        t["input"] += s["tokens"]["input"]
        t["output"] += s["tokens"]["output"]
    return {"llm_calls": sum(s.get("attempts", 1) for s in llm_steps), "tool_calls": len(tool_steps),
            "tools_used": [s["tool"] for s in tool_steps],
            "tool_errors": sum(s["status"] == "error" for s in tool_steps),
            "tokens_in": sum(t["input"] for t in by_model.values()),
            "tokens_out": sum(t["output"] for t in by_model.values()),
            "tokens_by_model": by_model, "elapsed_sec": round(elapsed_sec, 2)}


class TrajectoryLogger:
    """Збирає запуски агентів і після кожного перезаписує trajectory.json."""

    def __init__(self, path: str = "trajectory.json"):
        self.path = path
        self.runs: list[dict] = []

    def log_run(self, run_id: str, agent: str, query: str, steps: list[dict], final_answer: str,
                stop_reason: str, elapsed_sec: float, **extra) -> dict:
        run = {"run_id": run_id, "agent": agent, "timestamp": now(), "query": query, **extra,
               "stop_reason": stop_reason, "final_answer": final_answer,
               "summary": summarize(steps, elapsed_sec), "steps": steps}
        self.runs = [r for r in self.runs if r["run_id"] != run_id] + [run]  # повторний запуск клітинки замінює запис
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.runs, f, ensure_ascii=False, indent=2)
        return run

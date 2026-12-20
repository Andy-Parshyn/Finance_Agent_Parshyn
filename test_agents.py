"""Тести схем, tools, ReAct-циклу і checkpointer без звернень до API."""
import json
import sqlite3
import time

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import ValidationError

import finance_tools as ft
from react_agent import build_react_graph, new_run_state


def data(result: str) -> dict:
    payload = json.loads(result)
    assert payload["status"] == "ok", payload
    return payload["data"]


# ---------- Pydantic-схеми ----------

@pytest.mark.parametrize("schema, kwargs", [
    (ft.CompoundInterestInput, {"principal": 100_000, "rate": 12, "years": 5}),
    (ft.LoanPaymentInput, {"principal": 300_000, "annual_rate": 0, "months": 24}),
    (ft.StockPriceInput, {"ticker": "AAPL"}),
    (ft.CurrencyRateInput, {"base": "USD", "target": "UAH", "amount": 100}),
    (ft.InflationAdjustInput, {"amount": 100_000, "years": 5, "rate": 8}),
    (ft.TransferFundsInput, {"from_account": "UA-001", "to_account": "UA-002", "amount": 1000}),
])
def test_valid_inputs_accepted(schema, kwargs):
    schema(**kwargs)


@pytest.mark.parametrize("schema, kwargs", [
    (ft.CompoundInterestInput, {"principal": 100_000, "rate": -5, "years": 5}),    # від'ємна ставка
    (ft.CompoundInterestInput, {"principal": 100_000, "rate": 12, "years": 0}),    # нульовий строк
    (ft.CompoundInterestInput, {"principal": -1, "rate": 12, "years": 5}),         # від'ємна сума
    (ft.LoanPaymentInput, {"principal": 300_000, "annual_rate": 18, "months": 500}),
    (ft.StockPriceInput, {"ticker": "APPLE INC"}),
    (ft.CurrencyRateInput, {"base": "USD", "target": "usd"}),                     # однакові валюти
    (ft.CurrencyRateInput, {"base": "BTC", "target": "UAH"}),                     # невідома валюта
    (ft.TransferFundsInput, {"from_account": "UA-001", "to_account": "UA-002", "amount": 500_000}),
    (ft.TransferFundsInput, {"from_account": "12345", "to_account": "UA-002", "amount": 100}),
    (ft.LoanPaymentInput, {"principal": 1000, "annual_rate": 10, "months": 12, "bank": "mono"}),  # зайве поле
])
def test_invalid_inputs_rejected(schema, kwargs):
    with pytest.raises(ValidationError):
        schema(**kwargs)


def test_ticker_and_currency_normalized():
    assert ft.StockPriceInput(ticker=" aapl ").ticker == "AAPL"
    assert ft.CurrencyRateInput(base="usd", target="uah").base == "USD"


# ---------- Tools ----------

def test_compound_interest_annual():
    d = data(ft.compound_interest.invoke({"principal": 100_000, "rate": 12, "years": 5}))
    assert d["final_amount"] == pytest.approx(100_000 * 1.12 ** 5, abs=0.01)


def test_compound_interest_monthly_with_tax():
    d = data(ft.compound_interest.invoke({"principal": 100_000, "rate": 12, "years": 5, "frequency": "monthly", "tax_rate": 23}))
    gross = 100_000 * (1 + 0.01) ** 60 - 100_000
    assert d["gross_income"] == pytest.approx(gross, abs=0.01)
    assert d["net_income"] == pytest.approx(gross * 0.77, abs=0.01)


def test_compound_interest_tax_each_period():
    d = data(ft.compound_interest.invoke({"principal": 100_000, "rate": 12, "years": 5, "tax_rate": 23, "tax_timing": "each_period"}))
    assert d["final_amount"] == pytest.approx(100_000 * (1 + 0.12 * 0.77) ** 5, abs=0.01)
    assert d["tax"] == pytest.approx(d["gross_income"] * 0.23, abs=0.01)


def test_loan_payment_annuity():
    d = data(ft.loan_payment.invoke({"principal": 300_000, "annual_rate": 18, "months": 24}))
    r = 0.18 / 12
    assert d["monthly_payment"] == pytest.approx(300_000 * r / (1 - (1 + r) ** -24), abs=0.01)
    assert d["overpayment"] == pytest.approx(d["total_paid"] - 300_000, abs=0.01)


def test_loan_payment_zero_rate():
    assert data(ft.loan_payment.invoke({"principal": 12_000, "annual_rate": 0, "months": 12}))["monthly_payment"] == 1000


def test_stock_price_known_and_unknown():
    assert data(ft.stock_price.invoke({"ticker": "aapl"}))["price_usd"] == ft.STOCKS["AAPL"]["price_usd"]
    payload = json.loads(ft.stock_price.invoke({"ticker": "TSLA"}))
    assert payload["status"] == "error" and "TSLA" in payload["error"]


def test_currency_conversion():
    d = data(ft.currency_rate.invoke({"base": "UAH", "target": "USD", "amount": 100_000}))
    assert d["converted_amount"] == pytest.approx(100_000 / ft.RATES_UAH["USD"], abs=0.01)


def test_inflation_adjust():
    d = data(ft.inflation_adjust.invoke({"amount": 100_000, "years": 5, "rate": 8}))
    assert d["real_value"] == pytest.approx(100_000 / 1.08 ** 5, abs=0.01)


def test_tool_invoke_validates_args():
    with pytest.raises(ValidationError):
        ft.compound_interest.invoke({"principal": 1000, "rate": 0, "years": 1})


def test_transfer_funds(monkeypatch):
    monkeypatch.setattr(ft, "ACCOUNTS", {"UA-001": 1000.0, "UA-002": 0.0})
    d = data(ft.transfer_funds.invoke({"from_account": "UA-001", "to_account": "UA-002", "amount": 400}))
    assert d["balances_after"] == {"UA-001": 600.0, "UA-002": 400.0}
    payload = json.loads(ft.transfer_funds.invoke({"from_account": "UA-001", "to_account": "UA-002", "amount": 5000}))
    assert payload["status"] == "error" and ft.ACCOUNTS["UA-001"] == 600.0


# ---------- ReAct-цикл зі сценарною моделлю ----------

def call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


class ScriptedModel:
    """Замість LLM: script(номер виклику, повідомлення) повертає наступну відповідь."""

    def __init__(self, script):
        self.script = script
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return self.script(self.calls, messages)


def test_react_cycle_llm_tools_llm():
    def script(i, messages):
        if i == 1:
            return call("compound_interest", {"principal": 100_000, "rate": 12, "years": 5}, "c1")
        result = json.loads(messages[-1].content)  # результат tool повернувся в LLM
        return AIMessage(content=f"Кінцева сума {result['data']['final_amount']} грн")

    model = ScriptedModel(script)
    out = build_react_graph(model, ft.TOOLS, "test").compile().invoke(new_run_state("100000 під 12% на 5 років?"))
    assert [type(m).__name__ for m in out["messages"]] == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert "176234.17" in out["messages"][-1].content
    assert out["stop_reason"] == "final_answer" and model.calls == 2
    assert [s["node"] for s in out["trajectory"]] == ["agent", "tools", "agent"]


def test_tool_error_goes_back_to_model():
    def script(i, messages):
        if i == 1:
            return call("compound_interest", {"principal": 100_000, "rate": -3, "years": 5}, "bad")
        return AIMessage(content="Ставка не може бути від'ємною")

    out = build_react_graph(ScriptedModel(script), ft.TOOLS, "test").compile().invoke(new_run_state("x"))
    assert out["messages"][2].status == "error"
    assert out["trajectory"][1]["status"] == "error" and out["stop_reason"] == "final_answer"


def test_max_steps_guard():
    model = ScriptedModel(lambda i, m: call("compound_interest", {"principal": 1000, "rate": 10, "years": i}, f"c{i}"))
    out = build_react_graph(model, ft.TOOLS, "test", max_steps=3).compile().invoke(new_run_state("x"))
    assert out["stop_reason"] == "max_steps" and model.calls == 3


def test_repeat_guard_blocks_third_identical_call():
    model = ScriptedModel(lambda i, m: call("currency_rate", {"base": "USD", "target": "UAH"}, f"c{i}"))
    out = build_react_graph(model, ft.TOOLS, "test", max_repeats=2).compile().invoke(new_run_state("x"))
    executed = [s for s in out["trajectory"] if s["node"] == "tools"]
    assert out["stop_reason"] == "repeat" and model.calls == 3 and len(executed) == 2


def test_timeout_guard_stops_before_llm_call():
    model = ScriptedModel(lambda i, m: AIMessage(content="не має викликатись"))
    state = {**new_run_state("x"), "start_time": time.time() - 1000}
    out = build_react_graph(model, ft.TOOLS, "test", timeout_sec=120).compile().invoke(state)
    assert out["stop_reason"] == "timeout" and model.calls == 0


def test_checkpointer_keeps_history_per_thread():
    saver = SqliteSaver(sqlite3.connect(":memory:", check_same_thread=False))
    model = ScriptedModel(lambda i, m: AIMessage(content=f"відповідь {i}"))
    agent = build_react_graph(model, ft.TOOLS, "test").compile(checkpointer=saver)
    cfg = {"configurable": {"thread_id": "t1"}}
    agent.invoke(new_run_state("перше"), cfg)
    out = agent.invoke(new_run_state("друге"), cfg)
    assert len(out["messages"]) == 4
    assert agent.get_state(cfg).values["messages"][-1].content == "відповідь 2"
    other = agent.invoke(new_run_state("інший"), {"configurable": {"thread_id": "t2"}})
    assert len(other["messages"]) == 2

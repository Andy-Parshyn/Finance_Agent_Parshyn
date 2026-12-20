"""Фінансові tools агента: mock-дані, Pydantic-схеми з валідацією, обчислення."""
import json
import re
from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MARKET_DATE = "2026-12-20"

# Скільки гривень коштує 1 одиниця валюти (mock)
RATES_UAH = {"UAH": 1.0, "USD": 41.80, "EUR": 49.10, "PLN": 11.55, "GBP": 56.30}

# Mock-котирування: ціна в доларах, середня річна дохідність за 5 років і дивідендна дохідність, %
STOCKS = {
    "AAPL": {"name": "Apple", "price_usd": 248.50, "avg_return_5y": 18.2, "dividend_yield": 0.4},
    "MSFT": {"name": "Microsoft", "price_usd": 452.30, "avg_return_5y": 19.5, "dividend_yield": 0.7},
    "NVDA": {"name": "NVIDIA", "price_usd": 138.20, "avg_return_5y": 61.0, "dividend_yield": 0.03},
    "KO": {"name": "Coca-Cola", "price_usd": 64.10, "avg_return_5y": 7.1, "dividend_yield": 3.0},
    "VOO": {"name": "Vanguard S&P 500 ETF", "price_usd": 548.90, "avg_return_5y": 14.3, "dividend_yield": 1.2},
}

# Mock-рахунки клієнта для transfer_funds, баланс у гривнях
ACCOUNTS = {"UA-001": 250_000.0, "UA-002": 15_000.0, "UA-003": 0.0}
TRANSFER_LIMIT = 100_000.0  # максимум одного переказу
PERIODS = {"annual": 1, "quarterly": 4, "monthly": 12}


def ok(**data) -> str:
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def fail(error: str) -> str:
    return json.dumps({"status": "error", "error": error}, ensure_ascii=False)


class StrictInput(BaseModel):
    # extra="forbid": зайве поле від LLM дає помилку валідації, а не тихо ігнорується
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def in_range(value: float, low: float, high: float, message: str) -> float:
    if not low <= value <= high:
        raise ValueError(message)
    return value


def currency_code(value: str) -> str:
    code = value.upper()
    if code not in RATES_UAH:
        raise ValueError(f"Валюта {value} не підтримується. Доступні: {', '.join(RATES_UAH)}")
    return code


class CompoundInterestInput(StrictInput):
    """Параметри розрахунку складних відсотків."""
    principal: float = Field(description="Початкова сума, більше 0")
    rate: float = Field(description="Річна дохідність у відсотках, наприклад 12 для 12%")
    years: int = Field(description="Строк у роках, від 1 до 50")
    frequency: Literal["annual", "quarterly", "monthly"] = Field(
        default="annual", description="Капіталізація: annual (щороку), quarterly або monthly")
    tax_rate: float = Field(default=0.0, description="Податок на дохід у відсотках; 0, якщо дохід не оподатковується")
    tax_timing: Literal["each_period", "at_end"] = Field(
        default="at_end", description="each_period: податок утримується з кожного нарахування (депозит); "
                                      "at_end: податок з прибутку при продажу (акції, фонди)")

    @field_validator("principal")
    @classmethod
    def check_principal(cls, v: float) -> float:
        return in_range(v, 0.01, 1e10, "Сума має бути більше 0 і не більше 10 млрд")

    @field_validator("rate")
    @classmethod
    def check_rate(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Ставка має бути більше 0%")
        return in_range(v, 0, 100, "Ставка не може перевищувати 100% річних")

    @field_validator("years")
    @classmethod
    def check_years(cls, v: int) -> int:
        return in_range(v, 1, 50, "Строк має бути від 1 до 50 років")

    @field_validator("tax_rate")
    @classmethod
    def check_tax(cls, v: float) -> float:
        return in_range(v, 0, 50, "Податок має бути від 0 до 50%")


class LoanPaymentInput(StrictInput):
    """Параметри ануїтетного кредиту."""
    principal: float = Field(description="Сума кредиту, більше 0")
    annual_rate: float = Field(description="Річна ставка у відсотках, 0 для безвідсоткової розстрочки")
    months: int = Field(description="Строк у місяцях, від 1 до 360")

    @field_validator("principal")
    @classmethod
    def check_principal(cls, v: float) -> float:
        return in_range(v, 0.01, 1e10, "Сума кредиту має бути більше 0")

    @field_validator("annual_rate")
    @classmethod
    def check_rate(cls, v: float) -> float:
        return in_range(v, 0, 100, "Ставка має бути від 0 до 100% річних")

    @field_validator("months")
    @classmethod
    def check_months(cls, v: int) -> int:
        return in_range(v, 1, 360, "Строк кредиту має бути від 1 до 360 місяців")


class StockPriceInput(StrictInput):
    """Тікер акції або ETF."""
    ticker: str = Field(description="Біржовий тікер латиницею, наприклад AAPL")

    @field_validator("ticker")
    @classmethod
    def check_ticker(cls, v: str) -> str:
        v = v.upper()
        if not re.fullmatch(r"[A-Z]{1,5}", v):
            raise ValueError(f"Тікер має складатися з 1-5 латинських літер, отримано '{v}'")
        return v


class CurrencyRateInput(StrictInput):
    """Пара валют і, за потреби, сума для конвертації."""
    base: str = Field(description="Код валюти ISO 4217, з якої рахуємо, наприклад USD")
    target: str = Field(description="Код валюти ISO 4217, в яку рахуємо, наприклад UAH")
    amount: Optional[float] = Field(default=None, description="Сума в base для конвертації; без неї повертається лише курс")

    @field_validator("base", "target")
    @classmethod
    def check_code(cls, v: str) -> str:
        return currency_code(v)

    @field_validator("amount")
    @classmethod
    def check_amount(cls, v: Optional[float]) -> Optional[float]:
        return v if v is None else in_range(v, 0.01, 1e12, "Сума для конвертації має бути більше 0")

    @model_validator(mode="after")
    def check_pair(self):
        if self.base == self.target:
            raise ValueError("Валюти base і target мають відрізнятися")
        return self


class InflationAdjustInput(StrictInput):
    """Сума, строк і річна інфляція."""
    amount: float = Field(description="Номінальна сума в майбутньому, більше 0")
    years: int = Field(description="Через скільки років, від 1 до 50")
    rate: float = Field(description="Річна інфляція у відсотках, від -10 до 100")

    @field_validator("amount")
    @classmethod
    def check_amount(cls, v: float) -> float:
        return in_range(v, 0.01, 1e12, "Сума має бути більше 0")

    @field_validator("years")
    @classmethod
    def check_years(cls, v: int) -> int:
        return in_range(v, 1, 50, "Строк має бути від 1 до 50 років")

    @field_validator("rate")
    @classmethod
    def check_rate(cls, v: float) -> float:
        return in_range(v, -10, 100, "Інфляція має бути від -10 до 100% на рік")


class TransferFundsInput(StrictInput):
    """Переказ між рахунками клієнта (ризикова операція)."""
    from_account: str = Field(description="Рахунок списання у форматі UA-001")
    to_account: str = Field(description="Рахунок зарахування у форматі UA-002")
    amount: float = Field(description="Сума в гривнях, більше 0 і не більше ліміту переказу")

    @field_validator("from_account", "to_account")
    @classmethod
    def check_account(cls, v: str) -> str:
        v = v.upper()
        if not re.fullmatch(r"UA-\d{3}", v):
            raise ValueError(f"Рахунок має бути у форматі UA-001, отримано '{v}'")
        return v

    @field_validator("amount")
    @classmethod
    def check_amount(cls, v: float) -> float:
        return in_range(v, 0.01, TRANSFER_LIMIT, f"Сума переказу має бути від 0.01 до {TRANSFER_LIMIT:,.0f} грн")

    @model_validator(mode="after")
    def check_accounts(self):
        if self.from_account == self.to_account:
            raise ValueError("Рахунки списання і зарахування мають відрізнятися")
        return self


@tool(args_schema=CompoundInterestInput)
def compound_interest(principal: float, rate: float, years: int, frequency: str = "annual",
                      tax_rate: float = 0.0, tax_timing: str = "at_end") -> str:
    """Рахує складні відсотки: кінцеву суму і дохід вкладу чи інвестиції.

    Використовуй для депозитів, ОВДП і будь-якої інвестиції з відомою річною дохідністю.
    rate і tax_rate у відсотках. Валюта результату така сама, як у principal.
    Для депозиту податок утримує банк з кожного нарахування (tax_timing="each_period"), тому капіталізуються вже чисті відсотки.
    """
    n, t = PERIODS[frequency], tax_rate / 100
    if tax_timing == "each_period":
        final = principal * (1 + rate / 100 / n * (1 - t)) ** (n * years)
        net = final - principal
        gross = net / (1 - t) if t < 1 else net
    else:
        gross = principal * (1 + rate / 100 / n) ** (n * years) - principal
        net = gross * (1 - t)
        final = principal + net
    return ok(principal=principal, rate=rate, years=years, frequency=frequency, tax_rate=tax_rate, tax_timing=tax_timing,
              gross_income=round(gross, 2), tax=round(gross - net, 2), net_income=round(net, 2),
              final_amount=round(final, 2), effective_annual_rate=round(((1 + rate / 100 / n) ** n - 1) * 100, 3))


@tool(args_schema=LoanPaymentInput)
def loan_payment(principal: float, annual_rate: float, months: int) -> str:
    """Рахує щомісячний ануїтетний платіж, загальну суму виплат і переплату за кредитом.

    Використовуй для кредитів і розстрочок. annual_rate у відсотках, 0 означає розстрочку без відсотків.
    """
    r = annual_rate / 100 / 12
    payment = principal / months if r == 0 else principal * r / (1 - (1 + r) ** -months)
    total = payment * months
    return ok(principal=principal, annual_rate=annual_rate, months=months, monthly_payment=round(payment, 2),
              total_paid=round(total, 2), overpayment=round(total - principal, 2))


@tool(args_schema=StockPriceInput)
def stock_price(ticker: str) -> str:
    """Повертає mock-котирування акції чи ETF: ціну в доларах, середню річну дохідність за 5 років і дивіденди.

    Використовуй, коли потрібна ціна папера або очікувана дохідність для розрахунку інвестиції.
    Минула дохідність не гарантує майбутньої.
    """
    if ticker not in STOCKS:
        return fail(f"Тікер {ticker} не знайдено. Доступні: {', '.join(STOCKS)}")
    return ok(ticker=ticker, **STOCKS[ticker], currency="USD", as_of=MARKET_DATE)


@tool(args_schema=CurrencyRateInput)
def currency_rate(base: str, target: str, amount: Optional[float] = None) -> str:
    """Повертає курс base до target (скільки target коштує 1 base) і, якщо передано amount, конвертовану суму.

    Використовуй для перерахунку сум між гривнею, доларом, євро, злотим і фунтом. Курс mock на дату as_of.
    """
    rate = RATES_UAH[base] / RATES_UAH[target]
    data = {"base": base, "target": target, "rate": round(rate, 6), "as_of": MARKET_DATE}
    if amount is not None:
        data.update(amount=amount, converted_amount=round(amount * rate, 2))
    return ok(**data)


@tool(args_schema=InflationAdjustInput)
def inflation_adjust(amount: float, years: int, rate: float) -> str:
    """Перераховує майбутню суму в сьогоднішні гроші з урахуванням річної інфляції.

    Використовуй, щоб показати реальну вартість доходу чи переплати через кілька років. rate у відсотках.
    """
    real = amount / (1 + rate / 100) ** years
    return ok(nominal_amount=amount, years=years, inflation_rate=rate, real_value=round(real, 2),
              purchasing_power_loss_pct=round((1 - real / amount) * 100, 2))


@tool(args_schema=TransferFundsInput)
def transfer_funds(from_account: str, to_account: str, amount: float) -> str:
    """Переказує гривні між рахунками клієнта. РИЗИКОВА ОПЕРАЦІЯ: гроші реально списуються.

    Викликай лише на пряме прохання клієнта. Виконується після підтвердження оператора.
    """
    for account in (from_account, to_account):
        if account not in ACCOUNTS:
            return fail(f"Рахунок {account} не знайдено")
    if ACCOUNTS[from_account] < amount:
        return fail(f"Недостатньо коштів на {from_account}: {ACCOUNTS[from_account]:,.2f} грн")
    ACCOUNTS[from_account] -= amount
    ACCOUNTS[to_account] += amount
    return ok(from_account=from_account, to_account=to_account, amount=amount,
              balances_after={from_account: ACCOUNTS[from_account], to_account: ACCOUNTS[to_account]})


TOOLS = [compound_interest, loan_payment, stock_price, currency_rate, inflation_adjust]

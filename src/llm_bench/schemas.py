"""Extraction targets.

Optional values are `X | None` without a default on purpose: the key stays
required, so a model has to say `null` explicitly instead of omitting it.
"""

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- Invoice ---------------------------------------------------------------


class Currency(StrEnum):
    BRL = "BRL"
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"


class PaymentMethod(StrEnum):
    PIX = "pix"
    BOLETO = "boleto"
    CREDIT_CARD = "credit_card"
    BANK_TRANSFER = "bank_transfer"


class Party(Schema):
    name: str
    tax_id: str | None = Field(description="Tax ID (CNPJ, CPF, EIN, VAT) as written, without the label")


class LineItem(Schema):
    description: str
    quantity: float
    unit_price: float


class Invoice(Schema):
    number: str = Field(description="Invoice number as written, without the 'No.' prefix")
    issue_date: date
    due_date: date | None
    seller: Party
    buyer: Party
    items: list[LineItem]
    discount: float | None = Field(description="Discount as a positive amount")
    tax: float | None = Field(description="Total tax amount")
    total: float = Field(description="Final amount due")
    currency: Currency
    payment_method: PaymentMethod | None


# --- Support ticket --------------------------------------------------------


class TicketCategory(StrEnum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    SHIPPING = "shipping"


class Customer(Schema):
    name: str
    email: str | None
    phone: str | None = Field(description="Phone number as written")


class SupportTicket(Schema):
    customer: Customer
    category: TicketCategory
    product: str | None = Field(description="Name of the product or plan the email is about")
    order_id: str | None = Field(description="Order number as written, without '#'")
    is_urgent: bool = Field(description="True only if the sender says it is urgent or sets a deadline")
    error_codes: list[str] = Field(description="Error codes quoted in the email")
    refund_amount: float | None = Field(description="Amount the customer asks to get back")


# --- Resume ----------------------------------------------------------------


class LanguageLevel(StrEnum):
    BASIC = "basic"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    FLUENT = "fluent"
    NATIVE = "native"


class Position(Schema):
    company: str
    title: str = Field(description="Job title in the original language")
    start_year: int
    end_year: int | None = Field(description="null if this is the current job")


class SpokenLanguage(Schema):
    name: str = Field(description="Language name in English, e.g. 'Portuguese'")
    level: LanguageLevel


class Resume(Schema):
    full_name: str
    email: str | None
    city: str | None = Field(description="City only, without state or country")
    positions: list[Position]
    skills: list[str] = Field(description="Technical skills from the skills section")
    languages: list[SpokenLanguage]


# --- Contract --------------------------------------------------------------


class ContractType(StrEnum):
    SERVICE = "service"
    LEASE = "lease"
    EMPLOYMENT = "employment"
    NDA = "nda"


class PartyRole(StrEnum):
    PROVIDER = "provider"
    CLIENT = "client"
    LANDLORD = "landlord"
    TENANT = "tenant"
    EMPLOYER = "employer"
    EMPLOYEE = "employee"
    DISCLOSING_PARTY = "disclosing_party"
    RECEIVING_PARTY = "receiving_party"


class ContractParty(Schema):
    name: str
    role: PartyRole


class Payment(Schema):
    amount: float
    currency: Currency
    due_day: int | None = Field(description="Day of the month the payment is due")


class Contract(Schema):
    contract_type: ContractType
    parties: list[ContractParty]
    start_date: date
    duration_months: int | None = Field(description="Term in months; null if indefinite or not stated")
    monthly_payment: Payment | None = Field(description="null if there is no monthly payment")
    notice_days: int | None = Field(description="Notice period for termination, in days")
    jurisdiction: str | None = Field(description="City or state whose courts or laws apply, name only")


# --- Log incident ----------------------------------------------------------


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class LogEvent(Schema):
    time: str = Field(description="HH:MM:SS as written in the log line")
    severity: Severity = Field(description="Map WARN to warning and FATAL to critical")
    component: str = Field(description="Component name as written in the log line")


class LogIncident(Schema):
    log_date: date
    host: str
    events: list[LogEvent] = Field(description="One entry per log line, in order")
    error_codes: list[str] = Field(description="Distinct error codes, in order of first appearance")
    affected_user: str | None = Field(description="User ID or login mentioned in the log")
    resolved: bool = Field(description="True only if the log shows the service recovered")


SCHEMAS: dict[str, type[Schema]] = {
    cls.__name__: cls for cls in (Invoice, SupportTicket, Resume, Contract, LogIncident)
}

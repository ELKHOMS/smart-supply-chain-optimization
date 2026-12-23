"""Relational schema (SQLAlchemy 2). SQLite by default, PostgreSQL by URL."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    create_engine,
    event,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

MOVEMENT_TYPES = ("receipt", "sale", "waste", "adjustment")
PO_STATUSES = ("draft", "submitted", "partially_received", "received", "cancelled")


class Base(DeclarativeBase):
    pass


class Supplier(Base):
    __tablename__ = "suppliers"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    country: Mapped[str] = mapped_column(String(60), default="")
    promised_lead_time_days: Mapped[int] = mapped_column(Integer)
    email: Mapped[str] = mapped_column(String(120), default="")
    products: Mapped[list[Product]] = relationship(back_populates="supplier")
    purchase_orders: Mapped[list[PurchaseOrder]] = relationship(back_populates="supplier")
    __table_args__ = (CheckConstraint("promised_lead_time_days > 0", name="ck_supplier_lead_time"),)


class Product(Base):
    __tablename__ = "products"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sku: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(160))
    category: Mapped[str] = mapped_column(String(60), index=True)
    unit_cost: Mapped[float] = mapped_column(Float)
    unit_price: Mapped[float] = mapped_column(Float)
    holding_cost_rate: Mapped[float] = mapped_column(Float, default=0.25)  # per year, share of unit cost
    ordering_cost: Mapped[float] = mapped_column(Float, default=150.0)  # per purchase order line
    min_order_qty: Mapped[int] = mapped_column(Integer, default=1)
    shelf_life_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    service_level: Mapped[float] = mapped_column(Float, default=0.95)
    supplier_id: Mapped[int] = mapped_column(ForeignKey("suppliers.id"), index=True)
    active: Mapped[bool] = mapped_column(default=True)
    supplier: Mapped[Supplier] = relationship(back_populates="products")
    __table_args__ = (
        CheckConstraint("unit_cost > 0", name="ck_product_cost"),
        CheckConstraint("unit_price >= unit_cost", name="ck_product_price"),
        CheckConstraint("service_level > 0.5 AND service_level < 1", name="ck_product_service"),
        CheckConstraint("min_order_qty >= 1", name="ck_product_moq"),
    )


class StockMovement(Base):
    """Every change in stock is a movement. On-hand stock is the sum of movements."""

    __tablename__ = "stock_movements"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"), index=True)
    day: Mapped[date] = mapped_column(Date, index=True)
    type: Mapped[str] = mapped_column(String(12), index=True)
    qty: Mapped[float] = mapped_column(Float)  # signed: + in, - out
    po_line_id: Mapped[int | None] = mapped_column(ForeignKey("po_lines.id"), nullable=True)
    note: Mapped[str] = mapped_column(String(200), default="")
    __table_args__ = (CheckConstraint(f"type IN {MOVEMENT_TYPES}", name="ck_movement_type"),)


class PurchaseOrder(Base):
    __tablename__ = "purchase_orders"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    supplier_id: Mapped[int] = mapped_column(ForeignKey("suppliers.id"), index=True)
    status: Mapped[str] = mapped_column(String(20), default="draft", index=True)
    order_date: Mapped[date] = mapped_column(Date)
    expected_date: Mapped[date] = mapped_column(Date)
    received_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    supplier: Mapped[Supplier] = relationship(back_populates="purchase_orders")
    lines: Mapped[list[POLine]] = relationship(back_populates="po", cascade="all, delete-orphan")
    __table_args__ = (CheckConstraint(f"status IN {PO_STATUSES}", name="ck_po_status"),)


class POLine(Base):
    __tablename__ = "po_lines"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    po_id: Mapped[int] = mapped_column(ForeignKey("purchase_orders.id"), index=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"), index=True)
    qty: Mapped[float] = mapped_column(Float)
    unit_cost: Mapped[float] = mapped_column(Float)
    received_qty: Mapped[float] = mapped_column(Float, default=0.0)
    po: Mapped[PurchaseOrder] = relationship(back_populates="lines")
    product: Mapped[Product] = relationship()
    __table_args__ = (
        CheckConstraint("qty > 0", name="ck_line_qty"),
        UniqueConstraint("po_id", "product_id", name="uq_line_product"),
    )


def make_engine(url: str):
    engine = create_engine(url, future=True)
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _):
            dbapi_conn.execute("PRAGMA foreign_keys=ON")
    Base.metadata.create_all(engine)
    return engine


def make_session_factory(url: str):
    return sessionmaker(make_engine(url), expire_on_commit=False)

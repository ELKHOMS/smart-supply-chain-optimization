# Architecture

```mermaid
flowchart LR
    CSV[CSV import / demo generator] --> SEED[seed.py<br/>validation]
    SEED --> DB[(SQL database)]
    UI[Streamlit] --> SV[services.py<br/>business rules]
    API[FastAPI] --> SV
    SV --> DB
    DB --> FR[frames<br/>products, movements, PO lines]
    FR --> DM[demand.py<br/>daily panel, censoring]
    DM --> FC[forecast.py<br/>back-tested methods]
    FC --> EN[engine.py<br/>policy, risk, recommendations]
    FR --> SUP[suppliers.py<br/>lead times, scorecard]
    SUP --> EN
    EN --> UI
    EN --> API
    DM --> SIM[simulate.py<br/>policy replay]
    DM --> W[waste.py]
```

## Data model

| Table | Key columns | Rules |
|---|---|---|
| `suppliers` | name (unique), promised_lead_time_days | lead time > 0 |
| `products` | sku (unique), unit_cost, unit_price, min_order_qty, shelf_life_days, service_level, supplier_id | price ≥ cost, 0.5 < service level < 1, MOQ ≥ 1 |
| `stock_movements` | product_id, day, type, qty (signed) | type in receipt / sale / waste / adjustment |
| `purchase_orders` | supplier_id, status, order/expected/received dates | status in draft / submitted / partially_received / received / cancelled |
| `po_lines` | po_id, product_id, qty, received_qty, unit_cost | qty > 0, one line per product per order |

Stock on hand is never stored; it is the sum of movements, so it cannot drift from the history.
Database CHECK constraints back up the rules enforced in `services.py`.

## Purchase-order states

```
draft ──submit──> submitted ──receive──> received
  │                   │  └──partial──> partially_received ──receive rest──> received
  └──cancel──> cancelled <──cancel──┘                      └──close short──> received
```

## Plan calculation (per product)

1. Build the daily panel from movements. Days that closed at zero stock are **censored**: demand on those days is
   estimated from the same weekday in surrounding weeks instead of taking the (too low) sales figure.
2. Back-test three forecasting methods on the last 28 days and keep the lowest WAPE. Forecast 28 days.
3. Daily demand `d` = mean forecast; `σd` = back-test error sd.
4. Lead time `LT`, `σLT` = actual order-to-receipt days of the supplier (falls back to the promised value).
5. `SS = z(service level) · √(LT·σd² + d²·σLT²)`, `ROP = d·LT + SS`, `Q = EOQ`, capped by shelf life, rounded to MOQ.
6. Stockout probability = `P(N(d·LT, σd·√LT) > on hand + deliveries due within LT)`.
7. Status: out of stock → critical (p ≥ 50%) → reorder (position ≤ ROP) → excess (cover > 90 days or > shelf life) → ok.
8. Recommended quantity when position ≤ ROP: `max(Q, ROP − position + d)`, rounded to MOQ, capped by shelf life.

## Policy replay

For each product, the last 365 days are replayed twice (current rule, optimised policy) with the same estimated daily
demand. Each order's lead time and fill rate are drawn from that supplier's orders **before** the replay starts.
Policy parameters are recomputed every 30 days from the trailing 90 days. Perishable stock is kept in batches,
sold first-in-first-out, and wasted at expiry. Costs: holding (average stock value × yearly rate), ordering
(per order), waste (units × cost) and lost margin (unserved units × margin).

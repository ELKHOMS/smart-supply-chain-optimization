"""python -m supplyiq <command>"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import DB_URL, SAMPLE_DIR


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="supplyiq")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate-sample", help="Regenerate the SYNTHETIC demo CSVs")
    g.add_argument("--seed", type=int, default=7)
    i = sub.add_parser("init-db", help="Load CSVs (demo or your own) into the database")
    i.add_argument("--folder", type=Path, default=SAMPLE_DIR)
    sub.add_parser("plan", help="Print the inventory plan")
    r = sub.add_parser("report", help="Write an Excel report")
    r.add_argument("--output", type=Path, default=Path("supplyiq_report.xlsx"))
    args = p.parse_args(argv)
    try:
        if args.cmd == "generate-sample":
            from .seed import write_folder
            from .synthetic import generate

            write_folder(generate(args.seed), SAMPLE_DIR)
            print(f"Wrote synthetic demo data to {SAMPLE_DIR}")
            return 0
        from .db import make_session_factory

        factory = make_session_factory(DB_URL)
        if args.cmd == "init-db":
            from .seed import load_frames, read_folder

            with factory() as s:
                counts = load_frames(s, read_folder(args.folder))
            print("Loaded: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
            return 0
        from .analytics.engine import build_plan
        from .services import load_inputs

        with factory() as s:
            plan, _ = build_plan(load_inputs(s))
        if args.cmd == "plan":
            cols = ["sku", "status", "on_hand", "on_order", "reorder_point", "order_qty", "stockout_prob", "recommended_qty"]
            print(plan[cols].round(2).to_string(index=False))
        elif args.cmd == "report":
            from .reports import to_excel_bytes

            args.output.write_bytes(to_excel_bytes({"Inventory plan": plan.round(3)}))
            print(f"Wrote {args.output}")
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0

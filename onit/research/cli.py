"""CLI wiring for ``onit research`` (plan 3.1: opt-in subcommand, never default)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "research",
        help="Run an autonomous research campaign (docs/research-loop/RESEARCH_LOOP_PLAN.md).",
    )
    sub = parser.add_subparsers(dest="research_command")
    run_p = sub.add_parser("run", help="Run (or resume) a campaign from a spec file.")
    run_p.add_argument("spec", help="Path to campaign.yaml")
    run_p.add_argument(
        "--root",
        default=None,
        help="Campaign root (default ~/.onit/research/<campaign-id>/)",
    )
    run_p.add_argument(
        "--max-wall-s",
        type=float,
        default=None,
        help="Controller safety guard: stop the loop after this many seconds.",
    )
    status_p = sub.add_parser("status", help="Print campaign state as JSON.")
    status_p.add_argument("root", help="Campaign root directory")
    report_p = sub.add_parser("report", help="Write report.md (state, ledger, proxy caveat).")
    report_p.add_argument("root", help="Campaign root directory")


def _campaign_root(args: argparse.Namespace) -> Path:
    if getattr(args, "root", None):
        return Path(args.root)
    import yaml

    data = yaml.safe_load(Path(args.spec).read_text())
    campaign_id = (data or {}).get("id") or "campaign"
    return Path.home() / ".onit" / "research" / campaign_id


def execute(args: argparse.Namespace) -> int:
    if args.research_command == "run":
        from onit.research.campaign import run_campaign

        result = run_campaign(
            args.spec,
            args.root,
            max_wall_s=args.max_wall_s,
        )
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "iterations": result["iteration_counter"],
                    "best": result["best"],
                    "spend": result["spend"],
                },
                indent=2,
            )
        )
        return 0
    if args.research_command == "status":
        state_path = Path(args.root) / "state.json"
        if not state_path.exists():
            print(json.dumps({"error": "no campaign state", "root": args.root}))
            return 1
        print(state_path.read_text())
        return 0
    if args.research_command == "report":
        state_path = Path(args.root) / "state.json"
        spec_path = Path(args.root) / "spec.json"
        if not state_path.exists() or not spec_path.exists():
            print(
                json.dumps(
                    {
                        "error": "campaign root lacks state.json or spec.json",
                        "root": args.root,
                    }
                )
            )
            return 1
        from onit.research.spec import CampaignSpec
        from onit.research.campaign import CampaignController

        ctrl = CampaignController(
            CampaignSpec.from_dict(json.loads(spec_path.read_text())),
            Path(args.root),
        )
        path = ctrl.write_report()
        print(json.dumps({"report": str(path)}))
        return 0
    print("usage: onit research {run,status,report}")
    return 2

"""Run the deterministic metrics on a few fixed pages and reduce the results to the
numbers that end up in the paper's tables.

Used two ways:
- tests/test_metric_scores.py compares a fresh run against tests/golden/metric_scores.json.
- `python tests/metric_snapshot.py --update` rewrites that golden file. Do this only when a
  metric change is intended, and say in the commit which leaderboard numbers it moves.

The LLM-judge metrics are left out: they cost money and are not deterministic.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from responsive.dataset.loader import ResponsiveDataset  # noqa: E402
from responsive.eval.metrics import get_metric  # noqa: E402

GOLDEN = REPO / "tests" / "golden" / "metric_scores.json"

# (case name, dataset sample used as the reference, page treated as the model output)
CASES = [
    ("ref_0001_vs_itself", "0001", "dataset/references/0001.html"),
    ("stress_none_responsive_vs_0001", "0001", "stress_test/none_responsive.html"),
    ("stress_05_vs_0002", "0002", "stress_test/05.html"),
]

METRICS = [
    "layout_similarity",
    "accessibility",
    "accessible_no_keyboard_trap",
    "accessible_form_labels",
]

PLACES = 6


def _r(x: Any) -> Any:
    return round(x, PLACES) if isinstance(x, float) else x


def summarize(metric: str, res: dict[str, Any]) -> dict[str, Any]:
    """Keep the values that feed the reported scores, drop logs and examples."""
    if metric == "layout_similarity":
        return {
            "weighted_iou": _r(res.get("weighted_iou")),
            "viewports": {
                vp: _r(v.get("weighted_iou")) for vp, v in sorted(res.get("viewports", {}).items())
            },
        }
    if metric == "accessibility":
        return {
            "total_violations_count": res.get("total_violations_count"),
            "viewports": {
                vp: sorted(
                    f"{v['id']}:{len(v.get('nodes', []))}" for v in vr.get("violations", [])
                )
                for vp, vr in sorted(res.get("viewports", {}).items())
            },
        }
    if metric == "accessible_no_keyboard_trap":
        return {
            vp: {"score": _r(v.get("score")), "checks": v.get("checks"), "reason": v.get("reason")}
            for vp, v in sorted(res.get("viewport_results", {}).items())
        }
    if metric == "accessible_form_labels":
        return {
            vp: {
                "score": _r(v.get("score")),
                "passed": v.get("passed"),
                "checked": v.get("checked"),
                "reason": v.get("reason"),
            }
            for vp, v in sorted(res.get("viewport_results", {}).items())
        }
    raise ValueError(f"no summary defined for {metric}")


async def compute() -> dict[str, Any]:
    ds = ResponsiveDataset(REPO / "dataset")
    out: dict[str, Any] = {}
    for case, sample_id, page in CASES:
        sample = ds.get(sample_id)
        out[case] = {}
        for metric in METRICS:
            with tempfile.TemporaryDirectory() as tmp:
                ctx = {
                    "viewport": {"width": 480, "height": 800},
                    "playwright": {"headless": True, "timeout_ms": 30000},
                    "artifacts_dir": Path(tmp),
                    "judge": {},
                    "layout_block_f1": {},
                    "sketches": {},
                }
                res, _ = await get_metric(metric).run(sample, REPO / page, ctx)
            if res.get("status") != "success":
                raise RuntimeError(f"{case}/{metric} returned {res.get('status')}: {res.get('error')}")
            out[case][metric] = summarize(metric, res)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--update", action="store_true", help="rewrite the golden file")
    args = ap.parse_args()
    data = asyncio.run(compute())
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if args.update:
        GOLDEN.write_text(text)
        print(f"wrote {GOLDEN.relative_to(REPO)}")
    else:
        print(text)


if __name__ == "__main__":
    main()

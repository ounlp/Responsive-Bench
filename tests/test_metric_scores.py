"""Differential test: the deterministic metrics must give the same numbers as when
the golden file was written. A failure here means published leaderboard scores would
change if the benchmark were rerun, so treat it as a result change, not a flaky test.

Layout Similarity is compared with a small tolerance. It measures rendered text boxes,
and pages that ask for fonts the machine doesn't have (Verdana, Helvetica, ...) fall
back to whatever fonts are installed, which differs between machines. On the GitHub
runner vs a Claude cloud container that moved IoU by up to 0.0006. Everything else
(axe-core violations, keyboard and form checks) must match exactly.
"""

import asyncio
import json
import math

from metric_snapshot import GOLDEN, compute

LAYOUT_ABS_TOL = 0.002


def _diff(expected, actual, path, tol):
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = []
        for key in sorted(set(expected) | set(actual)):
            if key not in expected or key not in actual:
                out.append(f"{path}/{key}: only in {'actual' if key in actual else 'golden'}")
                continue
            sub_tol = LAYOUT_ABS_TOL if key == "layout_similarity" else tol
            out += _diff(expected[key], actual[key], f"{path}/{key}", sub_tol)
        return out
    if tol and isinstance(expected, float) and isinstance(actual, (int, float)):
        ok = math.isclose(expected, actual, rel_tol=0, abs_tol=tol)
    else:
        ok = expected == actual
    return [] if ok else [f"{path}: golden {expected!r}, now {actual!r}"]


def test_metric_scores_match_golden():
    expected = json.loads(GOLDEN.read_text())
    actual = json.loads(json.dumps(asyncio.run(compute()), sort_keys=True))
    diffs = _diff(expected, actual, "", 0)
    assert not diffs, (
        "Metric output changed:\n  " + "\n  ".join(diffs) + "\nIf the change is intended, rerun "
        "`python tests/metric_snapshot.py --update` yourself and explain the score change in the commit."
    )


def test_diff_tolerates_only_layout_noise():
    golden = {"c": {"layout_similarity": {"weighted_iou": 0.094624}, "accessibility": {"n": 4}}}
    font_noise = {"c": {"layout_similarity": {"weighted_iou": 0.094902}, "accessibility": {"n": 4}}}
    real_change = {"c": {"layout_similarity": {"weighted_iou": 0.0990}, "accessibility": {"n": 4}}}
    a11y_change = {"c": {"layout_similarity": {"weighted_iou": 0.094624}, "accessibility": {"n": 5}}}
    assert _diff(golden, font_noise, "", 0) == []
    assert _diff(golden, real_change, "", 0)
    assert _diff(golden, a11y_change, "", 0)

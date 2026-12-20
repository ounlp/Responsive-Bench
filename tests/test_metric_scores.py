"""Differential test: the deterministic metrics must give the same numbers as when
the golden file was written. A failure here means published leaderboard scores would
change if the benchmark were rerun, so treat it as a result change, not a flaky test."""

import asyncio
import json

from metric_snapshot import GOLDEN, compute


def test_metric_scores_match_golden():
    expected = json.loads(GOLDEN.read_text())
    actual = json.loads(json.dumps(asyncio.run(compute()), sort_keys=True))
    assert actual == expected, (
        "Metric output changed. If the change is intended, rerun "
        "`python tests/metric_snapshot.py --update` yourself and explain the score change in the commit."
    )

# Responsive-Bench

Run the checks with `bash scripts/check.sh` (about 80 s, no API keys). It is also the Stop hook in cloud sessions and the `check` job in CI.

## Results are the product

This repo backs a paper, so a silently changed number is the worst bug here.

- `frontend/leaderboard_data/*.json` and `human_study/annotations.jsonl` are published results. Regenerate them with `scripts/build_runs_data.py` and `scripts/export_human_alignment.py` from real runs; don't hand-edit them, because nobody could reproduce the edited numbers.
- `dataset/` and `stress_test/` are the released benchmark (ODC-By). Changing a page changes every score on it.
- `tests/golden/metric_scores.json` pins the deterministic metrics on three pages. If `test_metric_scores` fails, a metric's output changed. Only the maintainer updates the golden file (`python tests/metric_snapshot.py --update`), with the score change explained in the commit.
- Every reported run is judged by GPT-5.4 (`configs/eval_*.json`, `judge.model`). Swapping the judge model or prompt makes new scores incomparable with the paper, so keep it unless asked.

## Running things

- Generation and judging call paid APIs (keys in `.env`). Ask before running `scripts/run_generate.py` or `scripts/run_eval.py` with a real provider or the `llm_judge_screenshots` metric. For a dry run use `"provider": "fake"` and leave the judge metrics out.
- `scripts/upload_to_huggingface.py` publishes the dataset and Vercel deploys `main`. Leave both to the maintainer.
- The metrics clear `PLAYWRIGHT_BROWSERS_PATH` (`src/responsive/eval/metrics/a11y_helpers.py`), so Chromium has to be in Playwright's default cache: `env -u PLAYWRIGHT_BROWSERS_PATH python -m playwright install chromium`.
- The root `package.json` only provides axe-core for the accessibility metric. The site is in `frontend/`.
- `torch`/`transformers` in `requirements.txt` are only for the optional `hf` provider; `requirements-dev.txt` skips them.

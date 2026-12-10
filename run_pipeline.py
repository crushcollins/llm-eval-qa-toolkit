"""Run the full pipeline: load, validate, score, store, report."""
import argparse
from pathlib import Path

import pandas as pd

from src.llm_eval_qa import database, metrics, rubric, validate


def main(csv_path: str, db_path: str, report_path: str) -> None:
    raw = pd.read_csv(csv_path)
    issues = validate.validate(raw)

    # Score only the rows that passed validation; report the rest.
    bad_rows = set(issues["row"]) if not issues.empty else set()
    clean = raw.drop(index=list(bad_rows & set(raw.index))).copy()
    for col in rubric.SCORE_COLUMNS:
        clean[col] = clean[col].astype(int)
    scored = rubric.apply_rubric(clean)

    conn = database.load(scored, db_path)
    sql_results = database.run_sql_file(conn, "sql/queries.sql")
    conn.close()

    agreement = metrics.agreement_report(scored)
    lines = [
        "# Evaluation QA Report", "",
        f"- Records loaded: {len(raw)}",
        f"- Records rejected by validation: {len(bad_rows)}",
        f"- Records scored: {len(scored)}",
        f"- Overall pass rate: {(scored['verdict'] == 'pass').mean():.1%}",
        "", "## Validation issues", "",
        issues.to_markdown(index=False) if not issues.empty else "None found.",
        "", "## Evaluator agreement", "",
        f"- Double-evaluated responses: {agreement['n_pairs']}",
        f"- Raw pass/fail agreement: {agreement['raw_agreement']}",
        f"- Cohen's kappa: {agreement['kappa']}",
        "", "### Responses with a wide score gap", "",
        agreement["disputed"].to_markdown() if not agreement["disputed"].empty else "None.",
        "", "## Evaluator summary", "",
        metrics.evaluator_summary(scored).to_markdown(index=False),
        "", "## Task summary", "",
        metrics.task_summary(scored).to_markdown(index=False),
    ]
    for name, frame in sql_results.items():
        lines += ["", f"## SQL: {name}", "", frame.to_markdown(index=False)]

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text("\n".join(lines) + "\n")
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="LLM evaluation QA pipeline")
    p.add_argument("--csv", default="data/sample_evaluations.csv")
    p.add_argument("--db", default="evaluations.db")
    p.add_argument("--report", default="reports/summary.md")
    a = p.parse_args()
    main(a.csv, a.db, a.report)

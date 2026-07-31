"""Run the Risk Management and Strategizer pipeline end-to-end."""

from __future__ import annotations

import argparse

import pandas as pd

from src.data_loader import load_input_bundle
from src.fx_risk import analyze_fx_risk
from src.goal_engine import evaluate_goals
from src.pca_analysis import run_pca_analysis
from src.report_generator import (
    generate_text_report,
    generate_visualizations,
)
from src.risk_metrics import calculate_portfolio_risk_metrics
from src.stress_tests import run_stress_tests
from src.utils import ensure_directory


def _to_serializable(obj):
    if isinstance(obj, pd.DataFrame):
        frame = obj.reset_index()
        for column in frame.columns:
            if pd.api.types.is_datetime64_any_dtype(frame[column]):
                frame[column] = frame[column].dt.strftime("%Y-%m-%d")
        return frame.to_dict(orient="records")
    if isinstance(obj, pd.Series):
        series_name = obj.name or "value"
        frame = obj.rename(series_name).reset_index()
        for column in frame.columns:
            if pd.api.types.is_datetime64_any_dtype(frame[column]):
                frame[column] = frame[column].dt.strftime("%Y-%m-%d")
        return frame.to_dict(orient="records")
    return obj


def run_pipeline(
    output_dir: str = "outputs",
    input_json: str | None = None,
) -> dict:
    """Execute data loading, analytics, decisioning, and reporting."""
    if not input_json:
        raise ValueError("Provide a path to an auto-fetch portfolio JSON file.")

    data = load_input_bundle(input_json)

    holdings = data["holdings"]
    metadata = data["metadata"]
    prices = data["prices"]
    benchmark_prices = data["benchmark_prices"]
    fx_rates = data["fx_rates"]
    goals = data["user_goals"]
    stress_scenarios = data.get("stress_scenarios")

    analytics = calculate_portfolio_risk_metrics(
        holdings=holdings,
        metadata=metadata,
        prices=prices,
        benchmark_prices=benchmark_prices,
    )

    stress_output = run_stress_tests(
        holdings=holdings,
        metadata=metadata,
        base_currency=data.get("base_currency", "USD"),
        scenarios=stress_scenarios,
    )
    fx_output = analyze_fx_risk(
        holdings=holdings,
        metadata=metadata,
        fx_rates=fx_rates,
        base_currency=data.get("base_currency", "USD"),
    )
    pca_output = run_pca_analysis(prices=prices)

    analytics.update(
        {
            "worst_stress_loss": stress_output["worst_loss_pct"],
            "total_foreign_weight": fx_output["total_foreign_weight"],
            "fx_risk_score": fx_output["fx_risk_score"],
        }
    )

    decision_output = evaluate_goals(
        goals=goals,
        analytics=analytics,
        pca_output=pca_output,
        holdings=holdings,
        metadata=metadata,
        stress_output=stress_output,
        fx_output=fx_output,
        base_currency=data.get("base_currency", "USD"),
    )

    output_path = ensure_directory(output_dir)
    report_path = output_path / "risk_report.txt"

    text_report = generate_text_report(
        portfolio_name=data.get("portfolio_name", "Portfolio"),
        analytics=analytics,
        stress_output=stress_output,
        fx_output=fx_output,
        pca_output=pca_output,
        decision_output=decision_output,
        output_path=report_path,
    )

    chart_paths = generate_visualizations(
        analytics=analytics,
        stress_output=stress_output,
        pca_output=pca_output,
        decision_output=decision_output,
        output_dir=output_path,
    )

    full_output = {
        "analytics": {k: _to_serializable(v) for k, v in analytics.items()},
        "stress_output": {
            "scenario_results": stress_output["scenario_results"].to_dict(orient="records"),
            "worst_scenario": stress_output["worst_scenario"],
            "worst_loss_pct": stress_output["worst_loss_pct"],
        },
        "fx_output": {
            "total_foreign_weight": fx_output["total_foreign_weight"],
            "weighted_fx_risk": fx_output["weighted_fx_risk"],
            "top_currency_risk": fx_output["top_currency_risk"],
            "exposure_by_currency": fx_output["exposure_by_currency"].to_dict(orient="records"),
        },
        "pca_output": {
            "explained_variance_ratio": pca_output["explained_variance_ratio"],
            "loadings": _to_serializable(pca_output["loadings"]),
            "scores": _to_serializable(pca_output["scores"]),
            "top_drivers_pc1": pca_output["top_drivers_pc1"],
        },
        "decision_output": decision_output,
        "report_path": str(report_path),
        "chart_paths": chart_paths,
    }

    return full_output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run risk management project pipeline.")
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for generated report and plots.",
    )
    parser.add_argument(
        "input_json",
        help="Path to an auto-fetch JSON bundle with holdings, dates, and goals.",
    )
    args = parser.parse_args()

    output = run_pipeline(
        output_dir=args.output_dir,
        input_json=args.input_json,
    )

    print("Pipeline completed.")
    print(f"Report: {output['report_path']}")
    print("Charts:")
    for name, path in output["chart_paths"].items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()

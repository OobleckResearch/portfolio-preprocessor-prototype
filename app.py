from __future__ import annotations

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


DATA_DIR = Path(__file__).parent / "data"
EXAMPLE_INPUT_PATH = DATA_DIR / "example_preprocessor_input.csv"
EXAMPLE_RULES_PATH = DATA_DIR / "example_construction_rules.csv"

CORE_COLUMNS = ["PERIOD", "EXPOSURE", "EXPOSURE_REP", "GAIN", "PORTFOLIO"]
RULE_COLUMNS = [
    "OUTPUT_PORTFOLIO",
    "RULE_TYPE",
    "EFFECTIVE_PERIOD",
    "REBALANCE_FREQUENCY",
    "SOURCE_PORTFOLIO",
    "WEIGHT",
    "APPLY_FROM",
    "APPLY_TO",
    "COMMENT",
]
RULE_TYPES = ["identity", "manual_target", "scheduled_rebalance"]
REBALANCE_FREQUENCIES = ["none", "daily", "weekly", "monthly"]
WEIGHT_TOLERANCE = 1e-6


def load_example_input() -> pd.DataFrame:
    return pd.read_csv(EXAMPLE_INPUT_PATH)


def load_example_rules() -> pd.DataFrame:
    return pd.read_csv(EXAMPLE_RULES_PATH)


def get_classification_columns(input_df: pd.DataFrame) -> list[str]:
    if "PORTFOLIO" not in input_df.columns:
        return []
    portfolio_pos = list(input_df.columns).index("PORTFOLIO")
    return list(input_df.columns[portfolio_pos + 1 :])


def prepare_input_data(input_df: pd.DataFrame) -> pd.DataFrame:
    df = input_df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    if "PERIOD" in df.columns:
        df["PERIOD"] = pd.to_datetime(df["PERIOD"], errors="coerce")
    for col in ["EXPOSURE", "EXPOSURE_REP", "GAIN"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def prepare_rules(rules_df: pd.DataFrame) -> pd.DataFrame:
    rules = rules_df.copy()
    rules.columns = [str(col).strip() for col in rules.columns]

    for col in RULE_COLUMNS:
        if col not in rules.columns:
            rules[col] = ""

    rules = rules[RULE_COLUMNS].copy()
    for col in ["OUTPUT_PORTFOLIO", "RULE_TYPE", "REBALANCE_FREQUENCY", "SOURCE_PORTFOLIO", "COMMENT"]:
        rules[col] = rules[col].fillna("").astype(str).str.strip()

    for col in ["EFFECTIVE_PERIOD", "APPLY_FROM", "APPLY_TO"]:
        rules[col] = pd.to_datetime(rules[col], errors="coerce")

    rules["WEIGHT"] = pd.to_numeric(rules["WEIGHT"], errors="coerce")
    rules["RULE_TYPE"] = rules["RULE_TYPE"].str.lower()
    rules["REBALANCE_FREQUENCY"] = rules["REBALANCE_FREQUENCY"].str.lower().replace("", "none")
    return rules


def display_dates(df: pd.DataFrame) -> pd.DataFrame:
    shown = df.copy()
    for col in ["PERIOD", "EFFECTIVE_PERIOD", "APPLY_FROM", "APPLY_TO"]:
        if col in shown.columns:
            shown[col] = pd.to_datetime(shown[col], errors="coerce").dt.strftime("%Y-%m-%d")
            shown[col] = shown[col].replace("NaT", "")
    return shown


def generate_default_identity_rules(input_df: pd.DataFrame) -> pd.DataFrame:
    df = prepare_input_data(input_df)
    rows = []
    for portfolio in sorted(df["PORTFOLIO"].dropna().unique()):
        first_period = df.loc[df["PORTFOLIO"] == portfolio, "PERIOD"].min()
        rows.append(
            {
                "OUTPUT_PORTFOLIO": portfolio,
                "RULE_TYPE": "identity",
                "EFFECTIVE_PERIOD": first_period.strftime("%Y-%m-%d"),
                "REBALANCE_FREQUENCY": "none",
                "SOURCE_PORTFOLIO": portfolio,
                "WEIGHT": 1.0,
                "APPLY_FROM": "",
                "APPLY_TO": "",
                "COMMENT": "Generated 100% identity mapping",
            }
        )
    return pd.DataFrame(rows, columns=RULE_COLUMNS)


def validate_input_data(input_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    df = prepare_input_data(input_df)

    missing = [col for col in CORE_COLUMNS if col not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {', '.join(missing)}")
        return errors, warnings

    expected_prefix = CORE_COLUMNS
    actual_prefix = list(df.columns[: len(expected_prefix)])
    if actual_prefix != expected_prefix:
        warnings.append(
            "The first columns should be PERIOD, EXPOSURE, EXPOSURE_REP, GAIN, PORTFOLIO. "
            "Classification fields are detected as columns after PORTFOLIO."
        )

    if df.empty:
        errors.append("Input data is empty.")
    if df["PERIOD"].isna().any():
        errors.append("Some PERIOD values could not be parsed as dates.")
    if df["PORTFOLIO"].isna().any() or (df["PORTFOLIO"].astype(str).str.strip() == "").any():
        errors.append("PORTFOLIO values may not be blank.")
    for col in ["EXPOSURE", "EXPOSURE_REP", "GAIN"]:
        if df[col].isna().any():
            errors.append(f"{col} contains missing or non-numeric values.")

    totals = df.groupby(["PORTFOLIO", "PERIOD"], dropna=False)["EXPOSURE"].sum()
    zero_totals = totals[np.isclose(totals, 0.0)]
    if not zero_totals.empty:
        examples = [f"{idx[0]} on {idx[1].date()}" for idx in zero_totals.index[:5]]
        errors.append(
            "Each PORTFOLIO x PERIOD must have nonzero total EXPOSURE. "
            f"Problem examples: {', '.join(examples)}"
        )

    duplicated_rows = df.duplicated().sum()
    if duplicated_rows:
        warnings.append(f"Found {duplicated_rows} fully duplicated input rows.")

    return errors, warnings


def _target_weight_groups(rules: pd.DataFrame) -> pd.DataFrame:
    return rules[rules["RULE_TYPE"].isin(["identity", "manual_target", "scheduled_rebalance"])].copy()


def validate_rules(rules_df: pd.DataFrame, input_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    input_prepared = prepare_input_data(input_df)
    rules = prepare_rules(rules_df)

    missing = [col for col in RULE_COLUMNS if col not in rules_df.columns]
    if missing:
        warnings.append(f"Missing rule columns were added as blank defaults: {', '.join(missing)}")

    if rules.empty:
        errors.append("Construction rules are empty.")
        return errors, warnings

    required_rule_cols = ["OUTPUT_PORTFOLIO", "RULE_TYPE", "EFFECTIVE_PERIOD", "SOURCE_PORTFOLIO", "WEIGHT"]
    for col in required_rule_cols:
        if col == "EFFECTIVE_PERIOD":
            if rules[col].isna().any():
                errors.append("All rules need a valid EFFECTIVE_PERIOD.")
        elif col == "WEIGHT":
            if rules[col].isna().any():
                errors.append("All rules need a numeric WEIGHT.")
        elif (rules[col].astype(str).str.strip() == "").any():
            errors.append(f"All rules need a non-blank {col}.")

    bad_rule_types = sorted(set(rules["RULE_TYPE"]) - set(RULE_TYPES))
    if bad_rule_types:
        errors.append(f"Unsupported RULE_TYPE values: {', '.join(bad_rule_types)}")

    bad_frequencies = sorted(set(rules["REBALANCE_FREQUENCY"]) - set(REBALANCE_FREQUENCIES))
    if bad_frequencies:
        errors.append(f"Unsupported REBALANCE_FREQUENCY values: {', '.join(bad_frequencies)}")

    source_portfolios = set(input_prepared.get("PORTFOLIO", pd.Series(dtype=str)).dropna().astype(str))
    missing_sources = sorted(set(rules["SOURCE_PORTFOLIO"]) - source_portfolios)
    if missing_sources:
        errors.append(f"Rules reference source portfolios not found in input: {', '.join(missing_sources)}")

    for (output, effective_period), group in _target_weight_groups(rules).groupby(["OUTPUT_PORTFOLIO", "EFFECTIVE_PERIOD"]):
        total_weight = group["WEIGHT"].sum()
        if not np.isclose(total_weight, 1.0, atol=WEIGHT_TOLERANCE):
            date_label = effective_period.strftime("%Y-%m-%d") if pd.notna(effective_period) else "blank date"
            errors.append(
                f"Weights for {output} on {date_label} sum to {total_weight:.8f}; expected 1.0."
            )

    for output, group in rules.groupby("OUTPUT_PORTFOLIO"):
        freqs = sorted(set(group.loc[group["RULE_TYPE"] == "scheduled_rebalance", "REBALANCE_FREQUENCY"]) - {"none"})
        if len(freqs) > 1:
            warnings.append(
                f"{output} has multiple scheduled rebalance frequencies ({', '.join(freqs)}). "
                f"The first one in date order will be used."
            )

    negative_count = int((rules["WEIGHT"] < 0).sum())
    if negative_count:
        warnings.append(f"Negative weights are present in {negative_count} rule rows and will be allowed.")

    return errors, warnings


def _is_first_week_period(period: pd.Timestamp, periods: list[pd.Timestamp]) -> bool:
    iso = period.isocalendar()
    week_periods = [p for p in periods if p.isocalendar().year == iso.year and p.isocalendar().week == iso.week]
    return period == min(week_periods)


def _is_first_month_period(period: pd.Timestamp, periods: list[pd.Timestamp]) -> bool:
    month_periods = [p for p in periods if p.year == period.year and p.month == period.month]
    return period == min(month_periods)


def _scheduled_rebalance_periods(periods: list[pd.Timestamp], frequency: str) -> set[pd.Timestamp]:
    if frequency == "daily":
        return set(periods)
    if frequency == "weekly":
        return {period for period in periods if _is_first_week_period(period, periods)}
    if frequency == "monthly":
        return {period for period in periods if _is_first_month_period(period, periods)}
    return set()


def _is_pure_identity(output_portfolio: str, rules: pd.DataFrame) -> bool:
    if rules.empty or not (rules["RULE_TYPE"] == "identity").all():
        return False
    if len(rules) != 1:
        return False
    rule = rules.iloc[0]
    return (
        rule["OUTPUT_PORTFOLIO"] == output_portfolio
        and rule["SOURCE_PORTFOLIO"] == output_portfolio
        and np.isclose(rule["WEIGHT"], 1.0, atol=WEIGHT_TOLERANCE)
    )


def construct_output_dataset(
    input_df: pd.DataFrame,
    rules_df: pd.DataFrame,
    base_exposure: float = 1000.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    input_prepared = prepare_input_data(input_df)
    rules = prepare_rules(rules_df)
    class_cols = get_classification_columns(input_prepared)

    periods = sorted(input_prepared["PERIOD"].dropna().unique())
    periods = [pd.Timestamp(period) for period in periods]
    source_totals = input_prepared.groupby(["PORTFOLIO", "PERIOD"])["EXPOSURE"].sum().to_dict()
    source_period_rows = {
        key: group.copy()
        for key, group in input_prepared.groupby(["PORTFOLIO", "PERIOD"], sort=False)
    }

    output_rows: list[dict] = []
    debug_rows: list[dict] = []

    for output_portfolio, output_rules in rules.groupby("OUTPUT_PORTFOLIO", sort=True):
        output_rules = output_rules.sort_values(["EFFECTIVE_PERIOD", "RULE_TYPE", "SOURCE_PORTFOLIO"]).copy()
        source_portfolios = sorted(output_rules["SOURCE_PORTFOLIO"].dropna().unique())

        explicit_targets: dict[pd.Timestamp, dict[str, float]] = {}
        for effective_period, target_group in _target_weight_groups(output_rules).groupby("EFFECTIVE_PERIOD"):
            explicit_targets[pd.Timestamp(effective_period)] = dict(
                zip(target_group["SOURCE_PORTFOLIO"], target_group["WEIGHT"])
            )

        scheduled_rules = output_rules[output_rules["RULE_TYPE"] == "scheduled_rebalance"]
        scheduled_frequency = "none"
        if not scheduled_rules.empty:
            scheduled_frequency = scheduled_rules.sort_values("EFFECTIVE_PERIOD").iloc[0]["REBALANCE_FREQUENCY"]
        scheduled_periods = _scheduled_rebalance_periods(periods, scheduled_frequency)

        latest_target: dict[str, float] | None = None
        previous_allocated_rep: dict[str, float] | None = None
        pure_identity = _is_pure_identity(output_portfolio, output_rules)

        for period in periods:
            available_sources = [
                source
                for source in source_portfolios
                if (source, period) in source_period_rows and not np.isclose(source_totals[(source, period)], 0.0)
            ]
            if not available_sources:
                continue

            if period in explicit_targets:
                latest_target = explicit_targets[period]

            should_rebalance = period in explicit_targets or (
                latest_target is not None and period in scheduled_periods
            )

            if should_rebalance:
                if pure_identity:
                    source = output_rules.iloc[0]["SOURCE_PORTFOLIO"]
                    allocations = {source: source_totals[(source, period)]}
                else:
                    if previous_allocated_rep is None:
                        total_to_allocate = float(base_exposure)
                    else:
                        total_to_allocate = float(sum(previous_allocated_rep.values()))
                    allocations = {
                        source: total_to_allocate * latest_target.get(source, 0.0)
                        for source in source_portfolios
                    }
            elif previous_allocated_rep is not None:
                allocations = previous_allocated_rep.copy()
            else:
                # If there is no explicit target on the first available period, use the latest
                # rule before the period; otherwise start with equal weights across available sources.
                prior_dates = [date for date in explicit_targets if date <= period]
                if prior_dates:
                    latest_target = explicit_targets[max(prior_dates)]
                    allocations = {
                        source: float(base_exposure) * latest_target.get(source, 0.0)
                        for source in source_portfolios
                    }
                else:
                    equal_weight = 1.0 / len(available_sources)
                    allocations = {source: float(base_exposure) * equal_weight for source in available_sources}

            allocated_rep_for_next: dict[str, float] = {}
            for source, allocated_exposure in allocations.items():
                key = (source, period)
                if key not in source_period_rows:
                    continue
                source_total_exposure = float(source_totals[key])
                if np.isclose(source_total_exposure, 0.0):
                    continue

                source_rows = source_period_rows[key]
                for _, source_row in source_rows.iterrows():
                    scale = 1.0 if pure_identity and source == output_portfolio else float(allocated_exposure) / source_total_exposure
                    new_exposure = float(source_row["EXPOSURE"]) * scale
                    new_gain = float(source_row["GAIN"]) * scale
                    new_exposure_rep = float(source_row["EXPOSURE_REP"]) * scale

                    row = {
                        "PERIOD": period,
                        "EXPOSURE": new_exposure,
                        "EXPOSURE_REP": new_exposure_rep,
                        "GAIN": new_gain,
                        "PORTFOLIO": output_portfolio,
                    }
                    for class_col in class_cols:
                        row[class_col] = source_row[class_col]
                    output_rows.append(row)

                    debug_row = row.copy()
                    debug_row.update(
                        {
                            "SOURCE_PORTFOLIO": source,
                            "CONSTRUCTION_WEIGHT": (
                                np.nan
                                if latest_target is None
                                else float(latest_target.get(source, np.nan))
                            ),
                            "FLOW": new_exposure_rep - new_exposure - new_gain,
                            "SOURCE_TOTAL_EXPOSURE": source_total_exposure,
                            "ALLOCATED_SOURCE_EXPOSURE": float(allocated_exposure),
                        }
                    )
                    debug_rows.append(debug_row)

                allocated_rep_for_next[source] = float(source_rows["EXPOSURE_REP"].sum()) * (
                    float(allocated_exposure) / source_total_exposure
                )

            previous_allocated_rep = allocated_rep_for_next

    final_columns = CORE_COLUMNS + class_cols
    output_df = pd.DataFrame(output_rows, columns=final_columns)
    debug_df = pd.DataFrame(
        debug_rows,
        columns=final_columns
        + [
            "SOURCE_PORTFOLIO",
            "CONSTRUCTION_WEIGHT",
            "FLOW",
            "SOURCE_TOTAL_EXPOSURE",
            "ALLOCATED_SOURCE_EXPOSURE",
        ],
    )

    if not output_df.empty:
        output_df = output_df.sort_values(["PORTFOLIO", "PERIOD"] + class_cols).reset_index(drop=True)
    if not debug_df.empty:
        debug_df = debug_df.sort_values(["PORTFOLIO", "PERIOD", "SOURCE_PORTFOLIO"] + class_cols).reset_index(drop=True)

    return output_df, debug_df


def dataframe_to_csv(df: pd.DataFrame) -> str:
    exported = display_dates(df)
    return exported.to_csv(index=False)


def show_validation_messages(errors: list[str], warnings: list[str]) -> None:
    if errors:
        for error in errors:
            st.error(error)
    else:
        st.success("Validation passed.")
    for warning in warnings:
        st.warning(warning)


def load_uploaded_or_example(uploaded_file, example_loader) -> pd.DataFrame:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return example_loader()


def main() -> None:
    st.set_page_config(page_title="Portfolio Set Preprocessor Prototype", layout="wide")
    st.title("Portfolio Set Preprocessor Prototype")
    st.caption(
        "A generic constructor that turns existing PORTFOLIOs into new valid PORTFOLIOs using explicit construction rules."
    )

    if "input_df" not in st.session_state:
        st.session_state.input_df = load_example_input()
    if "rules_df" not in st.session_state:
        st.session_state.rules_df = load_example_rules()
    if "output_df" not in st.session_state:
        st.session_state.output_df = pd.DataFrame()
    if "debug_df" not in st.session_state:
        st.session_state.debug_df = pd.DataFrame()

    with st.sidebar:
        st.header("Demo setup")
        if st.button("Load existing example data", width="stretch"):
            st.session_state.input_df = load_example_input()
            st.session_state.rules_df = load_example_rules()
            st.session_state.output_df = pd.DataFrame()
            st.session_state.debug_df = pd.DataFrame()

        input_upload = st.file_uploader("Upload input portfolio CSV", type=["csv"])
        rules_upload = st.file_uploader("Upload construction rules CSV", type=["csv"])

        if input_upload is not None:
            st.session_state.input_df = load_uploaded_or_example(input_upload, load_example_input)
            st.session_state.output_df = pd.DataFrame()
            st.session_state.debug_df = pd.DataFrame()
        if rules_upload is not None:
            st.session_state.rules_df = load_uploaded_or_example(rules_upload, load_example_rules)
            st.session_state.output_df = pd.DataFrame()
            st.session_state.debug_df = pd.DataFrame()

        base_exposure = st.number_input("Base exposure for constructed portfolios", value=1000.0, step=100.0)

        if st.button("Generate default identity rules", width="stretch"):
            st.session_state.rules_df = generate_default_identity_rules(st.session_state.input_df)
            st.session_state.output_df = pd.DataFrame()
            st.session_state.debug_df = pd.DataFrame()

    input_df = prepare_input_data(st.session_state.input_df)
    rules_df = prepare_rules(st.session_state.rules_df)
    class_cols = get_classification_columns(input_df)

    tabs = st.tabs(["Input data", "Construction rules", "Output data", "Methodology"])

    with tabs[0]:
        st.subheader("Input data")
        st.write(f"Detected classification columns: {', '.join(class_cols) if class_cols else 'None'}")
        input_errors, input_warnings = validate_input_data(input_df)
        show_validation_messages(input_errors, input_warnings)
        st.dataframe(display_dates(input_df), width="stretch", hide_index=True)

    with tabs[1]:
        st.subheader("Construction rules")
        st.info(
            "Manual targets create explicit allocation dates. Scheduled rebalances redistribute the latest active "
            "target weights on the selected cadence. Periods between explicit targets and scheduled rebalances drift."
        )

        edited_rules = st.data_editor(
            display_dates(rules_df),
            width="stretch",
            hide_index=True,
            num_rows="dynamic",
            column_config={
                "RULE_TYPE": st.column_config.SelectboxColumn("RULE_TYPE", options=RULE_TYPES),
                "REBALANCE_FREQUENCY": st.column_config.SelectboxColumn(
                    "REBALANCE_FREQUENCY", options=REBALANCE_FREQUENCIES
                ),
                "WEIGHT": st.column_config.NumberColumn("WEIGHT", format="%.6f"),
            },
        )
        st.session_state.rules_df = edited_rules
        rule_errors, rule_warnings = validate_rules(edited_rules, input_df)
        show_validation_messages(rule_errors, rule_warnings)

    with tabs[2]:
        st.subheader("Output data")
        input_errors, _ = validate_input_data(input_df)
        rule_errors, _ = validate_rules(st.session_state.rules_df, input_df)
        can_run = not input_errors and not rule_errors

        if st.button("Run construction", disabled=not can_run, type="primary"):
            output_df, debug_df = construct_output_dataset(input_df, st.session_state.rules_df, base_exposure)
            st.session_state.output_df = output_df
            st.session_state.debug_df = debug_df

        if not can_run:
            st.warning("Fix input and rule validation errors before running construction.")

        output_df = st.session_state.output_df
        debug_df = st.session_state.debug_df
        if output_df.empty:
            st.info("Run construction to generate the output portfolio set.")
        else:
            shown_output = display_dates(output_df)
            st.dataframe(shown_output, width="stretch", hide_index=True)

            summary = (
                output_df.groupby(["PERIOD", "PORTFOLIO"], as_index=False)[["EXPOSURE", "GAIN", "EXPOSURE_REP"]]
                .sum()
                .sort_values(["PORTFOLIO", "PERIOD"])
            )
            st.subheader("Portfolio-period summary")
            st.dataframe(display_dates(summary), width="stretch", hide_index=True)

            with st.expander("Debug allocation columns"):
                st.dataframe(display_dates(debug_df), width="stretch", hide_index=True)

            st.download_button(
                "Download output CSV",
                data=dataframe_to_csv(output_df),
                file_name="constructed_portfolios.csv",
                mime="text/csv",
            )

    with tabs[3]:
        st.subheader("Methodology")
        st.markdown(
            """
This prototype reads one valid portfolio dataset and produces another valid portfolio dataset with the same schema.
The columns after `PORTFOLIO` are treated as user-supplied classification fields and are preserved from the source rows.

For each source row, implicit flow is:

```text
FLOW = EXPOSURE_REP - EXPOSURE - GAIN
```

When an output construction allocates amount `A` to a source portfolio in a period, each source row is scaled by the
source portfolio-period's total exposure:

```text
new_EXPOSURE     = A * old_EXPOSURE     / total_old_EXPOSURE
new_GAIN         = A * old_GAIN         / total_old_EXPOSURE
new_EXPOSURE_REP = A * old_EXPOSURE_REP / total_old_EXPOSURE
```

Because `EXPOSURE`, `GAIN`, and `EXPOSURE_REP` are scaled together, implicit flows are preserved as well. A pure 100%
identity mapping uses the source portfolio's own total exposure as `A`, making the pass-through lossless apart from
ordinary numeric precision.

The provided demo file intentionally has no meaningful flows, so the app can focus on benchmark-construction mechanics:
target assignment, scheduled rebalancing, and drift. The same scaling method remains compatible with datasets that do
contain flows.
"""
        )


if __name__ == "__main__":
    main()

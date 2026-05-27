# Portfolio Set Preprocessor Prototype

This Streamlit prototype demonstrates a generic portfolio-set constructor for attribution analytics. It reads a valid
portfolio dataset, applies construction rules, and produces a new valid portfolio dataset with the same schema.

The included demo data is loaded from:

- `data/example_preprocessor_input.csv`
- `data/example_construction_rules.csv`

The app does not overwrite those files. You can upload alternative input and rule CSVs in the sidebar.

## Run

```powershell
pip install -r requirements.txt
streamlit run app.py
```

## What It Demonstrates

- Dynamic classification columns: every column after `PORTFOLIO` is preserved without hard-coding names.
- Identity construction rules that pass a source portfolio through as an output portfolio.
- Manual target rules that update active target weights on specific dates.
- Scheduled rebalances with `daily`, `weekly`, and `monthly` frequencies.
- Drift between explicit target and rebalance periods.
- Flow-compatible normalized scaling of `EXPOSURE`, `GAIN`, and `EXPOSURE_REP`.

The final output CSV contains the same schema as the input:

```text
PERIOD, EXPOSURE, EXPOSURE_REP, GAIN, PORTFOLIO, <classification columns...>
```

Debug allocation columns are shown only in an expanded UI view and are not included in the downloaded output CSV.

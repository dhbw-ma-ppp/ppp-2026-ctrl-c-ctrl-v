# Ctrl-C Ctrl-V: Flight Delay Predictor

## What it does

The app estimates the risk of arrival delays for historical US flight routes from planned departure time, date, airline, origin, destination and distance. It uses a CatBoost classifier and shows six delay intervals, the probability of delays of at least 15 and 60 minutes, and model evaluation against a baseline. No live flight data is used.

## How to start it

From the repository root, using the course's Python 3.14 and uv:

```bash
uv sync --locked
uv run python -m streamlit run Code/app.py
```

Open http://localhost:8501 if the browser does not open automatically. The local ZIP distribution includes the annual CSV and a trained model, so no download or training is needed for the first start. The model is cached; restart Streamlit after retraining.

Run the same checks as CI:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## The data

Source: [BTS Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/), [monthly ZIP files](https://transtats.bts.gov/PREZIP/). US federal government data. Check the BTS terms of use before redistributing. The annual sample contains 300,000 flights from 2025, 25,000 per month, drawn after removing cancelled/diverted flights and missing values. Signed arrival and departure delays are retained; departure time is the scheduled local time. The previous `data/data.csv` and `data/sample_data.csv` are preserved unchanged, but only `data/data_2025.csv` is used for model training.

If the annual CSV is missing, copy it from the supplied local ZIP into `data/`, or download it again when BTS is available:

```bash
uv run python -m Code.load_data_test
```

If the model files are missing, or you change the data or model, train again:

```bash
uv run python -m Code.train_tree
```

The training script writes `models/delay.cbm` and `models/metrics.json`. The annual CSV and model directory are ignored by Git; the tests use small examples instead. Do not commit the local virtual environment or large generated files. The original monthly CSV remains present locally; coordinate any change to existing tracked data with the team.

### What the data reflects, and what it doesn't

- Training: January–September (225,000 flights); validation: October (25,000); test: November–December (50,000).
- The classes are `<5`, `[5,10)`, `[10,15)`, `[15,30)`, `[30,60)`, `>=60` minutes. The first class includes early arrivals. The actual departure and arrival delays are not input features.
- The included model's six-class accuracy is 66.788%, equal to the majority-class baseline. Adding the probabilities of the three classes at or above 15 minutes enables a separate risk warning. Its 19% threshold was selected on validation data. The test precision is 30.16% and recall 58.39%; many warnings are false positives. Probabilities are not separately calibrated.
- The model does not see live weather, operational disruptions, cancellations or schedule changes. The date provides month and day only. Only historical training routes and airlines are offered, and departure times are hypothetical.
- `Code/baselines.py` also preserves the original regression baselines; their MAE and RMSE are not directly comparable with classification accuracy.

## Code overview

- `Code/Reading_file.py`: read data and split by month.
- `Code/train_tree.py`: feature preparation, six classes, training and evaluation.
- `Code/baselines.py`: original regression baselines, without side effects on import.
- `Code/app.py`: simple Streamlit UI; shares feature preparation with training.
- `Code/load_data_test.py`: optional data download using existing dependencies.
- `tests/`: original course tests plus baseline, class boundary, split and prediction tests.

## Team

| Member | GitHub | Main work packages |
|---|---|---|
| | | |

Complete this table with your actual team members and responsibilities. The work packages are on the Project board of this repository. How we work: see [WORKFLOW.md](WORKFLOW.md).

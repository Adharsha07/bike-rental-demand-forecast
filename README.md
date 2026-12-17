# Bike rental demand: does weather improve the next-hour forecast?

**Research question.** It is the top of the hour. The rental count for the hour that just
finished has arrived, along with that hour's weather observation. Does adding that weather
improve the forecast for the *next* hour, beyond what the calendar and recent demand
already tell us — and if so, *when*?

**Answer, on six months of held-out data:**

> Adding the latest available weather changed next-hour forecast error by **+0.64 rentals
> per hour** (95% CI +0.18 to +1.10) — it made forecasts slightly **worse** — with the
> largest harm during **working-day evening peaks** (+4.87 rentals/hour) and the only real
> benefit during **hours of light rain or snow** (−4.62 rentals/hour).

[![Open in Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Adharsha07/bike-rental-demand-forecast/blob/main/notebooks/bike_rental_demand.ipynb)
[![Live demo](https://img.shields.io/badge/Live%20demo-replay-257de0)](https://adharsha07.github.io/bike-rental-demand-forecast/)
[![Dataset](https://img.shields.io/badge/Data-UCI%20Bike%20Sharing-00b894)](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

[**Full results and tables → `results/RESULTS.md`**](results/RESULTS.md) ·
[**Notebook → `notebooks/bike_rental_demand.ipynb`**](notebooks/bike_rental_demand.ipynb) ·
[**Interactive replay → live](https://adharsha07.github.io/bike-rental-demand-forecast/) or [`demo/replay.html`**](demo/replay.html)

![Forecasts against actual rentals for the week of 10 September 2012](results/figures/fig2_test_week.png)

---

## The prediction, stated precisely

Imagine it is 08:00 on a Tuesday. The model must predict how many rentals start across the
system between 08:00 and 09:00. The count for 07:00–08:00 has just become available.

To forecast hour *t*, a model may use:

* **calendar facts about hour *t*** — hour, weekday, month, holiday, working day, season,
  year. Known arbitrarily far ahead.
* **any observation from hour *t−1* or earlier** — past rental counts, and the weather
  recorded in the last completed hour.

Nothing from hour *t* itself. `casual` and `registered` are excluded outright: they sum
exactly to `cnt`, so either one hands over the answer.

Writing the rule down this way is what makes the rest of the project checkable — and the
code enforces it rather than assuming it (see *Guarding against leakage* below).

## Data

[UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
(`hour.csv`): 17,379 hourly records from the Capital Bikeshare system, Washington D.C.,
2011–2012. The target is `cnt`, total rentals in the hour. A copy ships in
[`data/raw/`](data/raw/); the notebook re-downloads it if absent.

The data supports a **system-wide** forecast. Predicting which station will run out of
bikes would need station-level records and inventory data, which this dataset does not
contain.

> Fanaee-T, H. and Gama, J. (2013). *Event labeling combining ensemble detectors and
> background knowledge.* Progress in Artificial Intelligence.
> [doi:10.1007/s13748-013-0040-3](https://doi.org/10.1007/s13748-013-0040-3)

## Method

| Step | What happens |
|---|---|
| **Timeline** | 2011–2012 spans 17,544 hours but only 17,379 were recorded. The 165 missing hours are laid on a complete hourly grid and left as `NaN` — unknown, never imputed. Every lag is then taken **by timestamp**, so a gap cannot silently shift a comparison onto the wrong hour. |
| **Splits** | 2011 trains · January–June 2012 chooses settings · **July–December 2012 is the final test** and is untouched until the settings are fixed. |
| **Shared hours** | Models are scored only on hours where *every* model's inputs exist (4,298 of 4,376 recorded test hours, 98.2%), so all three are compared on identical rows. |
| **Three forecasts** | ① same hour last week (benchmark) ② random forest on calendar + past demand ③ the same forest, **same settings**, with weather added — so the weather block is the only difference. |
| **Scoring** | MAE, which reads directly as "misses by *N* rentals in an average hour". The weather effect is a **paired** difference with a 95% interval from a bootstrap over whole **days**, because hourly errors are autocorrelated. |

### Guarding against leakage

Leakage does not raise an exception; it quietly improves the score. So the project does not
trust its own feature code. `audit_no_leakage` re-derives every feature value by looking it
up in the **original file** by timestamp and asserting equality — 5,000 comparisons across
500 sampled hours — and asserts that no headline model reads the target hour's own weather.
It runs inside the pipeline and again in the test suite.

## Architecture and flow

### Architecture diagram

This shows the parts of the study: the raw file, the `src/bike_demand` package that prepares data and fits the forecasts, the saved results, and the scripts and workflow that turn those results into the report, figures and live replay.

```mermaid
flowchart TB
    subgraph Inputs["Inputs"]
        direction LR
        RAW[("data/raw/hour.csv<br/>17,379 hourly rows")]
        CFG["config.py<br/>splits, feature lists, seed"]
    end

    subgraph Entry["Entry points"]
        direction LR
        RUN["run_pipeline.py<br/>12 printed stages"]
        NB["bike_rental_demand.ipynb<br/>same functions, Colab-ready"]
    end

    subgraph Prep["Data preparation, data.py and features.py"]
        LOAD["load_raw, build_timeline<br/>full hourly grid, gaps stay NaN"]
        FEAT["build_features<br/>lags read by timestamp,<br/>holiday-aware weekly lag"]
        AUDIT["audit_no_leakage<br/>re-derives values from the raw file"]
        SPLIT["forecastable_mask, split_by_date<br/>train 2011, valid H1 2012, test H2 2012"]
    end

    subgraph Model["Forecasting, models.py"]
        TUNE["tune_forest<br/>27 settings, scored on valid MAE"]
        FC["forecast_all<br/>refit on train plus valid,<br/>weekly_naive, rf_demand, rf_weather<br/>and supplementary forests"]
    end

    subgraph Eval["Evaluation, evaluate.py"]
        PRED[("results/test_predictions.csv")]
        SCORE["score_table, weather_effect<br/>day-block bootstrap, breakdowns,<br/>largest_misses"]
        TABLES[("results<br/>CSV and JSON tables")]
    end

    subgraph Out["Outputs"]
        direction LR
        REPORT["make_report.py<br/>results/RESULTS.md"]
        FIGS["make_figures.py, plots.py<br/>fig1 to fig6, build_replay"]
        REPLAY["demo/replay.html<br/>self-contained replay"]
    end

    subgraph Ship["Checks and publishing"]
        direction LR
        TESTS["tests/test_pipeline.py<br/>21 tests"]
        CI["deploy.yml<br/>pytest, RESULTS.md must match"]
        PAGES["GitHub Pages<br/>live replay"]
    end

    RAW --> LOAD
    CFG -.-> RUN
    RUN --> LOAD
    NB -.-> LOAD
    LOAD --> FEAT
    FEAT --> AUDIT
    AUDIT --> SPLIT
    SPLIT -- "train and valid" --> TUNE
    TUNE -- "one set of settings for every forest" --> FC
    SPLIT -- "test hours" --> FC
    FC --> PRED
    PRED --> SCORE
    SCORE --> TABLES
    TABLES --> REPORT
    TABLES --> FIGS
    PRED --> FIGS
    FIGS --> REPLAY
    REPLAY -- "copied into the site" --> CI
    CI --> TESTS
    CI -.-> REPORT
    CI --> PAGES
```

`run_pipeline.py` and the notebook call the same functions in `src/bike_demand`, with `config.py` as the single place that defines the date splits and each model's feature list. The raw file is laid on a complete hourly grid, features are looked up by timestamp, and the leakage audit checks them against the raw file before any model is trained. Forest settings are chosen on January to June 2012 and then shared by every forest, so the weather block is the only difference between `rf_demand` and `rf_weather`. The saved predictions and tables feed `make_report.py` and `make_figures.py`, and the workflow runs the tests, checks that `RESULTS.md` matches the code, and publishes the replay page from the default branch.

### Step-by-step flow

This follows one `python run_pipeline.py` from the raw file to the written results.

```mermaid
flowchart TD
    START(["Start: python run_pipeline.py"]) --> LOAD["Load hour.csv and lay it on a<br/>complete hourly grid, 165 hours stay NaN"]
    LOAD --> FEAT["Build lags, rolling mean and last hour's weather,<br/>each looked up by timestamp"]
    FEAT --> HOLQ{"Last week's same hour was a holiday<br/>and this hour is not?"}
    HOLQ -- "yes" --> STEPB["lag_168_adj steps back up to 3 weeks<br/>to a non-holiday hour"]
    HOLQ -- "no" --> KEEP["lag_168_adj keeps last week's value"]
    STEPB --> AUDIT{"Leakage audit: every sampled value<br/>matches the raw file?"}
    KEEP --> AUDIT
    AUDIT -- "no" --> FAIL(["End: assertion error, nothing is trained"])
    AUDIT -- "yes" --> MASK{"Every model's inputs and<br/>the target known for this hour?"}
    MASK -- "no" --> DROP["Leave the hour out of all scoring"]
    MASK -- "yes" --> SPLIT["Split by date: 2011 train,<br/>Jan to Jun 2012 valid, Jul to Dec 2012 test"]
    SPLIT --> TUNE["Fit 27 forest settings on 2011,<br/>keep the lowest validation MAE"]
    TUNE --> FIT["Refit every forest on 2011 plus H1 2012<br/>with those settings, forecast the test hours"]
    FIT --> SCORE["Score MAE and the paired weather effect,<br/>5,000 day-block bootstrap resamples"]
    SCORE --> SIGQ{"95% interval excludes zero?"}
    SIGQ -- "yes" --> SIG["Report the change as significant"]
    SIGQ -- "no" --> NSIG["Report it as not statistically clear"]
    SIG --> DONE(["End: tables in results, then make_report.py<br/>and make_figures.py build the report and replay"])
    NSIG --> DONE
```

The holiday check only swaps the weekly reference for an ordinary hour whose reference fell on a holiday, which is the repair described above. If the leakage audit finds any value that does not match the raw file, the run stops before training. Hours with any missing input are dropped for every model at once, so all forecasts are scored on the same rows, and each MAE difference is called significant only when its day-block bootstrap interval does not cross zero.

## What the results show

**1. Recent demand plus the calendar is a strong baseline.** MAE 33.80 against the weekly
benchmark's 62.56 — a 46% reduction.

**2. Weather does not add to it, and a perfect weather forecast would not either.** Giving
the model the target hour's *own* weather (which no real forecaster could have) still gives
+0.67. So the result is not caused by the observation being an hour stale: once the model
knows last hour's demand, last week's demand and the hour of the day, weather has very
little left to explain, and four weak columns dilute the forest's splits.

**3. The average hides two opposite effects.**

![Where adding weather helped and where it hurt](results/figures/fig4_weather_delta.png)

The model learns *"rain in the last hour, so cut the forecast."* In genuinely wet hours that
is right (−4.62). At a hot evening commute peak it is wrong (+4.87): people ride home
anyway, and the rain may already have stopped. Clear hours outnumber wet ones roughly ten to
one, so the harm outweighs the help.

**4. The largest errors are not about weather at all.** The worst hour of the test period is
Monday 10 September 2012, 08:00 — actual 730, forecast 340. Labor Day fell on 3 September,
so "the same hour last week" was a public-holiday morning, and it dragged the forecast down.
Five of the ten worst under-forecasts fall on the Monday after a holiday: three hours on 10 September (after Labor Day) and two on 15 October (after Columbus Day).

![The day of the worst miss, before and after repairing the weekly reference](results/figures/fig6_repair.png)

Flagging the holiday does not help — roughly eleven holidays a year is too few to learn
from. **Stepping over it does**: walk back in whole weeks to the most recent same-weekday
hour that was not a holiday. On the 116 affected hours MAE falls from 62.7 to 35.4, a 44%
cut. Across the whole test period the gain is only −0.28 rentals/hour and is *not*
statistically clear, because those hours are 2.7% of the total — a real, well-targeted fix
whose average effect is small because the problem it solves is rare.

## The demo

**[Open the live replay →](https://adharsha07.github.io/bike-rental-demand-forecast/)**

[`demo/replay.html`](demo/replay.html) is a historical replay of the test period, in a
single self-contained file — open it by double-clicking, no server needed. It is also
published to GitHub Pages by the workflow in `.github/workflows/deploy.yml`.

> **First-time setup:** the deploy job needs GitHub Pages enabled once — *Settings →
> Pages → Build and deployment → Source: **GitHub Actions***. Until that is done the
> deploy job fails with a 404 from the Pages API while the test job still passes, and
> the live-demo link above will 404.

Pick any of the 28 test weeks, hover an hour to compare all forecasts, and **click an hour
to see exactly what the model knew when it issued that forecast**: the previous hour's
demand, the same hour yesterday and last week, and the latest weather observation. The
largest under-forecast of each week is ringed, and *Jump to* goes straight to the worst
miss of the test period, or to the hours where weather helped and hurt most. There is a
table view and a dark mode.

## Running it

Requires Python 3.11+.

```bash
pip install -r requirements.txt

python run_pipeline.py     # timeline, audit, tuning, forecasts, every table   (~3 min)
python make_figures.py     # six figures + the replay dataset and demo page
python make_report.py      # regenerates results/RESULTS.md from the CSVs
pytest tests/ -q           # 21 tests
```

`run_pipeline.py` prints a readable report of all twelve stages and writes every table into
[`results/`](results/).

### In Google Colab

Open `notebooks/bike_rental_demand.ipynb` in
[Colab](https://colab.research.google.com/github/Adharsha07/bike-rental-demand-forecast/blob/main/notebooks/bike_rental_demand.ipynb)
and run all cells. The first cell clones this repository and the second fetches `hour.csv`
if it is not already present; everything else runs top to bottom in a couple of minutes.

## Layout

```
bike-rental-demand-forecast/
├── README.md
├── LICENSE
├── requirements.txt
├── run_pipeline.py              end-to-end study, writes results/
├── make_figures.py              figures + replay dataset + demo page
├── make_report.py               results/RESULTS.md from the CSVs
├── data/raw/hour.csv            the dataset, as published by UCI
├── src/bike_demand/
│   ├── config.py                paths, splits, feature groups — one source of truth
│   ├── data.py                  loading and the gap-aware hourly timeline
│   ├── features.py              forecast-time features + the leakage audit
│   ├── models.py                the three forecasts and validation tuning
│   ├── evaluate.py              MAE, breakdowns, day-block bootstrap
│   └── plots.py                 the six figures
├── notebooks/
│   └── bike_rental_demand.ipynb the study as a narrative, Colab-ready
├── demo/replay.html             self-contained interactive replay
├── results/
│   ├── RESULTS.md               full tables
│   ├── figures/                 fig1–fig6
│   └── *.csv, *.json            every number behind the write-up
├── tests/test_pipeline.py       21 tests
└── .github/workflows/          tests on every push; publishes the demo from main
```

## Honest limitations

* **`weathersit` is a four-level category, not rainfall in millimetres.** "Light rain" covers
  a drizzle and a downpour alike. Real precipitation depth would likely help more.
* **This uses a weather *observation*, not a weather *forecast*.** An operator at 08:00 would
  have a short-range forecast for 08:00–09:00, which is strictly more informative than the
  07:00 observation — though the perfect-weather ceiling above suggests the gain would be small.
* **Random forests cannot extrapolate.** No prediction can exceed the largest count seen in
  training, which caps peak forecasts. This is visible in the 2011-only training variant in
  `results/RESULTS.md`.
* **System-wide only.** The question an operator really asks — which docks will run empty —
  needs station-level data.
* **One year of training, one city, one era.** 2011–2012 Washington D.C. predates dockless
  bikes and e-bikes; the demand shape has moved on.

## Licence and attribution

Code in this repository is released under the MIT licence (see `LICENSE`). The dataset is redistributed
under the terms of the UCI Machine Learning Repository and must be cited as above; the
original `Readme.txt` is kept at [`data/raw/UCI_Readme.txt`](data/raw/UCI_Readme.txt).

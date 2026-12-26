# Urban Electricity Consumption Forecasting

**GridCast forecasts electricity demand one hour ahead** across three zones in Tetouan, Morocco. The ensemble reduced test RMSE by **41%** compared with assuming demand stays at its current level. Its mean absolute percentage error was **3.98%**.

[Explore the live GridCast dashboard](https://ianwambaire-urbanelectricityconsumptionforecasting-app-puqyec.streamlit.app/) · [Compare models](#results) · [Run locally](#setup)

![GridCast overview showing the forecast inputs and ensemble approach](docs/screenshots/overview.png)

## Forecast design

A utility planning for the next hour needs to know whether demand will rise or fall. GridCast estimates the combined consumption of all three zones six readings ahead.

- **Data** — The [UCI Power Consumption of Tetouan City dataset](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city) contains 52,416 observations at 10-minute intervals.
- **Inputs** — Weather, calendar features, current demand, demand 10, 30 and 60 minutes earlier, and the mean of the previous six readings.
- **Evaluation** — The first 80% of the prepared series trains the models. The final 20% tests forecasts on later observations. The persistence baseline uses the current reading as its forecast.
- **Ensemble** — The Voting Regressor averages predictions from Random Forest, Gradient Boosting and XGBoost.

## Results

The **Voting Regressor** achieved the best overall performance.

| Model | RMSE | R² | MAPE |
|---|---:|---:|---:|
| Voting Regressor | 3,500.08 | 0.9385 | 3.98% |
| XGBoost | 3,556.94 | 0.9365 | 4.15% |
| Random Forest | 3,642.31 | 0.9334 | 4.21% |
| Gradient Boosting | 3,670.70 | 0.9323 | 4.00% |
| Linear Regression | 4,656.03 | 0.8911 | 4.85% |
| Naive Baseline | 5,935.21 | 0.8231 | 6.46% |

The ensemble also achieved a mean absolute error of **2,442.66**. XGBoost came close, with an RMSE only 1.6% higher. These scores describe a historical test period in one city.

![Model Results comparing six approaches on the same test period](docs/screenshots/models.png)

## Dashboard walkthrough

### Prediction Results

Compare the ensemble forecast against observed demand on the held-out period.

![Prediction Results showing actual and predicted consumption](docs/screenshots/predictions.png)

### Consumption Analysis

Explore peak hours and compare demand patterns across the day.

![Consumption Analysis showing demand patterns and peak hour](docs/screenshots/analysis.png)

### Dataset Explorer

Inspect individual readings, summary statistics and column definitions.

![Dataset Explorer showing the Tetouan data preview](docs/screenshots/dataset.png)

## Project files

- [Feature engineering](src/feature_engineering.py) builds the lag features and one-hour target.
- [Training and evaluation](train_model.py) compares models and exports predictions.
- [Streamlit app](app.py) prepares the data for the [GridCast interface](gridcast.html).

## Setup

```bash
git clone https://github.com/ianwambaire/UrbanElectricityConsumptionForecasting.git
cd UrbanElectricityConsumptionForecasting

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

For Windows:

```bash
.venv\Scripts\activate
```

## Technologies

Python, Pandas, scikit-learn, XGBoost, Plotly and Streamlit.

## Team

- Ian Wambaire
- Sharon Kanyi
- Rurigi Maina
- Kyle Edwin
- DenzelSam Omondi
- Nancy Nduta
- Macklee Gitonga

**Strathmore University — Nairobi, Kenya**

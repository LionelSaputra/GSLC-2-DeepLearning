# Day-Ahead Electricity Demand Forecasting with RNN and LSTM

Forecasting the total electricity demand 24 hours ahead from the previous 3 days of hourly demand, using a Simple RNN and an LSTM, compared against two seasonal baselines.

Notebook (executed in Google Colab): https://colab.research.google.com/drive/1qzXREg1oFR7LRKHcKcHL3gh8YxVw8Ha5

| File | Description |
|---|---|
| `Electricity_Demand_RNN_LSTM.ipynb` | Full notebook (data loading, preprocessing, models, evaluation) |
| `requirements.txt` | Python packages used |

---

## 1. Introduction

Recurrent neural networks (RNNs) read a sequence one step at a time and carry a hidden state forward, so a prediction can depend on what came before. A plain RNN struggles with long sequences because gradients shrink as they are propagated back through many time steps (the vanishing gradient problem). The Long Short-Term Memory (LSTM) network adds a cell state and three gates (forget, input, output) that control what is kept, written and exposed at each step, which makes longer dependencies easier to learn.

This project applies both architectures to a real forecasting task and asks:

1. Do RNN-based models beat simple seasonal rules on real demand data?
2. Does the LSTM's gating give a measurable advantage over a Simple RNN?
3. Do the models overfit?

## 2. Case Description

**Problem.** Electricity cannot be stored cheaply at scale, so a utility has to buy or generate roughly what its customers will consume. A day-ahead demand forecast is used to plan generation and purchases for the next day. A forecast that is a few percent too low or too high translates directly into extra cost or supply risk.

**Task.** Given the last 72 hourly values of total demand (plus the hour of day and day of week), predict the total demand 24 hours after the last observation. This is a single-step regression problem.

**Approach.**

- Baseline 1, *same hour yesterday*: the forecast equals the demand at the same hour on the previous day.
- Baseline 2, *same hour last week*: the forecast equals the demand at the same hour one week earlier.
- Simple RNN and LSTM with identical layouts, so that the only difference is the recurrent cell.

## 3. Data Description

**Source.** UCI Machine Learning Repository, *ElectricityLoadDiagrams20112014* (dataset 321): https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014

The dataset contains the electricity consumption of 370 customers in Portugal, recorded every 15 minutes from 1 January 2011 to 1 January 2015 (140,256 rows x 370 columns, values in kW). Timestamps are in Portuguese local time.

**Building the series.**

- All 370 customers are summed into one demand curve, averaged per hour and converted to MW.
- Many customers only started in 2011 (their earlier values are zero), so only 2012 to 2014 is used: 26,304 hourly values.
- The hour lost to the daylight-saving change in spring appears as a zero and is treated as a gap and interpolated.

**Features (5 per hour).**

| Feature | Description |
|---|---|
| `load` | Total demand (MW), the target series |
| `hour_sin`, `hour_cos` | Hour of day on a circle, so 23:00 is close to 00:00 |
| `dow_sin`, `dow_cos` | Day of week on a circle |

**Split and scaling.** Chronological 70% / 15% / 15%, never shuffled. Standardization uses the training part only. Each sample is a window of 72 hours, and the target is the demand 24 hours after the window.

| Split | Windows | Approximate period (target time) |
|---|---|---|
| Train | 18,317 | 2012 to early 2014 |
| Validation | 3,850 | early 2014 to July 2014 |
| Test | 3,852 | 24 Jul 2014 to 31 Dec 2014 |

## 4. Performance Analysis

### 4.1 Model setup

- Architecture: `SimpleRNN` or `LSTM` (64 units), Dropout 0.2, Dense(32, ReLU), Dense(1).
- Loss: MSE on the standardized target. Optimizer: Adam (learning rate 1e-3, gradient clipping at norm 1.0).
- Training: up to 40 epochs, batch size 128, early stopping (patience 6, best weights restored), learning rate halved when validation loss stalls.
- Metrics: MAE and RMSE (MW), MAPE (%) and R².

### 4.2 Training and overfitting check

| Model | Epochs run | Best epoch | Train loss | Val loss | Gap (val - train) |
|---|---|---|---|---|---|
| SimpleRNN | 11 | 5 | 0.0327 | 0.0152 | -0.0175 |
| LSTM | 20 | 14 | 0.0243 | 0.0138 | -0.0105 |

There is no overfitting. Both validation curves flatten and stay below the training curves, and early stopping ended training with the best weights restored. Validation loss being lower than training loss is expected here: dropout is active only during training, and the validation months (spring) are calmer and easier to predict than the full training history.

### 4.3 Test results (MW)

| Model | MAE | RMSE | MAPE (%) | R² |
|---|---|---|---|---|
| Same hour yesterday | 8.752 | 15.105 | 3.946 | 0.970 |
| Same hour last week | 12.892 | 19.979 | 5.328 | 0.947 |
| SimpleRNN | 9.097 | 13.750 | 4.221 | 0.975 |
| **LSTM** | **7.721** | **12.650** | **3.415** | **0.979** |

Compared with the best baseline (same hour yesterday), the LSTM lowers MAE by about 12% (8.75 to 7.72 MW), RMSE by about 16% (15.11 to 12.65 MW) and MAPE from 3.95% to 3.42%. Compared with the weekly baseline, RMSE drops by about 37%.

### 4.4 Error by day type (MAPE, %)

| Day type | Same hour last week | SimpleRNN | LSTM |
|---|---|---|---|
| Weekday | 5.57 | 4.39 | 3.63 |
| Weekend | 4.74 | 3.80 | 2.88 |

### 4.5 Discussion

- Electricity demand has a strong daily and weekly rhythm, so even the naive "same hour yesterday" rule reaches R² = 0.97. This is why R² looks high for every model, and why the more informative numbers are the error reductions over that baseline.
- The LSTM is the best model on every metric. Its forecast follows the daily shape and also corrects it using the last three days, for example when demand is trending up or down or when the day type changes.
- The Simple RNN reduces RMSE compared with the baseline but its MAE is slightly worse than "same hour yesterday" (9.10 vs 8.75 MW). The LSTM's gates give it a clearer advantage on this 72-step input.
- Both models are more accurate on weekends than on weekdays, because weekend demand is lower and more regular.
- Limitations: the series is an aggregate of 370 customers, which is much smoother than the demand of a single household. No holiday or weather features were used, so public holidays and temperature-driven peaks are not explained. Results come from one random seed, and the number of customers grows over the period, which shifts the level of the series slightly. Natural extensions are adding temperature and a holiday flag, using several seeds, and forecasting a full 24-hour profile instead of a single hour.

## 5. Coding

The complete code is in [`Electricity_Demand_RNN_LSTM.ipynb`](Electricity_Demand_RNN_LSTM.ipynb). Outline:

1. **Load the data**: download the UCI archive and read `LD2011_2014.txt` (semicolon-separated, comma as decimal mark).
2. **Build one hourly series**: sum the customers, resample to hourly means in MW, keep 2012 to 2014, interpolate the daylight-saving zero, add hour and day-of-week sine/cosine features.
3. **Split**: 70/15/15 chronological split, training-only standardization, windows of 72 hours with a 24-hour horizon.
4. **Baselines**: same hour yesterday and same hour last week, plus the `score()` function (MAE, RMSE, MAPE, R²).
5. **Models**: `build()` creates a SimpleRNN or LSTM model; both are trained with early stopping and their loss curves are plotted.
6. **Evaluation**: test metrics, a plot of the first test week, actual vs predicted scatter, and error by weekday and weekend.

Core model definition:

```python
def build(kind, units=64, dropout=0.2):
    cell = layers.LSTM if kind == "lstm" else layers.SimpleRNN
    model = keras.Sequential([
        keras.Input(shape=(LOOKBACK, X_train.shape[2])),
        cell(units), layers.Dropout(dropout),
        layers.Dense(32, activation="relu"), layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0), loss="mse")
    return model
```

**Run it.** Open the notebook in Google Colab and choose Runtime > Run all. The download is about 250 MB and the whole run takes roughly 7 to 8 minutes on the free CPU runtime. To run locally: `pip install -r requirements.txt`, then open the notebook in Jupyter.

## References

- Trindade, A. (2015). *ElectricityLoadDiagrams20112014*. UCI Machine Learning Repository. https://doi.org/10.24432/C58C86
- Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735-1780.
- Pascanu, R., Mikolov, T. and Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML*.

# PM2.5 Forecasting in Beijing with RNN and LSTM

Forecasting the PM2.5 concentration six hours ahead from the previous 24 hours of air-quality and weather readings, using a Simple RNN and an LSTM, compared against a naive baseline.

Notebook (executed in Google Colab): https://colab.research.google.com/drive/1Ot_Irz6acZ-bDyrMKlcusjhj1yTBqd4z

Contents of this repository:

| File | Description |
|---|---|
| `Beijing_PM25_RNN_LSTM.ipynb` | Full notebook (data loading, preprocessing, models, evaluation) |
| `requirements.txt` | Python packages used |

---

## 1. Introduction

Recurrent neural networks (RNNs) process a sequence one step at a time and carry a hidden state forward, so the prediction at a given step can depend on what was seen before. A plain RNN has difficulty learning long-range dependencies because gradients shrink as they are propagated back through many time steps (the vanishing gradient problem). The Long Short-Term Memory (LSTM) network addresses this with a cell state and three gates (forget, input and output) that control what is kept, added and exposed at each step.

This project applies both architectures to a real forecasting task and answers three questions:

1. Do RNN-based models beat a naive baseline on real, noisy sensor data?
2. Does the LSTM's gating give a measurable advantage over a Simple RNN?
3. How much do the models overfit, and does stronger regularization help?

## 2. Case Description

**Problem.** Fine particulate matter (PM2.5) is one of the main air-pollution health risks in Beijing. Concentrations can change several-fold within a day, depending on wind, temperature and humidity. A forecast a few hours ahead lets people and authorities act before a bad air period arrives (for example, adjusting outdoor activity or issuing warnings).

**Task.** Given the last 24 hourly observations at one monitoring station, predict the PM2.5 value 6 hours after the last observation (a regression problem, single-step, multi-variable input).

**Approach.**

- Baseline: persistence, which assumes the PM2.5 in 6 hours equals the current value. A model is only useful if it beats this.
- Simple RNN and LSTM, each trained in two settings: a base setting (64 units, dropout 0.2) and a more regularized one (32 units, dropout 0.4).
- The setting for each architecture is chosen on validation loss only; the test set is used once at the end.

## 3. Data Description

**Source.** UCI Machine Learning Repository, *Beijing Multi-Site Air-Quality Data* (dataset 501): https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data

The dataset contains hourly measurements from 12 national air-quality monitoring stations in Beijing, from 1 March 2013 to 28 February 2017, together with meteorological data from the nearest weather station. This project uses the **Aotizhongxin** station (35,064 hourly rows).

**Variables used (11 raw + 4 derived = 15 features).**

| Group | Variables |
|---|---|
| Pollutants | PM2.5 (target), PM10, SO2, NO2, CO, O3 |
| Weather | TEMP, PRES, DEWP, RAIN, WSPM (wind speed) |
| Time (derived) | hour of day and month of year, each encoded as sine and cosine so that 23:00 is close to 00:00 and December is close to January |

Wind direction is not used, to keep the input numeric and simple.

**Preprocessing.**

- Missing values are filled by time interpolation (gaps up to 24 hours), then forward/backward fill for the remainder.
- Chronological split, never shuffled: 70% train, 15% validation, 15% test.
- Each feature is standardized with the mean and standard deviation of the training part only, so no information from the future leaks into training.
- Sliding windows: input shape `(24 hours, 15 features)`, target = PM2.5 at 6 hours after the window.

| Split | Windows |
|---|---|
| Train | 24,515 |
| Validation | 5,230 |
| Test | 5,232 |

## 4. Performance Analysis

### 4.1 Model setup

- Architecture: `SimpleRNN` or `LSTM` layer, then Dropout, Dense(32, ReLU), Dense(1).
- Loss: MSE on the standardized target. Optimizer: Adam (learning rate 1e-3, gradient clipping at norm 1.0).
- Training: up to 40 epochs, batch size 128, early stopping (patience 6, best weights restored), learning rate halved when validation loss stalls.
- Metrics (µg/m³): MAE, RMSE and R².

### 4.2 Overfitting check (validation, MSE on standardized target)

| Model | Setting | Train loss | Val loss | Gap (val − train) |
|---|---|---|---|---|
| SimpleRNN | base (64 units, dropout 0.2) | 0.342 | 0.465 | 0.123 |
| SimpleRNN | regularized (32 units, dropout 0.4) | 0.360 | **0.448** | **0.088** |
| LSTM | base (64 units, dropout 0.2) | 0.273 | 0.465 | 0.192 |
| LSTM | regularized (32 units, dropout 0.4) | 0.350 | **0.455** | **0.105** |

The base models overfit: training loss keeps decreasing while validation loss stops improving, and for the base LSTM it rises again after about epoch 7 (training loss falls to about 0.18 while validation loss climbs to about 0.53). The regularized models have a smaller train-validation gap and lower validation loss, so they were selected for both architectures. Neither model underfits: both clearly beat the baseline.

### 4.3 Test results (µg/m³, `*` = selected on validation loss)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Persistence (baseline) | 35.92 | 61.83 | 0.559 |
| SimpleRNN, base | 33.33 | 54.74 | 0.655 |
| SimpleRNN, regularized * | 34.12 | 54.67 | 0.655 |
| LSTM, base | 35.85 | 58.75 | 0.602 |
| **LSTM, regularized *** | 34.35 | **54.43** | **0.658** |

Compared with persistence, the selected LSTM lowers RMSE by about 12% (61.83 to 54.43) and raises R² from 0.559 to 0.658.

### 4.4 Error by pollution level (MAE, µg/m³)

| Actual PM2.5 | Persistence | SimpleRNN | LSTM |
|---|---|---|---|
| ≤ 35 (clean) | 22.3 | 27.4 | 28.3 |
| 36 – 75 | 31.0 | 22.6 | 20.7 |
| 76 – 150 | 38.7 | 30.0 | 31.3 |
| > 150 (heavily polluted) | 66.1 | 63.7 | 63.6 |

### 4.5 Discussion

- Both recurrent models are better than the naive baseline, which shows that the previous 24 hours of pollutants and weather carry useful information beyond the current PM2.5 value.
- Regularization matters most for the LSTM, which has more parameters and overfit more (validation RMSE improved from 58.75 to 54.43). For the Simple RNN it mainly narrowed the train-validation gap; test RMSE and R² were essentially unchanged.
- The LSTM and the Simple RNN end up very close (RMSE 54.43 vs 54.67). With a 24-step window the vanishing-gradient problem is not severe, so the LSTM's gates give little advantage here. The difference is within what could change with another random seed, so it should not be read as a clear win for either model.
- The models help most at moderate pollution (36–150 µg/m³). They are weaker at the extremes: persistence is better when the air is already clean (≤ 35), and for heavily polluted periods (> 150) the error stays high (about 64 µg/m³) because sudden pollution episodes depend on wind and regional transport that a single station cannot fully capture.
- Limitations: only one station, one random seed, no wind direction, and a single 6-hour horizon. Natural extensions are multi-station input, wind direction as a feature, several seeds with averaged results, and other horizons.

## 5. Coding

The complete code is in [`Beijing_PM25_RNN_LSTM.ipynb`](Beijing_PM25_RNN_LSTM.ipynb). Outline:

1. **Load the data**: download the UCI archive (a zip inside a zip), read the Aotizhongxin CSV and build a datetime index.
2. **Clean and build features**: interpolate gaps, add hour/month sine-cosine features, plot the series and the monthly average.
3. **Split**: 70/15/15 chronological split, training-only standardization, sliding windows of 24 hours with a 6-hour horizon.
4. **Baseline**: persistence forecast and the `score()` function (MAE, RMSE, R²).
5. **Models**: `build()` creates a SimpleRNN or LSTM model; a loop trains both architectures in both settings and records the train/validation loss.
6. **Evaluation**: select the setting by validation loss, report test metrics, plot predictions and the error by pollution level.

Core model definition:

```python
def build(kind, units, dropout):
    cell = layers.LSTM if kind == "lstm" else layers.SimpleRNN
    model = keras.Sequential([
        keras.Input(shape=(LOOKBACK, X_train.shape[2])),
        cell(units), layers.Dropout(dropout),
        layers.Dense(32, activation="relu"), layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0), loss="mse")
    return model
```

**Run it.** Open the notebook in Google Colab and choose Runtime > Run all (about 5 minutes on the free CPU runtime). To run locally: `pip install -r requirements.txt`, then open the notebook in Jupyter.

## References

- Chen, S. (2019). *Beijing Multi-Site Air-Quality Data*. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G
- Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
- Pascanu, R., Mikolov, T. and Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML*.

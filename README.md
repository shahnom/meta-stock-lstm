# mini project
i tried to forecast META's stock with an LSTM and found that **price direction isn't predictable from past prices, and volatility is only weakly predictable.**

> educational project, not financial advice

**resources:** stock price prediction in python with pytorch (NeuralNine), claude

## notebooks
- `01_price_prediction_lstm.ipynb`
- `02_volatility_prediction.ipynb`

## notebook 1: price prediction

fixes:

- fit the scaler on training data only (it was leaking the test period)
- plotted real dollars instead of scaled values, with correct dates
- predicted log returns instead of price levels
- added baselines: "tomorrow = today" and "predict zero return"


| metric (test set) | lstm | baseline |
|---|---|---|
| price rmse | $20.79 | $17.14 (naive) |
| return rmse | 0.0333 | 0.0268 (predict zero) |
| directional accuracy | 53.4% | ~50% (up days: 50.3%) |
| correlation with actual returns | -0.03 | n/a |

the predicted line hugs the naive line, so the model mostly copies yesterday's price. the biggest errors ($70 to $85) land on earnings and news gaps. with ~294 test days, 53.4% directional accuracy is within noise of a coin flip.

## notebook 2: volatility prediction

- predicted next-day |log return| (volatility) and turned it into a price range instead of a price line
- the lstm beats "yesterday," but so does any smooth average, and it only ties the 29-day average
- the predicted band (roughly ±1σ) covers about **66%** of days, against a 68% target, so it's calibrated on average
- the band is nearly constant in width: it gives the typical size of a daily move, not a warning before a big one


| metric (test set) | lstm | yesterday | 29-day avg |
|---|---|---|---|
| rmse | 0.01935 | 0.02673 | 0.01941 |
| correlation | 0.048 | 0.021 | 0.032 |

## takeaways
1. a good-looking prediction plot can hide a model that has learned nothing; always compare against a baseline
2. daily price direction from past prices is close to unpredictable
3. single-day volatility is dominated by earnings and news shocks that past returns can't see

## limitations and next steps
- only past returns are used as input
- next steps: an earnings-date flag, VIX, and a smoothed 5-day volatility target
- results vary slightly between runs because of random initialization (coverage was 65.6% to 66.3%)

## setup
```bash
pip install -r requirements.txt
```





data comes from `yfinance` (META, from 2021-01-01, downloaded december 2026). results may change if you re-download.

And requirements.txt

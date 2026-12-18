# Commodity Storage Contract and Forward Pricer

A tool that forecasts seasonal natural gas prices, values a gas storage contract against its real operating constraints, and compares that long-term storage profit with a shorter-term forward position.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DaniyalK03/Commodity-Storage-Contract-and-Forward-Pricer/blob/main/CommodityStorage.ipynb)

Slides: [Commodity_Storage_Slides.pdf](Commodity_Storage_Slides.pdf)

## The problem

Energy suppliers and traders constantly choose between three options: sell gas now, store it, or lock in a forward price. Prices are volatile and seasonal, and storage carries injection and withdrawal rates, volume limits, transport fees and monthly upkeep costs. The decision therefore needs a price forecast and a model of the contract that holds the gas.

## What it does

1. **Forecasts prices.** Fits a seasonal regression and an MLP neural network to monthly US natural gas prices and compares them on a hold-out period.
2. **Values a storage contract.** Takes injection and withdrawal dates and prices each event at the forecast price, applying capacity limits and all fees.
3. **Compares storage against a forward.** Builds a forward price using cost of carry and convenience yield, then compares the forward's net spread with the storage contract's profit.

## 1. Price forecasting

**Data:** monthly US natural gas prices, Oct 2020 – Sep 2024, from the J.P. Morgan Quantitative Research job simulation. It is an illustrative dataset, not live market data. The last ten months (Jan–Oct 2024) are held out for testing.

**Regression:** a linear trend plus two seasonal harmonics:

$$\hat{P}_t = \beta_0 + \beta_1 t + \beta_2 \sin(\omega_1 t) + \beta_3 \cos(\omega_1 t) + \beta_4 \sin(\omega_2 t) + \beta_5 \cos(\omega_2 t)$$

**MLP neural network:** feed-forward, two hidden layers (64, 32), ReLU activation, Adam optimiser, scaled inputs. Included as a quick contrast to the regression.

**Hold-out results:**

| Model | R² |
| --- | --- |
| Trend + seasonal regression | 0.81 |
| MLP neural network (64, 32) | -4.98 |

The regression tracks the hold-out period well. The MLP needs more data and tuning than a 48-point monthly series allows, whereas the regression works well with simple features and small datasets. The regression is therefore used for forecasting, including a 12-month forward projection beyond the data.

## 2. Storage contract valuation

`price_contract_simple` values a contract from a set injection and withdrawal schedule:

| Input | Meaning |
| --- | --- |
| `in_dates`, `out_dates` | Injection and withdrawal dates |
| `qty_per_event` | Volume moved on each event |
| `max_storage_volume` | Capacity; an event that would breach it is rejected |
| `inj_wdr_fee_per_unit` | Injection / withdrawal fee, $ per MMBtu |
| `transport_fee_inj`, `transport_fee_wdr` | Transport fee per injection / withdrawal |
| `storage_cost_monthly` | Upkeep cost per month of storage |
| `price_fn` | Price source, e.g. the fitted regression (`estimate_price`) for on-the-fly pricing |

- **Injection:** buying cost at the forecast price, plus injection fees and transport.
- **Withdrawal:** selling proceeds at the forecast price, minus withdrawal fees and transport.
- **Contract value = withdrawal proceeds − injection cost − storage cost** (undiscounted).

**Worked example:** inject 500,000 MMBtu on 2024-06-30 and 2024-07-31, withdraw 500,000 on 2024-12-31 and 2025-01-31, with a 1,000,000 capacity, a $100,000 monthly storage cost and fees of $0.01 per MMBtu plus $50,000 transport per event:

| Item | Value |
| --- | --- |
| Buy cost (incl. injection fees and transport) | $11,675,000 |
| Sell cash (net of withdrawal fees and transport) | $12,995,000 |
| Storage cost (8 months) | $800,000 |
| **Total contract value** | **$520,000** |

## 3. Forward pricing link

Would a short-term forward beat a long-term injection and withdrawal schedule? The forward price uses cost of carry (the cost of storing gas until maturity) and convenience yield (the value of having gas available now):

$$F_0(T) = S_0 \, e^{(r + u - y)T}$$

$$\text{Net Spread} = F_0(T) - S_0 - \text{(all fees)}$$

The net spread is then compared with the storage contract's profit over the same period, after the same logistics costs.

## Running it

Click the Colab badge above, or open `CommodityStorage.ipynb` in Jupyter. Built with Python (pandas, NumPy, scikit-learn, Matplotlib).

## Limitations and next steps

- One price series with about four years of monthly data; the forecast is deterministic and has no uncertainty band.
- Contracts are valued on a fixed schedule, so the schedule is not yet optimised and contract value is undiscounted.
- Possible extensions: optimise injection and withdrawal timing, add Monte Carlo price paths to value the contract's optionality, use a real forward curve, and test the forecasts with rolling-origin backtests.

## Author

Daniyal Khan, MSci Physics (UCL) · [GitHub](https://github.com/DaniyalK03)

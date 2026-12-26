# Hourly flood forecasting with rainfall assimilation

[Project](../README.md) · [Daily models](daily.md) · [Data and attribution](../data/hourly/SOURCES.md) · [Source code](../gammaconv/hourly/) · [Figures](figures/README.md) · [Reproduce](#reproduce-the-experiment)

**Additional analyses in the project overview** · [Complete hourly record](../README.md#observations-and-forecasts) · [Changes in routing](../README.md#rainfall-assimilation) · [Forecast errors by lead](../README.md#forecast-accuracy-by-lead) · [Paired +3 h peaks](../README.md#peak-magnitude-and-timing)

**Does rainfall feedback improve a three-hour forecast?** At Little Sugar Creek, updating rainfall and routing reduced discharge RMSE at +3 h from **8.71 to 8.21 m³/s**. Peak timing improved by 0.21 h on average, while errors in sampled peak magnitudes increased by 4.28 percentage points. The distinction matters for flood warnings. This study extends the daily GammaConv-Net model to hourly forecasting.

[![Measured flows and forecasts over the full quarter, with a separate comparison at the last lead](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_leads.png)](figures/hourly_leads.png)

*Figure 1. July–September 2024. The continuous forecast combines the three leads from each issue. The lower panels isolate forecasts issued three hours before their target.*

## Public observations and archived forecasts

The [Archdale record](../data/hourly/archdale.csv) pairs hourly discharge from [USGS 02146507](https://waterdata.usgs.gov/monitoring-location/USGS-02146507/) in Charlotte, North Carolina, with rainfall from four gauges and their nearest [NOAA HRRR](https://registry.opendata.aws/noaa-hrrr-pds/) cells. The reported drainage area is 110.3 km². All 5,832 hours have a discharge and a gauge rainfall estimate. The [data guide](../data/hourly/README.md) identifies the 10 hours with partial flow sampling, 11 hours with three complete rain gauges, and one delayed forecast cycle.

| Period in 2024 | Hours | Floods | Use of rainfall |
| --- | ---: | ---: | --- |
| February–April | 2,160 | 10 | Observed rainfall for all training leads |
| May–June | 1,464 | 7 | Archived forecasts for checkpoint selection and paired observations for error covariance |
| July–September | 2,208 | 14 | Sequential replay with the network weights frozen |

Times are UTC interval ends. The first validation issue is 1 May at 00:00 and the first test issue is 1 July at 00:00. The 3,672 paired forecast hours cover 1,224 three-hour blocks. In a normal cycle the weather model initializes three hours before the hydrologic issue, so HRRR leads 4–6 supply hydrologic leads 1–3. Weather coverage refreshes every three hours in both runs. [Archive timing, extraction and citations](../data/hourly/README.md#archived-rainfall-forecasts).

<details>
<summary>Gauge network and forecast grid</summary>

[![Archdale stream gauge, four rain gauges, grid cells and the NLDI outline](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_sites.png)](figures/hourly_sites.png)

*The NLDI outline includes the local catchment containing the stream gauge. The four gauges and forecast cells each receive equal weight when complete.*

</details>

## From measurement to forecast

[![Flow and rainfall inputs, model pathways and the rainfall-driven ensemble update at 12 UTC on 8 August](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_architecture.png)](figures/hourly_architecture.png)

*Figure 2. A worked issue at 12:00 UTC. Panel d compares the measured rainfall ending at 10, 11 and 12 UTC with rainfall supplied at 09:00. The resulting kernel feeds panel b. The curve in panel c shows the three values issued at noon.*

The [hourly network](../gammaconv/hourly/model.py) uses one Gamma response. An LSTM and recent flow changes describe the rising or receding limb. Rainfall features and routed rainfall contribute to a residual prediction relative to the latest observed flow. Each issue produces all leads together. The readout can use the complete rainfall forecast available at issue time. The routing calculation uses only rainfall through each respective target.

[![How the 30-hour window advances as a completed forecast block is replaced by observations](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_protocol.png)](figures/hourly_protocol.png)

*Figure 3. The one-hour model advances by one hour. The three-hour model advances by three hours. In each case, the next history contains 30 observed rain–flow pairs. No observation from inside a block changes an already issued forecast.*

### Two updates with different roles

1. **Adjust the rainfall input.** From training rainfall, estimate the lag-one correlation $\rho=0.4864$ and the largest hourly depth $P_{\max}=11.2395$ mm. For each lead $k$, combine the latest gauge depth $P_t$ and the archived forecast $F_{t,k}$. The gauge weight decreases from 0.486 at +1 h to 0.115 at +3 h. Only the weather forecast is capped.

$$
\widetilde P_{t,k}=\rho^k P_t+(1-\rho^k)\min(F_{t,k},P_{\max}).
$$

2. **Update the Gamma response.** Compare measured rain in the last completed block with the unadjusted forecast for that same block. A 64-member ensemble square-root filter updates the log offsets of shape $\alpha$ and rate $\beta$. The [implementation](../gammaconv/hourly/assimilation.py) uses a routed rainfall proxy. Rainfall alone cannot identify the physical parameters of a catchment. Discharge enters the next observed history, with no direct discharge correction.

<details>
<summary>Kernel, empirical covariance and serial ensemble update</summary>

For hourly lags $j=0,\ldots,29$, normalize the following weights to sum to one.

$$
w_j\propto(j+0.5)^{\alpha-1}\exp[-\beta(j+0.5)].
$$

The [run record](figure_data/hourly_run.json) gives a trained three-hour kernel with $\alpha_0=3.900$ and $\beta_0=1.253$ h⁻¹. Set $\alpha=\alpha_0\exp(z_1)$ and $\beta=\beta_0\exp(z_2)$. The state evolves between issues with retention $0.98^H$ and centered noise of standard deviation $0.02\sqrt H$ for block length $H$. Initial spread is 0.04. The forecast uses the ensemble mean of the log offsets. For almost dry blocks with combined measured and issued rain at most 0.2 mm, only the state evolution applies.

Let $C$ be the sample covariance of measured minus forecast rainfall across the validation blocks, with one coordinate per lead. Let $G$ be the lower triangular convolution matrix of the trained kernel. The filter whitens routed differences with the Cholesky factor of

$$
R=G C G^\mathsf{T}+(0.05\,\mathrm{mm})^2 I .
$$

The reference response routes measured rainfall using the trained kernel. Each ensemble member routes the previous raw forecast with its perturbed kernel. Both responses use the same observed history before the block. Serial deterministic updates use their cross-covariance with the log offsets, following the square-root approach of [Whitaker and Hamill (2002)](https://journals.ametsoc.org/view/journals/mwre/130/7/1520-0493_2002_130_1913_edawpo_2.0.co_2.xml). The ensemble represents routing uncertainty. Every rainfall forecast comes from the weather archive.

</details>

## Test results

### Fixed forecast leads

At +3 h, each model has the same 736 target hours. The observed and predicted maxima for each flood are both sampled at these hours. A peak between samples can be missed. The +1 h rows use the separate model issued every hour.

| Lead | Treatment | NSE ↑ | RMSE (m³/s) ↓ | Peak MAPE (%) ↓ | Peak-time MAE (h) ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| +1 h | Fixed | 0.9323 | 4.28 | 9.15 | 0.71 |
| +1 h | Joint | 0.9324 | 4.27 | 9.17 | 0.71 |
| +3 h | Persistence | 0.4785 | 11.73 | 0.00 | 3.00 |
| +3 h | Fixed | 0.7126 | 8.71 | 26.39 | 1.93 |
| +3 h | Capped weather forecast | 0.7073 | 8.79 | 27.63 | 1.93 |
| +3 h | Rainfall blend only | 0.7440 | 8.22 | 31.28 | 1.71 |
| +3 h | α and β only | 0.7135 | 8.70 | 25.78 | 1.93 |
| +3 h | Joint | **0.7448** | **8.21** | 30.67 | **1.71** |

The rainfall blend accounts for most of the gain in NSE. Updating α and β alone gives the smallest +3 h peak magnitude error among the GammaConv-Net treatments. Persistence copies the most recent observed discharge. Its peak can match exactly one issue late, which explains its zero magnitude error and three-hour timing error here. [Full scores](figure_data/hourly_scores.csv).

### Every test flood

[![Fourteen event hydrographs aligned to observed peak time and a comparison of their maxima](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_events.png)](figures/hourly_events.png)

*Figure 4. Joint forecasts for all 14 events in chronological order. The time above each panel is the first observed maximum. Hollow circles in a–n mark +3 h targets. Panel o compares maxima of the complete hourly series on logarithmic axes. [Vector version](figures/hourly_events.pdf) · [Event records](figure_data/hourly_events.csv).*

The [event rule](../gammaconv/hourly/metrics.py) uses observed rainfall of at least 0.25 mm/h to mark wet hours. Split groups when wet hours are more than six hours apart. Require at least 2 mm between the first and last wet hour, extend each group two hours before and ten hours after, then merge overlapping windows. Retain variable-flow events reaching the training 95th percentile of 4.608 m³/s. Apply the rule separately inside each period. A storm crossing 1 July contributes to the continuous metrics. Its test-period rainfall falls below the 2 mm event threshold.

**Peak magnitude and discharge at peak time answer different questions.** In the combined +1, +2 and +3 h series, joint updating changed NSE from 0.8251 to 0.8391. At the actual peak hours, percentage error averaged 39.95% for the fixed model and 36.50% for the joint model. Comparing each curve's own maximum instead gives 14.80% and 16.68%, respectively. Mean absolute timing error stayed at 0.93 h. In seven joint forecasts the issue producing the event maximum occurred at or after the observed peak.

[![Observed and forecast rainfall, predicted flow and the two Gamma parameters during the largest flood](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_event.png)](figures/hourly_event.png)

*Figure 5. Event E09 on 8 August. At noon the joint forecast for 15:00 was 123.55 m³/s, against 189.75 observed. The fixed forecast was 112.93 m³/s. The joint maximum of 186.88 m³/s at 16:00 came from the next issue, after the 15:00 measurement.*

### Rainfall uncertainty and robustness

[![Distribution of hourly rainfall errors, cumulative depth and all paired changes in peak error](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_uncertainty.png)](figures/hourly_uncertainty.png)

*Figure 6. Across the three-hour replay, the blend reduced hourly rain RMSE from 1.704 to 1.313 mm. Total depth remained low at 430.8 mm, compared with 428.0 mm from HRRR and 554.2 mm measured. The right panel shows joint minus fixed absolute peak error for the combined hourly series.*

The [rainfall statistics](figure_data/hourly_rain_errors.csv) include wet-hour errors and event detection by lead. Discrepancies combine weather error with differences between grid cells and gauges. The [paired resampling](figure_data/hourly_paired.csv) uses 10,000 samples of 14 events. Peak magnitude error decreased in six and increased in eight. The mean difference was +1.88 percentage points, with a descriptive 95% interval of −1.62 to +6.05. Across [three seeds](figure_data/hourly_seeds.csv), joint +3 h NSE ranged from 0.7446 to 0.7449. This checks sensitivity to initialization only.

<details>
<summary>All control runs and training choices</summary>

[![Flow efficiency and peak errors across persistence and five treatments](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_skill.png)](figures/hourly_skill.png)

*Figure 7. All leads combined. The five network treatments share weights within each horizon. Only the forcing and the routing offsets vary.*

The [training procedure](../gammaconv/hourly/fit.py) fits 2,130 one-hour and 2,128 three-hour windows, with separate ridge-initialized networks. The event loss uses non-overlapping forecasts, with relative peak height, soft peak time and shape weighted 45%, 45% and 10%. A separate pointwise loss covers all training windows. Epoch selection uses relative validation peak MAPE, peak-time MAE and RMSE in the same proportions. The default run selected epochs 10 and 6 out of a possible 80.

The initial Gamma mean of three hours and shape of four were chosen in validation pilots. A preliminary regression correction strongly attenuated accumulated rainfall. After inspecting that replay we compared two observation blends on validation alone. The lag-one blend performed better on validation peak magnitude and flow RMSE. We then repeated the same test period with this blend. Treat the comparison as exploratory. Prospective evaluation needs another season or catchment. Approved gauge values are assumed available at each hour end, and weather object timestamps approximate publication time. Sensor latency and revisions remain untested.

</details>

### Paired uncertainty in peak scores

The [summary table](../README.md#uncertainty-in-flood-scores) uses the same event IDs for both models. The code below reproduces the mean changes and the 2.5th and 97.5th percentiles from the published [event table](figure_data/hourly_events.csv). Empty prefixes refer to the combined three-lead series. The `endpoint_` prefix restricts both hydrographs to +3 h. Each resample draws whole floods, keeping the two forecasts for a given flood together.

```python
import numpy as np
import pandas as pd

events = pd.read_csv("docs/figure_data/hourly_events.csv").query("horizon == 3")
for prefix in ("endpoint_", ""):
    for metric in ("peak_error_pct", "time_error_h"):
        field = prefix + metric
        errors = events.pivot(index="event", columns="model", values=field).abs()
        delta = (errors["joint"] - errors["fixed"]).to_numpy()
        draws = np.random.default_rng(42).choice(delta, size=(10_000, len(delta)))
        bounds = np.quantile(draws.mean(axis=1), [0.025, 0.975])
        print(field, round(delta.mean(), 2), bounds.round(2))
```

The intervals describe the sensitivity of mean errors to the observed event mix. Storms in one season can share weather patterns, so this calculation alone cannot establish transfer to a different season, gauge or basin.

## Reproduce the experiment

After [installation](../README.md#reproduce-the-experiments), run these commands from the repository root.

```bash
python -m gammaconv hourly --out runs/hourly
python examples/hourly_sensitivity.py
python examples/make_figures.py --all
```

The first command writes `h1.pt`, `h3.pt`, `run.json` and five CSV files to `runs/hourly/`. The second runs seeds 17, 42 and 99 under `runs/sensitivity/`. The figure command reads the [archived tables](figure_data/README.md). It leaves new training runs separate. The reference run used Python 3.11, PyTorch 2.5.1, NumPy 2.4.6, pandas 2.2.3 and Matplotlib 3.10.0 on CPU. Numerical results can vary slightly across builds.

For a different catchment, supply `--data`, `--validation` and `--test`. Use the [input columns and units](../data/hourly/README.md#how-to-read-a-row), continuous hourly UTC records and full three-hour blocks. The code checks run and availability times before training. Reassess the storm threshold, lead schedule and rainfall coverage for the new basin.

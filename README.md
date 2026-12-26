# GammaConv-Net

**Rainfall–runoff modeling from daily records to hourly flood forecasts**

**Daily** · [Model principles](#model-structure) · [Paper results](#paper-results) · [Validation hydrographs](#daily-validation-example) · [Learned kernels](#learned-rainfall-responses)

**Hourly** · [Model principles](#hourly-model-and-training) · [Data assimilation](#rainfall-assimilation) · [Forecast results](#forecast-accuracy-by-lead) · [14 floods](#individual-floods) · [Uncertainty quantification](#rainfall-uncertainty)

**Resources** · [Data and sources](data/README.md) · [Reproduce](#reproduce-the-experiments) · [Figure files](docs/figures/README.md) · [Download ZIP](https://github.com/shawny1b0609/gammaConv-net/archive/refs/heads/main.zip)

GammaConv-Net learns how a catchment responds to rainfall. A Gamma kernel distributes the response over time, while a neural network combines rainfall features with the recent discharge history. The [published study](https://doi.org/10.14042/j.cnki.32.1309.2026.04.002) asks how well the model works with short daily records. The [hourly extension](docs/hourly.md) asks how new rainfall observations change the next flood forecast.

[![Rainfall and discharge around the largest measured daily and hourly peaks, alongside model efficiency by sample size and forecast lead](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/overview.png)](docs/figures/overview.png)

**Figure 1 · Two time scales.** The left panels center on the highest observed discharge in each evaluation period. Panel **a** uses the released daily example and **b** uses the paper's Table 1. Panel **c** shows the August flood at Little Sugar Creek. Panel **d** evaluates each lead of the three-hour model on 736 targets. [Vector figure](docs/figures/overview.pdf) · [Source data](docs/figure_data/README.md)

| Experiment | Data available at issue | Representative result |
| --- | --- | --- |
| [Daily study](#paper-results) | 30 days of measured rain and flow | At 5% training data, dual and triple kernels both achieved **NSE 0.86** in the paper. |
| [Hourly model](#forecast-accuracy-by-lead) | 30 measured hours and one forecast rainfall depth | **NSE 0.932** and **4.27 m³/s RMSE** on 2,208 one-hour forecasts. |
| [Three-hour model](#peak-magnitude-and-timing) | 30 measured hours and three forecast rainfall depths | At **+3 h** the joint update raised NSE from **0.713 to 0.745**. Peak timing improved in one flood, while mean peak magnitude error increased. |

The [daily](docs/daily.md) and [hourly](docs/hourly.md) studies have separate training records, weights and evaluation periods. The hourly results below come from a historical replay of archived forecasts.

## Hourly floods

[Observations and forecasts](#observations-and-forecasts) · [Assimilation](#rainfall-assimilation) · [Skill by lead](#forecast-accuracy-by-lead) · [Peak errors](#peak-magnitude-and-timing) · [Uncertainty](#rainfall-uncertainty)

### Observations and forecasts

**Little Sugar Creek at Archdale Drive, Charlotte, North Carolina.** The [USGS outlet gauge 02146507](https://waterdata.usgs.gov/monitoring-location/USGS-02146507/) drains approximately 110.3 km². Four rain gauges provide measured rainfall. For each gauge we use the nearest cell in the [NOAA High-Resolution Rapid Refresh archive](https://registry.opendata.aws/noaa-hrrr-pds/).

[![USGS catchment outline, outlet, rain gauges and nearest HRRR forecast cells](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_sites.png)](docs/figures/hourly_sites.png)

**Figure 2 · Observation network.** Lines pair each rain gauge with its forecast cell. The [USGS outline](data/hourly/SOURCES.md) includes the full local catchment containing the outlet. Equal-weight means approximate catchment rainfall. [Coordinates](docs/figure_data/hourly_sites.csv) · [PDF](docs/figures/hourly_sites.pdf)

[![Mirrored measured and archived forecast rainfall above a continuous hydrograph with training, validation and test boundaries](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_record.png)](docs/figures/hourly_record.png)

**Figure 3 · All 5,832 hours.** Measured rain extends above the center line and forecast rain below it, on the same depth scale. Gray shading marks training without forecast inputs. The largest measured test flow was more than three times the training maximum. [Hourly data](data/hourly/archdale.csv) · [PDF](docs/figures/hourly_record.pdf)

| 2024 period | Hours | Floods | Maximum flow (m³/s) | Role |
| --- | ---: | ---: | ---: | --- |
| February–April | 2,160 | 10 | 55.1 | Fit both networks with measured rainfall at every lead. |
| May–June | 1,464 | 7 | 128.6 | Select checkpoints and estimate the rainfall-error covariance. |
| July–September | 2,208 | 14 | 189.7 | Issue forecasts sequentially with network weights frozen. |

The [data guide](data/hourly/README.md) documents ten hours with partial flow sampling and eleven hours with only three complete rain gauges. All validation and test hours have matched archived forecasts. The archive supplies hourly accumulation, so the experiment can measure actual forecast discrepancies without adding random noise to gauge rainfall.

### Hourly model and training

At each issue, the model reads **30 observed rain–flow pairs**. The flow encoder follows the recent rise or recession. Rainfall features and a single Gamma kernel describe the input and its delayed response. The network predicts one hourly flow or three hourly flows together.

The hourly kernel samples the Gamma density at the midpoint of each of 30 one-hour intervals. At each lead, the model routes rainfall only through that target hour. A separate neural pathway can use the entire weather forecast available at the issue time. The model predicts changes relative to the latest measured flow.

The [training loss](gammaconv/hourly/fit.py) combines hourly discharge errors with an event term. That term weights **peak height and peak timing at 45% each**, with 10% for hydrograph shape. Both networks train with measured rainfall. Validation uses archived weather forecasts to select the epoch. The trained weights stay fixed during replay.

[![Worked forecast at 12 UTC on 8 August showing the flow encoder, rainfall pathway, Gamma routing and ensemble update](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_architecture.png)](docs/figures/hourly_architecture.png)

**Figure 4 · A forecast issued at noon.** Observations ending at 10, 11 and 12 UTC are compared with the rainfall forecast issued at 09 UTC. Panel **d** shows how the completed block informs the kernel in **b**. The three forecasts in **c** cover 13–15 UTC. [Network](gammaconv/hourly/model.py) · [Filter](gammaconv/hourly/assimilation.py) · [PDF](docs/figures/hourly_architecture.pdf)

[![Successive three-hour forecasts retain 27 observed hours and replace the completed three hours with measurements](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_protocol.png)](docs/figures/hourly_protocol.png)

**Figure 5 · What the model knows at issue time.** The one-hour run advances hourly. The three-hour run advances by three hours. New observations enter the next 30-hour history. Each issued forecast remains unchanged. [Replay code](gammaconv/hourly/experiment.py) · [PDF](docs/figures/hourly_protocol.pdf)

### Rainfall assimilation

Only a completed block can inform the next update. For example, at 12:00 UTC the model has all three measurements for the 09:00 issue. It uses those measurements in two ways.

- **Rainfall input.** Blend the latest measured hourly depth with each future forecast. The gauge weights at +1, +2 and +3 h are 0.486, 0.237 and 0.115, obtained from successive powers of the training lag-one correlation. The forecast component is capped at the training maximum of 11.2395 mm.
- **Routing response.** A 64-member ensemble square-root filter updates the log offsets of Gamma shape α and rate β. The reference kernel routes measured rain, while each member routes the original forecast over the same completed hours. Both paths start with the same observed history. The update uses their difference and the covariance below. Measured discharge enters the next history window.

For each of the **488 validation issues**, subtract the three archived forecast depths from the corresponding gauge depths. The sample covariance of these three-component errors is **C** in mm². The diagonal measures error variance at each lead. The other entries measure how errors vary together across leads.

| C (mm²) | +1 h | +2 h | +3 h |
| --- | ---: | ---: | ---: |
| +1 h | 5.122 | 0.308 | 0.417 |
| +2 h | 0.308 | 0.312 | 0.190 |
| +3 h | 0.417 | 0.190 | 2.626 |

The filter propagates this covariance through the trained routing matrix G and uses **R = G C Gᵀ + (0.05 mm)² I** to account for correlated errors. When the sum of measured and forecast rainfall in the completed block is at most 0.2 mm, the ensemble evolves without an observation update. [Filter equations](docs/hourly.md#two-updates-with-different-roles) · [Fitted covariance](docs/figure_data/hourly_run.json) · [Ensemble square-root method](https://journals.ametsoc.org/view/journals/mwre/130/7/1520-0493_2002_130_1913_edawpo_2.0.co_2.xml)

[![Time series of the Gamma mean response, the 106 updated pairs of alpha and beta, and their shortest and longest response kernels](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_routing.png)](docs/figures/hourly_routing.png)

**Figure 6 · How the kernel changes.** The filter assimilated rainfall at **106 of 736 issues**. The trained mean response time α/β was 3.11 h. The two highlighted updates span 2.18–4.05 h. Panel **c** shows the first 12 of 30 normalized lag weights. These are effective routing parameters inferred through a rainfall proxy. [Equations and update rule](docs/hourly.md#two-updates-with-different-roles) · [PDF](docs/figures/hourly_routing.pdf)

### Forecast accuracy by lead

[![Quarter-long observed and forecast discharge with a close view of the plus-three-hour targets during the August flood](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_leads.png)](docs/figures/hourly_leads.png)

**Figure 7 · The full test period.** Combining the +1, +2 and +3 h forecasts from each issue produces a continuous series of 2,208 values. Taking the final value of each issue gives 736 forecasts made exactly three hours earlier. [Predictions](docs/figure_data/hourly_predictions.csv) · [PDF](docs/figures/hourly_leads.pdf)

[![Forecast versus observed discharge for each of the three leads, with fixed model above and joint update below](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_accuracy.png)](docs/figures/hourly_accuracy.png)

**Figure 8 · Where the gain occurs.** Each panel contains 736 pairs. Both axes use square-root spacing with labels in m³/s. The dashed line indicates perfect agreement. Nash–Sutcliffe efficiency (NSE) and root mean square error (RMSE) use the original flows. [Plot code](examples/make_hourly_diagnostics.py) · [PDF](docs/figures/hourly_accuracy.pdf)

| Forecast schedule | Target hours | Fixed NSE ↑ | Joint NSE ↑ | Fixed RMSE (m³/s) ↓ | Joint RMSE (m³/s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hourly issue · +1 h | 2,208 | 0.9323 | 0.9324 | 4.28 | 4.27 |
| Three-hour issue · +1 h | 736 | 0.9474 | 0.9473 | 3.71 | 3.71 |
| Three-hour issue · +2 h | 736 | 0.8170 | 0.8273 | 7.22 | 7.01 |
| Three-hour issue · **+3 h** | 736 | 0.7126 | **0.7448** | 8.71 | **8.21** |
| Three-hour issue · all leads | 2,208 | 0.8251 | 0.8391 | 6.87 | 6.59 |

At +3 h, the joint update reduced discharge RMSE by **5.8%**. Most of the improvement came from the rainfall blend. The +1 h rows differ because the hourly model issues forecasts at every hour, while the three-hour model issues one block every three hours.

### Individual floods

The [event rule](gammaconv/hourly/metrics.py) groups wet hours at or above 0.25 mm/h and separates groups more than six hours apart. A storm needs at least 2 mm. Windows start two hours before the storm and extend ten hours past it. Overlapping windows merge. The flow threshold is the training 95th percentile, **4.608 m³/s**. All treatments use the same observed events within each period.

[![All 14 test floods aligned at their observed peak times, with the hourly forecast, three-hour forecast blocks and individual third-hour targets](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_events.png)](docs/figures/hourly_events.png)

**Figure 9 · All 14 test floods.** Zero on each time axis marks the measured peak. Open circles in **a–n** mark +3 h targets. The orange line joins all three leads. Panel **o** compares event maxima from the complete hourly series on log axes. [Event table](docs/figure_data/hourly_events.csv) · [PDF](docs/figures/hourly_events.pdf)

[![Measured, issued and adjusted rainfall, discharge and changes in Gamma parameters through the largest flood on 8 August](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_event.png)](docs/figures/hourly_event.png)

**Figure 10 · The largest flood, E09.** At **12:00 UTC** on 8 August the joint model predicted **123.55 m³/s** for 15:00. The fixed model predicted 112.93 m³/s. The observed peak reached **189.75 m³/s**. The much closer forecast of 186.88 m³/s for 16:00 came from the **15:00 issue**, after observing the peak. [PDF](docs/figures/hourly_event.pdf)

### Peak magnitude and timing

For a strict +3 h comparison we sample the observed and forecast hydrographs at the same 736 target hours. This can miss a peak between targets. For each flood, the first maximum defines its magnitude and time. Positive timing errors indicate a late forecast.

[![Signed peak errors, paired change in absolute peak error and timing errors for the 14 floods sampled only at three-hour targets](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_peak_errors.png)](docs/figures/hourly_peak_errors.png)

**Figure 11 · Paired errors at +3 h.** Joint updating reduced absolute peak error in six floods and increased it in eight. E03 accounted for the timing improvement, moving from three hours late to on time. In E07, the sampled peak was only 9.43 m³/s and the error grew by 64.4 percentage points. [Event records](docs/figure_data/hourly_events.csv) · [PDF](docs/figures/hourly_peak_errors.pdf)

| Treatment at +3 h | NSE ↑ | RMSE (m³/s) ↓ | Peak MAPE (%) ↓ | Peak-time MAE (h) ↓ |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 0.4785 | 11.73 | 0.00 | 3.00 |
| Fixed kernel and raw forecast | 0.7126 | 8.71 | 26.39 | 1.93 |
| Capped weather forecast | 0.7073 | 8.79 | 27.63 | 1.93 |
| Rainfall blend only | 0.7440 | 8.22 | 31.28 | 1.71 |
| α and β only | 0.7135 | 8.70 | 25.78 | 1.93 |
| Joint update | **0.7448** | **8.21** | 30.67 | 1.71 |

The α–β update alone had the lowest peak magnitude error among the network treatments. Persistence repeats the latest measured discharge. Its sampled maxima matched the observed magnitudes here while arriving three hours late. Peak mean absolute percentage error (MAPE) therefore needs to be read alongside peak-time mean absolute error (MAE).

[![Efficiency, percentage peak error and timing error for two forecast schedules with the six control treatments](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_skill.png)](docs/figures/hourly_skill.png)

**Figure 12 · All leads combined.** The three-hour series had peak MAPE of 14.80% with fixed parameters and 16.68% with joint updating. Peak-time MAE was 0.93 h for both. Evaluating discharge **at the observed peak hour** gave a different result, with error falling from 39.95% to 36.50%. [All scores](docs/figure_data/hourly_scores.csv) · [PDF](docs/figures/hourly_skill.pdf)

### Rainfall uncertainty

**How large are the forecast errors?** Each lead has 736 test hours. The table compares the archived HRRR depth with the observation blend. The 95th percentile refers to absolute hourly rainfall error across all targets. Wet-hour MAE uses the same hours in both treatments, selected when either the gauge mean or raw HRRR reached 0.25 mm.

| Lead | Wet hours | RMSE (mm) raw → blend | 95th percentile (mm) raw → blend | Wet-hour MAE (mm) raw → blend |
| --- | ---: | ---: | ---: | ---: |
| +1 h | 67 | 1.704 → 1.198 | 0.905 → 0.885 | 3.179 → 2.379 |
| +2 h | 67 | 1.613 → 1.152 | 0.757 → 1.115 | 2.986 → 2.534 |
| +3 h | 66 | 1.789 → 1.552 | 0.911 → 1.196 | 3.441 → 3.174 |

The blend lowered RMSE at every lead, while the 95th percentile increased at +2 and +3 h. At +3 h the number of correctly detected wet hours rose from 23 to 27 and false alarms rose from 15 to 20. These errors include differences between the spatial coverage of gauges and forecast cells.

[![Empirical rainfall error distribution, cumulative measured and forecast depth, and paired peak changes across the combined hourly series](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_uncertainty.png)](docs/figures/hourly_uncertainty.png)

**Figure 13 · Rainfall and peak errors.** The blend reduced hourly rainfall RMSE from 1.704 to 1.313 mm for three-hour blocks. Cumulative depth remained low at 430.8 mm, against 428.0 mm in HRRR and 554.2 mm measured. Panel **c** uses the combined series. Figure 11 isolates +3 h. [Rainfall statistics](docs/figure_data/hourly_rain_errors.csv) · [PDF](docs/figures/hourly_uncertainty.pdf)

### Uncertainty in flood scores

How sensitive is the result to which floods occurred? We resampled the 14 paired events 10,000 times with replacement. Each difference is **joint minus fixed**. Negative values indicate a reduction in absolute error.

| Peak metric | Change in mean error | 95% paired bootstrap interval |
| --- | ---: | ---: |
| Magnitude, +3 h only | +4.28 percentage points | −4.78 to +15.89 |
| Timing, +3 h only | −0.21 h | −0.64 to 0.00 h |
| Magnitude, all leads combined | +1.88 percentage points | −1.62 to +6.05 |
| Timing, all leads combined | 0.00 h | −0.21 to +0.21 h |

The intervals include zero, so these 14 floods provide limited evidence for a consistent peak improvement. They describe uncertainty in the **mean score change**. The replay produces point forecasts of discharge. The 64 ensemble members serve the routing update and do not provide calibrated prediction intervals for individual flows. [Reproduce the intervals](docs/hourly.md#paired-uncertainty-in-peak-scores) · [Combined results](docs/figure_data/hourly_paired.csv)

**Scope of the evidence.** The three-hour model achieved +3 h NSE of 0.7446–0.7449 across [three seeds](docs/figure_data/hourly_seeds.csv). The rainfall blend was revised after an initial replay and evaluated again on the same season. This is an exploratory single-catchment result. Gauge readings are assumed available at hour end. [Study design and limitations](docs/hourly.md) · [Archive timestamps](data/hourly/README.md#archived-rainfall-forecasts)

## Daily models

[Model structure](#model-structure) · [Paper results](#paper-results) · [Released example](#daily-validation-example) · [Learned responses](#learned-rainfall-responses)

### Model structure

The daily models use the preceding **30 days of observed rainfall and flow** to predict next-day discharge. The Gamma convolution describes a delayed rainfall response. A rainfall encoder and an LSTM provide additional information about rainfall and catchment memory.

Each kernel assigns a weight to rainfall at lags 0–29 days. The **shape α** and **rate β** determine how much weight falls at short and long lags. The implementation normalizes these weights over the 30-day window. For multiple kernels, the latest rain and the seven-day mean determine each component's share of the input. The component responses add together before prediction. [Daily kernel equation](docs/method.md#gamma-response)

[![Daily network diagram with rainfall response, rainfall features, flow memory and next-day discharge](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/architecture.png)](docs/figures/architecture.png)

**Figure 14 · Daily GammaConv-Net.** The three pathways meet in a prediction network that learns their relationship with measured discharge. The model learns the Gamma parameters alongside the neural weights. Adapted from manuscript Figure 1. [Method](docs/method.md) · [PDF](docs/figures/architecture.pdf)

[![Three daily architectures divide rainfall into one aggregate, two fast and slow, or three response pathways](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/kernel_variants.png)](docs/figures/kernel_variants.png)

**Figure 15 · Response components.** A single kernel describes the combined response. In the multi-kernel models, recent and antecedent rainfall determine how much input enters each pathway. The schematic curves illustrate the structures in manuscript Figure 2. [PDF](docs/figures/kernel_variants.pdf)

| Variant | Rainfall pathways | Implementation |
| --- | --- | --- |
| Single | Aggregate | [Single-kernel model](physics_informed/simplified_physics_model.py) |
| Dual | Fast and slow | [Dual-kernel model](physics_informed/dual_kernel_model.py) |
| Triple | Fast, intermediate and slow | [Triple-kernel model](physics_informed/improved_water_balanced_kernel.py) |

### Paper results

The [original study](docs/paper.md) compares all three variants against the Xin'anjiang model (XAJ) and a multilayer perceptron (MLP). The two figures below use the author's manuscript tables.

[![Published NSE, RMSE and MAE for five models at six training fractions](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/paper_performance.png)](docs/figures/paper_performance.png)

**Figure 16 · Performance across training fractions.** At 5%, the dual- and triple-kernel variants tied at NSE 0.86. Both reached 0.91 at the 50% and 75% fractions. [Table 1 data](docs/figure_data/paper_metrics.csv) · [PDF](docs/figures/paper_performance.pdf)

| Published results at 5% | NSE ↑ | RMSE (m³/s) ↓ | MAE (m³/s) ↓ |
| --- | ---: | ---: | ---: |
| Single kernel | 0.80 | 692.3 | 429.3 |
| Dual kernel | **0.86** | 577.2 | 393.4 |
| Triple kernel | **0.86** | **574.3** | **371.2** |
| Xin'anjiang | 0.67 | 870.7 | 645.7 |
| MLP | 0.73 | 805.7 | 439.0 |

[![Reported mean response times for the single, dual and triple kernels as training fraction changes](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/paper_response_times.png)](docs/figures/paper_response_times.png)

**Figure 17 · Fast and slow responses.** The continuous Gamma mean is α/β, with β expressed as a rate. At 5%, the paper reports mean response times of **0.27 and 6.32 days** for the dual model and **0.21, 1.20 and 8.67 days** for the triple model. [Table 2 data](docs/figure_data/paper_response_times.csv) · [PDF](docs/figures/paper_response_times.pdf)

### Daily validation example

The following results come from [release v0.1.0](https://github.com/shawny1b0609/gammaConv-net/releases/tag/v0.1.0), trained on de-identified series A. The [daily data](data/README.md) retain the measured values and their order, with anonymous day indices. These validation scores describe the released checkpoints separately from the paper's tables.

[![Selected contiguous training blocks in a 3286-day prefix followed by held-out validation days](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/sampling.png)](docs/figures/sampling.png)

**Figure 18 · How the daily sample is selected.** At 5%, the algorithm selected days 2,272–2,435. These 164 consecutive days provide **134 training windows**. Block selection and scaling use the full 3,286-day training prefix. [Sample boundaries](docs/figure_data/sampling.csv) · [PDF](docs/figures/sampling.pdf)

[![Validation hydrographs for the three daily variants with a detailed view around the largest observed discharge](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/validation_models.png)](docs/figures/validation_models.png)

**Figure 19 · Validation on 702 next-day targets.** The right panels show the same 31-day window around day 3,369, when flow reached 11,400 m³/s. The dual-kernel model had the highest validation NSE and the triple-kernel model had the lowest mean absolute error. [Daily predictions](docs/figure_data/example_predictions.csv) · [PDF](docs/figures/validation_models.pdf)

| Released example | Selected epoch | NSE ↑ | RMSE (m³/s) ↓ | MAE (m³/s) ↓ |
| --- | ---: | ---: | ---: | ---: |
| Single | 139 | 0.649 | 910.18 | 577.80 |
| Dual | 119 | **0.811** | **667.05** | 528.40 |
| Triple | 123 | 0.799 | 687.82 | **488.42** |

All three examples used seed 42 and a 150-epoch limit. The validation period also selected the checkpoint with the lowest RMSE. [Run metadata](docs/example_runs.json) · [Release checks](docs/validation.md)

### Learned rainfall responses

[![Fitted daily response weights at lags zero to 29 days in all three released models](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/model_kernels.png)](docs/figures/model_kernels.png)

**Figure 20 · Fitted kernels.** Each curve sums to one over 30 daily lags. The multi-kernel models combine a response concentrated at the first lag with a slower response spread over several days. [Kernel weights](docs/figure_data/example_kernels.csv) · [PDF](docs/figures/model_kernels.pdf)

[![Heatmaps of rainfall allocation among the fast, intermediate and slow pathways as recent rainfall changes](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/model_allocation.png)](docs/figures/model_allocation.png)

**Figure 21 · Rainfall allocation.** Read across for a change in the latest rainfall and upward for a change in the seven-day mean. Darker cells indicate a larger share of the rainfall input. White regions mark infeasible combinations. The model learns these components from total discharge. [Allocation grid](docs/figure_data/example_allocation.csv) · [PDF](docs/figures/model_allocation.pdf)

## Reproduce the experiments

Use Python 3.11 or 3.12. Both studies run on CPU with the included data. Clone the repository and create an environment.

```bash
git clone https://github.com/shawny1b0609/gammaConv-net.git
cd gammaConv-net
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
```

### Hourly training and flood replay

```bash
python -m gammaconv hourly --out runs/hourly
python examples/hourly_sensitivity.py
```

The first command writes both checkpoints, settings, timestamped forecasts, event records and score tables. The second repeats the experiment with seeds 17, 42 and 99. See [hourly replication](docs/hourly.md#reproduce-the-experiment) and [rebuilding the data from USGS and HRRR](data/hourly/README.md#rebuild-from-the-providers).

### Daily training and prediction

```bash
python -m gammaconv daily --fractions 0.05 --epochs 150 --out runs/example
python -m gammaconv.predict --checkpoint runs/example/0.05/dual/model.pt --data data/series_a.csv --out runs/dual.csv
```

Use `--epochs 3` for a quick check. For the full six-fraction preset run `python -m gammaconv daily --out runs/full`. The original [training commands](docs/daily.md#train-and-predict), [notebook](examples/walkthrough.ipynb) and [fitted checkpoints](https://github.com/shawny1b0609/gammaConv-net/releases/tag/v0.1.0) remain available.

### Redraw all 21 figures

```bash
python examples/make_figures.py --all
```

This reads the [archived figure data](docs/figure_data/README.md) and writes the [figure collection](docs/figures/README.md) in 300 dpi PNG, editable SVG and PDF, plus compact previews. Select any preview to open the full-size PNG. The scripts run without retraining. [Continuous integration](https://github.com/shawny1b0609/gammaConv-net/actions/workflows/tests.yml) checks the code on Python 3.11 and 3.12.

## Citation and permissions

The [original publication](docs/paper.md) covers the daily models. The hourly study is an extension of this repository. When using it, record the Git commit and credit the [observations, forecast archive and basin data](data/hourly/SOURCES.md). The Archdale case uses [USGS Water Data for the Nation](https://doi.org/10.5066/F7P55KJN), [NOAA HRRR](https://registry.opendata.aws/noaa-hrrr-pds/) and the [University of Utah Zarr archive](https://doi.org/10.1175/JTECH-D-21-0106.1). The [source notice](data/hourly/SOURCES.md) gives the station identifiers, access date and attribution guidance.

Yang, Y., Zhang, J., Liu, J., and Jiang, K. (2026). *Hydrological modeling with priors information and deep learning under small-sample conditions*. Advances in Water Science, 37(4), 607–618. [doi:10.14042/j.cnki.32.1309.2026.04.002](https://doi.org/10.14042/j.cnki.32.1309.2026.04.002). In Chinese: 融合先验信息与深度学习的小样本水文建模.

[Journal article](https://skxjz.nhri.cn/article/doi/10.14042/j.cnki.32.1309.2026.04.002) · [Institutional abstract](https://www.nhri.cn/xsjl/art/2026/art_01153cb27bf047df949ebc1c4c8aaa03.html) · [English bibliographic record](https://agris.fao.org/search/en/providers/122436/records/6a96d36d8a202ccda1b650c8) · [Access checks](docs/paper_access.md)

Copyright © 2026 Yibo Yang. This source-available project uses the [Noncommercial Research License](LICENSE). Commercial use requires prior written permission. The paper and third-party dependencies retain their own rights and licenses. See [CITATION.cff](CITATION.cff).

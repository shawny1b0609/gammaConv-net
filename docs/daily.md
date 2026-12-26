# Daily rainfall–runoff modeling

[Project overview](../README.md) · [Paper](paper.md) · [Daily data](../data/README.md) · [Hourly floods](hourly.md)

## Model structure

[![GammaConv-Net architecture: rainfall response, rainfall features, flow memory, and next-day prediction](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/architecture.png)](figures/architecture.png)

*Architecture adapted from manuscript Figure 1. The daily models use 30 observed days to predict the next day.*

[![Single-, dual-, and triple-kernel rainfall-response structures](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/kernel_variants.png)](figures/kernel_variants.png)

*Kernel structures adapted from manuscript Figure 2. Fast, intermediate, and slow denote learned response components.*

| Variant | Response components | Implementation |
| --- | --- | --- |
| Single | Aggregate | [Single-kernel model](../physics_informed/simplified_physics_model.py) |
| Dual | Fast and slow | [Dual-kernel model](../physics_informed/dual_kernel_model.py) |
| Triple | Fast, intermediate, and slow | [Triple-kernel model](../physics_informed/improved_water_balanced_kernel.py) |

[Implementation notes](method.md) describe kernel discretization, rainfall allocation, and the training protocol.

## Paper results

[![NSE, RMSE, and MAE for five models across six training fractions](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/paper_performance.png)](figures/paper_performance.png)

*Manuscript Table 1. At the 5% training fraction, the dual- and triple-kernel models achieve NSE 0.86. Xin'anjiang (XAJ) and MLP achieve 0.67 and 0.73.*

[![Mean Gamma response times across training fractions](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/paper_response_times.png)](figures/paper_response_times.png)

*Manuscript Table 2. The continuous Gamma mean, α/β, summarizes each component's response time scale.*

## Train and predict

After [installation](../README.md#reproduce-the-experiments), run the commands below from the project root.

```bash
python -m gammaconv.train --model dual --fraction 0.05 --epochs 3 --hidden 16 --out runs/quick
python -m gammaconv.predict --checkpoint runs/quick/model.pt --data data/series_a.csv --out runs/quick/rolling.csv
```

Daily commands default to CPU. Use `--device cuda` with a compatible PyTorch installation. For notebook use, install `python -m pip install -e ".[notebook]"` and open [the walkthrough](../examples/walkthrough.ipynb).

Each run saves the selected checkpoint, predictions, training history, and a `run.json` record of the settings, data split, scaler, and metrics.

## Daily example results

The following figures use de-identified series A and the 150-epoch examples supplied with [release v0.1.0](https://github.com/shawny1b0609/gammaConv-net/releases/tag/v0.1.0). Checkpoints are selected by validation RMSE. Reported scores describe validation performance. Settings and checks are recorded in [release validation](validation.md).

```bash
python -m gammaconv.experiment --fractions 0.05 --epochs 150 --out runs/example
```

[![Chronological split and contiguous training blocks on anonymous series A](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/sampling.png)](figures/sampling.png)

*Sampling across six fractions. The 5% example uses 164 consecutive days, yielding 134 training windows. Block selection and scaling use the complete training prefix.*

[![Observed and predicted hydrographs for all three models, with a peak-event detail](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/validation_models.png)](figures/validation_models.png)

*Validation hydrographs and a 31-day view around the largest observed peak.*

[![Learned discrete Gamma kernels for the three example models](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/model_kernels.png)](figures/model_kernels.png)

*Fitted daily response weights, including the lag-zero response.*

[![Dual- and triple-kernel allocation weights as rainfall conditions vary](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/model_allocation.png)](figures/model_allocation.png)

*Component allocation as a function of the latest rainfall and its seven-day mean.*

To use the fitted weights, extract the [checkpoint archive](https://github.com/shawny1b0609/gammaConv-net/releases/tag/v0.1.0) into the repository and run the command below.

```bash
python -m gammaconv.predict --checkpoint checkpoints/dual/model.pt --data data/series_a.csv --out runs/loaded.csv
```

The eight daily figures have [PNG, SVG, and PDF versions](figures/README.md), with [source tables](figure_data/README.md). Regenerate the daily figures with the following command.

```bash
python examples/make_readme_figures.py
```

For the full six-fraction preset, run `python -m gammaconv.experiment --out runs/full`. It fits all three variants at each fraction, for up to 2,500 epochs per fit. See the [experiment protocol](method.md#training-and-evaluation).

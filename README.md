# GammaConv-Net

**Rainfall–runoff modeling across daily and hourly time scales**

[Daily models](docs/daily.md) · [Hourly floods](docs/hourly.md) · [Data](data/README.md) · [Figure gallery](docs/figures/README.md) · [Reproduce](#reproduce-the-experiments) · [Tests](https://github.com/shawny1b0609/gammaConv-net/actions/workflows/tests.yml)

GammaConv-Net learns how rainfall reaches the outlet. A Gamma kernel describes the timing of runoff, while a neural network uses rainfall features and observed flow to forecast discharge. The two studies ask how much can be learned from short records and how a forecast changes as rainfall observations arrive.

![Daily and hourly hydrographs, published results by training fraction and hourly test efficiency by lead](docs/figures/overview.png)

*Two time scales, two experiments.* **a** Daily dual-kernel validation on anonymous series A. **b** Selected results from [Yang et al. (2026), Table 1](docs/figure_data/paper_metrics.csv). **c** Hourly forecasts around the largest test flood at Little Sugar Creek. **d** Nash–Sutcliffe efficiency (NSE) by lead for three-hour blocks, with 736 forecasts per lead. The two hydrographs center on the largest measured discharge in each evaluation period. [PDF](docs/figures/overview.pdf) · [SVG](docs/figures/overview.svg) · [Source tables](docs/figure_data/README.md).

## Research at two time scales

| | [Daily rainfall–runoff modeling](docs/daily.md) | [Hourly flood forecasting](docs/hourly.md) |
| --- | --- | --- |
| Question | How does training record length affect skill? | Can observed rainfall errors improve the next issue? |
| History | 30 observed days | 30 observed hours |
| Output | Next-day discharge | One hour ahead or a block of three hourly flows |
| Response | Single, dual or triple Gamma kernels | Single kernel with sequential updates of α and β |
| Evidence | [Paper](docs/paper.md) and [de-identified demonstrations](data/README.md) | [USGS observations and NOAA forecasts](data/hourly/SOURCES.md) |
| Results | [Six training fractions](docs/figures/paper_performance.png) | [All 14 test floods](docs/figures/hourly_events.png) |

### Daily models

At the 5% training fraction, the published dual- and triple-kernel models achieved NSE **0.86**. The [daily study](docs/daily.md) separates the manuscript tables from the released training runs, with response curves, component allocation and validation hydrographs.

![Daily single, dual and triple rainfall response pathways](docs/figures/kernel_variants.png)

### Hourly floods

The hourly extension uses archived weather forecasts and measures their errors against rain gauges. Each completed block supplies observations for the next forecast. The model keeps its trained weights and updates its rainfall input and routing parameters.

![Inputs, learned flow and rain pathways, the ensemble update and the 12 UTC discharge forecast on 8 August 2024](docs/figures/hourly_architecture.png)

At **+3 h**, joint updating raised NSE from **0.713 to 0.745** and reduced mean absolute peak timing error from **1.93 to 1.71 h**. Absolute percentage errors in the sampled peak magnitudes rose from **26.39% to 30.67%**. The [hourly study](docs/hourly.md) compares the rainfall and routing updates separately and shows how the result depends on lead time.

## Reproduce the experiments

Use Python 3.11 or 3.12. From a checkout containing both studies, create a virtual environment with `python -m venv .venv` and activate it with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
```

Both experiments run on CPU with the included data. The first command below is a short daily demonstration. The second runs the complete hourly study. The last redraws the figures from the archived tables without retraining.

```bash
python -m gammaconv daily --fractions 0.05 --epochs 3 --out runs/daily
python -m gammaconv hourly --out runs/hourly
python examples/make_figures.py --all
```

[Daily notebook](examples/walkthrough.ipynb) · [Daily checkpoints](https://github.com/shawny1b0609/gammaConv-net/releases/tag/v0.1.0) · [Hourly methods and replication](docs/hourly.md#reproduce-the-experiment) · [Data preparation](data/hourly/README.md#rebuild-from-the-providers)

## Citation and permissions

The [original publication](docs/paper.md) covers the daily models. The hourly study is an extension of this repository. When using it, record the Git commit and credit the [observations, forecast archive and basin data](data/hourly/SOURCES.md). The named Archdale data carry a separate source notice under the scope provision of the repository license.

Yang, Y., Zhang, J., Liu, J., and Jiang, K. (2026). *Hydrological modeling with priors information and deep learning under small-sample conditions*. Advances in Water Science, 37(4), 607–618. [doi:10.14042/j.cnki.32.1309.2026.04.002](https://doi.org/10.14042/j.cnki.32.1309.2026.04.002). In Chinese: 融合先验信息与深度学习的小样本水文建模.

[Journal article](https://skxjz.nhri.cn/article/doi/10.14042/j.cnki.32.1309.2026.04.002) · [Institutional abstract](https://www.nhri.cn/xsjl/art/2026/art_01153cb27bf047df949ebc1c4c8aaa03.html) · [English bibliographic record](https://agris.fao.org/search/en/providers/122436/records/6a96d36d8a202ccda1b650c8) · [Access checks](docs/paper_access.md)

Copyright © 2026 Yibo Yang. This source-available project uses the [Noncommercial Research License](LICENSE). Commercial use requires prior written permission. The paper and third-party dependencies retain their own rights and licenses. See [CITATION.cff](CITATION.cff).

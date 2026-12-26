# Figures

[Project overview](../../README.md) · [Source tables](../figure_data/README.md) · [Data attribution](../../data/hourly/SOURCES.md)

Select a preview to open its 300 dpi PNG. PDF files embed fonts and SVG files preserve editable text. For offline use, [download the project ZIP](https://github.com/shawny1b0609/gammaConv-net/archive/refs/heads/main.zip) and open the files under `docs/figures/`.

From the repository root, `python examples/make_figures.py --all` redraws the 21 figures in the [project README](../../README.md) and the smaller images in [preview/](preview/). Online previews use jsDelivr with a pinned Git revision. When publishing updated figures, commit the images first, then change the revision in the corresponding Markdown image URLs to that commit.

## Across time scales

[![Daily and hourly study overview](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/overview.png)](overview.png)

[PNG](overview.png) · [SVG](overview.svg) · [PDF](overview.pdf) · [Interpretation](../../README.md)

## Hourly study

| Figure | PNG | SVG | PDF |
| --- | --- | --- | --- |
| Gauge and forecast locations | [View](hourly_sites.png) | [Vector](hourly_sites.svg) | [Download](hourly_sites.pdf) |
| Complete record and period boundaries | [View](hourly_record.png) | [Vector](hourly_record.svg) | [Download](hourly_record.pdf) |
| Model and ensemble update | [View](hourly_architecture.png) | [Vector](hourly_architecture.svg) | [Download](hourly_architecture.pdf) |
| Issue and observation sequence | [View](hourly_protocol.png) | [Vector](hourly_protocol.svg) | [Download](hourly_protocol.pdf) |
| Response times, α and β, and routing weights | [View](hourly_routing.png) | [Vector](hourly_routing.svg) | [Download](hourly_routing.pdf) |
| Hydrograph and final leads | [View](hourly_leads.png) | [Vector](hourly_leads.svg) | [Download](hourly_leads.pdf) |
| Forecast and observed flow at each lead | [View](hourly_accuracy.png) | [Vector](hourly_accuracy.svg) | [Download](hourly_accuracy.pdf) |
| All 14 floods | [View](hourly_events.png) | [Vector](hourly_events.svg) | [Download](hourly_events.pdf) |
| Largest flood and routing changes | [View](hourly_event.png) | [Vector](hourly_event.svg) | [Download](hourly_event.pdf) |
| Peak magnitude and timing at +3 h | [View](hourly_peak_errors.png) | [Vector](hourly_peak_errors.svg) | [Download](hourly_peak_errors.pdf) |
| Ablation and persistence | [View](hourly_skill.png) | [Vector](hourly_skill.svg) | [Download](hourly_skill.pdf) |
| Rainfall uncertainty and paired changes | [View](hourly_uncertainty.png) | [Vector](hourly_uncertainty.svg) | [Download](hourly_uncertainty.pdf) |

See the [hourly experiment](../hourly.md) for figure captions, data splits, event rules and the distinction between block and final-lead skill.

The layouts draw on the [Nature guide to figure panels](https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/), [AGU guidance on accessible figures](https://www.agu.org/publications/authors/journals/text-graphics-requirements) and the event and lead comparisons in [Knowledge-Guided Machine Learning for Operational Flood Forecasting](https://doi.org/10.1029/2024WR039064). The hourly diagrams and charts were drawn from the Archdale inputs and model outputs.

## Daily study

English diagrams follow Figures 1–2 of the author's revised manuscript. Paper-result charts use its reported tables; example charts use the released data and fitted checkpoints. See the [source records](../figure_data/README.md).

| Figure | PNG | SVG | PDF |
| --- | --- | --- | --- |
| Model architecture | [View](architecture.png) | [Vector](architecture.svg) | [Download](architecture.pdf) |
| Kernel structures | [View](kernel_variants.png) | [Vector](kernel_variants.svg) | [Download](kernel_variants.pdf) |
| Paper performance | [View](paper_performance.png) | [Vector](paper_performance.svg) | [Download](paper_performance.pdf) |
| Paper response times | [View](paper_response_times.png) | [Vector](paper_response_times.svg) | [Download](paper_response_times.pdf) |
| Training blocks | [View](sampling.png) | [Vector](sampling.svg) | [Download](sampling.pdf) |
| Validation hydrographs | [View](validation_models.png) | [Vector](validation_models.svg) | [Download](validation_models.pdf) |
| Fitted daily kernels | [View](model_kernels.png) | [Vector](model_kernels.svg) | [Download](model_kernels.pdf) |
| Rainfall allocation | [View](model_allocation.png) | [Vector](model_allocation.svg) | [Download](model_allocation.pdf) |

To regenerate just the daily study, run the following command.

```bash
python examples/make_readme_figures.py
```

The script reads the public CSV tables and writes 300 dpi PNG previews plus SVG and PDF files. Diagram curves are schematic. Numerical charts preserve the source values; heatmap cells are rasterized within vector exports to keep file sizes small.

The earlier dual-model plots (`prediction`, `kernels`, and `allocation`) remain available for the command-line plotting walkthrough.

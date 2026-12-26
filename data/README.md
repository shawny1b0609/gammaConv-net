# GammaConv-Net data

[Project overview](../README.md) · [Daily study](../docs/daily.md) · [Hourly study](../docs/hourly.md)

| Collection | Coverage | Inputs | Provenance |
| --- | --- | --- | --- |
| Daily A and B | 4,018 and 2,557 days | Observed rain and flow | De-identified demonstration series |
| [Hourly Archdale](hourly/archdale.csv) | 5,832 hours in 2024 | Observations and 3,672 matched HRRR forecasts | [USGS, NOAA and University of Utah](hourly/SOURCES.md) |

The [hourly data guide](hourly/README.md) covers station identifiers, UTC hour ends, forecast availability and quality checks. Its [source notice](hourly/SOURCES.md) applies to the named public record. The description below applies to the two daily files.

## De-identified daily demonstration data

These files are supplied to demonstrate the model and its training workflow. They do not represent any particular basin, station, or calendar period.

| File | Rows | Time step |
| --- | ---: | --- |
| `series_a.csv` | 4,018 | One day |
| `series_b.csv` | 2,557 | One day |

| Column | Type | Meaning |
| --- | --- | --- |
| `day` | Integer | Anonymous consecutive index starting at 1 |
| `flow` | Numeric | Flow value in the original units, m³/s |
| `rain` | Numeric | Daily rainfall value in the original units, mm |

The release replaces calendar dates with day indices and removes original filenames, site labels, and local paths. Rainfall and flow retain their original numeric text, row order, and one-day spacing. Training applies scaling in memory.

Each series has an independent anonymous index. The calendar mapping remains private. Numerical sequence matching may still link unchanged values to external records.

[Data checksums and row checks](../docs/data_check.json) describe the released files. The loader rejects missing, non-finite, negative, or irregularly spaced records.

The files support method inspection and reproduction of the supplied runs under the [Noncommercial Research License](../LICENSE). Geographic descriptions in the cited paper apply to its study data; these files carry anonymous identities.

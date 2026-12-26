# Archdale hourly observations and issued precipitation

[Data availability and citation](SOURCES.md) · [Forecast experiment](../../docs/hourly.md) · [Daily and hourly data](../README.md)

[archdale.csv](archdale.csv) contains 5,832 consecutive hourly records for Little Sugar Creek at Archdale Drive, Charlotte, North Carolina. The [USGS stream gauge 02146507](https://waterdata.usgs.gov/monitoring-location/USGS-02146507/) has a reported drainage area of 42.6 mi² (about 110.3 km²). This public case study is separate from the de-identified daily examples.

[![Location of stream and rain gauges and their matched forecast cells](https://cdn.jsdelivr.net/gh/shawny1b0609/gammaConv-net@9f79640fe8c5075d0a9955253d16e8b8d41f4e9f/docs/figures/preview/hourly_sites.png)](../../docs/figures/hourly_sites.png)

## How to read a row

All timestamps are in UTC. A row at 15:00 represents the interval (14:00, 15:00]. The first row ends at 01:00 on 1 February 2024 and the last at 00:00 on 1 October. The forecast columns are deliberately empty for the first 2,160 hours. All 3,672 subsequent hours have paired forecasts and observations.

| Column | Definition |
| --- | --- |
| `time_utc` | End of the measurement and forecast interval |
| `flow_m3s`, `n_flow` | Mean observed flow in m³/s and number of 5-minute readings |
| `observed_mm`, `n_rain` | Mean hourly depth across complete gauges and number of gauges used |
| `crn19_mm`, `crn66_mm`, `crn15_mm`, `crn09_mm` | Hourly depth at each gauge, blank when any 5-minute increment is missing |
| `forecast_mm` | Mean one-hour HRRR precipitation depth at the four matched grid cells, mm |
| `run_utc`, `hrrr_lead_h` | Numerical weather prediction initialization and hours from initialization to interval end |
| `ready_utc` | Latest NOAA S3 GRIB2 object modification time among the three leads used together |
| `source_status` | `ok` for a scheduled run, `fallback` for a complete earlier run |

## Observations

The [USGS continuous records API](https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous) supplied approved readings. We rejected conflicting duplicates at monthly boundaries and converted ft³/s to m³/s using 0.028316846592. Of the 5,832 hours, 5,822 have all 12 flow samples, nine have 11, and one has 10. The hourly mean uses available readings within the hour. No later sample is used to interpolate an earlier hour.

| Rain gauge | USGS station | Missing 5-minute values | HRRR (x, y) |
| --- | --- | ---: | --- |
| CRN-19, Freedom Park | [351132080504145](https://waterdata.usgs.gov/monitoring-location/USGS-351132080504145/) | 2 | 1402, 452 |
| CRN-66, Briar Creek | [351229080480145](https://waterdata.usgs.gov/monitoring-location/USGS-351229080480145/) | 0 | 1403, 453 |
| CRN-15, Government Center | [351320080502645](https://waterdata.usgs.gov/monitoring-location/USGS-351320080502645/) | 17 | 1402, 453 |
| CRN-09, Fire Station 15 | [351414080463245](https://waterdata.usgs.gov/monitoring-location/USGS-351414080463245/) | 10 | 1404, 454 |

We summed 12 five-minute depths (parameter 00045, inches × 25.4) at each gauge and averaged the complete totals. All four contributed in 5,821 hours. The remaining 11 used three gauges. USGS-approved values retain any processing performed by the provider. The arithmetic means of gauges and forecast cells approximate basin rainfall. Spatial sampling, local convection and instrument errors all contribute to the measured forecast discrepancies.

The [NLDI outline](https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-02146507/basin?simplified=false) includes the whole local NHDPlus catchment containing the outlet. It provides context for the [site coordinates](../../docs/figure_data/hourly_sites.csv). The analysis uses the published drainage area for reference and pairs the four interior stations with their nearest HRRR grid centers. See the [USGS basin service](https://api.water.usgs.gov/docs/nldi/basin/).

## Archived rainfall forecasts

We used NOAA's [High-Resolution Rapid Refresh archive](https://registry.opendata.aws/noaa-hrrr-pds/), accessed 26 December 2026, and the University of Utah [HRRR Zarr archive](https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/zarr_variables.html). The field `surface/APCP_1hr_acc_fcst` provides a one-hour increment in kg/m², equivalent to mm of water. The [NOAA inventory](https://www.nco.ncep.noaa.gov/pmb/products/hrrr/hrrr.t00z.wrfsfcf02.grib2.shtml) distinguishes the hourly and run-total fields. The extractor verifies each forecast axis and decodes either storage precision. See also [Gowan et al., HRRR Zarr](https://doi.org/10.1175/JTECH-D-21-0106.1).

For each three-hour issue starting at 00, 03, …, 21 UTC, use the run initialized three hours earlier and leads 4, 5 and 6. Require every original source object to have an S3 modification time no later than the issue. Once during validation, at 00 UTC on 25 June, the scheduled run failed the check. All three targets use the 18 UTC run of 24 June, leads 7–9. The remaining 1,223 blocks use the scheduled run. Hourly discharge forecasts use the same weather schedule, updating observations each hour.

This is a historical replay. Original GRIB2 timestamps are a proxy for weather data availability. The Zarr copies can be repacked later. Approved gauge data are assumed available at the hour end, so the exercise does not measure real-time sensor latency or subsequent revisions.

## Rebuild from the providers

The checked-in hourly table is sufficient for training. To rebuild it from the repository root, install the optional decoder and run the following commands with Python 3.11 or 3.12. The downloader caches source tiles locally and makes several thousand public requests.

```bash
python -m pip install numcodecs==0.15.1
python examples/fetch_archdale_hrrr.py --cache runs/hrrr
python examples/prepare_archdale.py --out runs/archdale.csv
```

The first command-line script writes `runs/charlotte_3h.csv`. The second caches the original USGS files under `runs/usgs/`. The published tables contain derived measurements and forecasts. The source data remain subject to their providers' terms. See [USGS credits](https://www.usgs.gov/faqs/are-usgs-reportspublications-copyrighted) and [NOAA data access](https://registry.opendata.aws/noaa-hrrr-pds/).

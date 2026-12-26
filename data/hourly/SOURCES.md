# Data availability, attribution and use

[archdale.csv](archdale.csv) contains 5,832 hourly records for Little Sugar Creek in Charlotte, North Carolina. Observations span February–September 2024. Archived precipitation forecasts cover May–September. We accessed the sources on **26 December 2026**. The [data guide](README.md) explains UTC hour ends, missing samples and how to rebuild the table.

## USGS observations and map

U.S. Geological Survey (2026), [USGS Water Data for the Nation](https://doi.org/10.5066/F7P55KJN), National Water Information System database. Follow the [USGS citation guidance](https://waterdata.usgs.gov/citation/) and include the access date and station identifiers when citing this subset.

| USGS station | Location | Parameter |
| --- | --- | --- |
| [02146507](https://waterdata.usgs.gov/monitoring-location/USGS-02146507/) | Little Sugar Creek at Archdale Drive | `00060` discharge |
| [351132080504145](https://waterdata.usgs.gov/monitoring-location/USGS-351132080504145/) | CRN-19, Freedom Park | `00045` precipitation |
| [351229080480145](https://waterdata.usgs.gov/monitoring-location/USGS-351229080480145/) | CRN-66, Briar Creek below Edwards Branch | `00045` precipitation |
| [351320080502645](https://waterdata.usgs.gov/monitoring-location/USGS-351320080502645/) | CRN-15, Charlotte-Mecklenburg Government Center | `00045` precipitation |
| [351414080463245](https://waterdata.usgs.gov/monitoring-location/USGS-351414080463245/) | CRN-09, Fire Station 15 | `00045` precipitation |

[prepare_archdale.py](../../examples/prepare_archdale.py) aggregates approved five-minute [continuous records](https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous) into hourly mean discharge (m³/s) and hourly precipitation totals (mm) at each gauge.

The [map script](../../examples/make_hourly_map.py) uses [station coordinates](../../docs/figure_data/hourly_sites.csv) from [USGS monitoring locations](https://api.waterdata.usgs.gov/ogcapi/v1/collections/monitoring-locations) and an [archived polygon](../../docs/figure_data/hourly_basin.geojson) from the [USGS Network Linked Data Index](https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-02146507/basin?simplified=false). The [outline includes the complete local NHDPlusV2 catchment](https://api.water.usgs.gov/docs/nldi/basin/) containing the gauge. It provides geographic context only.

## NOAA precipitation forecasts

[fetch_archdale_hrrr.py](../../examples/fetch_archdale_hrrr.py) reads hourly `APCP_1hr_acc_fcst` depths from the [University of Utah MesoWest HRRR Zarr archive](https://mesowest.utah.edu/html/hrrr/). It checks original GRIB2 object timestamps in the [NOAA High-Resolution Rapid Refresh (HRRR) archive on AWS](https://registry.opendata.aws/noaa-hrrr-pds/) as a proxy for availability at issue time. The published series averages the four matched grid cells.

For the model and archive, see [Dowell et al. (2022), HRRR system description](https://doi.org/10.1175/WAF-D-21-0151.1) and [Gowan et al. (2022), HRRR data in Zarr format](https://doi.org/10.1175/JTECH-D-21-0106.1).

## Use and credit

This is the separate data notice referenced in section 1 of the repository license. The hourly files identify public stations. Section 5 describes the anonymous daily series.

The [repository's noncommercial research license](../../LICENSE) governs the authors' contributions. It does not change rights in the public source data. [USGS](https://www.usgs.gov/faqs/are-usgs-reportspublications-copyrighted) requests credit for its U.S. public-domain material. Follow [NOAA's use and attribution guidance](https://registry.opendata.aws/noaa-hrrr-pds/) when redistributing forecasts. Identify the hourly table as a derived research product and avoid implying agency endorsement.

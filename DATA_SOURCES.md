# Data sources

| Source | URL | Licence | Retrieved | Use |
|---|---|---|---|---|
| Licence events (P01 gold) | https://discover.data.vic.gov.au/dataset/victorian-liquor-licences-by-location | CC BY 4.0, Liquor Control Victoria | 2026-12-21 | treatment events |
| Pedestrian Counting System, hourly counts | https://data.melbourne.vic.gov.au/explore/dataset/pedestrian-counting-system-monthly-counts-per-hour/ | CC BY, City of Melbourne | 2026-12-22 | outcome (rolling window 2024-12-21 to 2026-12-20) |
| Pedestrian sensor locations | https://data.melbourne.vic.gov.au/explore/dataset/pedestrian-counting-system-sensor-locations/ | CC BY | 2026-12-22 | sensor coordinates |
| Open-Meteo historical weather archive | https://open-meteo.com/en/docs/historical-weather-api | CC BY 4.0, free for non-commercial use | 2026-12-22 | forecasting regressors (lagged) |
| `holidays` Python package (AU-VIC) | https://pypi.org/project/holidays/ | MIT | n/a | public-holiday weeks |

Access checks: data.melbourne.vic.gov.au robots.txt allows `/api/`; requests were sequential with an identifiable User-Agent and one bulk
export. Open-Meteo is an API intended for programmatic use. Raw downloads live outside the repository (`data/` is git-ignored).

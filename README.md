# Know Your Catchment

Everything about any catchment in India in one place, from free open data. Click an outlet (or upload a
boundary) and the app finds the catchment, splits it into SWAT-style subbasins, and builds a report on terrain,
IMD weather, water balance, land use, crops, soil, erosion, dams and more. An **Analysis** tab lets you explore the
data your own way, and everything can be downloaded as a PDF, an Excel workbook and QSWAT-ready GIS files.

For the 472 gauged CAMELS-IND catchments (with observed streamflow), use the companion app
[CAMELS-IND Explorer](https://camels-ind-explorer.streamlit.app). For SWAT input files, use
[SWAT Saathi](https://swat-saathi.streamlit.app).

## The four steps

1. **Find the catchment.** Click the outlet on a map, type its coordinates, or upload a boundary (zipped
   shapefile, GeoJSON, KML or GeoPackage). The point is moved onto the biggest river within 1 km. The catchment is
   traced at 90 m in a 50 km square that grows by itself (up to 300 km) until the whole catchment fits, then re-traced
   at 30 m for a sharp boundary. The 110 major rivers of India can be burned into the DEM so flow follows the real river
   on flat plains.
2. **Streams and subbasins.** A slider of round thresholds (0.5, 1, 2, 5, 10 km²…) shows how many subbasins each
   gives. Every stream junction starts a new subbasin, as in ArcSWAT and QSWAT; subbasin 1 is at the outlet. Each
   threshold's result is remembered, so going back is instant.
3. **Make the report.**
   - **Quick** (about 1–2 minutes): terrain, subbasins, 10 years of IMD weather, land cover, soil, dams and water bodies.
   - **Full** (a few minutes more): adds 30-year trends and drought, rainfall by subbasin over 30 years, crops from NDVI,
     the water balance, erosion, land cover change since 2017, districts and population.
   - **Choose parts myself.**
   You can also add **your own layers** (gauges, dams, canals, wells, project points as zipped shapefiles, GeoJSON,
   KML, GeoPackage or Latitude/Longitude CSV) and a **daily streamflow** CSV.
4. **Results.** One tab per part, plus:
   - **Analysis**: pick a data set (daily catchment weather, daily IMD rainfall of every subbasin, NDVI, yearly
     water balance, your streamflow, or any time series CSV you upload), choose variables, period and time step
     (as it is, monthly, seasonal, yearly), and view it as a time series, average year, box plot by month,
     exceedance curve, anomaly, Mann-Kendall trend test, moving average, relationship between two variables, or
     double mass curve, with a statistics table and a CSV download.
   - **Downloads**: PDF report, Excel workbook, GIS zip (QSWAT-ready `outlet.shp` and `subbasin_outlets.shp`,
     subbasins, streams, boundary, DEM, flow direction, flow accumulation, stream order and HAND rasters), daily
     weather CSV, methods paragraph and references.
   - **Limits**: what each result can and cannot tell you.

## Data (all open, no login)

| Data | Source | How |
|---|---|---|
| Elevation | Copernicus GLO-30 / GLO-90 DEM | read live from the free AWS copy (only the needed part) |
| Rainfall and temperature | IMD 0.25° rainfall, 1° temperature | IMD Data Puller engine (`kyc/imd_tools.py`); each year is downloaded once and kept on the server; exact area weights per cell |
| Humidity, wind, sunshine | NASA POWER | live API (from 1981) |
| Land cover | ESA WorldCover 2021 (AWS); Esri 10 m annual maps (Planetary Computer) | live |
| Greenness and ET | MODIS NDVI (MOD13Q1) and ET (MOD16A3GF) | live (Planetary Computer) |
| Soil | ISRIC SoilGrids 2.0 | live |
| Surface water | JRC Global Surface Water | live (Planetary Computer) |
| Rivers, canals, reservoirs, tanks, weirs, towns | OpenStreetMap | live (Overpass, in half-degree pieces) |
| Large dams | CWC National Register of Large Dams | `data/dams.csv` (0.6 MB, kept in the app) |
| Major rivers for burn-in | India-WRIS river lines | `data/india-wris-rivers.gpkg` (1.4 MB, kept in the app) |
| Districts, population | geoBoundaries, WorldPop | live |

## Put it online (Streamlit Community Cloud)

1. Upload everything in this folder to the GitHub repository (replace the old files; delete the old `kyc/` files
   that are no longer here, and old data files such as `cwc-gauges.csv` and `irrigation-projects.csv`).
2. On share.streamlit.io, the main file is `app.py`. Python 3.12 is a safe choice.
3. `.github/workflows/keep-awake.yml` opens the app every 6 hours so it does not fall asleep (the same robot as
   SWAT Saathi). Check that `APP_URL` in that file is your app's link.

To run it on your own computer: `pip install -r requirements.txt` then `streamlit run app.py`.
Set the environment variable `KYC_IMD_DIR` to a folder if you want downloaded IMD years kept somewhere specific.

## Project layout

```
app.py              the app: four steps, result tabs, Analysis tab
kyc/catchment.py    tracing (pyflwdir), 90 m search + 30 m re-trace, streams, subbasins, HAND
kyc/dem.py          Copernicus DEM and ESA WorldCover from AWS
kyc/imd_tools.py    IMD Data Puller engine (download, read, cell weights)
kyc/weather.py      IMD for the catchment and every subbasin
kyc/terrain.py      morphometry
kyc/subbasins.py    subbasin tab
kyc/meteo.py        NASA POWER, PET, extremes, trends, SPI, rainfall by subbasin
kyc/hydro.py        water balance, Budyko, curve number, streamflow analysis
kyc/landcover.py    land cover, NDVI, crops and irrigation
kyc/soil.py         SoilGrids, texture, soil groups, water holding, K factor
kyc/erosion.py      RUSLE and HAND hazard classes
kyc/water.py        NRLD dams, OpenStreetMap water features, JRC surface water
kyc/layers.py       your own layers
kyc/context.py      districts, states, population
kyc/analysis.py     the Analysis tab's calculations
kyc/report.py       PDF, Excel, GIS zip, study area paragraph
kyc/limits.py       the limits text
kyc/stats.py        Mann-Kendall, SPI, flood frequency, baseflow filter
```

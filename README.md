# Know Your Catchment

Everything about any catchment in India in one place, from free open data. Click an outlet (or upload a
boundary) and the app finds the catchment, splits it into SWAT-style subbasins, and builds a report on terrain,
IMD weather, water balance, land use, crops, soil, erosion, dams and more. An **Analysis** tab lets you explore the
data your own way, and everything can be downloaded as a PDF, an Excel workbook and QSWAT-ready GIS files.

For the 472 gauged CAMELS-IND catchments (with observed streamflow), use the companion app
[CAMELS-IND Explorer](https://hpmadival.github.io/CAMELS-IND-Explorer). For SWAT input files, use
[SWAT Saathi](https://swat-saathi.streamlit.app).

## How it works

**① Your catchment** — the SWAT Saathi delineation screen. One map with light, dark, street, satellite and
topographic base maps, the India outline, the IMD rainfall (0.25°) or temperature (1°) grid, place search, live
coordinates and full screen. Three ways in:
- **📍 Click the outlet** with the marker tool (it moves onto the biggest river within the distance you set),
- **⌨️ Type coordinates**, or
- **🗺️ Upload or draw a boundary** (shapefile, GeoJSON, GeoPackage, KML, or draw ⬠ / ▭ on the map).

The catchment is traced at 90 m in a square that grows by itself, then re-traced at 30 m. A progress bar shows the
time left and how long it took. Then a **stream threshold slider** (each value shows how many subbasins it gives),
five summary cards, the Subbasins and Catchment numbers tables, and a delineation zip (QSWAT-ready shapefiles,
flow grids, tables, GeoJSON).

**② The report** — ⚡ Quick, 🔬 Full or 🧩 your own choice, with a progress bar (step, % done, time left, time so far)
and the time each part took. Add your own layers and a daily streamflow file here or later.

**③ Results** — buttons for each section:
- **Overview**: key numbers, the auto-written study area paragraph, timings.
- **Maps**: every map as a layer on an interactive map (elevation with hill shading, slope, aspect, wetness index,
  stream order, land cover and change, NDVI, cropping intensity, irrigated cropland, soil texture, soil groups, clay,
  sand, carbon, water holding, curve number, HAND, erosion, surface water), with opacity, base map, subbasins,
  streams and the IMD cells on top. Each map downloads as a GeoTIFF with its QGIS style.
- **One section per topic** (terrain, subbasins, meteorology with **both IMD grids**, hydrology, land use, crops,
  soil, erosion, dams and water bodies, context, your layers).
- **Weather Lab** — the IMD Data Puller for the catchment and every subbasin: daily, yearly, anomaly, month-by-year
  heatmap, average year, compare subbasins, a **subbasin rainfall map with a year slider**, rain indices, trends,
  design rainfall (Gumbel and GEV by L-moments, 1–5 days), SPI drought periods and the IMD cells map.
- **Engineering Lab** — a monthly **water balance** (Thornthwaite–Mather bucket with sliders for root depth and
  quick runoff, checked against your flow if uploaded); a **design flood** for 2–100 years (IMD design rain + SCS
  curve number + SCS unit hydrograph, with a choice of time of concentration, ground wetness and storm pattern);
  and **What if?** sliders (turn farmland into built-up area or forest, change the rain) showing the change in
  runoff, the 100-year flood and soil erosion.
- **Streamflow Lab** — upload daily flow; data check (availability strip, gap list, longest gap); fill short gaps
  with flags, or send long gaps to **[Hydro Gap Fill](https://hpmadival.github.io/Hydro-Gap-Fill/)** with a ready
  CSV and bring the filled file back; then hydrograph with IMD rainfall, flow duration curve, seasonal pattern,
  water balance by June–May water year, CAMELS signatures, baseflow, flood frequency (Gumbel, GEV, Log-Pearson III),
  recession (Brutsaert–Nieber), an event explorer and a **GR4J rainfall-runoff model** (automatic calibration and
  validation, sliders for the four parameters, gap-free download).
- **Explorer** — any series, any time step, nine views, statistics and CSV.
- **Engineering Lab → Future climate** — change in rainfall, extremes and temperature for 2031–2050 against
  1995–2014 from seven high-resolution CMIP6 models (Open-Meteo climate service), what it means for runoff, water
  shortage and the 100-year flood, and a future daily weather file (delta method on the IMD record).
- **Satellite** — a cloud-free Sentinel-2 picture of the catchment for any season and year since 2017, the NDWI water
  index and an open-water map with its area; GeoTIFF downloads.
- **3D view** — turn and tilt the catchment over satellite or map tiles with the boundary and streams, or a 3D picture
  from the app's own DEM.
- **Compare** — put catchments side by side; save a catchment's numbers as a small card file and load cards later.
- **Downloads** — PDF report, Excel, GIS zip, every map for QGIS (GeoTIFF + .qml), Google Earth KMZ, daily weather.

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

### IMD pack: much faster weather (recommended)

IMD serves only whole-India files, one per year (rainfall: 25 MB a year), from a slow server. The **IMD pack** is a
compact copy cut into tiles and kept as files of this repository's GitHub Release `imd-pack-v1`; a catchment then
needs only a few MB. Build it once a year in Colab with `tools/build_imd_pack.py` (the steps are at the top of that
file). Years not in the pack, and every year if there is no pack, still come from IMD. To use a pack somewhere
else, set `KYC_IMD_PACK` to its address.

### Faster districts (optional)

District and state names come from geoBoundaries. To skip that download (and its occasional time-outs), put the two
"simplified" geoBoundaries files for India in the `data` folder with these names:

- `data/india-districts.geojson` ← geoBoundaries-IND-ADM2_simplified.geojson
- `data/india-states.geojson` ← geoBoundaries-IND-ADM1_simplified.geojson

Without them the app downloads the files once per server start and keeps a copy.

Population comes from WorldPop's 1 km population map of India (R2025A, 2025; one 16 MB file, downloaded once per
server start). To skip that download too, put the file in `data/india-population-1km.tif`.

### Big catchments and memory

The free Streamlit server has about 2.7 GB of memory. To stay safe, every delineation is kept under a *cell budget*
of 4 million cells: small catchments are traced at 30 m, big ones automatically at coarser cells (45 m, 60 m, 90 m,
135 m, 180 m …). Only the catchment's own box is loaded, not the whole search square. Heavy jobs (delineation, the
report, PDF, GIS and maps downloads) run one at a time, so two visitors can't crash the server together.

On your own computer you can raise the budget, for example `KYC_CELL_BUDGET=12000000 streamlit run app.py`
(about 12 million cells needs roughly 4–5 GB of memory).

## Project layout

```
app.py              the app: ① catchment, ② report, ③ results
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
kyc/maps.py         interactive map layers, GeoTIFF + QGIS styles, Google Earth KMZ
kyc/tracker.py      progress bar with time left and time taken (from SWAT Saathi)
kyc/streamflow.py   Streamflow Lab calculations (gaps, signatures, events, flood frequency)
kyc/engineering.py  water balance, design flood, what-if and GR4J calculations
kyc/ui_engineering.py  Engineering Lab screen
kyc/jobs.py         one heavy job at a time on the server
kyc/climate.py      future climate (Open-Meteo CMIP6 HighResMIP)
kyc/satellite.py    Sentinel-2 photo and NDWI water map
kyc/view3d.py       3D view
kyc/compare.py      catchment cards and comparison
kyc/ui_views.py     Satellite, 3D view and Compare screens
kyc/ui_weather.py   Weather Lab screen (IMD Data Puller views)
kyc/ui_flow.py      Streamflow Lab screen
kyc/ui_explorer.py  Explorer screen
kyc/imdp_analysis.py, kyc/imdp_charts.py   from the IMD Data Puller (design rainfall, SPI, charts)
kyc/context.py      districts, states, population
kyc/analysis.py     the Explorer's calculations
kyc/report.py       PDF, Excel, GIS zip, study area paragraph
kyc/limits.py       the limits text
kyc/stats.py        Mann-Kendall, SPI, flood frequency, baseflow filter
```

# Know Your Catchment

A one-stop web app to learn everything about a catchment in India using free, open data.

You define a catchment, and the app downloads the data, runs the analyses, and gives you maps, tables, a
ready-to-paste study area paragraph, a PDF report, an Excel workbook and GIS files.

## Four ways to define the catchment

1. **Click the outlet on a map.** The app downloads the 30 m Copernicus DEM around the point and traces the catchment.
2. **Start from a CWC gauging station.** Pick a gauge from the list. If its published area is known, the app snaps the
   gauge to a river big enough to match, and compares the delineated area with the published one.
3. **Type the outlet's latitude and longitude.**
4. **Upload a boundary**: a zipped shapefile, GeoJSON, KML or GeoPackage, with an optional outlet point.

## What it analyses

| Module | What you get |
|---|---|
| Terrain and shape | Area, perimeter, basin length, longest flow path, form factor, circularity, elongation, compactness, Strahler stream orders, bifurcation ratio, drainage density, stream frequency, texture, relief ratio, ruggedness, hypsometric curve and integral, slope and aspect maps, wetness index (TWI), long profile, 10–85 channel slope, time of concentration (Kirpich, California, Giandotti) |
| Meteorology | IMD 0.25° or NASA POWER rainfall, temperature, humidity, wind and sunshine; FAO-56 Penman-Monteith and Hargreaves PET; yearly, monthly and seasonal summaries; rainfall extremes (Rx1day, Rx5day, R10mm, R20mm, R95p, CDD, CWD, SDII); Mann-Kendall trends with Sen's slope; SPI-3 and SPI-12 drought index; aridity index |
| Hydrology and water balance | MODIS actual ET, rainfall minus ET, Budyko plot, SCS curve number map and runoff estimate. If you upload daily flow: flow duration curve, Lyne-Hollick baseflow index, runoff coefficient, recession analysis, flood frequency (Gumbel, Log-Pearson III), flow trends |
| Land use and land cover | ESA WorldCover 2021 (10 m) class areas; Esri 10 m annual maps from 2017 with a change matrix |
| Crops and irrigation | MODIS NDVI through the seasons, kharif, rabi and summer cropping, cropping intensity, likely irrigated cropland, cropland trend |
| Soil | SoilGrids 2.0 sand, silt, clay, organic carbon, bulk density, pH; USDA texture; field capacity, wilting point, water holding capacity, Ksat; hydrologic soil groups; RUSLE K factor |
| Erosion and hazards | RUSLE soil loss map and classes, sediment yield estimate, HAND flood-prone low land |
| Dams, reservoirs and irrigation | Dams, weirs, reservoirs, tanks, canals and rivers from OpenStreetMap; your own dam and irrigation project lists; JRC surface water history |
| Context | Districts and states with their areas, WorldPop population, towns |

The **Limits** tab (and the last page of the PDF) explains what each result can and cannot tell you.

## Put it online (Streamlit Community Cloud)

1. Create a new GitHub repository (for example `know-your-catchment`) and upload all these files, keeping the
   `kyc` and `data` folders and the `.streamlit` folder.
2. Go to share.streamlit.io, choose **Create app**, pick the repository, and set the main file to `app.py`.
3. Open **Advanced settings** and choose **Python 3.12**. Some libraries, including pysheds and numba, are not yet
   reliable on 3.13.
4. Deploy. The first build takes about 5 to 10 minutes.

To run it on your own computer instead:

```
pip install -r requirements.txt
streamlit run app.py
```

## Adding your own lists (CSV files in the `data` folder)

These three files ship with column headings only. Fill them in and upload them to GitHub, and the app will use them.
The column names are flexible: `lat`, `latitude`, `gauge_lat` and similar all work.

**`data/cwc-gauges.csv`**: the CWC gauging stations people can start from.

```
Station name,Station code,River,Basin,State,Latitude,Longitude,Catchment area (km²)
```

A good source is the gauge metadata file in CAMELS-IND (Mangukiya et al., 2025), which covers 472 CWC
stations with coordinates and catchment areas. The India-WRIS station list is another source. The catchment area
column is optional, but it is strongly recommended because it makes snapping much more reliable.

**`data/dams.csv`**: for example, dams from the CWC National Register of Large Dams (NRLD).

```
Name,Type,River,State,Year completed,Height (m),Gross storage (MCM),Purpose,Latitude,Longitude
```

**`data/irrigation-projects.csv`**: major and medium irrigation projects (for example from India-WRIS).

```
Name,Category,River,State,Culturable command area (ha),Status,Latitude,Longitude
```

Users can also upload these lists in the app (Step 1 for gauges, Step 2 for dams and projects) without changing GitHub.

## Streamflow file format

A CSV with a date column and a discharge column in m³/s, one row per day:

```
Date,Discharge
01-06-2001,12.4
02-06-2001,15.1
```

## Data sources

Copernicus GLO-30 DEM, ESA WorldCover, Esri/Impact Observatory land cover, MODIS NDVI and ET, and JRC Global Surface
Water are read from Microsoft Planetary Computer (no login needed). Other sources: IMD gridded data (through
imdlib), NASA POWER, ISRIC SoilGrids 2.0, OpenStreetMap (Overpass API), geoBoundaries and WorldPop. Full references
are listed in the app's Downloads tab and in the PDF.

## Project layout

```
app.py              the web app (three steps and the result tabs)
kyc/catchment.py    DEM download, delineation, streams, flow paths, HAND
kyc/terrain.py      morphometry
kyc/meteo.py        weather data, PET, extremes, trends, SPI
kyc/hydro.py        water balance, Budyko, curve number, streamflow analysis
kyc/landcover.py    land cover, NDVI, crops and irrigation
kyc/soil.py         SoilGrids, texture, soil groups, water holding, K factor
kyc/erosion.py      RUSLE and HAND hazard classes
kyc/water.py        dams, reservoirs, canals, surface water
kyc/context.py      districts, states, population
kyc/report.py       PDF, Excel, GIS zip, study area paragraph
kyc/limits.py       the limits text
kyc/stats.py        Mann-Kendall, SPI, flood frequency, baseflow filter
```

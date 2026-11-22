"""Plain-English limits of the app, shown in the Limits tab and in the PDF."""

LIMITS = [
    ("Catchment size", "Delineating from a clicked outlet or a CWC gauge searches a square box around the point, up to "
     "150 km in each direction. That covers catchments up to roughly 20,000–40,000 km², depending on shape. For bigger "
     "basins (for example the whole Krishna or Godavari), upload the boundary shapefile instead."),
    ("Cell size changes with size", "To fit in the free server's memory (about 1 GB), the DEM grid is about 3,000 × 3,000 "
     "cells at most. Small catchments get 30 m cells; a 300 km wide area gets about 100 m cells. Coarser cells give "
     "shorter stream lengths and gentler slopes, so morphometric values are scale dependent."),
    ("Stream threshold", "Stream counts, orders, drainage density and bifurcation ratios depend on the stream threshold "
     "you choose. Always report the threshold with these numbers."),
    ("DEM quality", "The Copernicus 30 m DEM is a surface model: in towns and forests it measures rooftops and tree tops. "
     "In very flat areas (deltas, coastal plains) the delineated boundary can go wrong; check it against a toposheet or "
     "the CWC/India-WRIS boundary."),
    ("CWC gauges", "The app only knows the gauges you put in data/cwc-gauges.csv (or upload). Gauge coordinates are often "
     "rounded, so the app snaps the gauge to the nearest river cell; always compare the delineated area with the "
     "published catchment area shown next to it."),
    ("Rainfall data", "IMD 0.25° gridded rainfall is the best choice for India but downloads about 25 MB per year, so long "
     "periods take a few minutes. NASA POWER (0.5°) is much faster but smooths out local rain, especially along the "
     "Western Ghats. Humidity, wind and sunshine always come from NASA POWER."),
    ("Small catchments and grid data", "Gridded weather data (0.25°–0.5°, roughly 25–50 km) cannot see differences inside "
     "a small catchment. Below about 500 km², treat rainfall statistics as regional values."),
    ("Evapotranspiration", "MODIS actual ET (500 m) is a satellite model estimate and is known to be biased in irrigated "
     "and urban areas. Rainfall minus ET is therefore an approximate water yield."),
    ("Groundwater (GRACE)", "GRACE groundwater storage is not included yet: its cells are about 300 km wide, larger than "
     "most catchments, and its free download needs a NASA Earthdata login."),
    ("Streamflow", "The app has no built-in flow data. CWC daily flow must be requested from India-WRIS (or taken from "
     "CAMELS-IND) and uploaded as a CSV. Flood frequency needs at least 8 years of record; 20 or more is better."),
    ("Land cover", "ESA WorldCover and Esri 10 m maps are machine-classified from Sentinel-2. Expect errors between "
     "cropland, grassland and shrubland, and in hilly or cloudy areas. The two products use different class lists."),
    ("Crops and irrigation", "Cropping intensity and 'likely irrigated' areas are estimates from MODIS NDVI (250 m). "
     "The app cannot tell crop types apart, and small fields mix with their surroundings at 250 m."),
    ("Soil", "SoilGrids values are global machine-learning predictions at 250 m, not field surveys. Soil groups, water "
     "holding and K factor are derived from them with pedotransfer equations. For design work use NBSS&LUP maps."),
    ("Erosion", "RUSLE gives long-term average sheet and rill erosion only. It does not include gully, stream-bank or "
     "landslide erosion, and the sediment delivery ratio is an empirical rough guide."),
    ("Dams, reservoirs, canals", "These come from OpenStreetMap, which is mapped by volunteers. Big dams and main canals "
     "are usually present; small tanks, check dams and distributaries are often missing. For official lists add the "
     "CWC National Register of Large Dams and India-WRIS irrigation projects as CSV files."),
    ("Boundaries and population", "District and state outlines come from geoBoundaries and may not match official "
     "Survey of India boundaries. Population is the WorldPop 2020 model estimate."),
    ("Internet services", "Every data set is downloaded live from free public servers (Microsoft Planetary Computer, IMD, "
     "NASA, ISRIC, OpenStreetMap, WorldPop). If one is busy or down, that part of the report is skipped and a note is shown; "
     "simply run it again later."),
    ("Not for design without checks", "This tool is for quick exploration, teaching and first-cut research. Check key "
     "numbers against field data and official sources before using them in design or decisions."),
]

"""Plain-English limits of the app, shown in the Limits tab and in the PDF."""

LIMITS = [
    ("Catchment size", "Clicking an outlet searches a square that grows from 50 km to 300 km wide. Catchments that "
     "still touch its edge (roughly over 30,000–50,000 km², like the whole Krishna or Godavari) are cut off: upload "
     "their boundary instead."),
    ("Cell size", "To stay inside the free server's memory, the app keeps every job under about 4 million cells. "
     "Catchments up to roughly 3,000 km² are traced at 30 m. Bigger ones get coarser cells automatically: about "
     "45–60 m up to 10,000 km², 90–135 m up to 30,000 km², and 180 m or more beyond that. Coarser cells give "
     "shorter streams and gentler slopes. The cell size used is always shown. Running the app on your own computer "
     "with a bigger KYC_CELL_BUDGET gives finer cells."),
    ("Busy server", "Delineation, the report and the big downloads run one at a time on the server. If another "
     "visitor's job is running, yours waits with a 'queued' message and then starts by itself."),
    ("Stream threshold", "Stream counts, orders, drainage density and the number of subbasins depend on the threshold. "
     "Always report it. The app makes at most 400 subbasins."),
    ("DEM quality", "The Copernicus DEM is a surface model: in towns and forests it measures rooftops and tree tops. In "
     "very flat areas the boundary can go wrong; burning in the major rivers helps, but check against a toposheet."),
    ("Outlet snapping", "Your point is moved onto the biggest river within 1 km. Near a confluence this can pick the "
     "wrong branch: check the outlet marker and click closer to the right river if needed."),
    ("IMD data", "Rainfall is IMD 0.25° (about 27 km) and temperature 1° (about 110 km) gridded data. Small catchments "
     "sit inside one or two cells, so treat their rainfall as a regional value. Each IMD year is downloaded once "
     "(about 25 MB for rainfall); the first run of a long period takes a few minutes, later runs are fast. IMD's "
     "server is sometimes busy: run again later and only missing years are fetched."),
    ("NASA POWER", "Humidity, wind and sunshine come from NASA POWER (0.5°, from 1981). They are needed for "
     "Penman-Monteith PET. IMD has no such variables."),
    ("Evapotranspiration", "MODIS actual ET (500 m) is a satellite model estimate and is known to be biased in irrigated "
     "and urban areas. Rainfall minus ET is therefore an approximate water yield."),
    ("Maps", "Interactive maps and the map downloads are stored at up to 1,200 cells on a side, so for big catchments "
     "they are slightly coarser than the analysis grid. The analysis itself uses the full grid."),
    ("Weather Lab", "Design rainfall needs at least 10 complete years and is less certain for 50 and 100 years; "
     "rainfall for each subbasin is made only up to 100 subbasins."),
    ("Streamflow Lab", "Short gaps are filled only by joining the values on either side and are flagged; long gaps "
     "should be filled in Hydro Gap Fill. Signatures use CAMELS definitions and need several complete years; flood "
     "frequency needs at least 8 water years."),
    ("Groundwater (GRACE)", "Not included: GRACE cells are about 300 km wide and its free download needs a login."),
    ("Streamflow", "The app has no built-in flow data. Upload daily flow as a CSV. For the CAMELS-IND gauges, use the "
     "CAMELS-IND Explorer app instead."),
    ("Land cover", "ESA WorldCover and Esri 10 m maps are machine-classified from Sentinel-2. Expect confusion between "
     "cropland, grassland and shrubland. The two products use different class lists."),
    ("Crops and irrigation", "Cropping intensity and 'likely irrigated' areas are estimates from MODIS NDVI (250 m). "
     "Crop types cannot be told apart, and small fields mix with their surroundings."),
    ("Soil", "SoilGrids values are global predictions at 250 m, not field surveys. Soil groups, water holding and K "
     "factor come from pedotransfer equations. For design work use NBSS&LUP maps."),
    ("Erosion", "RUSLE gives long-term sheet and rill erosion only, not gully, bank or landslide erosion. The sediment "
     "delivery ratio is a rough empirical guide."),
    ("Dams, reservoirs, canals", "Large dams come from the CWC National Register of Large Dams kept in the app (a dam is "
     "counted when its mapped point lies inside the catchment). Rivers, canals, reservoirs, tanks and weirs come live "
     "from OpenStreetMap: big features are usually mapped, small tanks and distributaries often are not. Add your "
     "own lists with 'Your own layers'."),
    ("Boundaries and population", "District and state outlines come from geoBoundaries and may not match official "
     "Survey of India boundaries. Population is the WorldPop 2025 model estimate (R2025A, 1 km)."),
    ("Internet services", "All data are downloaded live from free public servers. If one is busy, that part is skipped "
     "with a note; run it again later."),
    ("Not for design without checks", "This tool is for quick exploration, teaching and first-cut research. Check key "
     "numbers against field data and official sources before design or decisions."),
    ("Engineering Lab", "The monthly water balance is a simple bucket (Thornthwaite–Mather): good for seasons and "
     "years, not for single storms. The design flood uses one SCS unit hydrograph for the whole catchment and IMD "
     "1-day rain × 1.13 as the 24-hour rain; it is a planning check, not a replacement for the CWC flood estimation "
     "reports, and it is crude above a few thousand km². What-if results only change land cover and rainfall; slope, "
     "soils and river channels stay the same."),
    ("GR4J", "GR4J is a lumped model: one set of four numbers for the whole catchment. It struggles where dams, "
     "diversions or big irrigation withdrawals change the flow, and it needs at least about three years of flow that "
     "overlap the weather period. Always look at the validation scores, not only the calibration ones."),
    ("Future climate", "Comes from seven high-resolution CMIP6 models (HighResMIP) through the free Open-Meteo "
     "climate service: one emission path only (close to a high-emission future) and only up to 2050. The models are "
     "20–50 km wide, so small catchments get the change of the surrounding region. The app uses only the change "
     "between 1995–2014 and 2031–2050 (delta method), which keeps today's day-to-day pattern and does not capture "
     "changes in how rain falls within a month. For SSP2-4.5 or the end of the century, see the World Bank Climate "
     "Change Knowledge Portal or NEX-GDDP-CMIP6."),
    ("Satellite", "Sentinel-2 pictures exist from 2017. During the monsoon most scenes are cloudy, so the water map can "
     "have holes. NDWI can miss water under weeds or very muddy water and can mark wet fields or shadows as water; "
     "move the threshold and check against the photo. Big catchments are shown with coarser pixels."),
    ("3D view", "The interactive view uses the AWS Terrain Tiles for the ground (not the app's DEM), so small "
     "differences from the app's own heights are normal. The boundary and streams are lifted with the app's DEM."),
    ("Compare", "Cards only hold the numbers the report made. Compare catchments made with the same report type and "
     "a similar weather period, and remember that numbers like stream counts depend on the stream threshold."),
]

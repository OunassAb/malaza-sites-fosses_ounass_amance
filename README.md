# Ditch sites of Antananarivo, Madagascar – remote sensing & GIS

**Done by:** OUNASS Abdelaziz · DAGBA Honorin Amance Widékon
**Course:** Master 1 GMS, Aix-Marseille Université – Prof. Sébastien Gadal
**Live site (interactive map, methodology, results):** https://ounassab.github.io/malaza-sites-fosses_ounass_amance/

## Summary
Analysis of **18 ancient ditch sites** ("sites à fossés") in the Antananarivo region around the reference site **Malaza 1** (47.35237° E, 18.76820° S, UTM 38S), a 25.6 km² window of the Central Highlands of Madagascar. Hypothesis of the course: *water control → rice agriculture → population*.

Main findings (n = 18): 15 sites on crests/summits, median elevation 1,287 m, median distance to the nearest stream 231 m, to probable rice 139 m; sites are significantly higher, flatter and more dominant (TPI) than 2,000 random points; no significant preferred aspect (Rayleigh p = 0.115); Malaza 1 is a high crest site (1,353 m, TPI +30.7 m). See the website for details and limits.

## Repository structure
```
README.md
docs/                       GitHub Pages site (index.html + assets/{images,data,overlays})
inputs/                     site_centres_validated.gpkg (18 digitised centres)
scripts/malaza_pipeline.py  full analysis (QGIS Python console)
outputs/tables|figures|rasters|vectors|terrset_export
qgis/malaza_ditch_sites.qgz QGIS project
```
Raw data (DEM, Sentinel-2 indices, hydrology) stay in the shared course data folders and are referenced by path in the script; they are not duplicated here.

## Reproduce
Open the QGIS 3.44 Python console and run:
```python
exec(open(r"<project>\scripts\malaza_pipeline.py", encoding="utf-8").read())
```
Tools: QGIS (GDAL, OpenCV, NumPy, SciPy, Matplotlib), TerrSet (upstream processing), JASP (Spearman correlations).

## Data policy
Pléiades imagery is restricted (course use only) and is **not** included; no Pléiades-derived raster or value is published. Open data used: Copernicus GLO-30 DEM and Sentinel-2.

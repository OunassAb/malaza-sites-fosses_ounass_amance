# -*- coding: utf-8 -*-
"""
Malaza ditch sites - analysis pipeline (QGIS Python console: GDAL, OpenCV, NumPy, SciPy, Matplotlib).

Starts from the 18 ditch-site centres digitised by the students (photo-interpretation) and computes, for each site:
typology (relative), terrain (elevation, slope, aspect, TPI, TWI), hydrology (distance to streams / water),
probable rice and an indicative carrying capacity, plus a comparison with random points.
It also exports the web data (GeoJSON, map overlays) used by the GitHub Pages site.

Run (QGIS Python console):
    exec(open(r"<project>\\scripts\\malaza_pipeline.py", encoding="utf-8").read())

Raw data are NOT copied: they are read from the shared data folders of the course project (see DATA paths below).
Pleiades imagery is restricted data: Pleiades-derived values stay in outputs/tables_local (never published).
"""
import os, json, math, time, csv, shutil, traceback
import numpy as np, cv2
from osgeo import gdal, ogr, osr

# ------------------------------------------------------------------ paths
ROOT = r"C:\Users\OUNASS\Desktop\MALAZA 1"                      # shared project folder (raw data live here, untouched)
OUT = ROOT + r"\Malaza_Ditch_Sites_Project"                       # this organised project
DATA_DEM = ROOT + "\\donn\u00e9es\\mnt\\GeoTIFF"
DATA_IDX = ROOT + r"\traitement\indices\GeoTIFF"
DATA_HYD = ROOT + r"\test_projet_malaza\03_partie2_analyse\hydrologie"
DATA_STREAMS = ROOT + r"\test_projet_malaza\gis\hydrologie\cours_eau_lignes.gpkg"
CENTRES_SRC = ROOT + r"\test_2\02_detection\sites_candidats.gpkg"   # layer "sites_centres" (students' digitised centres)
MALAZA1_SHP = ROOT + r"\Projet SIG MADA\MALAZA 1.shp"
COMPOSITE = ROOT + r"\traitement\composites_couleur\GeoTIFF\cc_S2_20250630_B04B03B02_10m_couleurs_naturelles.tif"

D_IN = OUT + r"\inputs"
D_TAB = OUT + r"\outputs\tables"
D_LOC = OUT + r"\outputs\tables_local"
D_FIG = OUT + r"\outputs\figures"
D_RAS = OUT + r"\outputs\rasters"
D_VEC = OUT + r"\outputs\vectors"
D_TS = OUT + r"\outputs\terrset_export"
D_QGS = OUT + r"\qgis"
D_WEB = OUT + r"\docs\assets\data"
D_OV = OUT + r"\docs\assets\overlays"
D_SCR = OUT + r"\scripts"
TMP = OUT + r"\_tmp"
CENTRES = D_IN + r"\site_centres_validated.gpkg"

P = dict(
    malaza_lon=47.35237, malaza_lat=-18.76820,
    paddy_yield_t_ha=2.5, milling_rate=0.65, rice_kg_per_person_year=150.0,   # indicative agronomic assumptions
    rice_slope_max_deg=5.0, rice_dndvi_min=0.10, rice_twi_percentile=50,
    tpi_crest_m=4.0, tpi_valley_m=-4.0,
    site_diameter_m=100.0, n_random=2000, seed=42,                              # mean ditch-site diameter ~100-112 m (Accima, 2025)
)
TY = {"occ": "occupied (built-up / bare soil)", "cul": "cultivated (rice / crops)",
      "irr": "irrigation / water", "aba": "abandoned / fallow"}
TY_COL = {TY["occ"]: "#d95f02", TY["cul"]: "#1b9e77", TY["irr"]: "#1f78b4", TY["aba"]: "#7570b3"}
OCT = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
LOCAL_ONLY = ("ndvi_phr", "ndvi_phr_std", "ndwi_phr", "contrast_phr")        # Pleiades-derived: never published
T0 = time.time()


def log(m):
    try:
        os.makedirs(TMP, exist_ok=True)
        with open(TMP + r"\journal.txt", "a", encoding="utf-8") as f:
            f.write("[%4ds] %s\n" % (time.time() - T0, m))
    except Exception:
        pass
    print(m)


def ld(path):
    ds = gdal.Open(path)
    a = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
    nd = ds.GetRasterBand(1).GetNoDataValue()
    if nd is not None and not (isinstance(nd, float) and math.isnan(nd)):
        a[a == nd] = np.nan
    a[~np.isfinite(a)] = np.nan
    return a, ds.GetGeoTransform()


def px(gt, xy):
    return np.c_[(xy[:, 0] - gt[0]) / gt[1] - 0.5, (xy[:, 1] - gt[3]) / gt[5] - 0.5]


def pmask(shape, pxy, k=1.0):
    c = pxy.mean(axis=0)
    p = c + (pxy - c) * k
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(p * 16).astype(np.int32)], 1, shift=4)
    return m.astype(bool)


def nm(a, m):
    v = a[m]; v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def nsd(a, m):
    v = a[m]; v = v[np.isfinite(v)]
    return float(v.std()) if v.size > 1 else float("nan")


def zones(shape, pxy):
    return pmask(shape, pxy, 0.8), pmask(shape, pxy, 1.07) & ~pmask(shape, pxy, 0.93), pmask(shape, pxy, 1.40) & ~pmask(shape, pxy, 1.15)


def contrast(a, i, b, o):
    ext = np.concatenate([a[i], a[o]]); ext = ext[np.isfinite(ext)]
    bb = a[b]; bb = bb[np.isfinite(bb)]
    if ext.size < 5 or bb.size < 3:
        return float("nan")
    return float(abs(bb.mean() - ext.mean()) / (ext.std() + 1e-6))


def octant(a):
    return int(((a + 22.5) % 360.0) // 45.0)


def main():
    for d in (D_IN, D_TAB, D_LOC, D_FIG, D_RAS, D_VEC, D_TS, D_QGS, D_WEB, D_OV, D_SCR, TMP):
        os.makedirs(d, exist_ok=True)
    log("parameters: " + str(P))
    # ---------- input centres (copied once, geometry only) ----------
    if not os.path.exists(CENTRES):
        gdal.VectorTranslate(CENTRES, CENTRES_SRC, format="GPKG", layers=["sites_centres"], layerName="site_centres",
                             selectFields=[], dstSRS="EPSG:32738")
        log("centres copied to inputs/")
    # ---------- rasters (read from the shared data folders) ----------
    dem, g10 = ld(DATA_DEM + r"\MNT_GLO30_10m.tif")
    slope, _ = ld(DATA_DEM + r"\pente_deg_GLO30_10m.tif")
    twi, _ = ld(DATA_HYD + r"\twi_indice_topographique.tif")
    strm, _ = ld(DATA_HYD + r"\cours_eau_segments.tif")
    nd_dry, _ = ld(DATA_IDX + r"\ndvi_S2_20250630_10m.tif")
    nd_wet, _ = ld(DATA_IDX + r"\ndvi_S2_20260327_10m.tif")
    mw_wet, _ = ld(DATA_IDX + r"\mndwi_S2_20260327_10m_swir1_pansharp.tif")
    ndvi_p, g2 = ld(DATA_IDX + r"\ndvi_PHR_20250425_2m.tif")       # Pleiades (restricted)
    ndwi_p, _ = ld(DATA_IDX + r"\ndwi_PHR_20250425_2m.tif")        # Pleiades (restricted)
    S10 = dem.shape; S2 = ndvi_p.shape
    log("rasters read: 10 m grid %s, 2 m grid %s" % (S10, S2))
    # ---------- centres -> discs ----------
    ds = ogr.Open(CENTRES, 0); Lc = ds.GetLayer(0)
    cen = sorted((f.GetFID(), f.GetGeometryRef().GetX(), f.GetGeometryRef().GetY()) for f in Lc)
    ds = None
    sites = []
    for fid, x, y in cen:
        t = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        r0 = P["site_diameter_m"] / 2.0
        sites.append(dict(xy=np.c_[x + r0 * np.cos(t), y + r0 * np.sin(t)], rayon=r0, fid=fid, cx=x, cy=y))
    n = len(sites)
    if n == 0:
        log("no centre: stop"); return
    log("%d centres read -> discs of %.0f m diameter" % (n, P["site_diameter_m"]))
    s_wgs = osr.SpatialReference(); s_wgs.ImportFromEPSG(4326); s_wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    s_utm = osr.SpatialReference(); s_utm.ImportFromEPSG(32738); s_utm.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    mx, my, _ = osr.CoordinateTransformation(s_wgs, s_utm).TransformPoint(P["malaza_lon"], P["malaza_lat"])
    # ---------- aspect from the DEM ----------
    dem_g = np.where(np.isfinite(dem), dem, np.nanmean(dem)).astype(np.float32)
    gy_, gx_ = np.gradient(dem_g, 10.0)
    asp = (np.degrees(np.arctan2(-gx_, gy_)) % 360.0).astype(np.float32)     # azimuth of the downslope direction, 0 = north
    asp[~np.isfinite(dem)] = np.nan
    ok_a = (np.nan_to_num(slope, nan=0) >= 2.0).astype(np.float32)           # slope < 2 deg: aspect undefined
    sn_ = cv2.blur(np.sin(np.radians(asp)).astype(np.float32) * ok_a, (9, 9)); cs_ = cv2.blur(np.cos(np.radians(asp)).astype(np.float32) * ok_a, (9, 9))
    wt_ = cv2.blur(ok_a, (9, 9))
    asp_m = (np.degrees(np.arctan2(sn_, cs_)) % 360.0).astype(np.float32); asp_m[wt_ < 0.3] = np.nan   # circular mean over ~90 m
    # ---------- hydrology ----------
    smask = np.isfinite(strm)
    dist_c = cv2.distanceTransform((~smask).astype(np.uint8), cv2.DIST_L2, 5) * 10.0
    wmask = np.nan_to_num(mw_wet, nan=-1) > 0.0
    dist_w = cv2.distanceTransform((~wmask).astype(np.uint8), cv2.DIST_L2, 5) * 10.0 if wmask.any() else np.full(S10, np.nan, np.float32)
    # ---------- probable rice (phenological proxy) ----------
    dN = nd_wet - nd_dry
    thr_d = max(P["rice_dndvi_min"], float(np.nanpercentile(dN, 75)))
    twi_thr = float(np.nanpercentile(twi, P["rice_twi_percentile"]))
    riz = (dN > thr_d) & (slope < P["rice_slope_max_deg"]) & (twi >= twi_thr)
    riz = cv2.morphologyEx(riz.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    dist_r = cv2.distanceTransform((~riz).astype(np.uint8), cv2.DIST_L2, 5) * 10.0 if riz.any() else np.full(S10, np.nan, np.float32)
    frac_riz = float(riz.mean())
    log("probable rice: dNDVI > %.3f, TWI >= %.2f, %.1f %% of the area (%.0f ha)" % (thr_d, twi_thr, 100 * frac_riz, riz.sum() * 0.01))
    ds_h = ogr.Open(DATA_STREAMS)
    streams = [(f.GetGeometryRef().Clone(), f.GetField("value")) for f in ds_h.GetLayer(0)]
    # ---------- per-site attributes ----------
    rows = []
    for i, s in enumerate(sites, 1):
        xy = s["xy"]; c = xy.mean(axis=0)
        p2 = px(g2, xy); p10 = px(g10, xy)
        i2, b2, o2 = zones(S2, p2); i10, b10, o10 = zones(S10, p10)
        r = dict(site_id=i, centre_fid=s["fid"], x_utm=round(float(s["cx"]), 1), y_utm=round(float(s["cy"]), 1), diameter_m=P["site_diameter_m"])
        r["dist_malaza1_m"] = round(math.hypot(c[0] - mx, c[1] - my), 0)
        r["is_malaza1"] = int(r["dist_malaza1_m"] < s["rayon"] * 1.1)
        r["ndvi_phr"] = round(nm(ndvi_p, i2), 3); r["ndvi_phr_std"] = round(nsd(ndvi_p, i2), 3); r["ndwi_phr"] = round(nm(ndwi_p, i2), 3)
        r["ndvi_dry_s2"] = round(nm(nd_dry, i10), 3); r["ndvi_wet_s2"] = round(nm(nd_wet, i10), 3)
        r["dndvi_wet_minus_dry"] = round(nm(dN, i10), 3); r["mndwi_wet_s2"] = round(nm(mw_wet, i10), 3)
        r["contrast_phr"] = round(contrast(ndvi_p, i2, b2, o2), 3)
        r["contrast_dry_s2"] = round(contrast(nd_dry, i10, b10, o10), 3)
        r["contrast_wet_s2"] = round(contrast(nd_wet, i10, b10, o10), 3)
        r["elevation_m"] = round(nm(dem, i10), 1); r["slope_deg"] = round(nm(slope, i10), 2); r["twi"] = round(nm(twi, i10), 2)
        cx, cy = int(round(p10[:, 0].mean())), int(round(p10[:, 1].mean()))
        cxc, cyc = min(max(cx, 0), S10[1] - 1), min(max(cy, 0), S10[0] - 1)
        disc = np.zeros(S10, np.uint8); cv2.circle(disc, (cx, cy), 30, 1, -1)
        r["tpi_300m"] = round(r["elevation_m"] - nm(dem, disc.astype(bool)), 1)
        a_ = float(asp_m[cyc, cxc])
        r["aspect_deg"] = round(a_, 0) if np.isfinite(a_) else float("nan")
        r["aspect_class"] = OCT[octant(a_)] if np.isfinite(a_) else "flat"
        r["position"] = "summit / crest" if r["tpi_300m"] > P["tpi_crest_m"] else ("valley floor" if r["tpi_300m"] < P["tpi_valley_m"] else "slope")
        ring = ogr.Geometry(ogr.wkbLineString)
        for x, y in xy: ring.AddPoint_2D(float(x), float(y))
        ring.AddPoint_2D(float(xy[0, 0]), float(xy[0, 1]))
        dd = [(ring.Distance(g), v) for g, v in streams]
        dmin, order = min(dd, key=lambda t: t[0])
        r["dist_stream_m"] = round(dmin, 0); r["stream_order"] = order
        r["dist_water_m"] = round(float(dist_w[cyc, cxc]), 0); r["dist_rice_m"] = round(float(dist_r[cyc, cxc]), 0)
        for rad, key in ((500, "rice_500m_ha"), (1000, "rice_1km_ha"), (2000, "rice_2km_ha")):
            m = np.zeros(S10, np.uint8); cv2.circle(m, (cx, cy), int(rad / 10), 1, -1)
            r[key] = round(float((riz & m.astype(bool)).sum()) * 0.01, 1)
        r["pop_indicative_1km"] = round(r["rice_1km_ha"] * P["paddy_yield_t_ha"] * 1000 * P["milling_rate"] / P["rice_kg_per_person_year"], 0)
        rows.append(r)
    # relative typology (percentiles of the 18 sites)
    nv = np.array([r["ndvi_phr"] for r in rows]); dnv = np.array([r["dndvi_wet_minus_dry"] for r in rows])
    tw = np.array([r["twi"] for r in rows]); nw = np.array([r["ndwi_phr"] for r in rows])
    p20 = np.nanpercentile(nv, 20); p67d = np.nanpercentile(dnv, 67); p67t = np.nanpercentile(tw, 67); p50w = np.nanpercentile(nw, 50)
    for r in rows:
        if r["ndvi_phr"] <= p20: r["typology"] = TY["occ"]
        elif r["dndvi_wet_minus_dry"] >= p67d: r["typology"] = TY["cul"]
        elif r["twi"] >= p67t and r["ndwi_phr"] >= p50w: r["typology"] = TY["irr"]
        else: r["typology"] = TY["aba"]
    log("typology: " + str({t: sum(1 for r in rows if r["typology"] == t) for t in set(r["typology"] for r in rows)}))
    # ---------- spatial statistics ----------
    C = np.array([s["xy"].mean(axis=0) for s in sites])
    Dm = np.hypot(C[:, None, 0] - C[None, :, 0], C[:, None, 1] - C[None, :, 1]); np.fill_diagonal(Dm, 1e9)
    nn = Dm.min(axis=1)
    A = (S10[1] * 10.0) * (S10[0] * 10.0)
    exp_d = 0.5 / math.sqrt(n / A); nni = float(nn.mean() / exp_d); z = float((nn.mean() - exp_d) / (0.26136 / math.sqrt(n * n / A)))
    for r, d_ in zip(rows, nn): r["dist_nearest_site_m"] = round(float(d_), 0)
    # ---------- random-point control ----------
    from scipy import stats as sst
    rng = np.random.default_rng(P["seed"])
    tpi_r = dem_g - cv2.blur(dem_g, (61, 61))
    valid = np.isfinite(dem) & np.isfinite(slope) & np.isfinite(twi)
    vy, vx = np.nonzero(valid)
    kk = rng.choice(len(vy), size=P["n_random"], replace=False); ry, rx = vy[kk], vx[kk]
    sy_ = np.array([int(round(px(g10, np.array([[s["cx"], s["cy"]]]))[0, 1])) for s in sites]).clip(0, S10[0] - 1)
    sx_ = np.array([int(round(px(g10, np.array([[s["cx"], s["cy"]]]))[0, 0])) for s in sites]).clip(0, S10[1] - 1)
    ctrl = {}
    for nom, arr in (("elevation_m", dem), ("slope_deg", slope), ("twi", twi), ("tpi_300m", tpi_r), ("dist_stream_m", dist_c), ("dist_water_m", dist_w), ("dist_rice_m", dist_r)):
        a_s = arr[sy_, sx_]; a_r = arr[ry, rx]
        a_s = a_s[np.isfinite(a_s)]; a_r = a_r[np.isfinite(a_r)]
        u = sst.mannwhitneyu(a_s, a_r, alternative="two-sided")
        ctrl[nom] = dict(median_sites=float(np.median(a_s)), median_random=float(np.median(a_r)), p_mannwhitney=float(u.pvalue), n_sites=int(a_s.size), n_random=int(a_r.size))
    log("random control: " + str({k: (round(v["median_sites"], 1), round(v["median_random"], 1), round(v["p_mannwhitney"], 3)) for k, v in ctrl.items()}))
    a_s = asp_m[sy_, sx_]; a_s = a_s[np.isfinite(a_s)]; a_r = asp_m[ry, rx]; a_r = a_r[np.isfinite(a_r)]
    ns = a_s.size; Cs = np.cos(np.radians(a_s)).mean(); Ss = np.sin(np.radians(a_s)).mean(); Rb = float(math.hypot(Cs, Ss))
    p_ray = float(math.exp(math.sqrt(1 + 4 * ns + 4 * (ns * ns - (ns * Rb) ** 2)) - (1 + 2 * ns)))
    cnt_s = np.bincount([octant(a) for a in a_s], minlength=8); cnt_r = np.bincount([octant(a) for a in a_r], minlength=8); fr_r = cnt_r / cnt_r.sum()
    chi = sst.chisquare(cnt_s, f_exp=fr_r * cnt_s.sum())
    aspect = dict(n_sites=int(ns), mean_deg=float(math.degrees(math.atan2(Ss, Cs)) % 360.0), R=Rb, p_rayleigh=p_ray,
                  sites={OCT[k]: int(cnt_s[k]) for k in range(8)}, random_pct={OCT[k]: float(100 * fr_r[k]) for k in range(8)}, p_chi2=float(chi.pvalue))
    log("aspect: mean %.0f deg, R=%.2f, Rayleigh p=%.3f, chi2 p=%.3f" % (aspect["mean_deg"], Rb, p_ray, chi.pvalue))
    # ---------- summary ----------
    def q(k):
        v = np.array([r[k] for r in rows], float); v = v[np.isfinite(v)]
        return dict(min=float(v.min()), p25=float(np.percentile(v, 25)), median=float(np.median(v)), p75=float(np.percentile(v, 75)), max=float(v.max()), mean=float(v.mean()))
    cnt = lambda k: {t: sum(1 for r in rows if r[k] == t) for t in sorted(set(r[k] for r in rows))}
    bil = dict(n_sites=n, parameters=P, thresholds=dict(rice_dndvi=thr_d, rice_twi=twi_thr, p20_ndvi_phr=float(p20), p67_dndvi=float(p67d), p67_twi=float(p67t), p50_ndwi_phr=float(p50w)),
               rice=dict(fraction=frac_riz, area_ha=float(riz.sum()) * 0.01), nearest_neighbour=dict(R=nni, z=z, mean_m=float(nn.mean()), expected_m=exp_d),
               typology=cnt("typology"), position=cnt("position"), aspect_class=cnt("aspect_class"),
               stats={k: q(k) for k in ("elevation_m", "slope_deg", "tpi_300m", "dist_stream_m", "dist_water_m", "dist_rice_m", "rice_1km_ha", "pop_indicative_1km", "contrast_dry_s2", "contrast_wet_s2", "dist_nearest_site_m")},
               share_elev_1300_1350=float(np.mean([1300 <= r["elevation_m"] <= 1350 for r in rows])),
               share_stream_250_1200=float(np.mean([250 <= r["dist_stream_m"] <= 1200 for r in rows])),
               share_stream_lt_200=float(np.mean([r["dist_stream_m"] < 200 for r in rows])),
               random_control=ctrl, aspect=aspect,
               malaza1={k: v for k, v in [r for r in rows if r["is_malaza1"]][0].items() if k not in LOCAL_ONLY} if any(r["is_malaza1"] for r in rows) else None,
               study_area=dict(elev_min=float(np.nanmin(dem)), elev_max=float(np.nanmax(dem)), elev_mean=float(np.nanmean(dem)),
                               width_km=S10[1] * 0.01, height_km=S10[0] * 0.01, area_km2=S10[0] * S10[1] * 1e-4))
    json.dump(bil, open(D_TAB + r"\summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    keys_all = list(rows[0].keys()); keys_pub = [k for k in keys_all if k not in LOCAL_ONLY]
    for path, ks in ((D_LOC + r"\sites_attributes_full.csv", keys_all), (D_TAB + r"\sites_attributes.csv", keys_pub)):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=ks, delimiter=",", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    log("summary and CSV written")
    # ---------- vectors ----------
    gp = D_VEC + r"\validated_sites.gpkg"
    if os.path.exists(gp): os.remove(gp)
    od = ogr.GetDriverByName("GPKG").CreateDataSource(gp)
    def mk(name, gt_):
        L = od.CreateLayer(name, s_utm, gt_)
        for k in keys_pub:
            v = rows[0][k]
            L.CreateField(ogr.FieldDefn(k, ogr.OFTString if isinstance(v, str) else (ogr.OFTInteger if isinstance(v, (int, np.integer)) else ogr.OFTReal)))
        return L
    LP = mk("site_discs", ogr.wkbPolygon); LC = mk("site_centres", ogr.wkbPoint)
    for s, r in zip(sites, rows):
        xy = s["xy"]
        rg = ogr.Geometry(ogr.wkbLinearRing)
        for x, y in xy: rg.AddPoint_2D(float(x), float(y))
        rg.AddPoint_2D(float(xy[0, 0]), float(xy[0, 1]))
        pg = ogr.Geometry(ogr.wkbPolygon); pg.AddGeometry(rg)
        pt = ogr.Geometry(ogr.wkbPoint); pt.AddPoint_2D(float(s["cx"]), float(s["cy"]))
        for L, g in ((LP, pg), (LC, pt)):
            ft = ogr.Feature(L.GetLayerDefn()); ft.SetGeometry(g)
            for k in keys_pub:
                v = r[k]; ft.SetField(k, v.item() if isinstance(v, (np.integer, np.floating)) else v)
            L.CreateFeature(ft)
    od.FlushCache(); od = None
    for nmv in ("site_discs", "site_centres"):
        try:
            gdal.VectorTranslate(D_TS + "\\%s.shp" % nmv, gp, format="ESRI Shapefile", layers=[nmv])
        except Exception as e:
            log("shp %s: %s" % (nmv, e))
    # ---------- rasters ----------
    def wr(path, arr, nd=-9999.0, dt=gdal.GDT_Float32, rst=True):
        d = gdal.GetDriverByName("GTiff").Create(path, S10[1], S10[0], 1, dt)
        d.SetGeoTransform(g10); d.SetProjection(s_utm.ExportToWkt())
        b = d.GetRasterBand(1); b.SetNoDataValue(nd)
        b.WriteArray(np.where(np.isfinite(arr), arr, nd).astype(np.float32 if dt == gdal.GDT_Float32 else np.uint8)); d.FlushCache()
        if rst:
            try:
                gdal.GetDriverByName("RST").CreateCopy(D_TS + "\\" + os.path.basename(path).replace(".tif", ".rst"), d)
            except Exception as e:
                log("rst %s: %s" % (os.path.basename(path), e))
        d = None
    wr(D_RAS + r"\probable_rice_10m.tif", riz.astype(np.float32), nd=255.0, dt=gdal.GDT_Byte)
    wr(D_RAS + r"\dndvi_wet_minus_dry_10m.tif", dN)
    wr(D_RAS + r"\distance_to_streams_m.tif", dist_c)
    wr(D_RAS + r"\distance_to_surface_water_m.tif", dist_w)
    wr(D_RAS + r"\distance_to_rice_m.tif", dist_r)
    wr(D_RAS + r"\aspect_deg_90m.tif", asp_m)
    log("rasters written")
    for name, fn, args in (("figures", figures, (rows, sites, riz, dem, streams, mx, my, g10, bil, nn)), ("aspect figure", fig_aspect, (bil,)),
                           ("web export", web_export, (rows, sites, riz, dem, g10, bil, s_utm, s_wgs, streams)), ("QGIS project", project, (gp,))):
        try:
            fn(*args); log(name + " written")
        except Exception:
            log("ERROR %s:\n%s" % (name, traceback.format_exc()))
    try:
        shutil.copy(globals().get("__file__", "") or (D_SCR + r"\malaza_pipeline.py"), D_SCR + r"\malaza_pipeline.py")
    except Exception:
        pass
    log("DONE")


def hillshade(dem, res=10.0, az_deg=315, alt_deg=45):
    d = np.where(np.isfinite(dem), dem, np.nanmean(dem))
    gy, gx = np.gradient(d, res)
    az, alt = np.deg2rad(az_deg), np.deg2rad(alt_deg)
    slp = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
    return np.sin(alt) * np.cos(slp) + np.cos(alt) * np.sin(slp) * np.cos(az - asp)


def figures(rows, sites, riz, dem, streams, mx, my, g10, bil, nn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ext = (g10[0], g10[0] + g10[1] * dem.shape[1], g10[3] + g10[5] * dem.shape[0], g10[3])
    hs = hillshade(dem)
    fig, ax = plt.subplots(figsize=(10, 8.2))
    ax.imshow(hs, extent=ext, cmap="gray", vmin=0.2, vmax=1)
    ax.imshow(np.ma.masked_where(~riz, riz.astype(float)), extent=ext, cmap="Greens", alpha=0.55, vmin=0, vmax=1.4)
    for g, v in streams:
        ax.plot([g.GetX(k) for k in range(g.GetPointCount())], [g.GetY(k) for k in range(g.GetPointCount())], color="#2b83ba", lw=0.8)
    for s, r in zip(sites, rows):
        if r["is_malaza1"]:
            continue
        xy = np.vstack([s["xy"], s["xy"][:1]])
        ax.plot(xy[:, 0], xy[:, 1], color=TY_COL[r["typology"]], lw=2.2)
        ax.annotate(str(r["site_id"]), (s["cx"], s["cy"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.plot([mx], [my], marker="*", color="red", ms=18, mec="k", zorder=9)
    ax.annotate("Malaza 1", (mx, my), xytext=(8, 8), textcoords="offset points", color="red", fontweight="bold")
    h = [Line2D([0], [0], color=c, lw=2, label=t) for t, c in TY_COL.items()] + [Line2D([0], [0], color="#2b83ba", lw=1, label="Streams (DEM-derived)"),
         Line2D([0], [0], marker="*", color="w", mfc="red", mec="k", ms=14, label="Malaza 1"), plt.Rectangle((0, 0), 1, 1, fc="#41ab5d", alpha=.6, label="Probable rice")]
    ax.legend(handles=h, loc="lower left", fontsize=8, framealpha=.9)
    ax.set_title("Ditch sites (validated centres), streams and probable rice - Malaza study area")
    ax.set_xlabel("UTM 38S easting (m)"); ax.set_ylabel("UTM 38S northing (m)"); ax.ticklabel_format(style="plain")
    plt.tight_layout(); plt.savefig(D_FIG + r"\fig1_study_area_map.png", dpi=170); plt.close()
    # F2 hydrology
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    d = np.array([r["dist_stream_m"] for r in rows])
    axs[0].hist(d, bins=np.arange(0, max(d.max(), 600) + 100, 100), color="#2b83ba", edgecolor="w")
    axs[0].set_xlabel("Distance to nearest stream (m)"); axs[0].set_ylabel("Number of sites")
    axs[0].axvspan(250, 1200, color="orange", alpha=.15, label="250-1200 m (Gadal et al., 2026)"); axs[0].legend(fontsize=8)
    ds_ = np.sort(d); axs[1].plot(ds_, np.arange(1, len(ds_) + 1) / len(ds_) * 100, color="#2b83ba")
    axs[1].set_xlabel("Distance (m)"); axs[1].set_ylabel("Cumulative % of sites"); axs[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(D_FIG + r"\fig2_distance_to_streams.png", dpi=170); plt.close()
    # F3 relief
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    a = np.array([r["elevation_m"] for r in rows])
    axs[0].hist(a, bins=15, color="#8c6d31", edgecolor="w"); axs[0].axvspan(1300, 1350, color="orange", alpha=.2, label="1300-1350 m (Accima, 2025)")
    axs[0].set_xlabel("Mean site elevation (m)"); axs[0].set_ylabel("Number of sites"); axs[0].legend(fontsize=8)
    pos = bil["position"]; axs[1].bar(list(pos.keys()), list(pos.values()), color=["#a6611a", "#dfc27d", "#80cdc1"][:len(pos)])
    axs[1].set_ylabel("Number of sites"); axs[1].set_title("Topographic position (TPI, 300 m)", fontsize=10)
    plt.tight_layout(); plt.savefig(D_FIG + r"\fig3_elevation_position.png", dpi=170); plt.close()
    # F4 typology and random control
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    t = bil["typology"]; axs[0].barh(list(t.keys()), list(t.values()), color=[TY_COL[k] for k in t]); axs[0].set_xlabel("Number of sites")
    axs[0].set_title("Relative functional typology", fontsize=10)
    hz = bil["random_control"]; nms = [("dist_stream_m", "Dist. stream"), ("dist_rice_m", "Dist. rice"), ("elevation_m", "Elevation"), ("slope_deg", "Slope")]
    xx = np.arange(len(nms))
    axs[1].bar(xx - .2, [hz[k]["median_sites"] / hz[k]["median_random"] for k, _ in nms], .4, color="#1b9e77", label="Sites")
    axs[1].bar(xx + .2, [1] * len(nms), .4, color="#bbb", label="Random points")
    axs[1].set_xticks(xx); axs[1].set_xticklabels([l for _, l in nms], fontsize=8); axs[1].set_ylabel("Median / random median")
    axs[1].set_title("Sites versus random points", fontsize=10); axs[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(D_FIG + r"\fig4_typology_vs_random.png", dpi=170); plt.close()
    # F5 seasonal ring contrast (Sentinel-2 only)
    fig, ax = plt.subplots(figsize=(5.2, 4))
    st = bil["stats"]
    ax.bar(["Sentinel-2\ndry season\n(30 Jun 2025)", "Sentinel-2\nend of rains\n(27 Mar 2026)"], [st["contrast_dry_s2"]["mean"], st["contrast_wet_s2"]["mean"]], color=["#d8b365", "#5ab4ac"])
    ax.set_ylabel("Mean ring contrast (standard deviations)")
    plt.tight_layout(); plt.savefig(D_FIG + r"\fig5_seasonal_contrast.png", dpi=170); plt.close()
    # F6 rice vs streams
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.scatter([r["dist_stream_m"] for r in rows], [r["rice_1km_ha"] for r in rows], c=[TY_COL[r["typology"]] for r in rows], s=34, edgecolor="k", lw=.3)
    ax.set_xlabel("Distance to nearest stream (m)"); ax.set_ylabel("Probable rice within 1 km (ha)"); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(D_FIG + r"\fig6_rice_vs_streams.png", dpi=170); plt.close()


def fig_aspect(bil):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ex = bil["aspect"]; lab = list(ex["sites"].keys()); th = np.radians(np.arange(8) * 45.0)
    fig = plt.figure(figsize=(9, 4.2))
    ax = fig.add_subplot(121, projection="polar"); ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.bar(th - 0.17, [ex["sites"][k] / max(1, ex["n_sites"]) * 100 for k in lab], width=0.34, color="#1b9e77", label="Sites")
    ax.bar(th + 0.17, [ex["random_pct"][k] for k in lab], width=0.34, color="#bbbbbb", label="Random points")
    ax.set_xticks(th); ax.set_xticklabels(lab); ax.set_title("Aspect (% per sector)", fontsize=10); ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.2, -0.15))
    ax2 = fig.add_subplot(122); ax2.bar(lab, [ex["sites"][k] for k in lab], color="#1b9e77"); ax2.set_ylabel("Number of sites")
    ax2.set_title("Sites per aspect class (R = %.2f, Rayleigh p = %.2f)" % (ex["R"], ex["p_rayleigh"]), fontsize=9)
    plt.tight_layout(); plt.savefig(D_FIG + r"\fig7_aspect.png", dpi=170); plt.close()


def web_export(rows, sites, riz, dem, g10, bil, s_utm, s_wgs, streams):
    """GeoJSON + map overlays for the GitHub Pages site (WGS84). No Pleiades-derived value is exported."""
    tr = osr.CoordinateTransformation(s_utm, s_wgs)
    ll = lambda x, y: tuple(round(v, 6) for v in tr.TransformPoint(float(x), float(y))[:2])
    pub = ("site_id", "is_malaza1", "typology", "elevation_m", "slope_deg", "aspect_deg", "aspect_class", "tpi_300m", "position", "twi", "dist_stream_m", "dist_water_m",
           "dist_rice_m", "rice_1km_ha", "pop_indicative_1km", "ndvi_dry_s2", "ndvi_wet_s2", "dndvi_wet_minus_dry", "dist_malaza1_m", "dist_nearest_site_m")
    feats = []
    for s, r in zip(sites, rows):
        pr = {k: (None if (isinstance(r[k], float) and not np.isfinite(r[k])) else r[k]) for k in pub}
        pr["name"] = "Malaza 1 (reference site)" if r["is_malaza1"] else "Site %d" % r["site_id"]
        ring = [list(ll(x, y)) for x, y in s["xy"]]; ring.append(ring[0])
        feats.append(dict(type="Feature", properties=pr, geometry=dict(type="Point", coordinates=list(ll(s["cx"], s["cy"])))))
        feats[-1]["properties"]["disc"] = ring
    json.dump(dict(type="FeatureCollection", features=feats), open(D_WEB + r"\sites.geojson", "w", encoding="utf-8"), ensure_ascii=False)
    lines = []
    for g, v in streams:
        lines.append(dict(type="Feature", properties=dict(order=int(v) if v is not None else None),
                          geometry=dict(type="LineString", coordinates=[list(ll(g.GetX(k), g.GetY(k))) for k in range(g.GetPointCount())])))
    json.dump(dict(type="FeatureCollection", features=lines), open(D_WEB + r"\streams.geojson", "w"), separators=(",", ":"))
    x0, y0 = g10[0], g10[3]; x1, y1 = x0 + g10[1] * dem.shape[1], y0 + g10[5] * dem.shape[0]
    poly = [list(ll(x, y)) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
    json.dump(dict(type="FeatureCollection", features=[dict(type="Feature", properties=dict(name="Study area", area_km2=bil["study_area"]["area_km2"]),
              geometry=dict(type="Polygon", coordinates=[poly]))]), open(D_WEB + r"\study_area.geojson", "w"))
    # overlays (reprojected to WGS84 so that they align on web maps)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import cm
    def to_tif(arr, path, nd=-9999.0):
        d = gdal.GetDriverByName("GTiff").Create(path, arr.shape[1], arr.shape[0], 1, gdal.GDT_Float32)
        d.SetGeoTransform(g10); d.SetProjection(s_utm.ExportToWkt()); b = d.GetRasterBand(1); b.SetNoDataValue(nd)
        b.WriteArray(np.where(np.isfinite(arr), arr, nd).astype(np.float32)); d.FlushCache(); d = None
    def warp(src, name):
        dst = TMP + "\\w_%s.tif" % name
        gdal.Warp(dst, src, dstSRS="EPSG:4326", resampleAlg="near", xRes=0.00009, yRes=0.00009, dstNodata=-9999.0)
        d = gdal.Open(dst); a = d.GetRasterBand(1).ReadAsArray().astype(np.float32); gt = d.GetGeoTransform(); d = None
        a[a == -9999.0] = np.nan
        return a, [round(gt[3] + gt[5] * a.shape[0], 6), round(gt[0], 6), round(gt[3], 6), round(gt[0] + gt[1] * a.shape[1], 6)]   # S, W, N, E
    ov = {}
    def save(name, rgba, bounds):
        cv2.imwrite(D_OV + "\\%s.png" % name, cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)); ov[name] = bounds
    hs = hillshade(dem); to_tif(hs.astype(np.float32), TMP + r"\hs.tif")
    a, b = warp(TMP + r"\hs.tif", "hs")
    g = np.clip((np.nan_to_num(a, nan=1) - 0.15) / 0.95, 0, 1)
    rgba = np.dstack([(g * 255).astype(np.uint8)] * 3 + [np.where(np.isfinite(a), 255, 0).astype(np.uint8)]); save("hillshade", rgba, b)
    to_tif(dem.astype(np.float32), TMP + r"\dem.tif"); a, b = warp(TMP + r"\dem.tif", "dem")
    lo, hi = float(np.nanmin(dem)), float(np.nanmax(dem)); col = (matplotlib.colormaps["terrain"](np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1)) * 255).astype(np.uint8)
    col[..., 3] = np.where(np.isfinite(a), 255, 0); save("elevation", col, b)
    to_tif(riz.astype(np.float32), TMP + r"\rice.tif"); a, b = warp(TMP + r"\rice.tif", "rice")
    rg = np.zeros(a.shape + (4,), np.uint8); m = np.nan_to_num(a, nan=0) > 0.5; rg[m] = (60, 150, 50, 190); save("probable_rice", rg, b)
    json.dump(dict(bounds_SWNE=ov, elevation_range_m=[lo, hi]), open(D_OV + r"\overlays.json", "w"))


def project(gp):
    from qgis.core import (QgsProject, QgsVectorLayer, QgsRasterLayer, QgsCoordinateReferenceSystem, QgsCategorizedSymbolRenderer,
                           QgsRendererCategory, QgsSymbol, QgsRasterRange, QgsWkbTypes, Qgis)
    from qgis.PyQt.QtGui import QColor
    pr = QgsProject()
    pr.setCrs(QgsCoordinateReferenceSystem("EPSG:32738"))
    try:
        pr.setFilePathStorage(Qgis.FilePathType.Relative)
    except Exception:
        pass
    def rl(path, name, vis=True, op=1.0, nodata0=False):
        L = QgsRasterLayer(path, name)
        if not L.isValid():
            log("invalid raster: " + path); return None
        if op < 1: L.renderer().setOpacity(op)
        if nodata0: L.dataProvider().setUserNoDataValue(1, [QgsRasterRange(0, 0)])
        pr.addMapLayer(L, False); n = pr.layerTreeRoot().addLayer(L); n.setItemVisibilityChecked(vis); return L
    def vl(path, name, vis=True):
        L = QgsVectorLayer(path, name, "ogr")
        pr.addMapLayer(L, False); n = pr.layerTreeRoot().addLayer(L); n.setItemVisibilityChecked(vis); return L
    Lm = vl(gp + "|layername=site_centres", "Site centres", True)
    Ld = vl(gp + "|layername=site_discs", "Site discs (typology)", True)
    cats = []
    for k, c in TY_COL.items():
        sy = QgsSymbol.defaultSymbol(QgsWkbTypes.PolygonGeometry); sy.setColor(QColor(c)); sy.setOpacity(0.55)
        cats.append(QgsRendererCategory(k, sy, k))
    Ld.setRenderer(QgsCategorizedSymbolRenderer("typology", cats))
    vl(DATA_STREAMS, "Streams (DEM-derived)")
    vl(MALAZA1_SHP, "Malaza 1 (reference)")
    rl(D_RAS + r"\probable_rice_10m.tif", "Probable rice", True, 0.55, True)
    rl(D_RAS + r"\distance_to_streams_m.tif", "Distance to streams (m)", False, 0.7)
    rl(D_RAS + r"\dndvi_wet_minus_dry_10m.tif", "dNDVI wet minus dry", False, 0.7)
    rl(D_RAS + r"\aspect_deg_90m.tif", "Aspect (deg, 0 = north)", False, 0.7)
    rl(DATA_HYD + r"\twi_indice_topographique.tif", "TWI", False, 0.7)
    rl(DATA_DEM + r"\MNT_GLO30_10m.tif", "Copernicus GLO-30 DEM (10 m)", False, 0.8)
    rl(COMPOSITE, "Sentinel-2 true colour 30 Jun 2025", True)
    pr.write(D_QGS + r"\malaza_ditch_sites.qgz")


try:
    main()
except Exception:
    log("ERROR:\n" + traceback.format_exc())

"""
Interactive Segmentation Engine with HQ-SAM (Segment Anything High Quality)
LAPIG - Image Processing and Geoprocessing Laboratory (UFG)

Enables interactive parcel segmentation via prompt sampling (user click points)
utilizing the ViT-H architecture with NVIDIA GPU acceleration.
"""

import os
import sys
import io
import json
import glob
import uuid
import tempfile
import warnings
import numpy as np

# Silence harmless upstream deprecation/registry warnings from segment_anything_hq + timm
warnings.filterwarnings("ignore", message=".*Importing from timm\\.models\\..*is deprecated.*")
warnings.filterwarnings("ignore", message=".*Overwriting tiny_vit_.*in registry.*")
import rasterio
from rasterio.features import shapes, rasterize
from rasterio.warp import transform_bounds, transform
import shapely
from shapely.geometry import shape, mapping, MultiPolygon, Polygon, Point, LineString, MultiLineString
from shapely.ops import transform as shp_transform, unary_union, polygonize, linemerge
import pyproj
from PIL import Image

try:
    from samgeo.hq_sam import SamGeo
    from samgeo.common import tms_to_geotiff
except ImportError:
    SamGeo = None
    tms_to_geotiff = None

try:
    import geopandas as gpd
except ImportError:
    gpd = None

import math
import concurrent.futures
import requests
try:
    import scipy.ndimage as ndi
except ImportError:
    ndi = None

# Integration with official LAPIG s2_mosaic module
try:
    import ee
    from lapig_parcel_segmentation.s2_mosaic import initialize_earth_engine, get_sentinel2_ndvi_mosaic
except ImportError:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    try:
        import ee
        from lapig_parcel_segmentation.s2_mosaic import initialize_earth_engine, get_sentinel2_ndvi_mosaic
    except ImportError:
        ee = None
        initialize_earth_engine = None
        get_sentinel2_ndvi_mosaic = None

SENTINEL2_TMS_URL = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/{z}/{y}/{x}.jpg"
SENTINEL2_FALLBACK_TMS = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2022_3857/default/g/{z}/{y}/{x}.jpg"

class HQSamEngine:
    def __init__(self, model_type="vit_h", device=None):
        self.model_type = model_type
        self.device = device
        self.sam = None
        self._init_model()

        # Active Session State
        self.active_roi_id = None
        self.active_roi_name = "None"
        self.image_path = None
        self.image_crs = None
        self.image_bounds_wgs84 = None  # [min_lon, min_lat, max_lon, max_lat]
        self.overlay_png_path = None
        self.car_geojson = None
        self.saved_paddocks = []  # List of dictionaries: {id, name, area_ha, score, geojson}
        self.current_prompt_points = []  # [[lon, lat, label], ...]
        self.last_candidate_masks = None
        self.last_predict_reason = None

        # Real-time progress bar state
        self.progress = {
            "percent": 0,
            "status": "idle",
            "title": "Waiting",
            "message": "",
            "detail": ""
        }

    def set_progress(self, percent, title, message="", detail="", status="running"):
        self.progress = {
            "percent": max(0, min(100, int(percent))),
            "status": status,
            "title": title,
            "message": message,
            "detail": detail
        }

    def download_sentinel2_with_progress(self, tif_path, bbox, zoom=14):
        """
        Downloads Sentinel-2 Cloudless mosaic updating progress tile-by-tile.
        bbox: [min_lon, min_lat, max_lon, max_lat] in EPSG:4326
        """
        west, south, east, north = bbox
        self.set_progress(5, "Calculating Sentinel-2 orbital grid...", f"Bbox: [{west:.4f}, {south:.4f}, {east:.4f}, {north:.4f}]", "Grid partition")

        def deg2num(lat, lon, z):
            lat_r = math.radians(lat)
            n = 2**z
            xtile = (lon + 180) / 360 * n
            ytile = (1 - math.log(math.tan(lat_r) + 1 / math.cos(lat_r)) / math.pi) / 2 * n
            return (xtile, ytile)

        x0, y0 = deg2num(north, west, zoom)
        x1, y1 = deg2num(south, east, zoom)
        min_x, max_x = int(math.floor(min(x0, x1))), int(math.ceil(max(x0, x1)))
        min_y, max_y = int(math.floor(min(y0, y1))), int(math.ceil(max(y0, y1)))

        corners = [(x, y) for x in range(min_x, max_x) for y in range(min_y, max_y)]
        total_tiles = len(corners)

        self.set_progress(10, f"Downloading Sentinel-2 tiles (0/{total_tiles})...", "Starting parallel download of 10m tiles...", f"Zoom {zoom}")

        session = requests.Session()
        tiles_data = {}
        downloaded = 0

        def fetch_tile(xy):
            nonlocal downloaded
            x, y = xy
            url = SENTINEL2_TMS_URL.format(z=zoom, x=x, y=y)
            try:
                r = session.get(url, timeout=15)
                if r.status_code == 200:
                    img = Image.open(io.BytesIO(r.content)).convert("RGB")
                    tiles_data[(x, y)] = img
                else:
                    # Fallback
                    r_fb = session.get(SENTINEL2_FALLBACK_TMS.format(z=zoom, x=x, y=y), timeout=15)
                    if r_fb.status_code == 200:
                        img = Image.open(io.BytesIO(r_fb.content)).convert("RGB")
                        tiles_data[(x, y)] = img
            except Exception as e:
                print(f"Notice downloading tile ({x}, {y}): {e}")

            downloaded += 1
            pct = 10 + int((downloaded / max(1, total_tiles)) * 60)  # 10% to 70%
            self.set_progress(
                pct,
                f"Downloading Sentinel-2 tiles ({downloaded}/{total_tiles})...",
                f"Received tile data ({x}, {y})",
                f"Progress: {pct}%"
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            list(executor.map(fetch_tile, corners))

        self.set_progress(72, "Assembling Sentinel-2 mosaic...", "Stitching tiles and generating georeferenced GeoTIFF...", "RGB Composition")

        tile_w, tile_h = 256, 256
        cols = max_x - min_x
        rows = max_y - min_y
        big_img = Image.new("RGB", (cols * tile_w, rows * tile_h))
        for (x, y), img in tiles_data.items():
            dx = (x - min_x) * tile_w
            dy = (y - min_y) * tile_h
            big_img.paste(img, (dx, dy))

        frac_x0 = (min(x0, x1) - min_x) * tile_w
        frac_y0 = (min(y0, y1) - min_y) * tile_h
        frac_w = abs(x1 - x0) * tile_w
        frac_h = abs(y1 - y0) * tile_h
        cropped_img = big_img.crop((round(frac_x0), round(frac_y0), round(frac_x0 + frac_w), round(frac_y0 + frac_h)))

        self.set_progress(80, "Writing GeoTIFF file...", f"Dimensions: {cropped_img.width}x{cropped_img.height} pixels (3 RGB bands)", "EPSG:3857 Projection")

        EARTH_RADIUS = 6378137.0
        def from4326_to3857(lat, lon):
            return (math.radians(lon) * EARTH_RADIUS, math.log(math.tan(math.radians(45 + lat / 2.0))) * EARTH_RADIUS)

        xp0, yp0 = from4326_to3857(south, west)
        xp1, yp1 = from4326_to3857(north, east)
        min_xp, max_xp = min(xp0, xp1), max(xp0, xp1)
        min_yp, max_yp = min(yp0, yp1), max(yp0, yp1)
        pixel_w = (max_xp - min_xp) / max(1, cropped_img.width)
        pixel_h = (max_yp - min_yp) / max(1, cropped_img.height)

        arr = np.array(cropped_img)
        with rasterio.open(
            tif_path,
            'w',
            driver='GTiff',
            height=cropped_img.height,
            width=cropped_img.width,
            count=3,
            dtype=arr.dtype,
            crs='EPSG:3857',
            transform=rasterio.transform.from_origin(min_xp, max_yp, pixel_w, pixel_h),
            compress='deflate'
        ) as dst:
            for i in range(3):
                dst.write(arr[:, :, i], i + 1)

        self.set_progress(85, "Sentinel-2 GeoTIFF written!", "Preparing spectral visualization overlay...", "Done")

    def _init_model(self):
        """Initializes the HQ-SAM model on GPU once."""
        if SamGeo is None:
            print("Notice: samgeo.hq_sam not found.")
            return

        print(f"Initializing HQ-SAM (Architecture: {self.model_type})...")
        try:
            self.sam = SamGeo(model_type=self.model_type, automatic=False, device=self.device)
            print("HQ-SAM initialized successfully on GPU!")
        except Exception as e:
            print(f"[-] Error initializing HQ-SAM: {e}")

    def get_presets(self, results_dir="results", gpkg_path="car_goias_area_imovel_epsg4674_hottest.gpkg"):
        """Returns list of pre-processed demonstration farms ready for immediate interaction."""
        presets = []
        car_dict = {}
        if os.path.exists(gpkg_path) and gpd is not None:
            try:
                gdf = gpd.read_file(gpkg_path)
                for _, row in gdf.iterrows():
                    car_dict[str(row['cod_imovel'])] = {
                        'municipio': str(row.get('municipio', 'Goiás')),
                        'num_area': float(row.get('num_area', 0.0))
                    }
            except Exception:
                pass

        # Known presets
        car_dict['MS-5006309-8DC93A48C2424FD7B3EDF235F8B531E1'] = {'municipio': 'Paranaíba (MS)', 'num_area': 1085.22}
        car_dict['GO-5211008-46C08C6235D74D36BE07B5384A17B156'] = {'municipio': 'Itapirapuã (GO)', 'num_area': 193.59}

        if os.path.exists(results_dir):
            for folder in sorted(os.listdir(results_dir)):
                fpath = os.path.join(results_dir, folder)
                s2_tif = os.path.join(fpath, "s2_ndvi_rgb.tif")
                if os.path.isdir(fpath) and os.path.exists(s2_tif):
                    info = car_dict.get(folder, {})
                    mun = info.get('municipio', 'Goiás')
                    area = info.get('num_area', 0.0)
                    presets.append({
                        "id": folder,
                        "title": f"{mun} ({area:,.1f} ha)" if area else mun,
                        "municipio": mun,
                        "car_area_ha": area,
                        "tif_path": s2_tif
                    })
        return presets

    @staticmethod
    def _estimate_utm_crs(lon, lat):
        """Returns metric UTM EPSG string for a WGS84 coordinate."""
        zone = int((lon + 180.0) / 6.0) + 1
        epsg = (32700 + zone) if lat < 0 else (32600 + zone)
        return f"EPSG:{epsg}"

    @staticmethod
    def _sanitize_2d_feature(feature):
        """Ensures a GeoJSON Feature geometry is 2D."""
        geom = shape(feature["geometry"])
        geom_2d = shp_transform(lambda x, y, *args: (x, y), geom)
        if not geom_2d.is_valid:
            geom_2d = geom_2d.buffer(0)
        out = dict(feature)
        out["geometry"] = mapping(geom_2d)
        return out

    def _resolve_car_geometry(self, car_id, gpkg_path="car_goias_area_imovel_epsg4674_hottest.gpkg"):
        """
        Resolves CAR property boundary (2D WGS84 GeoJSON Feature) and municipality name.
        Checks: 1) local GPKG, 2) local cache, 3) Google Earth Engine CAR assets.
        """
        # 1. Local GPKG
        if os.path.exists(gpkg_path) and gpd is not None:
            try:
                gdf = gpd.read_file(gpkg_path)
                match = gdf[gdf['cod_imovel'] == car_id]
                if not match.empty:
                    mun = str(match.iloc[0].get('municipio', 'Goiás'))
                    feat = json.loads(match.to_crs("EPSG:4326").to_json())['features'][0]
                    return self._sanitize_2d_feature(feat), mun
            except Exception as e:
                print(f"Notice searching CAR in GPKG: {e}")

        # 2. Local cache
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cache")
        car_cache = os.path.join(cache_dir, f"car_{car_id}.geojson")
        if os.path.exists(car_cache):
            try:
                with open(car_cache, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                mun = str(cached.get("properties", {}).get("municipio", "CAR"))
                return self._sanitize_2d_feature(cached), mun
            except Exception:
                pass

        # 3. Google Earth Engine CAR assets fallback
        if ee is not None and initialize_earth_engine is not None:
            try:
                initialize_earth_engine(project='ee-vieiramesquita')
                from lapig_parcel_segmentation.roi_resolver import DEFAULT_CAR_ASSETS
                prefix = car_id.split("-")[0].upper() if "-" in car_id else ""
                ordered_assets = sorted(
                    DEFAULT_CAR_ASSETS,
                    key=lambda a: (0 if prefix and a.endswith(f"CAR_{prefix}") else 1)
                )
                for asset_path in ordered_assets:
                    try:
                        fc = ee.FeatureCollection(asset_path).filter(ee.Filter.eq('cod_imovel', car_id))
                        info = fc.limit(1).getInfo()
                        feats = info.get("features", []) if info else []
                        if feats:
                            feat = self._sanitize_2d_feature(feats[0])
                            mun = str(feat.get("properties", {}).get("municipio", "CAR"))
                            os.makedirs(cache_dir, exist_ok=True)
                            with open(car_cache, "w", encoding="utf-8") as f:
                                json.dump(feat, f, ensure_ascii=False)
                            return feat, mun
                    except Exception:
                        continue
            except Exception as e:
                print(f"Notice searching CAR in GEE: {e}")

        return None, None

    def _get_car_polygon_wgs84(self):
        """Returns the active CAR boundary as a valid Shapely geometry in EPSG:4326, or None."""
        if not self.car_geojson or not self.car_geojson.get("geometry"):
            return None
        try:
            g = shape(self.car_geojson["geometry"])
            if not g.is_valid:
                g = g.buffer(0)
            return g if not g.is_empty else None
        except Exception:
            return None

    @staticmethod
    def _clip_by_boundary(poly, boundary_geom, ref_pts=None):
        """Clips a polygon strictly to boundary_geom, keeping the relevant polygon part."""
        if boundary_geom is None or poly is None or poly.is_empty:
            return poly
        if not poly.intersects(boundary_geom):
            return Polygon()
        clipped = poly.intersection(boundary_geom)
        if clipped.is_empty:
            return Polygon()
        if clipped.geom_type == "GeometryCollection":
            parts = [g for g in clipped.geoms if isinstance(g, (Polygon, MultiPolygon)) and g.area > 0]
            if not parts:
                return Polygon()
            clipped = unary_union(parts)
        if isinstance(clipped, MultiPolygon):
            parts = [p for p in clipped.geoms if p.area > 0]
            if not parts:
                return Polygon()
            if ref_pts:
                best = max(
                    parts,
                    key=lambda p: (
                        sum(1 for pt in ref_pts if p.contains(pt) or p.touches(pt)),
                        p.area
                    )
                )
                return best
            return max(parts, key=lambda p: p.area)
        return clipped if isinstance(clipped, Polygon) else Polygon()

    @staticmethod
    def _smooth_ring_polygon(poly_utm, straight_tol=17.0):
        """Simplifies a single-ring UTM polygon with gentle post-to-post fence straightening."""
        if poly_utm is None or poly_utm.is_empty:
            return poly_utm
        tol = max(4.0, straight_tol * 0.78)
        simplified = poly_utm.simplify(tol, preserve_topology=True)
        if simplified.is_empty or simplified.area <= 0 or not isinstance(simplified, Polygon):
            return poly_utm

        # Two light passes of near-collinear vertex pruning to make shared & fence edges slightly straighter
        for pass_scale in (0.50, 0.42):
            coords = list(simplified.exterior.coords)
            if len(coords) <= 5:
                break
            pruned = [coords[0]]
            for i in range(1, len(coords) - 1):
                px0, py0 = float(pruned[-1][0]), float(pruned[-1][1])
                px1, py1 = float(coords[i][0]), float(coords[i][1])
                px2, py2 = float(coords[i + 1][0]), float(coords[i + 1][1])
                dx, dy = px2 - px0, py2 - py0
                seg_len = float(np.hypot(dx, dy))
                if seg_len > 1e-6:
                    perp_dist = abs(dx * (py1 - py0) - dy * (px1 - px0)) / seg_len
                    if perp_dist < (straight_tol * pass_scale):
                        continue
                pruned.append(coords[i])
            pruned.append(coords[0])
            if len(pruned) >= 4:
                cand = Polygon(pruned)
                if not cand.is_valid:
                    cand = cand.buffer(0)
                if isinstance(cand, Polygon) and cand.is_valid and cand.area > 0:
                    simplified = cand

        return simplified

    @classmethod
    def _smooth_and_rectify_polygon(cls, poly_utm, straight_tol=17.0, min_hole_area_m2=1500.0, keep_hole_pts=None):
        """
        Real-time cadastral smoothing in projected meters (UTM):
        1. Preserves real internal islands/holes (e.g., native vegetation fragments >= min_hole_area_m2
           or explicitly marked with a negative prompt point) while stripping micro-noise holes.
        2. Simplifies 10m Sentinel-2 pixel staircases into slightly straighter post-to-post fences.
        """
        if poly_utm is None or poly_utm.is_empty:
            return poly_utm
        if isinstance(poly_utm, MultiPolygon):
            poly_utm = max(poly_utm.geoms, key=lambda g: g.area)
        if not isinstance(poly_utm, Polygon):
            return poly_utm

        if not poly_utm.is_valid:
            poly_utm = poly_utm.buffer(0)
            if isinstance(poly_utm, MultiPolygon):
                poly_utm = max(poly_utm.geoms, key=lambda g: g.area)
            if not isinstance(poly_utm, Polygon):
                return poly_utm

        ext_smooth = cls._smooth_ring_polygon(Polygon(poly_utm.exterior), straight_tol=straight_tol)

        # Preserve and smooth meaningful internal islands (e.g., forest fragments / ponds)
        kept_holes = []
        keep_hole_pts = keep_hole_pts or []
        for ring in poly_utm.interiors:
            hole_poly = Polygon(ring)
            if not hole_poly.is_valid:
                hole_poly = hole_poly.buffer(0)
            if not isinstance(hole_poly, Polygon) or hole_poly.is_empty:
                continue
            has_neg_pt = any(hole_poly.contains(pt) or hole_poly.touches(pt) for pt in keep_hole_pts)
            if hole_poly.area >= min_hole_area_m2 or has_neg_pt:
                smooth_hole = cls._smooth_ring_polygon(hole_poly, straight_tol=max(8.0, straight_tol * 0.65))
                if isinstance(smooth_hole, Polygon) and smooth_hole.is_valid and smooth_hole.area > 100.0:
                    kept_holes.append(smooth_hole)

        if kept_holes:
            result = ext_smooth.difference(unary_union(kept_holes))
            if not result.is_valid:
                result = result.buffer(0)
            if isinstance(result, MultiPolygon):
                result = max(result.geoms, key=lambda g: g.area)
            if isinstance(result, Polygon) and not result.is_empty:
                return result

        return ext_smooth

    def _segment_negative_island_utm(self, neg_point_dict, pos_points, src_trans, project_src_to_utm, utm_pos_pts, neg_pt_utm, saved_raster_mask=None):
        """
        Attempts to segment the actual object (e.g. native vegetation island or pond) under a negative click
        using the already-computed GPU image embedding (~30ms), so it can be carved out cleanly instead of
        slicing the whole parcel in half with a straight bisector.
        """
        try:
            neg_coords = [[neg_point_dict['lon'], neg_point_dict['lat']]] + [[p['lon'], p['lat']] for p in pos_points]
            neg_labels = [1] + [0] * len(pos_points)
            n_masks, _, _ = self.sam.predict(
                point_coords=neg_coords,
                point_labels=neg_labels,
                point_crs="EPSG:4326",
                multimask_output=False,
                return_results=True
            )
            if len(n_masks) == 0:
                return None
            nm = n_masks[0].astype(np.uint8)
            if ndi is not None:
                nm = ndi.median_filter(nm, size=3)
            if saved_raster_mask is not None:
                nm[saved_raster_mask == 1] = 0

            cand_polys = []
            for geom, val in shapes(nm, transform=src_trans):
                if val == 1:
                    s = shape(geom)
                    if not s.is_valid:
                        s = s.buffer(0)
                    if s.is_valid and s.area > 0:
                        s_utm = shp_transform(project_src_to_utm, s)
                        if not s_utm.is_valid:
                            s_utm = s_utm.buffer(0)
                        if isinstance(s_utm, Polygon) and s_utm.area > 100.0:
                            cand_polys.append(s_utm)

            if not cand_polys:
                return None

            # Pick the polygon containing neg_pt_utm
            containing = [p for p in cand_polys if p.contains(neg_pt_utm) or p.touches(neg_pt_utm)]
            target = min(containing, key=lambda p: p.area) if containing else min(cand_polys, key=lambda p: p.distance(neg_pt_utm))

            # Reject if this negative object swallows any positive point (homogeneous field -> use bisector fallback)
            if any(target.contains(pt) for pt in utm_pos_pts):
                return None
            if not (target.contains(neg_pt_utm) or target.distance(neg_pt_utm) < 20.0):
                return None

            return self._smooth_ring_polygon(Polygon(target.exterior), straight_tol=12.0)
        except Exception:
            return None

    def _generate_overlay_png(self, tif_path, output_png_path):
        """Generates a normalized PNG (RGBA or RGB) for Leaflet map overlay."""
        with rasterio.open(tif_path) as src:
            arr = src.read()
            if arr.shape[0] >= 4:
                # 4 bands (RGBA from s2_mosaic / geemap)
                rgba = np.transpose(arr[:4], (1, 2, 0))
                if rgba.dtype != np.uint8:
                    p2, p98 = np.percentile(rgba[:, :, :3], (2, 98))
                    rgb_scaled = np.clip((rgba[:, :, :3] - p2) / (p98 - p2 + 1e-6) * 255, 0, 255).astype(np.uint8)
                    alpha = rgba[:, :, 3].astype(np.uint8)
                    rgba = np.dstack([rgb_scaled, alpha])
                img = Image.fromarray(rgba, "RGBA")
            elif arr.shape[0] >= 3:
                # 3 RGB bands
                rgb = np.transpose(arr[:3], (1, 2, 0))
                if rgb.dtype != np.uint8:
                    p2, p98 = np.percentile(rgb, (2, 98))
                    rgb = np.clip((rgb - p2) / (p98 - p2 + 1e-6) * 255, 0, 255).astype(np.uint8)
                img = Image.fromarray(rgb, "RGB")
            else:
                band = arr[0]
                if band.dtype != np.uint8:
                    p2, p98 = np.percentile(band, (2, 98))
                    band = np.clip((band - p2) / (p98 - p2 + 1e-6) * 255, 0, 255).astype(np.uint8)
                img = Image.fromarray(np.repeat(band[:, :, None], 3, axis=2), "RGB")

            img.save(output_png_path, "PNG")

    def acquire_sentinel2_image(self, roi_geometry_or_point, output_tif_path, buffer_m=1000, fallback_bbox=None, year=2024):
        """
        Acquires Sentinel-2 imagery prioritizing LAPIG's s2_mosaic (Google Earth Engine)
        with multi-temporal NDVI statistical composite and Cloud Score Plus (CS+) mask.
        In case of Earth Engine unavailability, falls back to tile-by-tile download.
        """
        success = False
        if get_sentinel2_ndvi_mosaic is not None:
            try:
                self.set_progress(15, "Connecting to Google Earth Engine...", "Initializing ee-vieiramesquita project...", "s2_mosaic")
                initialize_earth_engine(project='ee-vieiramesquita')
                import ee

                if isinstance(roi_geometry_or_point, (tuple, list)):
                    lat, lon = roi_geometry_or_point
                    ee_geom = ee.Geometry.Point([lon, lat])
                    roi_ee = ee.Feature(ee_geom)
                    buf_meters = int(buffer_m)
                elif hasattr(roi_geometry_or_point, '__geo_interface__'):
                    import shapely.ops
                    geom_2d = shapely.ops.transform(lambda x, y, *args: (x, y), roi_geometry_or_point)
                    ee_geom = ee.Geometry(geom_2d.__geo_interface__)
                    roi_ee = ee.Feature(ee_geom)
                    buf_meters = max(200, int(buffer_m))
                elif isinstance(roi_geometry_or_point, dict):
                    ee_geom = ee.Geometry(roi_geometry_or_point)
                    roi_ee = ee.Feature(ee_geom)
                    buf_meters = max(200, int(buffer_m))
                else:
                    roi_ee = ee.Feature(roi_geometry_or_point)
                    buf_meters = int(buffer_m)

                self.set_progress(35, "Querying Sentinel-2 catalog (GEE)...", f"Multi-temporal NDVI {year} mosaic with Cloud Score Plus (cs_cdf >= 0.65)...", "s2_mosaic")
                print(f"Executing s2_mosaic via Earth Engine (year {year}, buffer {buf_meters}m)...")

                _, out_path, _ = get_sentinel2_ndvi_mosaic(
                    roi_ee=roi_ee,
                    year=year,
                    start_month=3,
                    end_month=10,
                    buffer_meters=buf_meters,
                    output_path=output_tif_path,
                    ee_project='ee-vieiramesquita'
                )

                if os.path.exists(output_tif_path) and os.path.getsize(output_tif_path) > 1000:
                    self.set_progress(78, "Sentinel-2 mosaic generated successfully!", f"File: {os.path.basename(output_tif_path)} ({os.path.getsize(output_tif_path)/1024:.1f} KB)", "s2_mosaic")
                    print(f"Sentinel-2 image acquired via s2_mosaic: {output_tif_path}")
                    success = True
            except Exception as e:
                print(f"Warning obtaining image via s2_mosaic: {e}. Triggering fallback...")

        if not success:
            if fallback_bbox is None:
                if isinstance(roi_geometry_or_point, (tuple, list)):
                    lat, lon = roi_geometry_or_point
                    delta_lat = buffer_m / 111320.0
                    delta_lon = buffer_m / (111320.0 * np.cos(np.radians(lat)))
                    fallback_bbox = [lon - delta_lon, lat - delta_lat, lon + delta_lon, lat + delta_lat]
                else:
                    fallback_bbox = [-49.5, -16.5, -49.4, -16.4]

            self.set_progress(20, "Obtaining Sentinel-2 via orbital tile service...", f"Downloading tiles for bbox {fallback_bbox}...", "Fallback TMS")
            self.download_sentinel2_with_progress(output_tif_path, bbox=fallback_bbox, zoom=14)

    def load_preset(self, preset_id, results_dir="results", gpkg_path="car_goias_area_imovel_epsg4674_hottest.gpkg"):
        """Loads a pre-processed farm into the interactive session."""
        self.set_progress(10, "Loading Pre-processed Farm...", f"Fetching Sentinel-2 mosaic for {preset_id[:16]}...", "Reading files")
        folder = os.path.join(results_dir, preset_id)
        s2_tif = os.path.join(folder, "s2_ndvi_rgb.tif")
        if not os.path.exists(s2_tif):
            self.set_progress(0, "Error loading", f"Image not found: {s2_tif}", status="error")
            raise FileNotFoundError(f"Sentinel-2 image not found at: {s2_tif}")

        # Clear session
        self.clear_session()
        self.active_roi_id = preset_id
        self.image_path = s2_tif

        self.set_progress(30, "Reading spatial metadata...", "Extracting CRS and bounding box in WGS84...", "Projections")
        with rasterio.open(s2_tif) as src:
            self.image_crs = str(src.crs)
            self.image_bounds_wgs84 = list(transform_bounds(src.crs, "EPSG:4326", *src.bounds))

        # Generate temporary overlay PNG
        self.set_progress(50, "Generating spectral overlay...", "Normalizing RGB contrast for map rendering...", "Visualization")
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cache")
        os.makedirs(cache_dir, exist_ok=True)
        self.overlay_png_path = os.path.join(cache_dir, f"overlay_{preset_id}.png")
        self._generate_overlay_png(s2_tif, self.overlay_png_path)

        # Retrieve CAR geometry (local GPKG, cache, or GEE CAR assets)
        self.car_geojson, mun = self._resolve_car_geometry(preset_id, gpkg_path=gpkg_path)
        if mun:
            self.active_roi_name = mun

        # Load image into HQ-SAM image encoder
        if self.sam is not None:
            self.set_progress(75, "Allocating GPU tensors...", "Running ViT-H image encoder on NVIDIA GPU...", "Neural Network")
            print(f"Loading GeoTIFF into HQ-SAM image encoder: {s2_tif}...")
            self.sam.set_image(s2_tif)
            print("Image embeddings computed on GPU!")

        center_lon = (self.image_bounds_wgs84[0] + self.image_bounds_wgs84[2]) / 2
        center_lat = (self.image_bounds_wgs84[1] + self.image_bounds_wgs84[3]) / 2

        self.set_progress(100, "Completed!", "Property loaded and ready for segmentation!", "Ready", status="done")

        return {
            "roi_id": self.active_roi_id,
            "roi_name": self.active_roi_name,
            "bounds_wgs84": self.image_bounds_wgs84,
            "center": [center_lat, center_lon],
            "car_geojson": self.car_geojson,
            "has_overlay": True
        }

    def _find_preset_for_point(self, lat, lon):
        """Checks if a geographic coordinate falls inside an already processed property."""
        presets = self.get_presets()
        for p in presets:
            tif = p.get('tif_path')
            if tif and os.path.exists(tif):
                try:
                    with rasterio.open(tif) as src:
                        b = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                        if b[0] <= lon <= b[2] and b[1] <= lat <= b[3]:
                            return p['id']
                except Exception:
                    pass
        return None

    def load_coordinates(self, lat, lon, buffer_m=2000, **kwargs):
        """
        Loads area of interest from geographic coordinates.
        The HQ-SAM model always processes Sentinel-2 imagery (official standard).
        """
        # If coordinates lie within a pre-processed farm, load directly
        matched_preset = self._find_preset_for_point(lat, lon)
        if matched_preset:
            self.set_progress(15, "Coordinates matched pre-processed property!", f"Reusing Sentinel-2 data from {matched_preset}...")
            print(f"Coordinates match pre-processed farm: {matched_preset}")
            return self.load_preset(matched_preset)

        # Calculate bounding box in WGS84 for fallback
        delta_lat = buffer_m / 111320.0
        delta_lon = buffer_m / (111320.0 * np.cos(np.radians(lat)))
        min_lon = lon - delta_lon
        max_lon = lon + delta_lon
        min_lat = lat - delta_lat
        max_lat = lat + delta_lat

        bbox = [min_lon, min_lat, max_lon, max_lat]

        self.clear_session()
        roi_id = f"custom_s2_{uuid.uuid4().hex[:8]}"
        self.active_roi_id = roi_id
        self.active_roi_name = f"Sentinel-2 ({lat:.4f}, {lon:.4f})"

        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cache")
        os.makedirs(cache_dir, exist_ok=True)
        tif_path = os.path.join(cache_dir, f"{roi_id}.tif")

        # Acquire via s2_mosaic
        self.acquire_sentinel2_image(
            roi_geometry_or_point=(lat, lon),
            output_tif_path=tif_path,
            buffer_m=buffer_m,
            fallback_bbox=bbox,
            year=2024
        )

        self.image_path = tif_path
        with rasterio.open(tif_path) as src:
            self.image_crs = str(src.crs)
            self.image_bounds_wgs84 = list(transform_bounds(src.crs, "EPSG:4326", *src.bounds))

        self.set_progress(88, "Generating spectral overlay...", "Normalizing RGB contrast for map rendering...")
        self.overlay_png_path = os.path.join(cache_dir, f"overlay_{roi_id}.png")
        self._generate_overlay_png(tif_path, self.overlay_png_path)

        if self.sam is not None:
            self.set_progress(92, "Computing embeddings on GPU...", "Processing tensors on ViT-H...")
            print("Embedding Sentinel-2 in HQ-SAM encoder...")
            self.sam.set_image(tif_path)
            print("Sentinel-2 ready for prompt-based interactive segmentation!")

        self.set_progress(100, "Completed!", "Area loaded and ready for segmentation!", status="done")

        return {
            "roi_id": self.active_roi_id,
            "roi_name": self.active_roi_name,
            "bounds_wgs84": self.image_bounds_wgs84,
            "center": [lat, lon],
            "car_geojson": None,
            "has_overlay": True
        }

    def load_car_id(self, car_id, gpkg_path="car_goias_area_imovel_epsg4674_hottest.gpkg"):
        """Searches property by CAR code (local GPKG or GEE CAR assets) and loads Sentinel-2 imagery."""
        self.set_progress(10, "Searching property in CAR...", f"Searching code {car_id[:16]}... in CAR registry")

        # If already processed with multi-temporal Sentinel-2, load directly
        results_s2 = os.path.join("results", car_id, "s2_ndvi_rgb.tif")
        if os.path.exists(results_s2):
            self.set_progress(20, "Property located in pre-processed database!", "Loading multi-temporal Sentinel-2...")
            return self.load_preset(car_id, gpkg_path=gpkg_path)

        car_feat, mun = self._resolve_car_geometry(car_id, gpkg_path=gpkg_path)
        if car_feat is not None:
            geom_shp = shape(car_feat["geometry"])
            if not geom_shp.is_valid:
                geom_shp = geom_shp.buffer(0)
            bounds = geom_shp.bounds  # minx, miny, maxx, maxy
            c_lon = (bounds[0] + bounds[2]) / 2
            c_lat = (bounds[1] + bounds[3]) / 2

            # 15% buffer for external fence context
            width = bounds[2] - bounds[0]
            height = bounds[3] - bounds[1]
            bbox = [
                bounds[0] - width * 0.15,
                bounds[1] - height * 0.15,
                bounds[2] + width * 0.15,
                bounds[3] + height * 0.15
            ]

            self.clear_session()
            roi_id = f"car_s2_{car_id[:16]}"
            self.active_roi_id = car_id
            self.active_roi_name = f"{mun or 'CAR'} ({car_id[:18]}...)"
            self.car_geojson = car_feat

            cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cache")
            os.makedirs(cache_dir, exist_ok=True)
            tif_path = os.path.join(cache_dir, f"{roi_id}.tif")

            # Acquire image via s2_mosaic
            self.acquire_sentinel2_image(
                roi_geometry_or_point=geom_shp,
                output_tif_path=tif_path,
                buffer_m=500,
                fallback_bbox=bbox,
                year=2024
            )

            self.image_path = tif_path
            with rasterio.open(tif_path) as src:
                self.image_crs = str(src.crs)
                self.image_bounds_wgs84 = list(transform_bounds(src.crs, "EPSG:4326", *src.bounds))

            self.set_progress(88, "Generating spectral overlay...", "Normalizing RGB contrast for map rendering...")
            self.overlay_png_path = os.path.join(cache_dir, f"overlay_{roi_id}.png")
            self._generate_overlay_png(tif_path, self.overlay_png_path)

            if self.sam is not None:
                self.set_progress(92, "Computing embeddings on GPU...", "Processing tensors on ViT-H...")
                print("Embedding Sentinel-2 in HQ-SAM encoder...")
                self.sam.set_image(tif_path)
                print("Sentinel-2 loaded into GPU memory!")

            self.set_progress(100, "Completed!", "CAR property ready for segmentation!", status="done")

            return {
                "roi_id": self.active_roi_id,
                "roi_name": self.active_roi_name,
                "bounds_wgs84": self.image_bounds_wgs84,
                "center": [c_lat, c_lon],
                "car_geojson": self.car_geojson,
                "has_overlay": True
            }

        self.set_progress(0, "Error locating CAR", f"CAR code {car_id} not found in local database or GEE CAR assets.", status="error")
        raise ValueError(f"CAR code '{car_id}' not found in local database or GEE CAR assets.")

    def predict_prompts(self, points, multimask=False, exclude_paddock_id=None):
        """
        Executes prompt-based inference with sampling points on Sentinel-2 imagery.
        - Blocks selecting areas already occupied by saved parcels (except exclude_paddock_id when editing).
        - Guides HQ-SAM with implicit negative points from nearby saved parcels and masks saved areas at pixel level
          so neighboring parcels or halo pixels around them are never aggregated.
        - Preserves real internal islands (e.g., native vegetation fragments) and carves them cleanly before
          falling back to perpendicular bisector cuts.
        """
        if self.sam is None or self.image_path is None:
            raise RuntimeError("No Sentinel-2 image loaded in HQ-SAM.")

        if not points:
            raise ValueError("No prompt points provided.")

        self.last_predict_reason = None
        self.current_prompt_points = points

        with rasterio.open(self.image_path) as src:
            src_crs = src.crs
            src_trans = src.transform
            src_height = src.height
            src_width = src.width

        pos_points = [p for p in points if int(p.get('label', 1)) == 1]
        neg_points = [p for p in points if int(p.get('label', 1)) == 0]

        ref_lon = pos_points[0]['lon'] if pos_points else points[0]['lon']
        ref_lat = pos_points[0]['lat'] if pos_points else points[0]['lat']
        utm_crs = self._estimate_utm_crs(ref_lon, ref_lat)

        project_wgs_to_utm = pyproj.Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True).transform
        project_utm_to_wgs = pyproj.Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True).transform
        project_src_to_utm = pyproj.Transformer.from_crs(src_crs, utm_crs, always_xy=True).transform
        project_wgs_to_src = pyproj.Transformer.from_crs("EPSG:4326", src_crs, always_xy=True).transform

        utm_pos_pts = [Point(*project_wgs_to_utm(p['lon'], p['lat'])) for p in pos_points]
        utm_neg_pts = [Point(*project_wgs_to_utm(p['lon'], p['lat'])) for p in neg_points]
        target_pt_utm = utm_pos_pts[0] if utm_pos_pts else Point(*project_wgs_to_utm(ref_lon, ref_lat))

        # 1. Active CAR property boundary in UTM (strictly limits selection to property)
        car_poly_wgs = self._get_car_polygon_wgs84()
        car_poly_utm = shp_transform(project_wgs_to_utm, car_poly_wgs) if car_poly_wgs is not None else None
        if car_poly_utm is not None and not car_poly_utm.is_valid:
            car_poly_utm = car_poly_utm.buffer(0)

        if car_poly_utm is not None and utm_pos_pts:
            if not any(car_poly_utm.buffer(15.0).contains(pt) for pt in utm_pos_pts):
                self.last_candidate_masks = []
                self.last_predict_reason = "outside_car"
                return []

        # 2. Prepare saved parcels (excluding the one currently being edited, if any)
        saved_utm_geoms = []
        saved_src_geoms = []
        saved_rep_wgs_pts = []
        if self.saved_paddocks:
            for sp in self.saved_paddocks:
                if exclude_paddock_id and sp.get('id') == exclude_paddock_id:
                    continue
                if sp.get('geojson'):
                    try:
                        g_wgs = shape(sp['geojson'])
                        if not g_wgs.is_valid:
                            g_wgs = g_wgs.buffer(0)
                        if g_wgs.is_empty:
                            continue
                        g_utm = shp_transform(project_wgs_to_utm, g_wgs)
                        if not g_utm.is_valid:
                            g_utm = g_utm.buffer(0)
                        if not g_utm.is_empty:
                            saved_utm_geoms.append(g_utm)
                            saved_src_geoms.append(shp_transform(project_wgs_to_src, g_wgs))
                            rep_pt = g_wgs.representative_point()
                            saved_rep_wgs_pts.append((rep_pt.x, rep_pt.y, g_utm.distance(target_pt_utm)))
                    except Exception:
                        pass

        saved_utm_union = unary_union(saved_utm_geoms) if saved_utm_geoms else None

        # Reject if positive prompt clicks fall inside an already confirmed parcel
        if saved_utm_union is not None and utm_pos_pts:
            free_pos_indices = [idx for idx, pt in enumerate(utm_pos_pts) if not saved_utm_union.contains(pt)]
            if not free_pos_indices:
                self.last_candidate_masks = []
                self.last_predict_reason = "inside_saved_parcel"
                return []
            # If the most recently added positive point fell inside a saved parcel, reject it explicitly
            if saved_utm_union.contains(utm_pos_pts[-1]) and int(points[-1].get('label', 1)) == 1:
                self.last_candidate_masks = []
                self.last_predict_reason = "inside_saved_parcel"
                return []
            pos_points = [pos_points[idx] for idx in free_pos_indices]
            utm_pos_pts = [utm_pos_pts[idx] for idx in free_pos_indices]
            target_pt_utm = utm_pos_pts[0]

        # Guard against points outside the loaded Sentinel-2 image bounds
        if self.image_bounds_wgs84:
            b = self.image_bounds_wgs84
            in_bounds_pts = [p for p in points if b[0] <= p['lon'] <= b[2] and b[1] <= p['lat'] <= b[3]]
            if not in_bounds_pts:
                self.last_candidate_masks = []
                self.last_predict_reason = "outside_image"
                return []

        # Build prompt payload + implicit negative prompts from nearby saved parcels (prevents neighbor leakage)
        sam_coords = [[p['lon'], p['lat']] for p in pos_points] + [[p['lon'], p['lat']] for p in neg_points]
        sam_labels = [1] * len(pos_points) + [0] * len(neg_points)
        if saved_rep_wgs_pts:
            nearby_saved = sorted([x for x in saved_rep_wgs_pts if x[2] <= 750.0], key=lambda x: x[2])[:6]
            for sx, sy, _ in nearby_saved:
                sam_coords.append([sx, sy])
                sam_labels.append(0)

        # Rasterize saved parcels in image grid so neighbor halo pixels can never bridge into new selection
        saved_raster_mask = None
        if saved_src_geoms:
            try:
                saved_raster_mask = rasterize(
                    [(g, 1) for g in saved_src_geoms if g is not None and not g.is_empty],
                    out_shape=(src_height, src_width),
                    transform=src_trans,
                    fill=0,
                    dtype=np.uint8,
                    all_touched=False
                )
            except Exception:
                saved_raster_mask = None

        # Precompute pixel indices of positive points for connected-component isolation
        inv_trans = ~src_trans
        pos_rc = []
        for p in pos_points:
            sx, sy = project_wgs_to_src(p['lon'], p['lat'])
            col_f, row_f = inv_trans * (sx, sy)
            r_idx = int(np.clip(round(row_f), 0, src_height - 1))
            c_idx = int(np.clip(round(col_f), 0, src_width - 1))
            pos_rc.append((r_idx, c_idx))

        # Execute SAM HQ prediction over Sentinel-2
        try:
            masks, scores, logits = self.sam.predict(
                point_coords=sam_coords,
                point_labels=sam_labels,
                point_crs="EPSG:4326",
                multimask_output=multimask,
                return_results=True
            )
        except IndexError:
            self.last_candidate_masks = []
            return []

        results = []
        for i in range(len(masks)):
            m = masks[i]
            score = float(scores[i])

            # Light 3x3 median denoising to remove isolated 1-pixel teeth before vectorization
            mask_bin = m.astype(np.uint8)
            if ndi is not None:
                mask_bin = ndi.median_filter(mask_bin, size=3)
                if not np.any(mask_bin):
                    mask_bin = m.astype(np.uint8)

            # Hard pixel-level exclusion of already saved parcels + connected-component isolation
            # (eliminates halo/rim pixels clinging around neighboring confirmed parcels)
            if saved_raster_mask is not None:
                mask_bin = mask_bin.copy()
                mask_bin[saved_raster_mask == 1] = 0
                if not np.any(mask_bin):
                    continue
                if ndi is not None and pos_rc:
                    labeled, num_comp = ndi.label(mask_bin)
                    if num_comp > 1:
                        keep_labels = set()
                        for r_idx, c_idx in pos_rc:
                            lbl = int(labeled[r_idx, c_idx])
                            if lbl > 0:
                                keep_labels.add(lbl)
                            else:
                                # Check small 3x3 neighborhood around click in case click was on mask boundary
                                r0, r1 = max(0, r_idx - 2), min(src_height, r_idx + 3)
                                c0, c1 = max(0, c_idx - 2), min(src_width, c_idx + 3)
                                patch = labeled[r0:r1, c0:c1]
                                nz = patch[patch > 0]
                                if nz.size > 0:
                                    keep_labels.add(int(nz[0]))
                        if keep_labels:
                            mask_bin = np.isin(labeled, list(keep_labels)).astype(np.uint8)

            # Vectorize binary mask and project to metric UTM
            polys_utm = []
            for geom, val in shapes(mask_bin, transform=src_trans):
                if val == 1:
                    s = shape(geom)
                    if not s.is_valid:
                        s = s.buffer(0)
                    if s.is_valid and s.area > 0:
                        s_utm = shp_transform(project_src_to_utm, s)
                        if not s_utm.is_valid:
                            s_utm = s_utm.buffer(0)
                        if s_utm.area > 0:
                            polys_utm.append(s_utm)

            if not polys_utm:
                continue

            # Select polygon enclosing highest number of sampled positive points
            best_poly = None
            max_contained = -1
            min_dist = float('inf')

            for p in polys_utm:
                contained = sum(1 for pt in utm_pos_pts if p.contains(pt) or p.touches(pt))
                dist = p.distance(target_pt_utm)

                if contained > max_contained:
                    max_contained = contained
                    min_dist = dist
                    best_poly = p
                elif contained == max_contained and dist < min_dist:
                    min_dist = dist
                    best_poly = p

            selected_poly = best_poly or polys_utm[0]

            if isinstance(selected_poly, MultiPolygon):
                parts = list(selected_poly.geoms)
                selected_poly = max(
                    parts,
                    key=lambda part: (
                        sum(1 for pt in utm_pos_pts if part.contains(pt) or part.touches(pt)),
                        -part.distance(target_pt_utm)
                    )
                )

            # 1. Real-Time Cadastral Smoothing & Rectification (preserves internal islands/holes)
            selected_poly = self._smooth_and_rectify_polygon(
                selected_poly,
                straight_tol=17.0,
                min_hole_area_m2=1500.0,
                keep_hole_pts=utm_neg_pts
            )

            # 2. Negative Prompt Handling:
            #    - If HQ-SAM already carved the island/neighbor (neg_pt not inside selected_poly), do nothing!
            #    - If neg_pt is still inside selected_poly, first segment and carve out the negative object
            #      (e.g., native vegetation island inside the paddock) using HQ-SAM.
            #    - Only fall back to perpendicular bisector cut if the negative region has no separable boundary.
            if utm_neg_pts and utm_pos_pts:
                for neg_dict, neg_pt in zip(neg_points, utm_neg_pts):
                    if not selected_poly.contains(neg_pt):
                        continue
                    neg_island = self._segment_negative_island_utm(
                        neg_dict, pos_points, src_trans, project_src_to_utm,
                        utm_pos_pts, neg_pt, saved_raster_mask=saved_raster_mask
                    )
                    if neg_island is not None and selected_poly.intersects(neg_island):
                        carved = selected_poly.difference(neg_island)
                        if not carved.is_valid:
                            carved = carved.buffer(0)
                        if isinstance(carved, MultiPolygon):
                            carved = max(
                                carved.geoms,
                                key=lambda part: (
                                    sum(1 for pt in utm_pos_pts if part.contains(pt) or part.touches(pt)),
                                    part.area
                                )
                            )
                        if isinstance(carved, Polygon) and not carved.is_empty and carved.area > 100.0:
                            selected_poly = carved
                            continue
                    # Fallback for artificial split inside a visually homogeneous pasture
                    closest_pos = min(utm_pos_pts, key=lambda pt: pt.distance(neg_pt))
                    selected_poly = self._clip_polygon_by_bisector(selected_poly, closest_pos, neg_pt)

            # 3. Strict CAR Property Boundary Clipping (limits selection to property)
            if car_poly_utm is not None:
                selected_poly = self._clip_by_boundary(selected_poly, car_poly_utm, ref_pts=utm_pos_pts)
                if selected_poly.is_empty or selected_poly.area < 100.0:
                    continue

            # 4. Real-Time Zero-Overlap Enforcement with Existing Parcels (preserves internal islands!)
            if saved_utm_union is not None and selected_poly.intersects(saved_utm_union):
                diff = selected_poly.difference(saved_utm_union)
                if not diff.is_valid:
                    diff = diff.buffer(0)
                if diff.is_empty:
                    continue
                if diff.geom_type == "GeometryCollection":
                    polys = [g for g in diff.geoms if isinstance(g, (Polygon, MultiPolygon)) and g.area > 0]
                    if not polys:
                        continue
                    diff = unary_union(polys)
                if isinstance(diff, MultiPolygon):
                    diff = max(
                        diff.geoms,
                        key=lambda part: (
                            sum(1 for pt in utm_pos_pts if part.contains(pt) or part.touches(pt)),
                            -part.distance(target_pt_utm)
                        )
                    )
                if isinstance(diff, Polygon) and diff.area > 0:
                    selected_poly = diff
                else:
                    continue

            if selected_poly.is_empty or selected_poly.area < 100.0:
                continue

            # Calculate exact area in hectares in metric UTM
            area_ha = round(selected_poly.area / 10000.0, 2)

            # Convert smoothed & clipped polygon back to WGS84 GeoJSON
            poly_wgs84 = shp_transform(project_utm_to_wgs, selected_poly)

            results.append({
                "mask_index": i,
                "confidence_score": round(score * 100, 2),
                "area_ha": area_ha,
                "geojson": mapping(poly_wgs84)
            })

        # Sort descending by confidence score
        results.sort(key=lambda x: x['confidence_score'], reverse=True)
        self.last_candidate_masks = results
        return results

    @staticmethod
    def _clip_polygon_by_bisector(polygon, pos_pt, neg_pt):
        """
        Clips polygon by perpendicular bisector hyperplane between pos_pt and neg_pt (Eq. 1 in paper).
        Retains the half-plane containing pos_pt.
        """
        p_pos = np.array([pos_pt.x, pos_pt.y])
        p_neg = np.array([neg_pt.x, neg_pt.y])
        m = (p_pos + p_neg) / 2.0
        n = p_pos - p_neg
        dist = np.linalg.norm(n)
        if dist < 1e-6:
            return polygon

        u_perp = np.array([-n[1], n[0]]) / dist
        u_norm = n / dist

        minx, miny, maxx, maxy = polygon.bounds
        diag = np.sqrt((maxx - minx) ** 2 + (maxy - miny) ** 2) + 1000.0

        pt_left = m - u_perp * diag
        pt_right = m + u_perp * diag
        pt_top_right = pt_right + u_norm * diag
        pt_top_left = pt_left + u_norm * diag

        half_plane = Polygon([pt_left, pt_right, pt_top_right, pt_top_left])
        if not polygon.intersects(half_plane):
            return polygon

        clipped = polygon.intersection(half_plane)
        if clipped.is_empty:
            return polygon

        if isinstance(clipped, MultiPolygon):
            for comp in clipped.geoms:
                if comp.contains(pos_pt) or comp.touches(pos_pt):
                    return comp
            return min(clipped.geoms, key=lambda c: c.distance(pos_pt))
        elif isinstance(clipped, Polygon):
            return clipped
        return polygon

    @staticmethod
    def _calc_area_ha(geom, is_wgs84=True):
        """Calculates accurate surface area in hectares."""
        if not is_wgs84:
            return round(geom.area / 10000.0, 2)
        c_lat = (geom.bounds[1] + geom.bounds[3]) / 2.0
        cos_lat = math.cos(math.radians(c_lat))
        area_m2 = geom.area * (111320.0 * cos_lat) * 110540.0
        return round(area_m2 / 10000.0, 2)

    def save_paddock(self, paddock_data, prevent_overlap=True):
        """Saves a confirmed parcel ensuring watertight topology (0% overlap with existing parcels)."""
        pid = paddock_data.get('id') or str(uuid.uuid4())[:8]
        name = paddock_data.get('name') or f"Parcel {len(self.saved_paddocks) + 1}"

        poly_shp = shape(paddock_data.get('geojson'))
        if not poly_shp.is_valid:
            poly_shp = poly_shp.buffer(0)

        # Enforce CAR property boundary if active
        car_poly_wgs = self._get_car_polygon_wgs84()
        if car_poly_wgs is not None:
            poly_shp = self._clip_by_boundary(poly_shp, car_poly_wgs)
            if poly_shp.is_empty:
                raise ValueError("Parcel lies outside the active CAR property boundary.")

        # Rigorous mutual overlap prevention
        if prevent_overlap and self.saved_paddocks:
            saved_geoms = []
            for sp in self.saved_paddocks:
                if sp.get('geojson'):
                    try:
                        g = shape(sp['geojson'])
                        if g.is_valid and not g.is_empty:
                            saved_geoms.append(g)
                    except Exception:
                        pass
            if saved_geoms:
                saved_union = unary_union(saved_geoms)
                if poly_shp.intersects(saved_union):
                    diff = poly_shp.difference(saved_union)
                    if not diff.is_valid:
                        diff = diff.buffer(0)
                    if diff.is_empty:
                        raise ValueError("Parcel overlaps completely with already confirmed parcels.")
                    if diff.geom_type == "GeometryCollection":
                        polys = [g for g in diff.geoms if isinstance(g, (Polygon, MultiPolygon)) and g.area > 0]
                        if not polys:
                            raise ValueError("Parcel overlaps completely with already confirmed parcels.")
                        diff = unary_union(polys)
                    if isinstance(diff, MultiPolygon):
                        diff = max(diff.geoms, key=lambda g: g.area)
                    if isinstance(diff, Polygon) and diff.area > 0:
                        poly_shp = diff
                    else:
                        raise ValueError("Parcel overlaps completely with already confirmed parcels.")

        poly_shp = poly_shp.simplify(0.00001, preserve_topology=True)
        area_ha = self._calc_area_ha(poly_shp, is_wgs84=True)

        record = {
            "id": pid,
            "name": name,
            "area_ha": area_ha,
            "confidence_score": paddock_data.get('confidence_score', 100.0),
            "geojson": mapping(poly_shp),
            "points": paddock_data.get('points', [])
        }
        self.saved_paddocks.append(record)
        self.current_prompt_points = []
        return record

    def update_paddock(self, paddock_id, paddock_data):
        """Updates geometry and metrics of an existing parcel ensuring clean topology."""
        for p in self.saved_paddocks:
            if p['id'] == paddock_id:
                if 'name' in paddock_data and paddock_data['name']:
                    p['name'] = paddock_data['name']
                if 'confidence_score' in paddock_data:
                    p['confidence_score'] = paddock_data['confidence_score']
                if 'points' in paddock_data:
                    p['points'] = paddock_data['points']
                if 'geojson' in paddock_data and paddock_data['geojson']:
                    poly_shp = shape(paddock_data['geojson'])
                    if not poly_shp.is_valid:
                        poly_shp = poly_shp.buffer(0)

                    # Enforce CAR property boundary if active
                    car_poly_wgs = self._get_car_polygon_wgs84()
                    if car_poly_wgs is not None:
                        poly_shp = self._clip_by_boundary(poly_shp, car_poly_wgs)
                        if poly_shp.is_empty:
                            raise ValueError("Updated parcel lies outside the active CAR property boundary.")

                    # Subtract other parcels (excluding itself)
                    other_geoms = [shape(sp['geojson']) for sp in self.saved_paddocks if sp['id'] != paddock_id and sp.get('geojson')]
                    if other_geoms:
                        other_union = unary_union(other_geoms)
                        if poly_shp.intersects(other_union):
                            diff = poly_shp.difference(other_union)
                            if not diff.is_valid:
                                diff = diff.buffer(0)
                            if diff.is_empty:
                                raise ValueError("Updated parcel overlaps completely with already confirmed parcels.")
                            if diff.geom_type == "GeometryCollection":
                                polys = [g for g in diff.geoms if isinstance(g, (Polygon, MultiPolygon)) and g.area > 0]
                                if not polys:
                                    raise ValueError("Updated parcel overlaps completely with already confirmed parcels.")
                                diff = unary_union(polys)
                            if isinstance(diff, MultiPolygon):
                                diff = max(diff.geoms, key=lambda g: g.area)
                            if isinstance(diff, Polygon) and diff.area > 0:
                                poly_shp = diff
                            else:
                                raise ValueError("Updated parcel overlaps completely with already confirmed parcels.")

                    poly_shp = poly_shp.simplify(0.00001, preserve_topology=True)
                    p['geojson'] = mapping(poly_shp)
                    p['area_ha'] = self._calc_area_ha(poly_shp, is_wgs84=True)
                return p
        raise ValueError(f"Parcel {paddock_id} not found.")

    def regularize_paddocks_topology(self, straight_tol=21.0):
        """
        Reconstructs all session parcels into a Watertight Planar Graph.
        Rectifies shared fences via Hausdorff distance, eliminates gaps/slivers, and guarantees 0% mutual overlap.
        """
        if not self.saved_paddocks:
            return {"status": "no_paddocks", "count": 0, "paddocks": []}

        car_poly_wgs = self._get_car_polygon_wgs84()

        if len(self.saved_paddocks) == 1:
            p = shape(self.saved_paddocks[0]['geojson'])
            if not p.is_valid:
                p = p.buffer(0)
            c = p.centroid
            utm_crs = self._estimate_utm_crs(c.x, c.y)
            to_utm = pyproj.Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True).transform
            to_wgs = pyproj.Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True).transform
            p_utm = self._smooth_and_rectify_polygon(shp_transform(to_utm, p), straight_tol=straight_tol)
            if car_poly_wgs is not None:
                car_utm = shp_transform(to_utm, car_poly_wgs)
                p_utm = self._clip_by_boundary(p_utm, car_utm)
            p_clean = shp_transform(to_wgs, p_utm)
            self.saved_paddocks[0]['geojson'] = mapping(p_clean)
            self.saved_paddocks[0]['area_ha'] = round(p_utm.area / 10000.0, 2)
            return {"status": "success", "count": 1, "paddocks": self.saved_paddocks, "total_area_ha": self.saved_paddocks[0]['area_ha']}

        # 1. Load geometries into GeoDataFrame
        records = []
        for p in self.saved_paddocks:
            geom = shape(p['geojson'])
            if not geom.is_valid:
                geom = geom.buffer(0)
            records.append({'id': p['id'], 'name': p['name'], 'score': p.get('confidence_score', 100.0), 'geometry': geom})

        gdf = gpd.GeoDataFrame(records, crs="EPSG:4326")
        utm_crs = gdf.estimate_utm_crs()
        gdf_utm = gdf.to_crs(utm_crs)

        # 2. Planar Graph Decomposition
        boundaries = [poly.boundary for poly in gdf_utm.geometry if poly.is_valid and not poly.is_empty]
        noded = shapely.node(unary_union(boundaries))
        merged = linemerge(noded)
        lines = merged.geoms if isinstance(merged, MultiLineString) else [merged]

        # 3. Rectify Shared Fence Lines
        straight_lines = []
        for line in lines:
            if line.length < 5.0:
                continue
            coords = np.array(line.coords)
            chord = LineString([coords[0], coords[-1]])
            h_dist = line.hausdorff_distance(chord)
            if h_dist <= straight_tol:
                straight_lines.append(chord)
            else:
                straight_lines.append(line.simplify(straight_tol * 0.75, preserve_topology=True))

        # 4. Planar Reconstruction (Polygonize)
        noded_straight = shapely.node(unary_union(straight_lines))
        reconstructed = list(polygonize(noded_straight))

        # 5. Cell Assignment to Original Parcels
        assigned_cells = {p['id']: [] for p in self.saved_paddocks}
        for cell in reconstructed:
            if cell.area < 100.0:  # Discard micro-noise under 100m²
                continue
            best_id = None
            max_inter = 0.0
            for idx, row in gdf_utm.iterrows():
                inter_area = cell.intersection(row.geometry).area
                if inter_area > max_inter:
                    max_inter = inter_area
                    best_id = row['id']
            if best_id and max_inter > (cell.area * 0.2):
                assigned_cells[best_id].append(cell)

        # 6. Update Saved Parcels
        updated_paddocks = []
        for p in self.saved_paddocks:
            pid = p['id']
            cells = assigned_cells.get(pid, [])
            if cells:
                u_poly = unary_union(cells)
                if isinstance(u_poly, MultiPolygon):
                    u_poly = max(u_poly.geoms, key=lambda g: g.area)
                if not u_poly.is_valid:
                    u_poly = u_poly.buffer(0)
                if isinstance(u_poly, Polygon):
                    # Keep meaningful internal islands (>= 1500 m²) while discarding micro-slivers
                    kept_holes = [ring for ring in u_poly.interiors if Polygon(ring).area >= 1500.0]
                    u_poly = Polygon(u_poly.exterior, kept_holes)

                if car_poly_wgs is not None:
                    car_utm = gpd.GeoDataFrame([{'geometry': car_poly_wgs}], crs="EPSG:4326").to_crs(utm_crs).geometry.iloc[0]
                    u_poly = self._clip_by_boundary(u_poly, car_utm)

                if u_poly.is_empty:
                    continue

                # Convert back to WGS84
                gdf_single = gpd.GeoDataFrame([{'geometry': u_poly}], crs=utm_crs).to_crs("EPSG:4326")
                geom_wgs84 = gdf_single.geometry.iloc[0]
                p['geojson'] = mapping(geom_wgs84)
                p['area_ha'] = round(u_poly.area / 10000.0, 2)
            updated_paddocks.append(p)

        self.saved_paddocks = updated_paddocks
        return {
            "status": "success",
            "count": len(self.saved_paddocks),
            "paddocks": self.saved_paddocks,
            "total_area_ha": round(sum(p['area_ha'] for p in self.saved_paddocks), 2)
        }

    def delete_paddock(self, paddock_id):
        """Removes a parcel by ID."""
        self.saved_paddocks = [p for p in self.saved_paddocks if p['id'] != paddock_id]
        return len(self.saved_paddocks)

    def clear_session(self):
        """Clears active session parcels, ROI, and cached image embeddings while keeping the model ready."""
        self.saved_paddocks = []
        self.current_prompt_points = []
        self.last_candidate_masks = None
        self.image_path = None
        self.image_crs = None
        self.image_bounds_wgs84 = None
        self.active_roi_id = None
        self.active_roi_name = "None"
        self.overlay_png_path = None
        self.car_geojson = None
        if self.sam is not None and getattr(self.sam, "predictor", None) is not None:
            try:
                self.sam.predictor.reset_image()
            except Exception:
                pass

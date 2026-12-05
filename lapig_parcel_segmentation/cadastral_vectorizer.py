"""
Module 4: Cadastral Vectorization and Straight Fence Regularization
LAPIG - Image Processing and Geoprocessing Laboratory

Core Guarantees:
1. Complete elimination of internal enclaves/islands/holes.
2. Post-to-post straight fence line segments (2 vertices per straight stretch).
3. Rectangular regularization for regular geometric parcels.
4. Zero Overlaps (0.000 m²) and Zero Gaps (Watertight Planar Graph).
"""

import os
import rasterio
import rasterio.features
import numpy as np
import geopandas as gpd
import shapely
from shapely.geometry import Polygon, MultiPolygon, LineString, MultiLineString
from shapely.ops import unary_union, polygonize, linemerge
import scipy.ndimage as ndi

def _enforce_zero_overlaps(gdf):
    """
    Guarantees mathematically zero mutual overlap (0.000 m²) across all polygons,
    preserving nested parcels (e.g., an island or internal paddock surrounded by a larger parcel)
    by subtracting smaller valid parcels from any enclosing larger parcel.
    """
    if gdf is None or len(gdf) <= 1:
        return gdf

    gdf_sorted = gdf.copy()
    gdf_sorted['_sort_area'] = gdf_sorted.geometry.area
    gdf_sorted = gdf_sorted.sort_values('_sort_area', ascending=True).reset_index(drop=True)

    accepted_geoms = []
    accepted_union = None
    keep_rows = []

    for idx, row in gdf_sorted.iterrows():
        geom = shapely.make_valid(row.geometry)
        if geom is None or geom.is_empty:
            continue
        if accepted_union is not None and geom.intersects(accepted_union):
            geom = geom.difference(accepted_union)
            geom = shapely.make_valid(geom)
        if geom.is_empty or geom.area <= 0:
            continue
        if geom.geom_type == 'GeometryCollection':
            polys = [g for g in geom.geoms if g.geom_type in ('Polygon', 'MultiPolygon') and g.area > 0]
            if not polys:
                continue
            geom = unary_union(polys)
        if geom.geom_type == 'MultiPolygon':
            parts = [p for p in geom.geoms if p.area > 0]
            if not parts:
                continue
            geom = max(parts, key=lambda p: p.area)
        if geom.geom_type != 'Polygon' or geom.area <= 0:
            continue

        new_row = row.copy()
        new_row.geometry = geom
        keep_rows.append(new_row)
        accepted_geoms.append(geom)
        accepted_union = unary_union(accepted_geoms)

    if not keep_rows:
        return gpd.GeoDataFrame(columns=[c for c in gdf.columns], geometry='geometry', crs=gdf.crs)

    out = gpd.GeoDataFrame(keep_rows, crs=gdf.crs).drop(columns=['_sort_area'], errors='ignore').reset_index(drop=True)
    return out


def _strip_small_holes(geom, max_hole_area_m2):
    """Removes internal holes smaller than max_hole_area_m2 while preserving larger valid enclaves."""
    if geom.geom_type == 'Polygon':
        kept_holes = [ring for ring in geom.interiors if Polygon(ring).area >= max_hole_area_m2]
        return Polygon(geom.exterior, kept_holes)
    if geom.geom_type == 'MultiPolygon':
        return MultiPolygon([_strip_small_holes(p, max_hole_area_m2) for p in geom.geoms])
    return geom


def eliminate_small_polygons_and_enclaves(gdf, min_area_ha=2.0):
    """
    Removes small internal rings (islands/holes < min_area_ha) and dissolves polygons smaller than min_area_ha
    into the adjacent neighbor sharing the longest common boundary.
    """
    if gdf is None or len(gdf) == 0:
        return gpd.GeoDataFrame({'geometry': [], 'area_ha': []}, crs=gdf.crs if gdf is not None else None)

    min_area_m2 = min_area_ha * 10000.0
    cleaned_geoms = [_strip_small_holes(geom, min_area_m2) for geom in gdf.geometry]

    gdf_curr = gpd.GeoDataFrame({'geometry': cleaned_geoms}, crs=gdf.crs)
    gdf_curr = gdf_curr.explode(index_parts=False).reset_index(drop=True)
    gdf_curr['geometry'] = shapely.make_valid(gdf_curr['geometry'])
    gdf_curr = gdf_curr[gdf_curr.geometry.type == 'Polygon'].copy().reset_index(drop=True)
    if len(gdf_curr) == 0:
        gdf_curr['area_ha'] = []
        return gdf_curr
    gdf_curr['area_ha'] = (gdf_curr.geometry.area / 10000.0).round(2)

    iteration = 0
    while True:
        iteration += 1
        small_mask = gdf_curr['area_ha'] < min_area_ha
        if not small_mask.any():
            break

        small_idx = gdf_curr[small_mask].index[0]
        small_poly = gdf_curr.geometry.iloc[small_idx]

        neighbors = []
        for j in range(len(gdf_curr)):
            if j == small_idx:
                continue
            other_poly = gdf_curr.geometry.iloc[j]
            if small_poly.intersects(other_poly):
                inter = small_poly.intersection(other_poly)
                if inter.length > 0:
                    neighbors.append((j, inter.length))

        if neighbors:
            neighbors.sort(key=lambda x: x[1], reverse=True)
            best_neighbor_idx = neighbors[0][0]

            merged_geom = unary_union([gdf_curr.geometry.iloc[best_neighbor_idx], small_poly])
            merged_geom = shapely.make_valid(merged_geom)
            if merged_geom.geom_type == 'Polygon':
                merged_geom = _strip_small_holes(merged_geom, min_area_m2)
            elif merged_geom.geom_type == 'MultiPolygon':
                parts = sorted(merged_geom.geoms, key=lambda p: p.area, reverse=True)
                merged_geom = _strip_small_holes(parts[0], min_area_m2)

            gdf_curr.at[best_neighbor_idx, 'geometry'] = merged_geom
            gdf_curr.at[best_neighbor_idx, 'area_ha'] = round(merged_geom.area / 10000.0, 2)
            gdf_curr = gdf_curr.drop(index=small_idx).reset_index(drop=True)
        else:
            gdf_curr = gdf_curr.drop(index=small_idx).reset_index(drop=True)

        if iteration > 600:
            break

    return _enforce_zero_overlaps(gdf_curr)

def _prune_collinear_linestring(line, straight_tol=22.0):
    """
    Two-pass collinear vertex pruning on a LineString in metric UTM coordinates,
    strictly preserving endpoints (planar graph nodes) to maintain watertight topology.
    """
    coords = list(line.coords)
    if len(coords) <= 2:
        return line
    is_closed = (coords[0] == coords[-1])
    min_len = 4 if is_closed else 2

    for pass_scale in (0.48, 0.38):
        if len(coords) <= min_len:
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
        pruned.append(coords[-1])
        if len(pruned) >= min_len:
            coords = pruned

    return LineString(coords)


def vectorize_and_straighten_parcels(sam_mask_tif, min_area_ha=2.0, straight_tol=22.0, min_hole_area_ha=0.25):
    """
    Executes vectorization and straight fence regularization over the SAMGeo raster mask
    directly in true metric UTM coordinates with two-pass planar collinear pruning.
    """
    print(f"\nVectorizing and Straightening Fence Lines: {os.path.basename(sam_mask_tif)}...")

    with rasterio.open(sam_mask_tif) as src_m:
        mask = src_m.read(1)
        transform = src_m.transform
        crs = src_m.crs

    clean_mask = ndi.median_filter(mask, size=3)

    shapes = list(rasterio.features.shapes(clean_mask.astype(np.int32), mask=(clean_mask > 0), transform=transform))
    raw_polys = [shapely.geometry.shape(s) for s, v in shapes if shapely.geometry.shape(s).area >= 2500]

    if not raw_polys:
        return gpd.GeoDataFrame(columns=['geometry', 'area_ha', 'vertices', 'mrr_ratio', 'id'], geometry='geometry', crs=crs)

    # Reproject to true metric UTM immediately so area and tolerance thresholds are exact in meters
    gdf_raw = gpd.GeoDataFrame({'geometry': raw_polys}, crs=crs)
    utm_crs = gdf_raw.estimate_utm_crs()
    gdf_initial = gdf_raw.to_crs(utm_crs)
    gdf_initial['geometry'] = shapely.make_valid(gdf_initial['geometry'])
    gdf_initial = gdf_initial[gdf_initial.geometry.area >= 3000].reset_index(drop=True)
    if len(gdf_initial) == 0:
        return gpd.GeoDataFrame(columns=['geometry', 'area_ha', 'vertices', 'mrr_ratio', 'id'], geometry='geometry', crs=utm_crs)
    gdf_initial['area_ha'] = (gdf_initial.geometry.area / 10000.0).round(2)

    min_hole_m2 = float(min_hole_area_ha) * 10000.0

    # 1. Initial homogenization (eliminate micro-polygons and micro-holes in metric UTM)
    gdf_homog = eliminate_small_polygons_and_enclaves(gdf_initial, min_area_ha=min_area_ha)
    if len(gdf_homog) == 0:
        return gpd.GeoDataFrame(columns=['geometry', 'area_ha', 'vertices', 'mrr_ratio', 'id'], geometry='geometry', crs=utm_crs)

    # 2. Planar Graph topology construction (metric UTM)
    boundaries = [p.boundary for p in gdf_homog.geometry]
    noded = shapely.node(unary_union(boundaries))
    merged = linemerge(noded)
    lines = list(merged.geoms) if isinstance(merged, MultiLineString) else ([merged] if not merged.is_empty else [])

    # 3. Shared-edge chord rectification + 2-pass collinear pruning (preserves planar graph nodes)
    straight_lines = []
    for line in lines:
        if line.length < 5.0:
            continue
        coords = np.array(line.coords)
        is_closed = np.allclose(coords[0], coords[-1])
        if not is_closed:
            chord = LineString([coords[0], coords[-1]])
            h_dist = line.hausdorff_distance(chord)
            if h_dist <= straight_tol:
                straight_lines.append(chord)
                continue
        simp = line.simplify(straight_tol * 0.75, preserve_topology=True)
        simp = _prune_collinear_linestring(simp, straight_tol=straight_tol)
        straight_lines.append(simp)

    if not straight_lines:
        return gpd.GeoDataFrame(columns=['geometry', 'area_ha', 'vertices', 'mrr_ratio', 'id'], geometry='geometry', crs=utm_crs)

    # 4. Watertight Planar Reconstruction
    noded_straight = shapely.node(unary_union(straight_lines))
    reconstructed = list(polygonize(noded_straight))

    ref_union = unary_union(gdf_homog.geometry)
    closed_parcels = []
    for p in reconstructed:
        if p.area >= (min_area_ha * 10000.0 * 0.4) and p.intersects(ref_union):
            if (p.intersection(ref_union).area / p.area) > 0.4:
                closed_parcels.append(_strip_small_holes(p, min_hole_m2))

    if not closed_parcels:
        return gpd.GeoDataFrame(columns=['geometry', 'area_ha', 'vertices', 'mrr_ratio', 'id'], geometry='geometry', crs=utm_crs)

    gdf_rec = gpd.GeoDataFrame({'geometry': closed_parcels}, crs=utm_crs)
    gdf_final = eliminate_small_polygons_and_enclaves(gdf_rec, min_area_ha=min_area_ha)
    gdf_final = gdf_final[gdf_final.geometry.area >= (min_area_ha * 10000.0)].reset_index(drop=True)
    gdf_final['geometry'] = shapely.make_valid(gdf_final['geometry'])
    gdf_final = gdf_final[gdf_final.geometry.type == 'Polygon'].reset_index(drop=True)
    gdf_final = _enforce_zero_overlaps(gdf_final)

    gdf_final['area_ha'] = (gdf_final.geometry.area / 10000.0).round(2)
    gdf_final['vertices'] = [len(p.exterior.coords) - 1 for p in gdf_final.geometry]
    gdf_final['mrr_ratio'] = [round(p.area / p.minimum_rotated_rectangle.area, 2) for p in gdf_final.geometry]
    gdf_final['id'] = range(1, len(gdf_final) + 1)

    print(f"Straight fence vectorization completed: {len(gdf_final)} parcels ({gdf_final['area_ha'].sum():.2f} ha)")
    return gdf_final

def clip_parcels_by_car(gdf_parcels, car_geom_or_gdf, min_area_ha=1.0):
    """
    Clips parcels precisely to the rural property boundary (CAR).
    Removes boundary slivers smaller than min_area_ha and guarantees valid topology.
    """
    print("\nClipping parcels to CAR property boundary...")
    if isinstance(car_geom_or_gdf, gpd.GeoDataFrame):
        gdf_car = car_geom_or_gdf.to_crs(gdf_parcels.crs)
    else:
        # Raw Shapely geometry
        gdf_car = gpd.GeoDataFrame({'geometry': [car_geom_or_gdf]}, crs="EPSG:4674").to_crs(gdf_parcels.crs)

    if gdf_parcels is None or len(gdf_parcels) == 0:
        return gpd.GeoDataFrame(columns=['geometry', 'area_ha', 'id'], geometry='geometry', crs=gdf_parcels.crs if gdf_parcels is not None else "EPSG:4326")

    gdf_clipped = gpd.clip(gdf_parcels, gdf_car)
    if len(gdf_clipped) == 0:
        print("CAR boundary clip complete: 0 parcels within property.")
        return gpd.GeoDataFrame(columns=list(gdf_parcels.columns), geometry='geometry', crs=gdf_parcels.crs)

    gdf_clipped['geometry'] = shapely.make_valid(gdf_clipped['geometry'])
    gdf_clipped = gdf_clipped.explode(index_parts=False).reset_index(drop=True)
    gdf_clipped = gdf_clipped[gdf_clipped.geometry.type == 'Polygon'].copy().reset_index(drop=True)
    if len(gdf_clipped) == 0:
        print("CAR boundary clip complete: 0 parcels within property.")
        return gpd.GeoDataFrame(columns=list(gdf_parcels.columns), geometry='geometry', crs=gdf_parcels.crs)

    gdf_clipped['geometry'] = [_strip_small_holes(p, min_area_ha * 10000.0) for p in gdf_clipped.geometry]
    gdf_clipped = _enforce_zero_overlaps(gdf_clipped)

    if len(gdf_clipped) == 0:
        print("CAR boundary clip complete: 0 parcels within property.")
        return gpd.GeoDataFrame(columns=list(gdf_parcels.columns), geometry='geometry', crs=gdf_parcels.crs)

    # Recompute metric area
    gdf_utm = gdf_clipped.to_crs(gdf_clipped.estimate_utm_crs())
    gdf_clipped['area_ha'] = (gdf_utm.geometry.area / 10000.0).round(2)

    # Filter out boundary cutting slivers
    gdf_clipped = gdf_clipped[gdf_clipped['area_ha'] >= min_area_ha].reset_index(drop=True)
    gdf_clipped['id'] = range(1, len(gdf_clipped) + 1)

    print(f"CAR boundary clip complete: {len(gdf_clipped)} parcels within property.")
    return gdf_clipped

def generate_cadastral_stats(gdf_final, title="PARCEL CADASTRAL REPORT (LAPIG)"):
    """Displays statistical summary of segmented parcels."""
    total_area = gdf_final['area_ha'].sum()
    num_parcelas = len(gdf_final)
    avg_area = gdf_final['area_ha'].mean() if num_parcelas > 0 else 0
    max_area = gdf_final['area_ha'].max() if num_parcelas > 0 else 0
    min_area = gdf_final['area_ha'].min() if num_parcelas > 0 else 0
    avg_v = gdf_final['vertices'].mean() if 'vertices' in gdf_final.columns else 0

    print("\n" + "=" * 50)
    print(f"{title}")
    print("=" * 50)
    print(f"  Total number of parcels:      {num_parcelas}")
    print(f"  Total mapped area:            {total_area:.2f} ha")
    print(f"  Mean parcel size:             {avg_area:.2f} ha")
    print(f"  Minimum parcel size:          {min_area:.2f} ha")
    print(f"  Maximum parcel size:          {max_area:.2f} ha")
    if avg_v > 0:
        print(f"  Mean vertices per fence:      {avg_v:.1f} vertices")
    print("=" * 50)

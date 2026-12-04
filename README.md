# 🛰️ ParcelAnything — Rural Land Parcel Mapping (LAPIG / UFG)

[![Technical Docs](https://img.shields.io/badge/Technical%20Docs-GitHub%20Pages-0ea5e9?style=for-the-badge)](https://vieiramesquita.github.io/sentinel2ParcelAnything/)
[![Live Demo](https://img.shields.io/badge/Interactive%20Demo-Try%20Online-10b981?style=for-the-badge)](https://vieiramesquita.github.io/sentinel2parcel_test/)
[![Benchmark Dashboard](https://img.shields.io/badge/Hardware%20Benchmarks-49.8k%20ha%20Audited-f59e0b?style=for-the-badge)](https://vieiramesquita.github.io/sentinel2ParcelAnything/dashboard_benchmark.html)

**ParcelAnything** transforms free Sentinel-2 satellite imagery into clean, GIS-ready farm and pasture parcel maps — with straight fence lines, zero overlapping polygons, and automatic clipping to the official Brazilian rural property boundary (**CAR**).

Developed by the **Image Processing and Geoprocessing Laboratory (LAPIG)** at the **Federal University of Goiás (UFG)**.

> 📘 **Looking for full technical documentation, architecture diagrams, planar-graph math, CLI reference, and hardware benchmarks?**  
> Visit our dedicated documentation site on GitHub Pages: **[vieiramesquita.github.io/sentinel2ParcelAnything](https://vieiramesquita.github.io/sentinel2ParcelAnything/)**

---

## ✨ What It Does

- **Clean Rural Boundaries:** Turns satellite imagery into tidy, post-to-post straight parcel boundaries instead of jagged pixel edges.
- **Zero Overlaps, Zero Gaps:** Neighboring parcels share exact borders so total farm areas add up cleanly in QGIS or ArcGIS.
- **Respects Property Limits (CAR):** Automatically plots the rural property perimeter and keeps every mapped parcel strictly inside it.
- **Pasture vs. Nature Separation:** Uses MapBiomas land-cover data to separate productive pastures from riparian forests, reserves, and crops.
- **Two Ways to Work:** Map interactively with clicks in your browser, or run fully automated batches across dozens of farms.

![Interactive Mode Preview](images/fig_interactive_ui.png)

---

## 🗺️ Two Operating Modes

| Mode | Best For | How You Use It |
| :--- | :--- | :--- |
| **🖱️ Interactive Mode** (`interactive_hq_sam/`) | Auditing a farm, drawing or refining specific paddocks with visual feedback | Open in your browser, load a farm (Demo, CAR code, GPS, or KML/GPKG/Shapefile), click **`+`** to include or **`−`** to split/exclude, and click **Finish** to regularize, export GeoJSON, and reset for the next farm (or optionally stop the server). |
| **⚙️ Auto Mode** (`lapig_parcel_segmentation/`) | Mapping entire estates or large regional batches unattended | Run one command with a GeoPackage/Shapefile or GPS coordinate to export ready-to-use Shapefiles (all physical parcels + validated pastures). |

---

## 📸 Sample Results

| Caiapônia (GO) — 749.5 ha | Paranaíba (MS) — 1,085.2 ha |
| :---: | :---: |
| ![Caiapônia Results](images/fig_caiaponia_results.png) | ![Paranaíba Results](images/fig_paranaiba_results.png) |

---

## 🚀 Quick Start

### Requirements
- **Python 3.10+** on Linux or Windows (WSL 2)
- **NVIDIA GPU** (8 GB+ VRAM recommended, detected automatically)
- **Google Earth Engine** account (`earthengine authenticate`)

### 1. Install
```bash
git clone https://github.com/vieiramesquita/sentinel2ParcelAnything.git
cd sentinel2ParcelAnything

python3 -m venv venv
source venv/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install "segment-geospatial[hq]" earthengine-api geopandas shapely rasterio matplotlib pandas duckdb psutil plotly uvicorn fastapi pydantic pyproj pillow python-multipart

earthengine authenticate
```

### 2. Download Model Weights (Auto Mode)
```bash
mkdir -p models
curl -L -o models/sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```
*(Interactive Mode downloads HQ-SAM weights automatically on first run.)*

### 3. Run Interactive Mode (Web App)
```bash
python3 interactive_hq_sam/run_interactive_app.py --port 8088
```
Open **[http://localhost:8088/](http://localhost:8088/)** in your browser. When you finish a property, click **Finish** in the top-right bar to regularize, download GeoJSON, and reset the workspace for the next farm — keeping the interface open (with an optional **Stop Server** action inside the modal).

### 4. Run Auto Mode (Batch CLI)
```bash
# Process one farm from the included sample GeoPackage
python3 -m lapig_parcel_segmentation.example_run \
    --input "car_goias_area_imovel_epsg4674_hottest.gpkg" \
    --id-col "cod_imovel" \
    --id-val "GO-5204409-01D1AD1F9586415E9D46BF93115D27DF" \
    --year 2025

# Or process directly by GPS coordinates
python3 -m lapig_parcel_segmentation.example_run --coord "-16.1234, -50.5678" --year 2025
```

---

## 📚 Documentation & Links

- **Technical Documentation (Architecture, Methods, CLI & API Reference):** [vieiramesquita.github.io/sentinel2ParcelAnything](https://vieiramesquita.github.io/sentinel2ParcelAnything/)
- **Interactive Hardware Benchmark Dashboard (21 estates | 49,760 ha):** [Dashboard](https://vieiramesquita.github.io/sentinel2ParcelAnything/dashboard_benchmark.html)
- **Live Browser Demo (no installation required):** [vieiramesquita.github.io/sentinel2parcel_test](https://vieiramesquita.github.io/sentinel2parcel_test/)
- **Jupyter Walkthrough:** [run_in_jupyter.ipynb](run_in_jupyter.ipynb)

---

## 👥 Credits

* **Image Processing and Geoprocessing Laboratory (LAPIG)** — Federal University of Goiás (UFG, Brazil)
* **Lead Development & Architecture:** Vinícius Mesquita & LAPIG Team
* **AI & Engineering Collaboration:** Antigravity (Google DeepMind)

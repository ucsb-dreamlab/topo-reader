import marimo

__generated_with = "0.20.1"
app = marimo.App(width="medium")


@app.cell
def _():
    with open("skills.md", "r") as f:
        print(f.read())
    return


@app.cell
def _():
    import marimo as mo
    import pathlib
    import rioxarray
    import xarray as xr

    # Define the path to your tiff directory
    tiff_dir = pathlib.Path("tiffs")

    # Get a list of all .tif and .tiff files
    tiff_files = sorted([f.name for f in tiff_dir.glob("*.tif*")])

    # Create a selection UI
    tiff_selector = mo.ui.dropdown(
        options=tiff_files, 
        label="Select Soviet Map Sheet (TIFF)",
        value=tiff_files[0] if tiff_files else None
    )

    mo.md(
        f"""
        # Soviet Topographic Maps Explorer
        Found **{len(tiff_files)}** map sheets in `{tiff_dir}/`.

        {tiff_selector}
        """
    )
    return mo, rioxarray, tiff_dir, tiff_selector


@app.cell
def _(mo, rioxarray, tiff_dir, tiff_selector):
    # This cell will re-run whenever you pick a new file in the dropdown
    mo.stop(not tiff_selector.value, mo.md("No TIFF files found in the directory."))

    # Load the metadata and a low-resolution overview of the selected map
    # We use 'overview_level' to avoid loading a massive file into memory if it's large
    path_to_file = tiff_dir / tiff_selector.value
    raster = rioxarray.open_rasterio(path_to_file, masked=True)

    # Extract basic metadata
    crs = raster.rio.crs
    bounds = raster.rio.bounds()
    res = raster.rio.resolution()

    mo.vstack([
        mo.md(f"### Metadata for `{tiff_selector.value}`"),
        mo.hstack([
            mo.stat(label="CRS", value=str(crs)),
            mo.stat(label="Resolution", value=f"{res[0]:.6f}, {res[1]:.6f}"),
            mo.stat(label="Bounds", value=f"L: {bounds[0]:.2f}, R: {bounds[2]:.2f}")
        ])
    ])
    return (raster,)


@app.cell
def _(raster, tiff_selector):
    import matplotlib.pyplot as plt
    import numpy as np

    # Downsample for performance
    # 1/10th resolution (every 10th pixel) is safer for very large Soviet maps
    _downsample_factor = 10
    _preview_data = raster.isel(
        x=slice(0, -1, _downsample_factor), 
        y=slice(0, -1, _downsample_factor)
    )

    # Prepare the data for plotting
    # If it's 3-band RGB (C, Y, X), we need to transpose it to (Y, X, C) for matplotlib
    if _preview_data.rio.count == 3:
        _plot_data = _preview_data.transpose("y", "x", "band").values
        # Normalize to 0-1 if values are 0-255 (standard for scans)
        if _plot_data.max() > 1:
            _plot_data = _plot_data / 255.0
    else:
        _plot_data = _preview_data.squeeze().values

    _fig, _ax = plt.subplots(figsize=(12, 10))
    _ax.imshow(_plot_data, cmap="gray" if _preview_data.rio.count == 1 else None)
    _ax.set_title(f"Visual Preview: {tiff_selector.value} (Downsampled {_downsample_factor}x)")
    _ax.axis("off")

    # In marimo, returning the figure object is the standard for display
    _fig
    return np, plt


@app.cell
def _(mo, raster):
    # Convert to grayscale if it's RGB, otherwise use the single band
    if raster.rio.count == 3:
        # Standard grayscale conversion: 0.299R + 0.587G + 0.114B
        grayscale = (
            0.299 * raster.sel(band=1) + 
            0.587 * raster.sel(band=2) + 
            0.114 * raster.sel(band=3)
        )
    else:
        grayscale = raster.squeeze()

    # Thresholding: In Soviet maps, text/buildings are usually dark (low values)
    # Adjust the threshold (e.g., 100) based on the scan quality
    threshold_slider = mo.ui.slider(0, 255, value=100, label="Darkness Threshold (Lower = Darker)")
    threshold_slider
    return grayscale, threshold_slider


@app.cell
def _():
    return


@app.cell
def _(grayscale, mo, threshold_slider):
    # Create the binary mask where 'True' (1) represents the dark features
    # We invert it so that the features (text/lines) are 1 and background is 0
    text_mask = grayscale < threshold_slider.value

    mo.md(f"Mask created using threshold: {threshold_slider.value}")
    return (text_mask,)


@app.cell
def _(mo):
    from skimage import measure, morphology
    import polars as pl

    # Convert the boolean mask to an integer label image
    # Objects with 150+ pixels are likely buildings/infrastructure
    min_building_size = mo.ui.number(start=10, stop=1000, value=150, label="Min Building Size (pixels)")
    min_building_size
    return measure, min_building_size, morphology, pl


@app.cell
def _():
    return


@app.cell
def _(measure, min_building_size, mo, np, text_mask):
    # Initialize masks to empty arrays to avoid "not defined" errors in downstream cells
    text_only_mask = np.zeros(text_mask.shape, dtype=np.uint8)
    building_only_mask = np.zeros(text_mask.shape, dtype=np.uint8)

    try:
        # .values extracts the numpy array from xarray
        _mask_np = text_mask.values.astype(np.uint8)

        # Label connected components (finds blobs of pixels)
        _labels = measure.label(_mask_np)
        _props = measure.regionprops(_labels)

        for prop in _props:
            if prop.area >= min_building_size.value:
                # High area = Infrastructure
                for coord in prop.coords:
                    building_only_mask[coord[0], coord[1]] = 1
            else:
                # Low area = Text
                for coord in prop.coords:
                    text_only_mask[coord[0], coord[1]] = 1

        _status_msg = f"Successfully processed {len(_props)} objects."
    except Exception as e:
        _status_msg = f"Error processing mask: {str(e)}."

    mo.md(_status_msg)
    return building_only_mask, text_only_mask


@app.cell
def _(building_only_mask, plt, text_only_mask):
    _fig_sep, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(16, 8))

    # Downsample for preview
    _ds = 5
    _text_preview = text_only_mask[::_ds, ::_ds]
    _build_preview = building_only_mask[::_ds, ::_ds]

    _ax1.imshow(_text_preview, cmap="Greys")
    _ax1.set_title("Potential Text (Small Blobs)")
    _ax1.axis("off")

    _ax2.imshow(_build_preview, cmap="Greys")
    _ax2.set_title("Infrastructure (Large/Rectilinear)")
    _ax2.axis("off")

    _fig_sep
    return


@app.cell
def _():
    return


@app.cell
def _(grayscale, mo, np, pl, text_only_mask):
    import pytesseract
    from PIL import Image

    # We use the original grayscale image but mask it with our text-only mask
    # to remove background noise and lines
    _text_only_image = grayscale.values * text_only_mask

    # Convert to a PIL Image for Tesseract
    _pil_image = Image.fromarray((_text_only_image * 255).astype(np.uint8))

    # Perform OCR (using Russian and English languages)
    # --psm 11 looks for sparse text
    ocr_data = pytesseract.image_to_data(_pil_image, lang='rus+eng', output_type=pytesseract.Output.DATAFRAME)

    # Convert to polars using the dictionary approach to avoid pyarrow dependency issues with mixed types
    found_text = pl.from_dicts(ocr_data.to_dict('records')).filter(pl.col("conf") > 50)
    mo.ui.table(found_text)
    return Image, pytesseract


@app.cell
def _():
    return


@app.cell
def _(building_only_mask, measure, mo, pl, raster):
    # Extract properties of the "Infrastructure" blobs
    _build_labels = measure.label(building_only_mask)
    _build_props = measure.regionprops(_build_labels)

    buildings_data = []
    for proposed in _build_props:
        # Get pixel centroid
        row, col = proposed.centroid

        # Transform pixel coordinates to CRS coordinates (Lat/Lon or Meters)
        lon, lat = raster.rio.transform() * (col, row)

        buildings_data.append({
            "area_px": proposed.area,
            "eccentricity": proposed.eccentricity,
            "lon": lon,
            "lat": lat
        })

    buildings_df = pl.DataFrame(buildings_data)
    mo.ui.table(buildings_df)
    return (buildings_df,)


@app.cell
def _():
    return


@app.cell
def _(buildings_df, mo, pl, raster):
    import pyproj

    # Get the source CRS from the raster metadata
    _src_crs = raster.rio.crs

    # Create a transformer to WGS84 (Lat/Lon)
    _transformer = pyproj.Transformer.from_crs(_src_crs, "EPSG:4326", always_xy=True)

    # Update buildings_df with WGS84 coordinates
    _wgs84_data = []
    for _row in buildings_df.to_dicts():
        # Convert from map CRS to WGS84
        _lon_wgs, _lat_wgs = _transformer.transform(_row["lon"], _row["lat"])
        _wgs84_data.append({
            "area_px": _row["area_px"],
            "eccentricity": _row["eccentricity"],
            "lon": _lon_wgs,
            "lat": _lat_wgs
        })

    # Overwrite buildings_df with the corrected coordinates
    buildings_df_wgs84 = pl.DataFrame(_wgs84_data)

    # Sample 10 buildings
    sampled_buildings = buildings_df_wgs84.sample(n=min(10, len(buildings_df_wgs84)), seed=42)

    mo.md(f"### Visualizing {len(sampled_buildings)} Sampled Buildings (Reprojected to WGS84)")
    return pyproj, sampled_buildings


@app.cell
def _():
    return


@app.cell
def _(sampled_buildings):
    import folium

    # Calculate the map center
    _center_lat = sampled_buildings["lat"].mean()
    _center_lon = sampled_buildings["lon"].mean()

    # Create a Leaflet map
    # We use OpenStreetMap as the default basemap
    m = folium.Map(
        location=[_center_lat, _center_lon], 
        zoom_start=14, 
        tiles="OpenStreetMap"
    )

    # Add markers
    for _row in sampled_buildings.to_dicts():
        folium.Marker(
            location=[_row["lat"], _row["lon"]],
            popup=f"Area: {_row['area_px']}px",
            icon=folium.Icon(color="red", icon="home")
        ).add_to(m)

    # Standard display for folium in marimo
    m
    return (folium,)


@app.cell
def _(folium, pyproj, raster, sampled_buildings):
    def _():
        import base64
        from io import BytesIO
        from PIL import Image
        import numpy as np

        def _get_raster_chip(lat_wgs, lon_wgs, buffer_px=150):
            """Extracts a pixel chip from the raster around a WGS84 coordinate."""
            # 1. Transform WGS84 back to Raster CRS to find pixel coordinates
            _back_transformer = pyproj.Transformer.from_crs("EPSG:4326", raster.rio.crs, always_xy=True)
            _target_x, _target_y = _back_transformer.transform(lon_wgs, lat_wgs)

            # 2. Get pixel indices using the raster's inverse transform
            _inv_transform = ~raster.rio.transform()
            _px_col, _px_row = [int(_v) for _v in _inv_transform * (_target_x, _target_y)]

            # 3. Slice the raster (handle boundaries)
            _y_slice = slice(max(0, _px_row - buffer_px), min(raster.rio.height, _px_row + buffer_px))
            _x_slice = slice(max(0, _px_col - buffer_px), min(raster.rio.width, _px_col + buffer_px))

            _chip = raster.isel(y=_y_slice, x=_x_slice)

            # 4. Convert to RGB PIL Image
            if _chip.rio.count == 3:
                _data = _chip.transpose("y", "x", "band").values
                if _data.max() > 1: _data = (_data).astype(np.uint8)
            else:
                _data = _chip.squeeze().values
                # Simple grayscale to RGB for PIL
                _data = np.stack([_data]*3, axis=-1).astype(np.uint8)

            _img = Image.fromarray(_data)

            # 5. Encode to Base64 for Folium Popup
            _buffered = BytesIO()
            _img.save(_buffered, format="PNG")
            _img_str = base64.b64encode(_buffered.getvalue()).decode()
            return f'<img src="data:image/png;base64,{_img_str}" width="200px">'

        # Create the map
        _m_chips = folium.Map(
            location=[sampled_buildings["lat"].mean(), sampled_buildings["lon"].mean()], 
            zoom_start=17, 
            tiles="OpenStreetMap"
        )

        for _row in sampled_buildings.to_dicts():
            # Get the image HTML for the popup
            try:
                _html_img = _get_raster_chip(_row["lat"], _row["lon"], buffer_px=150) # 300px total width/height
                _popup_content = folium.Popup(f"<b>Building Candidate</b><br>{_html_img}<br>Area: {_row['area_px']}px", max_width=250)
            except Exception as e:
                _popup_content = f"Error loading chip: {e}"

            # Add the marker
            folium.Marker(
                location=[_row["lat"], _row["lon"]],
                popup=_popup_content,
                icon=folium.Icon(color="red", icon="home")
            ).add_to(_m_chips)
        return _m_chips


    _()
    return


@app.cell
def _():
    return


@app.cell
def _(building_only_mask, measure, mo, pl, pyproj, raster):
    def _():
        import shapely.geometry as sg

        # 1. COMPILE BUILDINGS INTO POLYGONS
        buildings_polygons = []

        # Label the infrastructure mask again to iterate through individual blobs
        _build_labels = measure.label(building_only_mask)
        _build_props = measure.regionprops(_build_labels)

        # Transformer for coordinate conversion
        _transformer = pyproj.Transformer.from_crs(raster.rio.crs, "EPSG:4326", always_xy=True)

        for prop in _build_props:
            # Find contours for this specific object (returns list of [row, col] arrays)
            # We use level=0.5 for binary masks
            _contours = measure.find_contours(building_only_mask[prop.slice], level=0.5)

            if _contours:
                # Take the longest contour (the outer boundary)
                _contour = _contours[0]

                # Adjust contour coordinates back to global raster pixel coordinates
                _rows = _contour[:, 0] + prop.slice[0].start
                _cols = _contour[:, 1] + prop.slice[1].start

                # Transform pixels to Map CRS then to WGS84
                _lons, _lats = raster.rio.transform() * (_cols, _rows)
                _wgs_coords = [_transformer.transform(x, y) for x, y in zip(_lons, _lats)]

                if len(_wgs_coords) >= 3:
                    buildings_polygons.append({
                        "geometry": sg.Polygon(_wgs_coords),
                        "area_px": prop.area,
                        "eccentricity": prop.eccentricity
                    })

        # Convert to a Geo-ready Polars DataFrame (using WKT for geometry for compatibility)
        buildings_final = pl.DataFrame([
            {**p, "geometry": p["geometry"].wkt} for p in buildings_polygons
        ])
        return mo.md(f"### Compiled {len(buildings_final)} Building Polygons")


    _()
    return


@app.cell
def _():
    return


@app.cell
def _(
    Image,
    grayscale,
    mo,
    np,
    pl,
    pyproj,
    pytesseract,
    raster,
    text_only_mask,
):
    # 2. COMPILE TEXT WITH GEOGRAPHIC COORDINATES
    # Re-run OCR on the masked text image
    _text_only_image = (grayscale.values * text_only_mask * 255).astype(np.uint8)
    _pil_text_image = Image.fromarray(_text_only_image)

    # Get OCR data (using Russian and English)
    _ocr_df = pytesseract.image_to_data(_pil_text_image, lang='rus+eng', output_type=pytesseract.Output.DATAFRAME)

    # Ensure the coordinate transformer is available
    _src_crs = raster.rio.crs
    _transformer_ocr = pyproj.Transformer.from_crs(_src_crs, "EPSG:4326", always_xy=True)

    text_results = []
    for _, _row in _ocr_df.iterrows():
        # Only keep results with actual text and decent confidence
        if str(_row['text']).strip() and _row['conf'] > 40:
            # Pixel coordinates (center of the bounding box)
            _px_x = _row['left'] + (_row['width'] / 2)
            _px_y = _row['top'] + (_row['height'] / 2)

            # Transform to Map CRS then to WGS84
            _lon_map, _lat_map = raster.rio.transform() * (_px_x, _px_y)
            _lon_wgs, _lat_wgs = _transformer_ocr.transform(_lon_map, _lat_map)

            text_results.append({
                "text": _row['text'],
                "conf": _row['conf'],
                "lat": _lat_wgs,
                "lon": _lon_wgs
            })

    text_final = pl.DataFrame(text_results)

    mo.vstack([
        mo.md(f"### Compiled {len(text_final)} Text Labels"),
        mo.ui.table(text_final)
    ])
    return (text_final,)


@app.cell
def _(building_only_mask, measure, mo, pyproj, raster, text_final):
    import geopandas as gpd
    from shapely import wkt
    import os
    import shapely.geometry as sg

    # Create an output directory if it doesn't exist
    output_dir = "outputdata"
    os.makedirs(output_dir, exist_ok=True)

    # 1. Compile Buildings Polygons
    # Since buildings_final was previously defined inside a local function scope, 
    # we re-extract the polygons here for the export process.
    _buildings_polygons = []
    _build_labels_export = measure.label(building_only_mask)
    _build_props_export = measure.regionprops(_build_labels_export)
    _transformer_export = pyproj.Transformer.from_crs(raster.rio.crs, "EPSG:4326", always_xy=True)

    for _prop in _build_props_export:
        _contours = measure.find_contours(building_only_mask[_prop.slice], level=0.5)
        if _contours:
            _contour = _contours[0]
            _rows = _contour[:, 0] + _prop.slice[0].start
            _cols = _contour[:, 1] + _prop.slice[1].start
            _lons, _lats = raster.rio.transform() * (_cols, _rows)
            _wgs_coords = [_transformer_export.transform(x, y) for x, y in zip(_lons, _lats)]
            if len(_wgs_coords) >= 3:
                _buildings_polygons.append({
                    "geometry": sg.Polygon(_wgs_coords),
                    "area_px": _prop.area,
                    "eccentricity": _prop.eccentricity
                })

    _gdf_buildings = gpd.GeoDataFrame(
        _buildings_polygons,
        crs="EPSG:4326"
    )

    _buildings_path = os.path.join(output_dir, "soviet_buildings.shp")
    _gdf_buildings.to_file(_buildings_path)

    # 2. Export Text (Points)
    _gdf_text = gpd.GeoDataFrame(
        text_final.to_dicts(),
        geometry=gpd.points_from_xy(text_final["lon"], text_final["lat"]),
        crs="EPSG:4326"
    )
    _text_path = os.path.join(output_dir, "soviet_text_labels.shp")
    _gdf_text.to_file(_text_path)

    mo.vstack([
        mo.md("### Data Exported Successfully"),
        mo.hstack([
            mo.stat(label="Buildings Shapefile", value=_buildings_path),
            mo.stat(label="Text Labels Shapefile", value=_text_path)
        ]),
        mo.md(f"Files saved in `{output_dir}/`. You can now load these into QGIS or ArcGIS.")
    ])
    return os, output_dir, sg


@app.cell
def _(measure, mo, np, raster, text_mask):
    def _():
        # Helper to extract color masks
        _r = raster.sel(band=1).values
        _g = raster.sel(band=2).values
        _b = raster.sel(band=3).values

        # Hydrology Mask (Blue is significantly higher than Red/Green)
        blue_mask = (_b > _r * 1.1) & (_b > _g * 1.05) & (_b > 100)

        # Urban Red Mask (Red is significantly higher than Blue/Green)
        red_mask = (_r > _g * 1.2) & (_r > _b * 1.2) & (_r > 120)

        # Linear Features (Dark/Black lines that aren't buildings)
        # We use the previous text_mask but filter for long, thin shapes
        _mask_np = text_mask.values.astype(np.uint8)
        _labels = measure.label(_mask_np)
        _props = measure.regionprops(_labels)

        line_mask = np.zeros(text_mask.shape, dtype=np.uint8)
        for prop in _props:
            # Lines have high eccentricity and a large bounding box relative to area
            if prop.eccentricity > 0.95 and prop.major_axis_length > 50:
                for coord in prop.coords:
                    line_mask[coord[0], coord[1]] = 1
        return mo.md("Generated color masks for Water, Urban Red, and Linear features.")


    _()
    return


@app.cell
def _(mo, raster):
    def _():
        from skimage import morphology

        # Extract the Urban Red Mask locally to ensure it is defined within this scope
        # Red is significantly higher than Blue/Green and above a brightness threshold
        _r = raster.sel(band=1).values
        _g = raster.sel(band=2).values
        _b = raster.sel(band=3).values
        _red_mask_local = (_r > _g * 1.2) & (_r > _b * 1.2) & (_r > 120)

        # Closing fills the gaps (streets) between red blocks
        # Using a large disk size (e.g., 15 pixels) connects the urban fabric
        _urban_footprint = morphology.binary_closing(_red_mask_local, morphology.disk(15))
        urban_area_mask = morphology.remove_small_objects(_urban_footprint, min_size=1000)
        return mo.md("Processed Urban footprint by closing gaps between red building blocks.")


    _()
    return


@app.cell
def _(
    measure,
    mo,
    morphology,
    np,
    os,
    output_dir,
    pyproj,
    raster,
    sg,
    text_mask,
):
    def _():
        import geopandas as gpd
        from shapely.geometry import shape

        # Extract color masks locally to ensure they are defined within this scope
        _r = raster.sel(band=1).values
        _g = raster.sel(band=2).values
        _b = raster.sel(band=3).values

        # Hydrology Mask
        _blue_mask_local = (_b > _r * 1.1) & (_b > _g * 1.05) & (_b > 100)

        # Urban Red Mask
        _red_mask_local = (_r > _g * 1.2) & (_r > _b * 1.2) & (_r > 120)

        # Urban Footprint
        _urban_footprint = morphology.binary_closing(_red_mask_local, morphology.disk(15))
        _urban_area_mask_local = morphology.remove_small_objects(_urban_footprint, min_size=1000)

        # Linear Features
        _mask_np = text_mask.values.astype(np.uint8)
        _labels = measure.label(_mask_np)
        _props = measure.regionprops(_labels)
        _line_mask_local = np.zeros(text_mask.shape, dtype=np.uint8)
        for _prop in _props:
            if _prop.eccentricity > 0.95 and _prop.major_axis_length > 50:
                for _coord in _prop.coords:
                    _line_mask_local[_coord[0], _coord[1]] = 1

        def mask_to_gdf(mask, layer_name, geom_type="polygon"):
            """Helper to convert a numpy mask to a GeoDataFrame and save it."""
            _contours = measure.find_contours(mask, 0.5)
            _geoms = []
            _transformer = pyproj.Transformer.from_crs(raster.rio.crs, "EPSG:4326", always_xy=True)

            for _c in _contours:
                _rows, _cols = _c[:, 0], _c[:, 1]
                _lons, _lats = raster.rio.transform() * (_cols, _rows)
                _coords = [_transformer.transform(x, y) for x, y in zip(_lons, _lats)]

                if len(_coords) >= 3:
                    if geom_type == "polygon":
                        _geoms.append(sg.Polygon(_coords))
                    else:
                        _geoms.append(sg.LineString(_coords))

            _gdf = gpd.GeoDataFrame(geometry=_geoms, crs="EPSG:4326")
            _path = os.path.join(output_dir, f"{layer_name}.shp")
            if not _gdf.empty:
                _gdf.to_file(_path)
            return _path

        # Export the layers using locally defined masks
        paths = {
            "Rivers/Lakes": mask_to_gdf(_blue_mask_local, "soviet_hydrology"),
            "Urban Footprint": mask_to_gdf(_urban_area_mask_local, "soviet_urban_area"),
            "Red Urban Blocks": mask_to_gdf(_red_mask_local, "soviet_red_blocks"),
            "Roads/Railroads (Lines)": mask_to_gdf(_line_mask_local, "soviet_transport_lines", geom_type="line"),
        }
        return mo.vstack([
            mo.md("### Advanced Feature Extraction Complete"),
            mo.ui.table([{"Layer": k, "Path": v} for k, v in paths.items()])
        ])


    _()
    return


@app.cell
def _(measure, mo, np, os, output_dir, pyproj, raster, sg, text_mask):
    # alternatie for previous cell that elimiates the deprecation warnings

    def _():
        import geopandas as gpd
        from shapely.geometry import shape
        from skimage import morphology

        # 1. Extract color masks locally
        _r = raster.sel(band=1).values
        _g = raster.sel(band=2).values
        _b = raster.sel(band=3).values

        # Hydrology Mask
        _blue_mask_local = (_b > _r * 1.1) & (_b > _g * 1.05) & (_b > 100)

        # Urban Red Mask
        _red_mask_local = (_r > _g * 1.2) & (_r > _b * 1.2) & (_r > 120)

        # Urban Footprint (Using updated morphology.closing)
        _urban_footprint = morphology.closing(_red_mask_local, morphology.disk(15))
        # Using area_threshold instead of min_size to address the deprecation
        _urban_area_mask_local = morphology.remove_small_objects(_urban_footprint, area_threshold=1000)

        # Linear Features (Using updated axis_major_length)
        _mask_np = text_mask.values.astype(np.uint8)
        _labels = measure.label(_mask_np)
        _props = measure.regionprops(_labels)
        _line_mask_local = np.zeros(text_mask.shape, dtype=np.uint8)
    
        for _prop in _props:
            # eccentricity > 0.95 targets long thin things (roads/railroads)
            if _prop.eccentricity > 0.95 and _prop.axis_major_length > 50:
                for _coord in _prop.coords:
                    _line_mask_local[_coord[0], _coord[1]] = 1

        def mask_to_gdf(mask, layer_name, geom_type="polygon"):
            """Helper to convert a numpy mask to a GeoDataFrame and save it."""
            _contours = measure.find_contours(mask, 0.5)
            _geoms = []
            _transformer = pyproj.Transformer.from_crs(raster.rio.crs, "EPSG:4326", always_xy=True)

            for _c in _contours:
                _rows, _cols = _c[:, 0], _c[:, 1]
                _lons, _lats = raster.rio.transform() * (_cols, _rows)
                _coords = [_transformer.transform(x, y) for x, y in zip(_lons, _lats)]

                if len(_coords) >= 3:
                    if geom_type == "polygon":
                        _geoms.append(sg.Polygon(_coords))
                    else:
                        _geoms.append(sg.LineString(_coords))

            _gdf = gpd.GeoDataFrame(geometry=_geoms, crs="EPSG:4326")
            _path = os.path.join(output_dir, f"{layer_name}.shp")
            if not _gdf.empty:
                _gdf.to_file(_path)
            return _path

        # Export the layers
        paths = {
            "Rivers/Lakes": mask_to_gdf(_blue_mask_local, "soviet_hydrology"),
            "Urban Footprint": mask_to_gdf(_urban_area_mask_local, "soviet_urban_area"),
            "Red Urban Blocks": mask_to_gdf(_red_mask_local, "soviet_red_blocks"),
            "Roads/Railroads (Lines)": mask_to_gdf(_line_mask_local, "soviet_transport_lines", geom_type="line"),
        }
        return mo.vstack([
            mo.md("### Advanced Feature Extraction Complete (Clean)"),
            mo.ui.table([{"Layer": k, "Path": v} for k, v in paths.items()])
        ])

    _()
    return


if __name__ == "__main__":
    app.run()

#!/usr/bin/env python3
"""Draw Fig. 1 (study area) from the SHIFT, PlanetScope and EMIT source data.

Run python run.py study-area from the repository root.
Requires Cartopy, GeoPandas, Matplotlib, NumPy, Pillow and Rasterio.
The locator uses Esri World Imagery and Natural Earth. Its tiles are cached
locally on the first run. No notebook state or previously rendered figure is used.
"""
import study_paths as study
import argparse
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import cartopy.crs as ccrs
import cartopy.feature as cf
import cartopy.io.img_tiles as cimgt
import geopandas as gpd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image
import rasterio
from rasterio.plot import plotting_extent

HERE = study.WORK / "0_src"
DATA = HERE.parent / "1_imagery_data"
OUTPUT = HERE / "0_exported_figures" / "Fig_1"
DPI = 1000
TILES = OUTPUT / ".esri_cache"
TRAIN, FIELD, STUDY, CAMPAIGN = "cyan", "blue", "lime", "black"
LABEL = dict(fontweight="bold", fontstyle="italic")
FIELD_TITLE = "Field sampling plots"
FIELD_NOTES = ("Shrubland and grassland plots (8 m × 8 m)", "Individual tree crowns")
SENSOR_LABELS = ("PlanetScope (5 m)", "EMIT (60 m)")


class EsriImagery(cimgt.GoogleTiles):
    """Use the notebook's World Imagery service, rejecting missing tiles."""

    def _image_url(self, tile):
        x, y, z = tile
        return ("https://services.arcgisonline.com/ArcGIS/rest/services/"
                f"World_Imagery/MapServer/tile/{z}/{y}/{x}")

    def get_image(self, tile):
        x, y, z = tile
        path = TILES / f"{z}_{y}_{x}.jpg"
        if path.exists():
            return Image.open(path).convert("RGB"), self.tileextent(tile), "lower"
        for attempt in range(3):
            try:
                with urlopen(self._image_url(tile), timeout=25) as response:
                    raw = response.read()
                image = Image.open(BytesIO(raw)).convert("RGB")
                if image.size != (256, 256):
                    raise ValueError(f"Unexpected tile dimensions {image.size}")
                path.write_bytes(raw)
                return image, self.tileextent(tile), "lower"
            except (OSError, ValueError) as exc:
                if attempt == 2:
                    raise RuntimeError(f"Could not load Esri tile {tile}") from exc


def read_rgb(path, bands, epsg, mask_nonpositive=True):
    """Use one-based channel numbers and a per-band 2nd–98th percentile stretch."""
    with rasterio.open(path) as src:
        if src.crs.to_epsg() != epsg:
            raise ValueError(f"Expected EPSG:{epsg} for {path.name}, found {src.crs}")
        rgb = src.read(bands, out_dtype="float32")
        extent = plotting_extent(src)
    rgba = np.empty((*rgb.shape[1:], 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    for i, band in enumerate(rgb):
        if mask_nonpositive:
            band[band <= 0] = np.nan
        valid = np.isfinite(band)
        rgba[:, :, 3] *= valid
        low, high = np.percentile(band[valid], (2, 98), overwrite_input=True)
        if not (np.isfinite([low, high]).all() and low < high):
            raise ValueError(f"Invalid display range for {path.name}, band {bands[i]}")
        band -= low
        band /= high - low
        np.copyto(band, 0, where=~valid)
        np.clip(band, 0, 1, out=band)
        rgba[:, :, i] = np.rint(band * 255)
    print(f"{path.name}: {np.count_nonzero(rgba[:, :, 3]):,} visible pixels", flush=True)
    return rgba, extent


def locator(fig, area):
    """Lambert conformal California locator and field sampling key."""
    proj = ccrs.LambertConformal(central_longitude=-119, central_latitude=37.5)
    ax = fig.add_axes((0.16, 0.52, 0.23, 0.46), projection=proj)
    ax.set_zorder(-1)  # Keep the dashed study-area arrows above this inset.
    ax.set_extent([-124, -114, 32, 42.5], crs=ccrs.PlateCarree())
    TILES.mkdir(exist_ok=True, parents=True)
    ax.add_image(EsriImagery(), 7)
    # Composite the basemap features at export resolution, keeping type editable.
    ax.set_rasterization_zorder(2.4)
    ax.add_feature(cf.LAND.with_scale("110m"), alpha=0.1)
    ax.add_feature(cf.BORDERS.with_scale("110m"), linestyle="--", lw=1, edgecolor="white")
    ax.add_feature(cf.LAKES.with_scale("110m"), alpha=0.2)
    ax.add_feature(cf.OCEAN.with_scale("110m"), alpha=0.1, zorder=2.2)
    ax.add_feature(cf.COASTLINE.with_scale("110m"), lw=1)
    ax.add_feature(cf.RIVERS.with_scale("110m"), lw=0.2)
    borders = cf.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines",
                                     "50m", facecolor="none")
    ax.add_feature(borders, lw=0.6, edgecolor="white")
    ax.gridlines(draw_labels=False, linestyle=":", linewidth=0.3, color="black")
    ax.spines["geo"].set_linewidth(1)
    area.to_crs(4326).plot(ax=ax, facecolor="none", edgecolor=STUDY, linewidth=1,
                           transform=ccrs.PlateCarree())
    for x, y, name in [(0.23, 0.50, "California"), (0.56, 0.75, "Nevada")]:
        ax.text(x, y, name, transform=ax.transAxes, color="white", fontsize=9, **LABEL)

    ax.text(1.06, 0.97, FIELD_TITLE, transform=ax.transAxes, fontsize=8, **LABEL)
    for y, note in zip((0.89, 0.81), FIELD_NOTES):
        ax.text(1.06, y, "• " + note, transform=ax.transAxes, fontsize=6.9, **LABEL)
    handles = [Rectangle((0, 0), 1, 1, edgecolor=c, facecolor="none", linewidth=1.5)
               for c in (TRAIN, FIELD, STUDY, CAMPAIGN)]
    ax.legend(handles, ["Fusion model training area", FIELD_TITLE, "Research area",
                        "SHIFT campaign area"], loc="lower right", fontsize=9,
              frameon=False, bbox_to_anchor=(2.8, -1.1))


def map_axes(fig, rect):
    """Data and boundaries are already in the same UTM zone on each map."""
    ax = fig.add_axes(rect, frameon=False)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return ax


def draw_map(ax, path, bands, epsg, mask_nonpositive=True):
    rgba, extent = read_rgb(path, bands, epsg, mask_nonpositive)
    ax.imshow(rgba, extent=extent, origin="upper", interpolation="antialiased")


def draw_figure(data):
    shp = data / "shp"
    area = gpd.read_file(shp / "0_for_plotting_study_area_figure.shp")
    training = gpd.read_file(shp / "2_whole_training_shp.shp").to_crs(32611)
    plots = gpd.read_file(shp / "SHIFT_vegetation_plot_event_polygons.shp").to_crs(32610)
    outline = gpd.read_file(shp / "shift_outline.shp").to_crs(32610)
    print(f"Field polygons: {len(plots)}", flush=True)
    fig = plt.figure(figsize=(10, 5))

    # Keep the capture extents, outline widths, and inset positions from Fig. 1.
    shift = map_axes(fig, (0.182, -0.04, 0.571, 1.0))
    for layer, color, width in [(outline, CAMPAIGN, 1.5), (area.to_crs(32610), STUDY, 1.5),
                                (plots, FIELD, 0.5)]:
        layer.plot(ax=shift, facecolor="none", edgecolor=color, linewidth=width)

    planet = map_axes(fig, (0, 0.5, 0.171, 0.5))
    emit = map_axes(fig, (0, 0, 0.171, 0.5))
    for ax, label, x, y in [(planet, SENSOR_LABELS[0], 0.15, 0.63),
                            (emit, SENSOR_LABELS[1], 0.25, 0.68)]:
        ax.set_rasterization_zorder(1.5)
        training.plot(ax=ax, facecolor="none", edgecolor=TRAIN, linewidth=1.5)
        ax.text(x, y, label, transform=ax.transAxes, fontsize=9, rotation=36, **LABEL)

    for i, rect in enumerate([(0.60, 0, 0.15, 0.7), (0.52, 0, 0.05, 0.5),
                              (0.42, 0, 0.05, 0.2)], start=1):
        inset = map_axes(fig, rect)
        sample = gpd.read_file(shp / f"plot_polygons{i}.shp").to_crs(32610)
        sample.plot(ax=inset, facecolor="none", edgecolor=FIELD, linewidth=0.5)

    locator(fig, area)
    # Set the native raster extents first, so the layout can be checked before
    # the full-resolution rasters are loaded into memory.
    maps = [(planet, shp / "Planet_area.tif", [8, 6, 4], 32611, True),
            (emit, shp / "EMIT_area.tif", [37, 28, 16], 32611, True),
            (shift, data / "SHIFT_RFL_20220420_vnir.tif", [4, 3, 2], 32610, False)]
    for ax, path, *_ in maps:
        with rasterio.open(path) as src:
            extent = plotting_extent(src)
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])

    for start, end, color in [((0.675, 0.725), (0.65, 0.42), FIELD),
                              ((0.634, 0.63), (0.55, 0.32), FIELD),
                              ((0.365, 0.32), (0.445, 0.19), FIELD),
                              ((0.47, 0.934), (0.62, 0.73), FIELD),
                              ((0.257, 0.68), (0.18, 0.8), STUDY),
                              ((0.257, 0.68), (0.185, 0.29), STUDY),
                              ((0.257, 0.68), (0.31, 0.47), STUDY)]:
        inset.annotate("", xy=end, xytext=start, xycoords="figure fraction",
                       arrowprops=dict(arrowstyle="->", color=color, linestyle="dashed",
                                       lw=0.5 if color == FIELD else 1))
    return fig, maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--dpi", type=int, default=DPI)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none",
                         "image.composite_image": False})
    fig, maps = draw_figure(args.data)
    planet, emit, shift = (item[0] for item in maps)
    # Fixed map bounds plus the original 0.1-inch margin in all formats.
    box = Bbox.union([ax.get_position() for ax in (planet, emit, shift)])
    crop = box.transformed(fig.transFigure - fig.dpi_scale_trans).padded(0.1)
    # Agg truncates 7.729999999999999 inches to 7729 pixels at 1000 dpi.
    # Preserve the full right margin without rescaling the maps.
    crop.x1 = np.nextafter(round(crop.x1, 12), np.inf)
    for spec in maps:
        draw_map(*spec)
    for name in ("Fig_1.png", "Fig_1.pdf", "Fig_1.svg"):
        target = args.out / name
        print(f"Saving {target}", flush=True)
        fig.savefig(target, dpi=args.dpi, facecolor="white", bbox_inches=crop)
    plt.close(fig)
    with Image.open(args.out / "Fig_1.png") as img:
        img.thumbnail((1600, 1600), Image.LANCZOS)
        img.save(args.out / "Fig_1_preview.png")


if __name__ == "__main__":
    main()

"""Read prepared, aligned fusion input tiles."""
import numpy as np
from osgeo import gdal

def read_tif(tif_file):
    dataset = gdal.Open(tif_file)
    cols = dataset.RasterXSize
    rows = dataset.RasterYSize
    im_proj = (dataset.GetProjection())
    im_Geotrans = (dataset.GetGeoTransform())
    im_data = dataset.ReadAsArray(0, 0, cols, rows)
    if im_data.ndim == 3:
        im_data = np.moveaxis(dataset.ReadAsArray(0, 0, cols, rows), 0, -1)

    dataset = None
    return im_data, im_Geotrans, im_proj,rows, cols

def array_to_geotiff(array, output_path, geo_transform, projection, band_names=None):
    rows, cols, num_bands = array.shape
    driver = gdal.GetDriverByName('GTiff')
    dataset = driver.Create(output_path, cols, rows, num_bands, gdal.GDT_Float32)

    dataset.SetGeoTransform(geo_transform)
    dataset.SetProjection(projection)

    for band_num in range(num_bands):
        band = dataset.GetRasterBand(band_num + 1)
        band.WriteArray(array[:, :, band_num])
        band.FlushCache()

        if band_names:
            band.SetDescription(band_names[band_num])
    return

def load_resampled_img(lr_file, hr_file, hr_hsi_file):
    """
    Load imagery that has already been FWHM- and spatially-resampled
    (the *_resampled.tif files). Mirrors the cropping / scale-ratio logic at
    the tail of resample_img(), but reads the files directly instead of
    regenerating and then deleting them.

    lr_file      -> low spatial resolution hyperspectral (EMIT)
    hr_file      -> high spatial resolution multispectral (Planet)
    hr_hsi_file  -> high spatial resolution hyperspectral reference (HR_HSI)
    """
    lr_data, lr_Geotrans, lr_proj, lr_rows, lr_cols = read_tif(lr_file)
    hr_data, hr_Geotrans, hr_proj, hr_rows, hr_cols = read_tif(hr_file)
    hr_hsi_data, hr_hsi_Geotrans, hr_hsi_proj, hr_hsi_rows, hr_hsi_cols = read_tif(hr_hsi_file)

    scale_ratio = lr_Geotrans[1] / hr_Geotrans[1]
    new_row = int(hr_data.shape[0] // scale_ratio * scale_ratio)
    new_col = int(hr_data.shape[1] // scale_ratio * scale_ratio)
    hr_img = hr_data[:new_row, :new_col, :]
    hr_hsi_img = hr_hsi_data[:new_row, :new_col, :]

    lr_rows = int(hr_img.shape[0] // scale_ratio)
    lr_cols = int(hr_img.shape[1] // scale_ratio)
    lr_img = lr_data[:lr_rows, :lr_cols, :]

    print(f"- Lower spatial resolution, hyperspectral imagery: {lr_img.shape} (rows, cols, bands) --> Geotransform: {lr_Geotrans}")
    print(f"- Higher spatial resolution, multispectral imagery: {hr_img.shape} (rows, cols, bands) --> Geotransform: {hr_Geotrans}")
    print(f"- Higher spatial resolution, hyperspectral imagery: {hr_hsi_img.shape} (rows, cols, bands) --> Geotransform: {hr_hsi_Geotrans}")

    return scale_ratio, lr_img, lr_Geotrans, lr_proj, hr_img, hr_Geotrans, hr_proj, hr_hsi_img, hr_hsi_Geotrans, hr_hsi_proj

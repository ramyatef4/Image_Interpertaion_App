"""
Satellite Image Processing Studio
Course: Satellite Image Interpretation

Install:  pip install streamlit opencv-python numpy pillow
Optional: pip install torch        (only for the U-Net tool)
Run:      streamlit run image_studio.py

Note: ordinary photos (JPG/PNG) carry no sensor metadata, so the radiometric
tools use the values you type. Use real band files and their metadata values
for physically meaningful results.
"""
import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image

EPS = 1e-6


# ---------------------------------------------------------------- helpers
def load_image(data):
    """Read bytes to a float32 RGB (H, W, 3) array. Returns (image, max DN)."""
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError("This file could not be read as an image.")
    peak = 65535.0 if arr.dtype == np.uint16 else 255.0
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
    else:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr.astype(np.float32), peak


def to8(img, peak):
    return np.clip(img / peak * 255.0, 0, 255).round().astype(np.uint8)


def from8(u8, peak):
    return u8.astype(np.float32) * (peak / 255.0)


def gray(img):
    return img.mean(axis=2).astype(np.float32)


def rgb(channel):
    return np.repeat(channel[..., None], 3, axis=2).astype(np.float32)


def match_size(ref, img):
    return cv2.resize(ref, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


def per_band(img, fn):
    return np.dstack([fn(img[..., i]) for i in range(img.shape[2])]).astype(np.float32)


def stretch(x):
    lo, hi = np.percentile(x, (1, 99))
    return np.clip((x - lo) / (hi - lo + EPS), 0, 1)


INTERP = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR,
          "cubic convolution": cv2.INTER_CUBIC}


# ------------------------------------------------ 1. radiometric correction
# Calibration functions return (image, new peak) because the units change.
def dn_to_radiance(img, peak, gain, offset):
    out = img * gain + offset
    return out, max(float(peak * gain + offset), EPS)


def dn_to_radiance_minmax(img, peak, lmin, lmax, qmin, qmax):
    gain = (lmax - lmin) / max(qmax - qmin, EPS)
    return gain * (img - qmin) + lmin, max(float(lmax), EPS)


def radiance_to_reflectance(img, peak, esun, sun_elevation, distance_au):
    """rho = pi * L * d^2 / (ESUN * cos(zenith)), Lambertian surface."""
    cos_z = np.cos(np.radians(90.0 - sun_elevation))
    return np.pi * img * distance_au ** 2 / (esun * cos_z + EPS), 1.0


def sun_elevation_correction(img, sun_elevation):
    return img / np.sin(np.radians(sun_elevation))


def earth_sun_correction(img, distance_au):
    return img * distance_au ** 2


def dark_object_subtraction(img, percentile):
    dark = np.percentile(img.reshape(-1, 3), percentile, axis=0)
    return np.clip(img - dark, 0, None).astype(np.float32)


def topographic_correction(img, dem, sun_elevation, sun_azimuth, pixel_size, c):
    """Cosine correction (c = 0) or C-correction (c > 0). DEM heights in metres."""
    z = match_size(gray(dem), img)
    dy, dx = np.gradient(z, pixel_size)          # rows increase southwards
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)                 # clockwise from north, downslope
    zen = np.radians(90.0 - sun_elevation)
    cos_i = (np.cos(zen) * np.cos(slope) +
             np.sin(zen) * np.sin(slope) * np.cos(np.radians(sun_azimuth) - aspect))
    factor = (np.cos(zen) + c) / (np.clip(cos_i, 0.1, None) + c)
    return (img * factor[..., None]).astype(np.float32)


def normalize_mean_std(img, ref):
    out = np.empty_like(img)
    for i in range(3):
        s, r = img[..., i], ref[..., i]
        out[..., i] = (s - s.mean()) * (r.std() / (s.std() + EPS)) + r.mean()
    return out


def histogram_match(img, ref):
    out = np.empty_like(img)
    for i in range(3):
        _, inv, counts = np.unique(img[..., i], return_inverse=True, return_counts=True)
        r_val, r_counts = np.unique(ref[..., i], return_counts=True)
        mapped = np.interp(np.cumsum(counts) / img[..., i].size,
                           np.cumsum(r_counts) / ref[..., i].size, r_val)
        out[..., i] = mapped[inv].reshape(img.shape[:2])
    return out


# ------------------------------------------------------- 2. noise removal
def destripe(img, detectors):
    """Moment matching: give every detector the mean and std of the whole band."""
    def one(band):
        out = band.copy()
        mean, std = band.mean(), band.std()
        for k in range(detectors):
            lines = band[k::detectors]
            out[k::detectors] = (lines - lines.mean()) * (std / (lines.std() + EPS)) + mean
        return out
    return per_band(img, one)


def periodic_notch(img, strength, keep_radius):
    """Suppress isolated bright peaks in the Fourier spectrum (periodic noise)."""
    h, w = img.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    away = (yy - h // 2) ** 2 + (xx - w // 2) ** 2 > keep_radius ** 2

    def one(band):
        f = np.fft.fftshift(np.fft.fft2(band))
        mag = np.log1p(np.abs(f)).astype(np.float32)
        background = cv2.GaussianBlur(mag, (0, 0), 5)
        peaks = (mag - background > strength) & away
        f[peaks] = 0
        return np.real(np.fft.ifft2(np.fft.ifftshift(f)))
    return per_band(img, one)


def repair_line_drop(img, no_data):
    """Replace dropped rows with the average of the good rows above and below."""
    out = img.copy()
    bad = (gray(img) <= no_data).mean(axis=1) > 0.9
    good = np.flatnonzero(~bad)
    if good.size == 0:
        return out
    for row in np.flatnonzero(bad):
        above, below = good[good < row], good[good > row]
        a = img[above[-1]] if above.size else img[below[0]]
        b = img[below[0]] if below.size else a
        out[row] = (a + b) / 2
    return out


def despeckle(img, threshold, peak):
    """Salt-and-pepper: replace pixels that differ too much from the neighbours."""
    kernel = np.ones((3, 3), np.float32) / 8
    kernel[1, 1] = 0

    def one(band):
        median = cv2.medianBlur(band, 3)
        noisy = np.abs(band - median) > threshold / 255 * peak
        mean8 = cv2.filter2D(band, -1, kernel)
        # median is safer than the mean when several neighbours are noisy
        fill = np.where(np.abs(mean8 - median) > threshold / 255 * peak, median, mean8)
        return np.where(noisy, fill, band)
    return per_band(img, one)


def smooth(img, method, size):
    size = size | 1
    if method == "median":
        return from8(cv2.medianBlur(to8(img, img.max() or 1), size), img.max() or 1)
    if method == "gaussian":
        return cv2.GaussianBlur(img, (size, size), 0)
    if method == "mean":
        return cv2.blur(img, (size, size))
    return cv2.bilateralFilter(img, size, float(img.std()) + EPS, size)


# -------------------------------------------------------- 3. enhancement
def brightness_contrast(img, peak, brightness, contrast):
    return np.clip((img - peak / 2) * contrast + peak / 2 + brightness / 100 * peak, 0, peak)


def linear_stretch(img, peak, low, high):
    def one(band):
        lo, hi = np.percentile(band, (low, high))
        return np.clip((band - lo) / (hi - lo + EPS), 0, 1) * peak
    return per_band(img, one)


def gamma_correction(img, peak, gamma):
    return (np.clip(img / peak, 0, 1) ** (1 / gamma) * peak).astype(np.float32)


def equalize(img, peak, method, clip_limit):
    lab = cv2.cvtColor(to8(img, peak), cv2.COLOR_RGB2LAB)
    if method == "CLAHE (local)":
        lab[..., 0] = cv2.createCLAHE(clip_limit, (8, 8)).apply(lab[..., 0])
    else:
        lab[..., 0] = cv2.equalizeHist(lab[..., 0])
    return from8(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), peak)


def color_adjust(img, peak, saturation, hue_shift):
    hsv = cv2.cvtColor(to8(img, peak), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + hue_shift / 2) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
    return from8(cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB), peak)


def white_balance(img, peak):
    means = img.reshape(-1, 3).mean(axis=0)
    return np.clip(img * (means.mean() / (means + EPS)), 0, peak).astype(np.float32)


def sharpen(img, peak, amount, sigma):
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return np.clip(img + amount * (img - blur), 0, peak)


def upscale(img, peak, factor, method):
    out = cv2.resize(img, None, fx=factor, fy=factor, interpolation=INTERP[method])
    return np.clip(out, 0, peak)


def auto_enhance(img, peak):
    out = despeckle(img, 60, peak)
    out = linear_stretch(out, peak, 0.5, 99.5)
    out = equalize(out, peak, "CLAHE (local)", 1.5)
    return sharpen(out, peak, 0.5, 1.5)


# ------------------------------------------ 4. sampling and quantization
def resample_grid(img, factor, method):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(w // factor, 1), max(h // factor, 1)),
                       interpolation=INTERP[method])
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def quantize(img, peak, bits):
    levels = 2 ** bits - 1
    return (np.round(np.clip(img / peak, 0, 1) * levels) / levels * peak).astype(np.float32)


# ----------------------------------------------- 5. geometric correction
def earth_rotation_skew(latitude, period_min, height_px):
    """Total east-west skew in pixels for square pixels and a near-polar orbit."""
    omega_e = 7.2921e-5                              # Earth rotation, rad/s
    orbit_rate = 2 * np.pi / (period_min * 60)       # rad/s
    return omega_e * np.cos(np.radians(latitude)) / orbit_rate * height_px


def deskew(img, latitude, period_min):
    """Shift each line progressively west to undo Earth rotation (descending pass)."""
    h, w = img.shape[:2]
    total = earth_rotation_skew(latitude, period_min, h)
    m = np.float32([[1, -total / h, total], [0, 1, 0]])
    return cv2.warpAffine(img, m, (int(np.ceil(w + total)), h), flags=cv2.INTER_LINEAR)


def parse_gcps(text):
    """One GCP per line: column,row,map_x,map_y."""
    rows = [[float(v) for v in line.split(",")] for line in text.strip().splitlines() if line.strip()]
    if not rows or any(len(r) != 4 for r in rows):
        raise ValueError("Each GCP line needs four numbers: column,row,map_x,map_y")
    a = np.array(rows, np.float64)
    return a[:, :2], a[:, 2:]


def gcp_rectify(img, gcps, transform, method):
    """Georeference with GCPs. Returns (image, RMSE in map units, world-file text)."""
    pix, world = parse_gcps(gcps)
    need = {"affine": 3, "projective": 4, "polynomial (2nd order)": 6}[transform]
    if len(pix) < need:
        raise ValueError(f"{transform} needs at least {need} GCPs, you gave {len(pix)}.")
    h, w = img.shape[:2]
    origin = world.mean(axis=0)
    scale = max(float(np.ptp(world, axis=0).max()), EPS)

    def terms(p):
        x, y = p[:, 0], p[:, 1]
        cols = [np.ones_like(x), x, y]
        if transform.startswith("poly"):
            cols += [x * y, x * x, y * y]
        return np.column_stack(cols)

    def fit(src, dst):
        if transform == "projective":
            matrix, _ = cv2.findHomography(src, dst)
            if matrix is None:
                raise ValueError("The GCPs are degenerate (for example all on one line).")
            return lambda p: cv2.perspectiveTransform(p.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        basis = terms(src)
        if np.linalg.matrix_rank(basis) < basis.shape[1]:
            raise ValueError("The GCPs are degenerate (for example all on one line).")
        coef = np.linalg.lstsq(basis, dst, rcond=None)[0]
        return lambda p: terms(p) @ coef

    px_scale = float(max(w, h))
    norm_world = (world - origin) / scale
    forward = fit(pix / px_scale, norm_world)        # pixel -> map
    inverse = fit(norm_world, pix / px_scale)        # map -> pixel
    rmse = float(np.sqrt(np.mean(np.sum(((forward(pix / px_scale) - norm_world) * scale) ** 2, axis=1))))

    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    border = np.vstack([np.linspace(corners[i], corners[(i + 1) % 4], 50) for i in range(4)])
    ext = forward(border / px_scale) * scale + origin
    (xmin, ymin), (xmax, ymax) = ext.min(axis=0), ext.max(axis=0)
    res = max(xmax - xmin, ymax - ymin) / max(w, h)  # square output pixels
    ow, oh = int(np.ceil((xmax - xmin) / res)), int(np.ceil((ymax - ymin) / res))
    if ow * oh > 40_000_000:
        raise ValueError("Output would be too large. Check the GCP coordinates.")
    gx, gy = np.meshgrid(xmin + (np.arange(ow) + 0.5) * res, ymax - (np.arange(oh) + 0.5) * res)
    grid = (np.column_stack([gx.ravel(), gy.ravel()]) - origin) / scale
    src = (inverse(grid) * px_scale).astype(np.float32)
    out = cv2.remap(img, src[:, 0].reshape(oh, ow), src[:, 1].reshape(oh, ow), INTERP[method])
    worldfile = f"{res}\n0\n0\n{-res}\n{xmin + res / 2}\n{ymax - res / 2}\n"
    return out, rmse, worldfile


# --------------------------- 6. co-registration, mosaic, subset, composite
def coregister(img, ref):
    """Align img to ref: ORB features + RANSAC homography."""
    orb = cv2.ORB_create(5000)
    g1 = cv2.normalize(gray(img), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    g2 = cv2.normalize(gray(ref), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        raise ValueError("No features found. Use images with visible detail.")
    matches = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2),
                     key=lambda m: m.distance)[:500]
    if len(matches) < 10:
        raise ValueError("Not enough matching points. Do the images overlap?")
    p1 = np.float32([k1[m.queryIdx].pt for m in matches])
    p2 = np.float32([k2[m.trainIdx].pt for m in matches])
    matrix, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
    if matrix is None or mask.sum() < 10:
        raise ValueError("Alignment failed: the images do not match well enough.")
    return cv2.warpPerspective(img, matrix, (ref.shape[1], ref.shape[0]))


def mosaic(images):
    """Stitch overlapping 8-bit images."""
    status, pano = cv2.Stitcher_create(cv2.Stitcher_SCANS).stitch(
        [cv2.cvtColor(i, cv2.COLOR_RGB2BGR) for i in images])
    if status != cv2.Stitcher_OK:
        raise ValueError("Mosaicking failed. The images need more overlap and detail.")
    return cv2.cvtColor(pano, cv2.COLOR_BGR2RGB)


def subset(img, left, top, width, height):
    h, w = img.shape[:2]
    x, y = int(w * left / 100), int(h * top / 100)
    cw, ch = max(int(w * width / 100), 1), max(int(h * height / 100), 1)
    return img[y:y + ch, x:x + cw].copy()


def composite(bands, peak):
    """Stack three single bands as R, G, B (e.g. NIR, Red, Green = false colour)."""
    h, w = bands[0].shape[:2]
    stacked = np.dstack([cv2.resize(gray(b), (w, h)) for b in bands])
    return linear_stretch(stacked, peak, 1, 99)


def blend(img, ref, alpha):
    return (1 - alpha) * img + alpha * match_size(ref, img)


def band_index(a, b):
    """Normalised difference (a - b) / (a + b). NDVI: a = NIR, b = Red."""
    x, y = gray(a), match_size(gray(b), a)
    return (x - y) / (x + y + EPS)


def biophysical_model(index, samples):
    """Least-squares line between index values and ground measurements.
    samples: one 'column,row,measured_value' per line."""
    data = np.array([[float(v) for v in s.split(",")] for s in samples.strip().splitlines()])
    if data.ndim != 2 or data.shape[1] != 3 or len(data) < 2:
        raise ValueError("Give at least two lines of column,row,value.")
    cols, rows = data[:, 0].astype(int), data[:, 1].astype(int)
    if (cols < 0).any() or (rows < 0).any() or (cols >= index.shape[1]).any() or (rows >= index.shape[0]).any():
        raise ValueError("A sample point is outside the image.")
    x, y = index[rows, cols], data[:, 2]
    if np.ptp(x) < 1e-9:
        raise ValueError("All samples have the same index value. Pick points on different surfaces "
                         "and check that the NIR and Red bands are different files.")
    slope, intercept = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - slope * x - intercept) ** 2) / (np.sum((y - y.mean()) ** 2) + EPS)
    return slope * index + intercept, slope, intercept, r2


# ------------------------------------------------ 7. analysis and features
def change_detection(img, ref, threshold, pixel_size, peak):
    ref = normalize_mean_std(match_size(ref, img), img)
    diff = np.abs(gray(img) - gray(ref)) / peak * 255
    mask = cv2.morphologyEx((diff > threshold).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
    overlay = to8(img, peak)
    overlay[mask > 0] = (255, 0, 0)
    return overlay, float(mask.sum()) * pixel_size ** 2


def classify(img, peak, classes, pixel_size):
    """Unsupervised K-means classification."""
    data = to8(img, peak).reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(0)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centers = cv2.kmeans(data, classes, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    areas = [float((labels == k).sum()) * pixel_size ** 2 for k in range(classes)]
    colors = cv2.applyColorMap((np.arange(classes) * 255 // max(classes - 1, 1)).astype(np.uint8)
                               .reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)[:, ::-1]
    return colors[labels].reshape(img.shape).astype(np.uint8), areas, colors


def texture(img, peak, measure, window):
    g = gray(img) / peak * 255
    if measure == "local standard deviation":
        mean = cv2.blur(g, (window, window))
        out = np.sqrt(np.maximum(cv2.blur(g * g, (window, window)) - mean * mean, 0))
    elif measure == "tonal rate of change (gradient)":
        out = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    else:  # GLCM-style contrast and homogeneity from horizontal neighbours
        q = np.floor(g / 32).astype(np.float32)
        d = q - np.roll(q, -1, axis=1)
        d[:, -1] = 0
        value = d * d if measure == "GLCM contrast" else 1 / (1 + d * d)
        out = cv2.blur(value, (window, window))
    return (stretch(out) * 255).astype(np.uint8)


def shape_analysis(img, peak, min_area, pixel_size):
    g = cv2.GaussianBlur(to8(img, peak).mean(axis=2).astype(np.uint8), (5, 5), 0)
    _, binary = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out, table = to8(img, peak), []
    for c in contours:
        area, per = cv2.contourArea(c), cv2.arcLength(c, True)
        if area < min_area:
            continue
        cv2.drawContours(out, [c], -1, (255, 255, 0), 2)
        x, y = c[0][0]
        cv2.putText(out, str(len(table) + 1), (int(x), int(y)), 0, 0.5, (255, 0, 0), 1)
        table.append({"object": len(table) + 1, "area": round(area * pixel_size ** 2, 2),
                      "perimeter": round(per * pixel_size, 2),
                      "circularity": round(4 * np.pi * area / (per ** 2 + EPS), 3)})
    return out, table


def edges(img, peak, low, high):
    return cv2.Canny(to8(img, peak), low, high)


def pattern_spectrum(img):
    """Regular (periodic) patterns appear as bright points in the Fourier spectrum."""
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray(img) - gray(img).mean()))))
    return (stretch(mag) * 255).astype(np.uint8)


def pca(img):
    """Principal components of the bands (band reduction, as used on hyperspectral data)."""
    x = img.reshape(-1, 3).astype(np.float64)
    x -= x.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(x, rowvar=False))
    order = np.argsort(values)[::-1]
    pcs = (x @ vectors[:, order]).reshape(img.shape)
    share = values[order] / (values.sum() + EPS)
    return per_band(pcs, lambda b: stretch(b) * 255).astype(np.uint8), share


# ---------------------------------------- 8. quality and segmentation
def quality(a, b, peak):
    x, y = gray(a) / peak * 255, match_size(gray(b), a) / peak * 255
    rmse = float(np.sqrt(np.mean((x - y) ** 2)))
    psnr = float("inf") if rmse == 0 else float(20 * np.log10(255 / rmse))
    blur = lambda v: cv2.GaussianBlur(v, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    vx, vy, cov = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = float(np.mean((2 * mx * my + c1) * (2 * cov + c2) /
                         ((mx * mx + my * my + c1) * (vx + vy + c2))))
    return rmse, psnr, ssim


def dice_score(a, b):
    a, b = a > 0, b > 0
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else float(2 * (a & b).sum() / total)


def train_unet(train_img, train_mask, target, peak, steps, progress=None):
    """Train a small U-Net on patches of one labelled image, then segment target."""
    import torch
    from torch import nn
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1, self.e2, self.mid = block(3, 16), block(16, 32), block(32, 64)
            self.u2, self.d2 = nn.ConvTranspose2d(64, 32, 2, 2), block(64, 32)
            self.u1, self.d1 = nn.ConvTranspose2d(32, 16, 2, 2), block(32, 16)
            self.out = nn.Conv2d(16, 1, 1)

        def forward(self, x):
            a = self.e1(x)
            b = self.e2(nn.functional.max_pool2d(a, 2))
            c = self.mid(nn.functional.max_pool2d(b, 2))
            y = self.d2(torch.cat([self.u2(c), b], 1))
            return self.out(self.d1(torch.cat([self.u1(y), a], 1)))

    size = 64
    x = cv2.resize(train_img, (max(train_img.shape[1], size), max(train_img.shape[0], size))) / peak
    mask = cv2.resize((gray(train_mask) > train_mask.max() / 2).astype(np.float32),
                      (x.shape[1], x.shape[0]), interpolation=cv2.INTER_NEAREST)
    if mask.min() == mask.max():
        raise ValueError("The mask must contain both white (target) and black pixels.")
    net = UNet()
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for step in range(steps):
        xs, ys = [], []
        for _ in range(8):
            r = rng.integers(0, x.shape[0] - size + 1)
            c = rng.integers(0, x.shape[1] - size + 1)
            xs.append(x[r:r + size, c:c + size])
            ys.append(mask[r:r + size, c:c + size])
        xb = torch.tensor(np.array(xs, np.float32)).permute(0, 3, 1, 2)
        yb = torch.tensor(np.array(ys)).unsqueeze(1)
        logits = net(xb)
        prob = torch.sigmoid(logits)
        dice_loss = 1 - (2 * (prob * yb).sum() + 1) / (prob.sum() + yb.sum() + 1)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, yb) + dice_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if progress:
            progress((step + 1) / steps)
    net.eval()
    h, w = target.shape[:2]
    padded = np.pad(target / peak, ((0, -h % 4), (0, -w % 4), (0, 0)), mode="edge")
    with torch.no_grad():
        pred = net(torch.tensor(padded[None].astype(np.float32)).permute(0, 3, 1, 2))
    return ((torch.sigmoid(pred)[0, 0].numpy()[:h, :w] > 0.5) * 255).astype(np.uint8)


# ----------------------------------------------------------------- the app
def png_bytes(u8):
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, "PNG")
    return buf.getvalue()


def upload(label, key):
    f = st.file_uploader(label, type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"], key=key)
    if f is None:
        return None
    img, peak = load_image(f.getvalue())
    return img / peak * st.session_state.base_peak   # same DN scale as the main image


def commit(img, name, peak=None):
    s = st.session_state
    s.history.append((s.img, s.peak, name))
    s.img = img.astype(np.float32)
    if peak is not None:
        s.peak = peak


def radiometric_ui(img, peak):
    tool = st.selectbox("Tool", [
        "DN to radiance (gain/offset)", "DN to radiance (Lmin/Lmax)", "Radiance to reflectance",
        "Sun elevation correction", "Earth-Sun distance correction", "Dark Object Subtraction",
        "Topographic correction", "Sensor normalization"])
    n = st.number_input
    if tool == "DN to radiance (gain/offset)":
        g, o = n("Gain", value=0.05, format="%.6f"), n("Offset", value=0.0, format="%.6f")
        if st.button("Apply"):
            out, new_peak = dn_to_radiance(img, peak, g, o)
            commit(out, tool, new_peak)
    elif tool == "DN to radiance (Lmin/Lmax)":
        lmin, lmax = n("Lmin", value=0.0), n("Lmax", value=200.0)
        qmin, qmax = n("Minimum DN", value=0.0), n("Maximum DN", value=float(peak))
        if st.button("Apply"):
            out, new_peak = dn_to_radiance_minmax(img, peak, lmin, lmax, qmin, qmax)
            commit(out, tool, new_peak)
    elif tool == "Radiance to reflectance":
        st.caption("Use this after converting DN to radiance.")
        esun = n("Solar irradiance ESUN (W/m²/µm)", value=1550.0, min_value=1.0)
        elev = st.slider("Sun elevation (degrees)", 1.0, 90.0, 45.0)
        d = n("Earth-Sun distance (AU)", value=1.0, min_value=0.9, max_value=1.1)
        if st.button("Apply"):
            out, new_peak = radiance_to_reflectance(img, peak, esun, elev, d)
            commit(out, tool, new_peak)
    elif tool == "Sun elevation correction":
        st.caption("Use once. Do not repeat it after the reflectance tool, which already includes it.")
        elev = st.slider("Sun elevation (degrees)", 5.0, 90.0, 45.0)
        if st.button("Apply"):
            commit(sun_elevation_correction(img, elev), tool)
    elif tool == "Earth-Sun distance correction":
        st.caption("Use once. The reflectance tool already includes it.")
        d = n("Earth-Sun distance (AU)", value=1.0167, min_value=0.9, max_value=1.1, format="%.4f")
        if st.button("Apply"):
            commit(earth_sun_correction(img, d), tool)
    elif tool == "Dark Object Subtraction":
        p = st.slider("Dark object percentile (0 = minimum value)", 0.0, 5.0, 0.1)
        if st.button("Apply"):
            commit(dark_object_subtraction(img, p), tool)
    elif tool == "Topographic correction":
        dem = upload("Elevation model (DEM), pixel value = height in metres", "dem")
        dem_scale = n("Metres per DEM grey level", value=1.0, min_value=0.001)
        elev = st.slider("Sun elevation (degrees)", 5.0, 90.0, 45.0)
        az = st.slider("Sun azimuth (degrees from north)", 0.0, 360.0, 135.0)
        size = n("Pixel size (m)", value=30.0, min_value=0.1)
        c = n("C constant (0 = plain cosine correction)", value=0.0, min_value=0.0)
        if dem is not None and st.button("Apply"):
            heights = dem / st.session_state.base_peak * st.session_state.file_peak * dem_scale
            commit(topographic_correction(img, heights, elev, az, size, c), tool)
    else:
        ref = upload("Reference image (other date or sensor)", "norm")
        method = st.radio("Method", ["histogram matching", "mean and standard deviation"])
        if ref is not None and st.button("Apply"):
            ref = ref / st.session_state.base_peak * peak
            fn = histogram_match if method.startswith("hist") else normalize_mean_std
            commit(fn(img, ref), tool)


def noise_ui(img, peak):
    tool = st.selectbox("Tool", ["Destripe", "Periodic noise (Fourier)", "Line drop repair",
                                 "Salt and pepper", "Smoothing filter"])
    if tool == "Destripe":
        k = st.slider("Number of detectors (stripe period in lines)", 2, 32, 6)
        fn = lambda: destripe(img, k)
    elif tool == "Periodic noise (Fourier)":
        s = st.slider("Peak threshold (lower = stronger)", 1.0, 8.0, 3.0)
        r = st.slider("Protected centre radius", 3, 60, 10)
        fn = lambda: periodic_notch(img, s, r)
    elif tool == "Line drop repair":
        v = st.slider("No-data value (rows at or below this are dropped lines)", 0, 30, 0)
        fn = lambda: repair_line_drop(img, v / 255 * peak)
    elif tool == "Salt and pepper":
        t = st.slider("Difference threshold", 5, 150, 50)
        fn = lambda: despeckle(img, t, peak)
    else:
        m = st.selectbox("Filter", ["gaussian", "median", "mean", "bilateral"])
        k = st.slider("Size", 3, 15, 3, step=2)
        fn = lambda: smooth(img, m, k)
    if st.button("Apply"):
        commit(fn(), tool)


def enhance_ui(img, peak):
    tool = st.selectbox("Tool", ["Auto enhance", "Brightness and contrast", "Percent linear stretch",
                                 "Gamma", "Histogram equalization", "Color", "White balance",
                                 "Sharpen", "Upscale", "Sampling", "Quantization"])
    s = st.slider
    if tool == "Auto enhance":
        fn = lambda: auto_enhance(img, peak)
    elif tool == "Brightness and contrast":
        b, c = s("Brightness", -100, 100, 0), s("Contrast", 0.2, 3.0, 1.0)
        fn = lambda: brightness_contrast(img, peak, b, c)
    elif tool == "Percent linear stretch":
        lo, hi = s("Low percentile", 0.0, 10.0, 1.0), s("High percentile", 90.0, 100.0, 99.0)
        fn = lambda: linear_stretch(img, peak, lo, hi)
    elif tool == "Gamma":
        g = s("Gamma (above 1 brightens)", 0.2, 4.0, 1.2)
        fn = lambda: gamma_correction(img, peak, g)
    elif tool == "Histogram equalization":
        m = st.radio("Method", ["CLAHE (local)", "global"])
        c = s("CLAHE clip limit", 1.0, 8.0, 2.0)
        fn = lambda: equalize(img, peak, m, c)
    elif tool == "Color":
        sat, hue = s("Saturation", 0.0, 3.0, 1.2), s("Hue shift (degrees)", -180, 180, 0)
        fn = lambda: color_adjust(img, peak, sat, hue)
    elif tool == "White balance":
        fn = lambda: white_balance(img, peak)
    elif tool == "Sharpen":
        a, r = s("Amount", 0.1, 3.0, 1.0), s("Radius", 0.5, 5.0, 1.5)
        fn = lambda: sharpen(img, peak, a, r)
    elif tool == "Upscale":
        f, m = s("Factor", 2, 4, 2), st.selectbox("Interpolation", list(INTERP), index=2)
        st.caption("Interpolation adds pixels, not new detail.")
        fn = lambda: upscale(img, peak, f, m)
    elif tool == "Sampling":
        f, m = s("Keep every n-th pixel", 2, 32, 4), st.selectbox("Interpolation", list(INTERP))
        fn = lambda: resample_grid(img, f, m)
    else:
        bits = s("Bits", 1, 8, 4)
        fn = lambda: quantize(img, peak, bits)
    if st.button("Apply"):
        commit(fn(), tool)


def geometry_ui(img, peak):
    tool = st.selectbox("Tool", ["Deskew (Earth rotation)", "GCP rectification", "Rotate",
                                 "Flip", "Subset (crop)", "Co-registration", "Mosaicking"])
    if tool == "Deskew (Earth rotation)":
        lat = st.slider("Latitude (degrees)", -80.0, 80.0, 30.0)
        period = st.number_input("Orbit period (minutes)", value=98.9, min_value=85.0)
        st.caption("Assumes square pixels, a descending pass and ignores orbit inclination.")
        if st.button("Apply"):
            commit(deskew(img, lat, period), tool)
    elif tool == "GCP rectification":
        st.caption(f"Image size: {img.shape[1]} × {img.shape[0]}. One point per line: column,row,x,y")
        h, w = img.shape[:2]
        text = st.text_area("Ground control points", f"0,0,31.00,29.10\n{w},0,31.10,29.11\n"
                            f"{w},{h},31.09,29.01\n0,{h},30.99,29.00")
        t = st.selectbox("Transformation", ["affine", "projective", "polynomial (2nd order)"])
        m = st.selectbox("Resampling", list(INTERP))
        if st.button("Apply"):
            out, rmse, worldfile = gcp_rectify(img, text, t, m)
            st.session_state.note = f"GCP fit RMSE: {rmse:.6f} map units"
            st.session_state.worldfile = worldfile
            commit(out, tool)
    elif tool == "Rotate":
        angle = st.slider("Angle (degrees)", -180, 180, 0)
        if st.button("Apply"):
            h, w = img.shape[:2]
            m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
            cos, sin = abs(m[0, 0]), abs(m[0, 1])
            nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
            m[:, 2] += ((nw - w) / 2, (nh - h) / 2)
            commit(cv2.warpAffine(img, m, (nw, nh)), tool)
    elif tool == "Flip":
        d = st.radio("Direction", ["horizontal", "vertical"])
        if st.button("Apply"):
            commit(np.flip(img, 1 if d == "horizontal" else 0).copy(), tool)
    elif tool == "Subset (crop)":
        l, t = st.slider("Left %", 0, 99, 0), st.slider("Top %", 0, 99, 0)
        w, h = st.slider("Width %", 1, 100, 50), st.slider("Height %", 1, 100, 50)
        if st.button("Apply"):
            commit(subset(img, l, t, w, h), tool)
    elif tool == "Co-registration":
        ref = upload("Reference image", "coreg")
        if ref is not None and st.button("Apply"):
            commit(coregister(img, ref / st.session_state.base_peak * peak), tool)
    else:
        other = upload("Overlapping image", "mosaic")
        if other is not None and st.button("Apply"):
            pano = mosaic([to8(img, peak), to8(other, st.session_state.base_peak)])
            commit(from8(pano, peak), tool)


def analysis_ui(img, peak):
    tool = st.selectbox("Tool", [
        "False-color composite", "Band index (NDVI)", "Biophysical model", "Image blending (fusion)",
        "Change detection", "K-means classification", "Texture", "Shape", "Edges",
        "Pattern (Fourier spectrum)", "PCA", "Quality metrics", "U-Net segmentation"])
    size = 1.0
    if tool in ("Change detection", "K-means classification", "Shape", "U-Net segmentation"):
        size = st.number_input("Pixel size (m), for areas", value=1.0, min_value=0.001)

    if tool == "False-color composite":
        bands = [upload(f"Band shown as {c}", "band" + c) for c in ("red", "green", "blue")]
        if all(b is not None for b in bands) and st.button("Apply"):
            commit(composite(bands, st.session_state.base_peak), tool, st.session_state.base_peak)
    elif tool in ("Band index (NDVI)", "Biophysical model"):
        nir, red = upload("NIR band", "nir"), upload("Red band", "red")
        samples = None
        if tool == "Biophysical model":
            samples = st.text_area("Ground samples: column,row,measured value", "10,10,0.5\n50,50,2.0")
        if nir is not None and red is not None and st.button("Run"):
            index = band_index(nir, red)
            if samples is None:
                st.image(cv2.applyColorMap(((index + 1) * 127.5).astype(np.uint8),
                                           cv2.COLORMAP_SUMMER)[..., ::-1])
                st.write(f"Mean index: {index.mean():.3f}")
            else:
                model, slope, intercept, r2 = biophysical_model(index, samples)
                st.write(f"value = {slope:.3f} × index + {intercept:.3f},  R² = {r2:.3f}")
                st.image((stretch(model) * 255).astype(np.uint8), caption="Predicted value map")
    elif tool == "Image blending (fusion)":
        ref = upload("Second image", "blend")
        a = st.slider("Weight of second image", 0.0, 1.0, 0.5)
        if ref is not None and st.button("Apply"):
            commit(blend(img, ref / st.session_state.base_peak * peak, a), tool)
    elif tool == "Change detection":
        ref = upload("Earlier image (align it first with co-registration)", "change")
        t = st.slider("Change threshold", 5, 150, 40)
        if ref is not None and st.button("Run"):
            over, area = change_detection(img, ref / st.session_state.base_peak * peak, t, size, peak)
            st.image(over)
            st.write(f"Changed area: {area:,.1f} m²")
    elif tool == "K-means classification":
        k = st.slider("Classes", 2, 10, 4)
        if st.button("Run"):
            out, areas, colors = classify(img, peak, k, size)
            st.image(out)
            for i, a in enumerate(areas):
                hexc = "#%02x%02x%02x" % tuple(int(v) for v in colors[i])
                st.markdown(f"<span style='color:{hexc}'>■</span> Class {i + 1}: {a:,.1f} m²",
                            unsafe_allow_html=True)
    elif tool == "Texture":
        m = st.selectbox("Measure", ["local standard deviation", "tonal rate of change (gradient)",
                                     "GLCM contrast", "GLCM homogeneity"])
        w = st.slider("Window", 3, 31, 7, step=2)
        if st.button("Run"):
            st.image(texture(img, peak, m, w))
    elif tool == "Shape":
        a = st.number_input("Minimum object area (pixels)", value=100, min_value=1)
        if st.button("Run"):
            out, table = shape_analysis(img, peak, a, size)
            st.image(out)
            st.dataframe(table)
    elif tool == "Edges":
        lo, hi = st.slider("Low", 10, 200, 80), st.slider("High", 50, 400, 160)
        if st.button("Run"):
            st.image(edges(img, peak, lo, hi))
    elif tool == "Pattern (Fourier spectrum)":
        if st.button("Run"):
            st.image(pattern_spectrum(img))
    elif tool == "PCA":
        if st.button("Run"):
            out, share = pca(img)
            st.image(out, caption="PC1, PC2, PC3 shown as R, G, B")
            st.write("Variance explained: " + ", ".join(f"{v:.1%}" for v in share))
    elif tool == "Quality metrics":
        ref = upload("Clean reference image (default: the original)", "quality")
        if st.button("Run"):
            ref = st.session_state.original if ref is None else ref
            a = to8(img, peak).astype(np.float32)
            b = to8(ref, st.session_state.base_peak).astype(np.float32)
            rmse, psnr, ssim = quality(a, b, 255)
            st.write(f"RMSE {rmse:.2f} · PSNR {psnr:.2f} dB · SSIM {ssim:.3f}")
    else:
        st.caption("Trains a small U-Net on your labelled example. Mask: white = target.")
        tr = upload("Training image", "utrain")
        mk = upload("Training mask", "umask")
        gt = upload("True mask of the current image (optional, for Dice)", "utruth")
        steps = st.slider("Training steps", 20, 500, 100)
        if tr is not None and mk is not None and st.button("Train and segment"):
            bp = st.session_state.base_peak
            bar = st.progress(0.0)
            pred = train_unet(tr / bp * peak, mk, img, peak, steps, bar.progress)
            st.image(pred, caption="Predicted mask")
            st.write(f"Target area: {(pred > 0).sum() * size ** 2:,.1f} m²")
            if gt is not None:
                truth = match_size(gray(gt), img) > bp / 2
                st.write(f"Dice score: {dice_score(pred, truth):.3f}")


def main():
    st.set_page_config("Satellite Image Studio", layout="wide")
    st.title("Satellite Image Processing Studio")
    s = st.session_state
    f = st.sidebar.file_uploader("Open a photo", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
    if f is None:
        st.info("Open a photo in the sidebar to start.")
        return
    if s.get("file_id") != f.file_id:
        try:
            img, peak = load_image(f.getvalue())
        except ValueError as e:
            st.error(str(e))
            return
        s.file_id, s.original, s.img = f.file_id, img, img
        s.peak = s.base_peak = s.file_peak = peak
        s.history, s.worldfile = [], None

    a, b, c = st.sidebar.columns(3)
    if a.button("Undo") and s.history:
        s.img, s.peak, _ = s.history.pop()
    if b.button("Reset"):
        s.img, s.peak, s.history, s.worldfile = s.original, s.base_peak, [], None

    groups = {"Radiometric": radiometric_ui, "Noise removal": noise_ui,
              "Enhancement": enhance_ui, "Geometry": geometry_ui, "Analysis": analysis_ui}
    with st.sidebar:
        group = st.radio("Category", list(groups))
    left, right = st.columns([1, 2])
    with left:
        try:
            groups[group](s.img, s.peak)
        except ImportError:
            st.error("This tool needs PyTorch: pip install torch")
        except (ValueError, cv2.error) as e:
            st.error(str(e))
    with right:
        before, after = st.columns(2)
        before.image(to8(s.original, s.base_peak), caption="Original")
        after.image(to8(s.img, s.peak), caption="Current result")
        if s.get("note"):
            st.success(s.pop("note"))
        st.caption(f"Value range: {s.img.min():.3f} to {s.img.max():.3f}")
        st.write("Steps: " + (" → ".join(h[2] for h in s.history) or "none"))
        st.download_button("Download result (PNG)", png_bytes(to8(s.img, s.peak)), "result.png")
        if s.get("worldfile"):
            st.download_button("Download world file (.pgw)", s.worldfile, "result.pgw")


if __name__ == "__main__":
    main()

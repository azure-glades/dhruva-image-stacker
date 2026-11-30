"""FITS reading, wavelength detection, colour assignment and stacking.

Kept separate from the Flask routes in app.py so it can be reused / tested
without a web server.

Memory notes
------------
* Files are opened memory-mapped and only the first 2-D plane of a cube is
  read (via ``hdu.section``), so large cubes are never loaded whole.
* Header inspection (``read_fits_info``) never touches pixel data.
* Images are processed as float32 and streamed one at a time into a fixed
  set of accumulators, so peak memory is roughly 5 image planes (3 colour
  accumulators + current image + 1 scratch buffer) regardless of how many
  files are stacked.
* Normalisation, stretching and smoothing work in place.
"""
import re

import numpy as np
import cv2 as cv
from astropy.io import fits
from astropy.visualization import make_lupton_rgb
from scipy.ndimage import gaussian_filter

SPEED_OF_LIGHT = 299_792_458.0  # m/s

# Working precision for pixel data. float32 is plenty for display output and
# halves memory compared with float64.
DTYPE = np.float32

# Percentiles are estimated from a strided sample of at most this many pixels.
# Set to None for exact percentiles over the full image (slower, more memory).
PERCENTILE_SAMPLE = 2_000_000

# ---------------------------------------------------------------------------
# Wavelength / frequency detection from FITS headers
# ---------------------------------------------------------------------------

# Header keywords that commonly hold a central / pivot wavelength.
WAVELENGTH_KEYS = [
    'WAVELEN', 'WAVELNTH', 'WAVELENG', 'WAVELENGTH', 'WAVE', 'LAMBDA',
    'LAMBDA_C', 'WLEN', 'CENTWAVE', 'EFFWAVE', 'PHOTPLAM', 'PIVOT',
]
# Header keywords that commonly hold a frequency (radio / sub-mm data).
FREQUENCY_KEYS = ['FREQ', 'FREQUENCY', 'RESTFRQ', 'RESTFREQ', 'OBSFREQ', 'CENTFREQ']
# Header keywords that commonly hold a filter name.
FILTER_KEYS = ['FILTER', 'FILTER1', 'FILTER2', 'FILTNAM1', 'FILTNAM2', 'FILTNAME', 'BAND']

# Approximate central wavelengths (nm) of common broad / narrow band filters.
FILTER_WAVELENGTHS_NM = {
    # Johnson-Cousins / 2MASS (upper case)
    'U': 365, 'B': 445, 'V': 551, 'R': 658, 'I': 806,
    'J': 1235, 'H': 1662, 'K': 2159, 'KS': 2159,
    # SDSS / Pan-STARRS (lower case)
    'u': 355, 'g': 477, 'r': 623, 'i': 763, 'z': 913, 'y': 1004,
    # Narrow band
    'HALPHA': 656.3, 'HA': 656.3, 'H-ALPHA': 656.3, 'H_ALPHA': 656.3,
    'HBETA': 486.1, 'HB': 486.1, 'H-BETA': 486.1,
    'OIII': 500.7, 'O3': 500.7, 'O-III': 500.7,
    'SII': 671.6, 'S2': 671.6, 'S-II': 671.6,
    'NII': 658.4, 'N2': 658.4,
}
_FILTERS_UPPER = {k.upper(): v for k, v in FILTER_WAVELENGTHS_NM.items() if len(k) > 1}

_LENGTH_TO_NM = {'m': 1e9, 'cm': 1e7, 'mm': 1e6, 'um': 1e3, 'nm': 1.0, 'angstrom': 0.1}
_FREQ_TO_HZ = {'hz': 1.0, 'khz': 1e3, 'mhz': 1e6, 'ghz': 1e9, 'thz': 1e12}

_UNIT_PATTERNS = [
    (r'angstrom|\baa\b|Å|\[a\]', 'angstrom'),
    (r'micron|micrometer|\bum\b|µm|μm', 'um'),
    (r'nanomet|\bnm\b', 'nm'),
    (r'\bthz\b', 'thz'), (r'\bghz\b', 'ghz'), (r'\bmhz\b', 'mhz'),
    (r'\bkhz\b', 'khz'), (r'\bhz\b', 'hz'),
    (r'\bcm\b', 'cm'), (r'\bmm\b', 'mm'),
    (r'\bmeters?\b|\bmetres?\b|\[m\]|^m$', 'm'),
]


def _parse_unit(text):
    text = (text or '').strip().lower()
    for pattern, unit in _UNIT_PATTERNS:
        if re.search(pattern, text):
            return unit
    return None


def _guess_length_nm(value):
    """Convert a wavelength with unknown unit to nm using its magnitude."""
    if value <= 0:
        return None
    if value < 1e-3:      # metres (e.g. 6.563e-7)
        return value * 1e9
    if value < 50:        # microns (e.g. 0.656, 2.2, 24)
        return value * 1e3
    if value < 3000:      # nanometres (e.g. 656)
        return value
    return value * 0.1    # Angstroms (e.g. 6563)


def _length_to_nm(value, unit):
    if unit in _LENGTH_TO_NM:
        return value * _LENGTH_TO_NM[unit]
    return _guess_length_nm(value)


def _freq_to_nm(value, unit):
    if value <= 0:
        return None
    if unit not in _FREQ_TO_HZ:
        unit = 'hz' if value > 1e6 else 'ghz'
    return SPEED_OF_LIGHT / (value * _FREQ_TO_HZ[unit]) * 1e9


def _as_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def _wavelength_from_filter(name, telescope=''):
    raw = str(name).strip()
    if not raw:
        return None

    # HST / JWST style filter names: F606W, F160W, F444W, F656N ...
    m = re.search(r'F(\d{3,4})(LP|W2|W|M|N|X)\b', raw.upper())
    if m:
        number = int(m.group(1))
        if 'JWST' in telescope.upper():
            return number * 10.0               # JWST: units of 10 nm
        if len(m.group(1)) == 3 and number < 200:
            return number * 10.0               # HST WFC3/IR & NICMOS
        return float(number)                    # HST UVIS / ACS: nm

    # Explicit wavelength inside the name: "656nm", "Ha 7nm 656.3nm", "2.2um"
    m = re.search(r'(\d+(?:\.\d+)?)\s*(nm|um|µm|micron|a|angstrom)\b', raw.lower())
    if m:
        return _length_to_nm(float(m.group(1)), _parse_unit(m.group(2)) or 'nm')

    tokens = [t for t in re.split(r"[\s_/:,'\-]+", raw) if t]
    for candidate in [raw, raw.rstrip("'")] + tokens[::-1]:
        if candidate in FILTER_WAVELENGTHS_NM:
            return float(FILTER_WAVELENGTHS_NM[candidate])
        if candidate.upper() in _FILTERS_UPPER:
            return float(_FILTERS_UPPER[candidate.upper()])
    return None


def detect_wavelength(headers):
    """Return (wavelength_nm, description) from a list of FITS headers, or (None, None)."""
    telescope = ''
    for h in headers:
        telescope = telescope or str(h.get('TELESCOP', ''))

    for h in headers:
        for key in WAVELENGTH_KEYS:
            value = _as_float(h.get(key))
            if value is None:
                continue
            unit = _parse_unit(h.comments[key]) or _parse_unit(h.get('WAVEUNIT', '') or h.get('TUNIT', ''))
            if key == 'PHOTPLAM' and unit is None:
                unit = 'angstrom'
            nm = _length_to_nm(value, unit)
            if nm:
                return nm, f'{key} = {value:g}'

        for key in FREQUENCY_KEYS:
            value = _as_float(h.get(key))
            if value is None:
                continue
            nm = _freq_to_nm(value, _parse_unit(h.comments[key]))
            if nm:
                return nm, f'{key} = {value:g}'

        # Spectral WCS axis (e.g. a radio cube with CTYPE3 = 'FREQ')
        for axis in range(1, (h.get('NAXIS') or 0) + 1):
            ctype = str(h.get(f'CTYPE{axis}', '')).upper()
            value = _as_float(h.get(f'CRVAL{axis}'))
            if value is None:
                continue
            unit = _parse_unit(h.get(f'CUNIT{axis}', ''))
            if ctype.startswith(('WAVE', 'AWAV')):
                nm = _length_to_nm(value, unit or 'm')
            elif ctype.startswith('FREQ'):
                nm = _freq_to_nm(value, unit or 'hz')
            else:
                continue
            if nm:
                return nm, f'CRVAL{axis} ({ctype.strip()}) = {value:g}'

    for h in headers:
        for key in FILTER_KEYS:
            if key in h:
                nm = _wavelength_from_filter(h[key], telescope)
                if nm:
                    return nm, f'{key} = {str(h[key]).strip()}'

    return None, None


def _image_hdu(hdul):
    """First HDU holding >= 2-D image data, decided from the header alone
    (accessing ``hdu.data`` would read the whole array)."""
    for hdu in hdul:
        if not hdu.is_image:
            continue
        shape = hdu.shape
        if len(shape) >= 2 and all(s > 0 for s in shape):
            return hdu
    raise ValueError('no 2-D image data found')


def _first(headers, keys):
    """First non-empty value among `keys` across `headers`."""
    for h in headers:
        for key in keys:
            value = h.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            return value
    return None


def _format_ra(value):
    if isinstance(value, str):
        return value.strip()
    deg = float(value) % 360
    hours = deg / 15
    h = int(hours)
    m = int((hours - h) * 60)
    s = ((hours - h) * 60 - m) * 60
    return f'{h:02d}h {m:02d}m {s:05.2f}s'


def _format_dec(value):
    if isinstance(value, str):
        return value.strip()
    value = float(value)
    sign = '-' if value < 0 else '+'
    value = abs(value)
    d = int(value)
    m = int((value - d) * 60)
    s = ((value - d) * 60 - m) * 60
    return f'{sign}{d:02d}° {m:02d}′ {s:04.1f}″'


def _format_duration(seconds):
    seconds = float(seconds)
    if seconds >= 3600:
        return f'{seconds / 3600:.2f} h ({seconds:g} s)'
    if seconds >= 60:
        return f'{seconds / 60:.1f} min ({seconds:g} s)'
    return f'{seconds:g} s'


def header_details(headers):
    """Pick out human-interesting header values as an ordered list of (label, value)."""
    details = []

    def add(label, keys, fmt=None):
        value = _first(headers, keys)
        if value is None:
            return
        try:
            text = fmt(value) if fmt else str(value).strip()
        except (TypeError, ValueError):
            text = str(value).strip()
        if text:
            details.append((label, text))

    add('Object', ['OBJECT', 'TARGNAME', 'TARGET', 'OBJNAME'])
    add('Telescope', ['TELESCOP', 'TELESCOPE', 'OBSERVAT'])
    add('Instrument', ['INSTRUME', 'INSTRUMENT', 'CAMERA'])
    add('Detector', ['DETECTOR', 'CCDNAME'])

    date = _first(headers, ['DATE-OBS', 'DATE_OBS', 'DATE-BEG', 'OBSDATE', 'DATE'])
    time_obs = _first(headers, ['TIME-OBS', 'TIME_OBS', 'UT', 'UTSTART', 'UT-START'])
    if date is not None:
        text = str(date).strip().replace('T', ' ')
        if time_obs is not None and ':' not in text:
            text += f' {str(time_obs).strip()}'
        details.append(('Observed (UTC)', text))
    add('MJD', ['MJD-OBS', 'MJD_OBS', 'EXPSTART', 'MJD-BEG'], lambda v: f'{float(v):.5f}')
    add('Exposure', ['EXPTIME', 'EXPOSURE', 'EFFEXPTM', 'TEXPTIME', 'ITIME'], _format_duration)

    ra = _first(headers, ['RA', 'OBJCTRA', 'RA_OBJ', 'RA_TARG', 'TARG_RA', 'CRVAL1'])
    dec = _first(headers, ['DEC', 'OBJCTDEC', 'DEC_OBJ', 'DEC_TARG', 'TARG_DEC', 'CRVAL2'])
    # Only trust CRVAL1/2 when the WCS is celestial
    if ra is not None and _first(headers, ['RA', 'OBJCTRA', 'RA_OBJ', 'RA_TARG', 'TARG_RA']) is None:
        if not str(_first(headers, ['CTYPE1']) or '').upper().startswith('RA'):
            ra = dec = None
    if ra is not None:
        try:
            details.append(('RA', _format_ra(ra)))
        except (TypeError, ValueError):
            details.append(('RA', str(ra)))
    if dec is not None:
        try:
            details.append(('Dec', _format_dec(dec)))
        except (TypeError, ValueError):
            details.append(('Dec', str(dec)))
    add('Equinox', ['EQUINOX', 'EPOCH'], lambda v: f'J{float(v):g}' if not isinstance(v, str) else v)
    add('Frame', ['RADESYS', 'RADECSYS'])

    add('Observer', ['OBSERVER', 'PI_NAME', 'PI'])
    add('Programme', ['PROPOSID', 'PROGRAM', 'PROG_ID', 'PROGID', 'PROPOSAL'])
    add('Airmass', ['AIRMASS'], lambda v: f'{float(v):.3f}')
    add('Pixel scale', ['PIXSCALE', 'SECPIX', 'PIXSCAL1'], lambda v: f'{float(v):g}″/px')
    add('Units', ['BUNIT'])
    add('Gain', ['GAIN', 'EGAIN', 'CCDGAIN'], lambda v: f'{float(v):g} e⁻/ADU')
    add('CCD temp', ['CCD-TEMP', 'CCDTEMP', 'DET-TEMP'], lambda v: f'{float(v):g} °C')
    add('Origin', ['ORIGIN'])
    add('Software', ['SWCREATE', 'CREATOR'])
    return details


def read_fits_info(path):
    """Read header information needed to configure the stack (no pixel data is read)."""
    with fits.open(path, memmap=True) as hdul:
        hdu = _image_hdu(hdul)
        headers = [hdu.header] if hdu is hdul[0] else [hdu.header, hdul[0].header]
        wavelength, source = detect_wavelength(headers)
        filter_name = next((str(h[k]).strip() for h in headers for k in FILTER_KEYS if k in h), '')
        shape = tuple(int(s) for s in hdu.shape)
        details = header_details(headers)
    return {
        'wavelength_nm': wavelength,
        'wavelength_source': source,
        'filter': filter_name,
        'shape': shape,
        'header': details,
    }


def load_image(path, dtype=DTYPE):
    """Load the first 2-D plane of the first image HDU as a writable, native
    ``dtype`` array. Only that plane is read from disk, even for large cubes."""
    with fits.open(path, memmap=True) as hdul:
        hdu = _image_hdu(hdul)
        index = (0,) * (len(hdu.shape) - 2) + (slice(None), slice(None))
        try:
            raw = hdu.section[index]          # lazy: reads (and scales) just this plane
        except (AttributeError, TypeError):
            raw = hdu.data[index]
        # Copy into native byte order / dtype; detaches from the memmap.
        data = np.array(raw, dtype=dtype)
        del raw
    np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return data


# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------

def wavelength_to_rgb(nm):
    """Approximate RGB (0-1, max component 1) of a visible wavelength (380-750 nm)."""
    nm = float(np.clip(nm, 380, 750))
    if nm < 440:
        r, g, b = -(nm - 440) / (440 - 380), 0.0, 1.0
    elif nm < 490:
        r, g, b = 0.0, (nm - 440) / (490 - 440), 1.0
    elif nm < 510:
        r, g, b = 0.0, 1.0, -(nm - 510) / (510 - 490)
    elif nm < 580:
        r, g, b = (nm - 510) / (580 - 510), 1.0, 0.0
    elif nm < 645:
        r, g, b = 1.0, -(nm - 645) / (645 - 580), 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    peak = max(r, g, b) or 1.0
    return r / peak, g / peak, b / peak


def rgb_to_hex(rgb):
    return '#' + ''.join(f'{int(round(np.clip(c, 0, 1) * 255)):02x}' for c in rgb)


def hex_to_rgb(value):
    value = value.lstrip('#')
    return tuple(int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


VISIBLE_RANGE_NM = (380.0, 750.0)
# When filters are outside the visible range (or spread over several bands),
# map them in order of wavelength onto this blue -> red span ("chromatic ordering").
CHROMATIC_SPAN_NM = (440.0, 650.0)


def default_colors(wavelengths):
    """Pick a default hex colour for each file from its wavelength (None if unknown).

    * All known wavelengths visible   -> true colour of that wavelength.
    * Otherwise                       -> chromatic ordering: log-wavelength mapped
                                         from blue (shortest) to red (longest).
    * No wavelengths known at all     -> upload order is used (first = bluest).
    * Some unknown                    -> white for the unknown ones.
    """
    n = len(wavelengths)
    if n == 0:
        return []
    if n == 1:
        return ['#ffffff']

    known = [w for w in wavelengths if w]
    if not known:
        positions = [i / (n - 1) for i in range(n)]
        return [rgb_to_hex(wavelength_to_rgb(_span(p))) for p in positions]

    lo, hi = VISIBLE_RANGE_NM
    if all(lo <= w <= hi for w in known) and len(set(known)) > 1:
        return [rgb_to_hex(wavelength_to_rgb(w)) if w else '#ffffff' for w in wavelengths]

    logs = np.log10(known)
    log_min, log_max = logs.min(), logs.max()
    colors = []
    for w in wavelengths:
        if not w:
            colors.append('#ffffff')
        elif log_max == log_min:
            colors.append('#ffffff')
        else:
            p = (np.log10(w) - log_min) / (log_max - log_min)
            colors.append(rgb_to_hex(wavelength_to_rgb(_span(p))))
    return colors


def _span(p):
    a, b = CHROMATIC_SPAN_NM
    return a + p * (b - a)


# ---------------------------------------------------------------------------
# Stacking
# ---------------------------------------------------------------------------

def _percentiles(img, pcts):
    """Percentiles of `img`, estimated from a strided sample when it is large."""
    flat = img.reshape(-1)
    if PERCENTILE_SAMPLE and flat.size > PERCENTILE_SAMPLE:
        flat = flat[::flat.size // PERCENTILE_SAMPLE]
    return np.percentile(flat, pcts)


def normalize(img, low_pct=0.5, high_pct=99.5):
    """Background-subtract and scale so the high percentile maps to 1 (values above 1 kept).

    Works IN PLACE on a float array and returns it.
    """
    lo, hi = _percentiles(img, [low_pct, high_pct])
    if hi <= lo:
        hi = lo + 1.0
    img -= float(lo)
    img *= float(1.0 / (hi - lo))
    np.maximum(img, 0, out=img)
    return img


def apply_stretch(img, stretch):
    """Apply a display stretch and clip to 0-1. Works IN PLACE and returns `img`."""
    np.maximum(img, 0, out=img)
    if stretch == 'sqrt':
        np.sqrt(img, out=img)
    elif stretch == 'asinh':
        a = 10.0
        img *= a
        np.arcsinh(img, out=img)
        img *= float(1.0 / np.arcsinh(a))
    elif stretch == 'log':
        a = 1000.0
        img *= a
        np.log1p(img, out=img)
        img *= float(1.0 / np.log1p(a))
    np.minimum(img, 1, out=img)
    return img


def stack(paths, colors, weights, *, monochrome=False, algorithm='linear',
          stretch='asinh', normalize_inputs=True, smoothing=0.0,
          lupton_q=8.0, lupton_stretch=0.5, lupton_minimum=0.0):
    """Stack FITS images into an 8-bit RGB array (H x W x 3, display orientation).

    colors   : list of (r, g, b) floats in 0-1, one per file (ignored when monochrome)
    weights  : list of non-negative floats, one per file (0 excludes a file)
    Returns (rgb_uint8, warnings).

    Images are loaded one at a time and added straight into per-channel
    accumulators, so memory does not grow with the number of files.
    """
    warnings = []
    use = [i for i, w in enumerate(weights) if w > 0]
    if not use:
        raise ValueError('All weights are zero - give at least one file a weight above 0.')

    w = np.array([weights[i] for i in use], dtype=np.float64)

    # Per-file, per-channel coefficients, computed up front so each image can
    # be folded into the accumulators and discarded immediately.
    if monochrome:
        coeffs = (w / w.sum())[:, None]                            # (n, 1)
    else:
        c = np.array([colors[i] for i in use], dtype=np.float64)  # (n, 3)
        contribution = (w[:, None] * c).sum(axis=0)                # total weight per channel
        scale = contribution.max()
        if scale <= 0:
            raise ValueError('All selected colours are black - pick at least one non-black colour.')
        coeffs = w[:, None] * c / scale                            # (n, 3)
    n_ch = coeffs.shape[1]

    acc = tmp = ref_shape = None
    for k, i in enumerate(use):
        img = load_image(paths[i])
        if ref_shape is None:
            ref_shape = img.shape
            acc = np.zeros((n_ch,) + ref_shape, dtype=DTYPE)
            tmp = np.empty(ref_shape, dtype=DTYPE)
        elif img.shape != ref_shape:
            warnings.append(f'File {i + 1} was {img.shape[1]}x{img.shape[0]} and was resized to '
                            f'{ref_shape[1]}x{ref_shape[0]} (images are not aligned/registered).')
            img = cv.resize(img, (ref_shape[1], ref_shape[0]), interpolation=cv.INTER_AREA)

        if normalize_inputs:
            normalize(img)
        else:
            np.maximum(img, 0, out=img)

        for ch in range(n_ch):
            coef = coeffs[k, ch]
            if coef == 0:
                continue
            np.multiply(img, DTYPE(coef), out=tmp)
            acc[ch] += tmp
        del img

    if smoothing > 0:
        for ch in range(n_ch):
            gaussian_filter(acc[ch], sigma=smoothing, output=tmp)
            acc[ch] = tmp
    del tmp

    # FITS row 0 is the bottom of the image; flip for display (via views, no copies).
    if algorithm == 'lupton':
        planes = [acc[0]] * 3 if monochrome else [acc[0], acc[1], acc[2]]
        rgb = make_lupton_rgb(*(p[::-1] for p in planes),
                              minimum=lupton_minimum, stretch=lupton_stretch, Q=lupton_q)
        rgb = np.ascontiguousarray(rgb)
    else:
        rgb = np.empty(ref_shape + (3,), dtype=np.uint8)
        for ch in range(n_ch):
            plane = apply_stretch(acc[ch], stretch)
            plane *= 255
            np.rint(plane, out=plane)
            if monochrome:
                rgb[...] = plane[::-1, :, None]
            else:
                rgb[..., ch] = plane[::-1]

    return rgb, warnings


def save_png(rgb, path):
    cv.imwrite(path, cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
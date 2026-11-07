# Image stacker
- Web app that stacks any number of `.fits` files into a single colour (or monochrome) image
- Upload the files, then tune the stack on the settings page and re-stack as often as you like; the result is shown next to the settings and can be downloaded as a PNG
- Install dependencies with `pip install -r requirements.txt` and run with `python app.py` (or `gunicorn app:app`)

### Features
- **Any number of files** (1 or more). Files that can't be read are skipped with a message.
- **Automatic colours from wavelength / frequency.** The app looks in each file's header for
  - a wavelength (`WAVELEN`, `WAVELNTH`, `LAMBDA`, `PHOTPLAM`, ...), or
  - a frequency (`FREQ`, `RESTFRQ`, `OBSFREQ`, ...), or
  - a spectral WCS axis (`CTYPEn = WAVE/FREQ` with `CRVALn`), or
  - a filter name (`FILTER`, `FILTNAM1`, ...) such as `B`, `V`, `r`, `Ha`, `OIII`, `F606W` (HST) or `F444W` (JWST).

  If every wavelength is in the visible range, each file gets the true colour of its wavelength. Otherwise files are
  coloured by *chromatic ordering*: shortest wavelength → blue, longest → red (log-spaced). If no wavelength is found in
  any file, upload order is used (first = blue).
- **Manual colours** per file with a colour picker (and an "auto" button to go back to the wavelength colour).
- **Monochrome** output (weighted mean of all files, colours ignored).
- **Per-file weights** (0 excludes a file).
- **Stacking algorithms**
  - *Weighted mean* with a choice of linear / sqrt / asinh / log stretch
  - *Lupton* (`astropy.visualization.make_lupton_rgb`) with adjustable Q, stretch and minimum
- Optional per-file percentile normalisation and Gaussian smoothing.

### Notes
- Images are assumed to be aligned already (same pixel grid). Files with a different size are resized to the first
  file's size with a warning; this does not register them.
- For data cubes, the first 2-D plane is used.

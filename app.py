import json
import os
import re
import shutil
import time
import uuid

from flask import Flask, request, render_template, redirect, url_for, abort
from werkzeug.utils import secure_filename

import stacking

app = Flask(__name__)

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
PROCESSED_FOLDER = os.path.join(BASE_DIR, 'static', 'processed')
ALLOWED_EXTENSIONS = {'fits', 'fit', 'fts'}
JOB_MAX_AGE_SECONDS = 24 * 3600

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PROCESSED_FOLDER'] = PROCESSED_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

DEFAULT_SETTINGS = {
    'mode': 'color',            # 'color' | 'monochrome'
    'algorithm': 'linear',      # 'linear' (weighted mean) | 'lupton'
    'stretch': 'asinh',         # linear only: linear | sqrt | asinh | log
    'normalize': True,
    'smoothing': 0.0,
    'lupton_q': 8.0,
    'lupton_stretch': 0.5,
    'lupton_minimum': 0.0,
}


# HELPERS
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def job_dir(job_id):
    if not re.fullmatch(r'[0-9a-f]{32}', job_id or ''):
        abort(404)
    path = os.path.join(UPLOAD_FOLDER, job_id)
    if not os.path.isdir(path):
        abort(404)
    return path


def load_job(job_id):
    with open(os.path.join(job_dir(job_id), 'job.json')) as f:
        return json.load(f)


def save_job(job_id, job):
    with open(os.path.join(job_dir(job_id), 'job.json'), 'w') as f:
        json.dump(job, f, indent=2)


def cleanup_old_jobs():
    cutoff = time.time() - JOB_MAX_AGE_SECONDS
    for name in os.listdir(UPLOAD_FOLDER):
        path = os.path.join(UPLOAD_FOLDER, name)
        if os.path.isdir(path) and os.path.getmtime(path) < cutoff:
            shutil.rmtree(path, ignore_errors=True)
            try:
                os.remove(os.path.join(PROCESSED_FOLDER, f'{name}.png'))
            except OSError:
                pass


def _float(form, key, default, lo=None, hi=None):
    try:
        value = float(form.get(key, default))
    except (TypeError, ValueError):
        value = default
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return value


SUMMARY_LABELS = ['Object', 'Telescope', 'Instrument']


def common_details(files):
    """Header values (e.g. object, telescope) shared by every file, for the page summary."""
    summary = []
    for label in SUMMARY_LABELS:
        values = {dict(map(tuple, f.get('header', []))).get(label) for f in files}
        if len(values) == 1 and None not in values:
            summary.append((label, values.pop()))
    return summary


def render_job(job_id, job, image_url=None, errors=None, warnings=None):
    return render_template('stack.html', job_id=job_id, files=job['files'],
                           settings=job['settings'], image_url=image_url,
                           summary=common_details(job['files']),
                           errors=errors or [], warnings=warnings or [])


# THE WEBPAGES
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    files = [f for f in request.files.getlist('files[]') if f and allowed_file(f.filename)]
    if not files:
        return render_template('index.html', error='Please choose at least one .fits file.')

    cleanup_old_jobs()
    job_id = uuid.uuid4().hex
    folder = os.path.join(UPLOAD_FOLDER, job_id)
    os.makedirs(folder)

    entries, errors = [], []
    for i, file in enumerate(files):
        name = secure_filename(file.filename) or f'file{i}.fits'
        path = os.path.join(folder, f'{i:02d}_{name}')
        file.save(path)
        try:
            info = stacking.read_fits_info(path)
        except Exception as e:  # unreadable / not an image
            errors.append(f'{file.filename}: could not be read ({e}); skipped.')
            os.remove(path)
            continue
        info.update({'name': file.filename, 'path': os.path.basename(path), 'weight': 1.0})
        entries.append(info)

    if not entries:
        shutil.rmtree(folder, ignore_errors=True)
        return render_template('index.html', error=' '.join(errors) or 'No usable files.')

    for entry, color in zip(entries, stacking.default_colors([e['wavelength_nm'] for e in entries])):
        entry['auto_color'] = color
        entry['color'] = color

    job = {'files': entries, 'settings': dict(DEFAULT_SETTINGS), 'upload_errors': errors}
    save_job(job_id, job)
    return redirect(url_for('configure', job_id=job_id))


@app.route('/job/<job_id>')
def configure(job_id):
    job = load_job(job_id)
    image_url = None
    if os.path.exists(os.path.join(PROCESSED_FOLDER, f'{job_id}.png')):
        image_url = url_for('static', filename=f'processed/{job_id}.png', v=job.get('version', 0))
    return render_job(job_id, job, image_url=image_url, errors=job.get('upload_errors'))


@app.route('/job/<job_id>/stack', methods=['POST'])
def stack_job(job_id):
    folder = job_dir(job_id)
    job = load_job(job_id)
    form = request.form

    for i, entry in enumerate(job['files']):
        color = form.get(f'color_{i}', entry['color'])
        if re.fullmatch(r'#[0-9a-fA-F]{6}', color):
            entry['color'] = color.lower()
        entry['weight'] = _float(form, f'weight_{i}', entry['weight'], lo=0.0, hi=100.0)

    s = job['settings']
    s['mode'] = 'monochrome' if form.get('mode') == 'monochrome' else 'color'
    s['algorithm'] = 'lupton' if form.get('algorithm') == 'lupton' else 'linear'
    s['stretch'] = form.get('stretch') if form.get('stretch') in ('linear', 'sqrt', 'asinh', 'log') else 'asinh'
    s['normalize'] = form.get('normalize') == 'on'
    s['smoothing'] = _float(form, 'smoothing', 0.0, lo=0.0, hi=20.0)
    s['lupton_q'] = _float(form, 'lupton_q', 8.0, lo=0.0, hi=100.0)
    s['lupton_stretch'] = _float(form, 'lupton_stretch', 0.5, lo=1e-4, hi=100.0)
    s['lupton_minimum'] = _float(form, 'lupton_minimum', 0.0)
    job['upload_errors'] = []

    try:
        rgb, warnings = stacking.stack(
            [os.path.join(folder, e['path']) for e in job['files']],
            [stacking.hex_to_rgb(e['color']) for e in job['files']],
            [e['weight'] for e in job['files']],
            monochrome=s['mode'] == 'monochrome',
            algorithm=s['algorithm'],
            stretch=s['stretch'],
            normalize_inputs=s['normalize'],
            smoothing=s['smoothing'],
            lupton_q=s['lupton_q'],
            lupton_stretch=s['lupton_stretch'],
            lupton_minimum=s['lupton_minimum'],
        )
    except ValueError as e:
        save_job(job_id, job)
        return render_job(job_id, job, errors=[str(e)])

    stacking.save_png(rgb, os.path.join(PROCESSED_FOLDER, f'{job_id}.png'))
    job['version'] = job.get('version', 0) + 1
    save_job(job_id, job)
    image_url = url_for('static', filename=f'processed/{job_id}.png', v=job['version'])
    return render_job(job_id, job, image_url=image_url, warnings=warnings)


if __name__ == '__main__':
    app.run()

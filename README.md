# DATA.VIZ

A lightweight Flask web app for uploading a dataset and generating interactive or static charts in the browser, with optional machine-learning overlays (regression trendline, best-point detection, cluster centers).

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Flask](https://img.shields.io/badge/flask-3.x-black)
![License](https://img.shields.io/badge/license-MIT-green)

## Features

- **Multi-format upload** — CSV, Excel (`.xlsx`/`.xls`), JSON
- **Three plotting backends** — Matplotlib, Seaborn, Plotly (interactive)
- **Six chart types** — Scatter, Line, Bar, Histogram, Box, Heatmap (correlation)
- **Grouping** — optional hue/color-by column across all chart types
- **ML insights** — linear regression trendline, best-point (max/min) highlighting, KMeans cluster centers
- **Dataset summary** — row/column counts, dtype badges, `df.info()`, first-5-rows preview
- **Upload history** — reuse a recently uploaded file without re-uploading (session-scoped)
- **Download** — export Matplotlib/Seaborn charts as PNG; Plotly charts export via their built-in toolbar
- **Dark mode** — persisted via `localStorage`
- **Security** — CSRF protection, path-traversal-safe file handling, upload size cap, per-file unique storage names

## Project structure

```
Data Visualization Tool/
├── app.py                 # Flask app: routes, plotting, ML overlays
├── requirements.txt
├── static/
│   ├── css/style.css
│   └── uploads/           # uploaded datasets (auto-cleaned after 24h)
└── templates/
    └── index.html
```

## Requirements

- Python 3.9+
- See `requirements.txt` for Python packages (Flask, Flask-WTF, pandas, matplotlib, seaborn, plotly, scikit-learn, numpy, openpyxl)

## Setup

```bash
# 1. Clone / unzip the project, then move into it
cd "Data Visualization Tool"

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Recommended) set a real secret key for CSRF/session signing
export SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"

# 5. Run the app
python app.py
```

The app starts at `http://127.0.0.1:5000` by default.

## Configuration

All configuration is via environment variables — no code changes needed.

| Variable      | Default     | Description                              |
|---------------|-------------|-------------------------------------------|
| `SECRET_KEY`  | dev key     | Flask session/CSRF signing key — **set this in any real deployment** |
| `FLASK_DEBUG` | `0`         | Set to `1` to enable debug mode (dev only) |
| `FLASK_HOST`  | `127.0.0.1` | Bind address                              |
| `FLASK_PORT`  | `5000`      | Bind port                                 |

## Usage

1. **Upload** a `.csv`, `.xlsx`, `.xls`, or `.json` file (max 20 MB), or pick a recently uploaded file from the history dropdown.
2. **Configure** — choose X/Y axes, an optional group-by column, a plot type, a rendering library, and (for Scatter/Line) an ML insight mode.
3. **Generate** — view the chart inline; download it (Matplotlib/Seaborn) or use the Plotly toolbar to export.

### ML insight modes

| Mode              | What it does                                                        |
|-------------------|-----------------------------------------------------------------------|
| Trendline          | Fits a linear regression line and reports R²                        |
| Best point (max Y) | Highlights the row with the highest Y value                         |
| Best point (min Y) | Highlights the row with the lowest Y value                          |
| Best cluster       | Runs KMeans (k≤3) and highlights the centroid of the largest cluster |

Requires numeric X and Y columns with at least 3 valid (non-null) rows; only available for Scatter and Line plots.

## Deployment notes

This app ships configured for local development. For production:

- Set `SECRET_KEY` to a strong random value (never the dev default).
- Run behind a production WSGI server (e.g. `gunicorn app:app`) rather than `app.run()`.
- Put it behind a reverse proxy (nginx/Caddy) with HTTPS.
- Consider external storage (S3, etc.) instead of local `static/uploads/` if running multiple instances, since uploads are currently local-disk and per-instance.
- The 24-hour upload auto-cleanup runs on each request; for high traffic, move this to a scheduled job instead.

## Known limitations

- Uploads are stored per-instance on local disk; not suitable for multi-instance/horizontal scaling without a shared or object-store backend.
- Upload history is session-based (cookie), not tied to a user account — clearing cookies clears history.
- Heatmap mode uses only numeric columns; non-numeric columns are silently excluded from the correlation matrix.

## License

MIT — see [LICENSE](LICENSE).

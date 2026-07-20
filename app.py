import os
import io
import time
import uuid
import base64
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from flask import Flask, render_template, request, flash, session
from flask_wtf import CSRFProtect
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-only-change-me')
csrf = CSRFProtect(app)

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024  # 20 MB upload cap
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXT = {'.csv', '.xlsx', '.xls', '.json'}
ALLOWED_PLOTS = {"Scatter", "Line", "Bar", "Histogram", "Box", "Heatmap"}
ALLOWED_LIBS = {"Matplotlib", "Seaborn", "Plotly"}
ALLOWED_ML_MODES = {"", "trendline", "best_max", "best_min", "cluster_center"}
FILE_TTL_SECONDS = 24 * 60 * 60  # cleanup uploads older than this
HISTORY_LIMIT = 5

def cleanup_old_uploads():
    now = time.time()
    folder = app.config['UPLOAD_FOLDER']
    try:
        for name in os.listdir(folder):
            path = os.path.join(folder, name)
            if os.path.isfile(path) and now - os.path.getmtime(path) > FILE_TTL_SECONDS:
                os.remove(path)
    except OSError:
        pass

def safe_filepath(filename):
    """Resolve filename to path strictly inside UPLOAD_FOLDER. Blocks traversal."""
    safe_name = secure_filename(filename or "")
    if not safe_name:
        return None
    full = os.path.abspath(os.path.join(app.config['UPLOAD_FOLDER'], safe_name))
    base = os.path.abspath(app.config['UPLOAD_FOLDER'])
    if not full.startswith(base + os.sep):
        return None
    return full

def load_dataframe(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.csv':
        return pd.read_csv(filepath)
    elif ext in ('.xlsx', '.xls'):
        return pd.read_excel(filepath)
    elif ext == '.json':
        return pd.read_json(filepath)
    raise ValueError(f"Unsupported file type: {ext}")

def get_dataset_info(df):
    buffer = io.StringIO()
    df.info(buf=buffer)
    return buffer.getvalue()

def get_column_types(df):
    """Returns [{'name':..., 'kind':'numeric'|'text'|'date'|'bool'}] for badges."""
    out = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            kind = "bool"
        elif pd.api.types.is_numeric_dtype(s):
            kind = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(s):
            kind = "date"
        else:
            kind = "text"
        out.append({"name": col, "kind": kind})
    return out

def remember_upload(unique_name, original_name):
    history = session.get('upload_history', [])
    history = [h for h in history if h['filename'] != unique_name]
    history.insert(0, {"filename": unique_name, "label": original_name})
    session['upload_history'] = history[:HISTORY_LIMIT]

def get_upload_history():
    history = session.get('upload_history', [])
    valid = []
    for h in history:
        if safe_filepath(h.get('filename', '')) and os.path.isfile(safe_filepath(h['filename'])):
            valid.append(h)
    if len(valid) != len(history):
        session['upload_history'] = valid
    return valid

def compute_ml_overlay(df, x, y, ml_mode):
    """Returns a dict describing what to draw, or None if not applicable/valid."""
    if not ml_mode or ml_mode not in ALLOWED_ML_MODES:
        return None
    if x not in df.columns or not y or y not in df.columns:
        return None
    sub = df[[x, y]].dropna()
    if not pd.api.types.is_numeric_dtype(sub[x]) or not pd.api.types.is_numeric_dtype(sub[y]):
        return None
    if len(sub) < 3:
        return None

    if ml_mode == "trendline":
        X = sub[[x]].values
        yv = sub[y].values
        model = LinearRegression().fit(X, yv)
        x_line = np.linspace(sub[x].min(), sub[x].max(), 100)
        y_line = model.predict(x_line.reshape(-1, 1))
        r2 = model.score(X, yv)
        return {"type": "trendline", "x": x_line, "y": y_line, "r2": r2}

    if ml_mode in ("best_max", "best_min"):
        idx = sub[y].idxmax() if ml_mode == "best_max" else sub[y].idxmin()
        return {"type": ml_mode, "x": sub.loc[idx, x], "y": sub.loc[idx, y]}

    if ml_mode == "cluster_center":
        k = min(3, len(sub))
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(sub[[x, y]].values)
        sizes = np.bincount(km.labels_)
        best_cluster = int(np.argmax(sizes))
        centers = km.cluster_centers_
        return {"type": "cluster_center", "centers": centers, "best_idx": best_cluster}

    return None

def generate_plot(df, x, y, plot_type, library, hue=None, ml_mode=None):
    if plot_type not in ALLOWED_PLOTS:
        return f"<p style='color:red;'>Invalid plot type: {plot_type}</p>"
    if library not in ALLOWED_LIBS:
        return f"<p style='color:red;'>Invalid library: {library}</p>"
    hue = hue if hue and hue in df.columns and hue not in (x, y) else None
    overlay = compute_ml_overlay(df, x, y, ml_mode) if plot_type in ("Scatter", "Line") else None
    try:
        if library in ("Matplotlib", "Seaborn"):
            plt.figure(figsize=(8, 5))

            if library == "Matplotlib":
                if plot_type == "Scatter":
                    if hue:
                        for val, grp in df.groupby(hue):
                            plt.scatter(grp[x], grp[y], label=str(val))
                        plt.legend(title=hue)
                    else:
                        plt.scatter(df[x], df[y])
                elif plot_type == "Line":
                    plt.plot(df[x], df[y])
                elif plot_type == "Bar":
                    plt.bar(df[x], df[y])
                elif plot_type == "Histogram":
                    plt.hist(df[x].dropna(), bins=30)
                elif plot_type == "Box":
                    df.boxplot(column=y, by=x) if x else df.boxplot(column=y)
                elif plot_type == "Heatmap":
                    corr = df.select_dtypes(include='number').corr()
                    plt.imshow(corr, cmap='coolwarm', aspect='auto')
                    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
                    plt.yticks(range(len(corr.columns)), corr.columns)
                    plt.colorbar()
                plt.title(f"{plot_type} Plot")

            elif library == "Seaborn":
                if plot_type == "Scatter":
                    sns.scatterplot(data=df, x=x, y=y, hue=hue)
                elif plot_type == "Line":
                    sns.lineplot(data=df, x=x, y=y, hue=hue)
                elif plot_type == "Bar":
                    sns.barplot(data=df, x=x, y=y, hue=hue)
                elif plot_type == "Histogram":
                    sns.histplot(data=df, x=x, hue=hue, kde=True)
                elif plot_type == "Box":
                    sns.boxplot(data=df, x=x, y=y, hue=hue)
                elif plot_type == "Heatmap":
                    corr = df.select_dtypes(include='number').corr()
                    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
                plt.title(f"{plot_type} Plot (Seaborn)")

            if plot_type not in ("Heatmap",):
                plt.xlabel(x)
                if plot_type != "Histogram":
                    plt.ylabel(y)

            if overlay:
                if overlay["type"] == "trendline":
                    plt.plot(overlay["x"], overlay["y"], color="#c026d3", linewidth=2,
                              linestyle="--", label=f"Trend (R²={overlay['r2']:.2f})")
                    plt.legend()
                elif overlay["type"] in ("best_max", "best_min"):
                    label = "Best (max)" if overlay["type"] == "best_max" else "Best (min)"
                    plt.scatter([overlay["x"]], [overlay["y"]], color="#22ffcc", s=160,
                                edgecolor="black", zorder=5, marker="*", label=label)
                    plt.legend()
                elif overlay["type"] == "cluster_center":
                    centers = overlay["centers"]
                    best_idx = overlay["best_idx"]
                    for i, c in enumerate(centers):
                        is_best = i == best_idx
                        plt.scatter([c[0]], [c[1]],
                                    color="#22ffcc" if is_best else "#c026d3",
                                    s=180 if is_best else 100, edgecolor="black",
                                    zorder=5, marker="X",
                                    label="Best cluster" if is_best else None)
                    plt.legend()

            buf = io.BytesIO()
            plt.savefig(buf, format="png", bbox_inches="tight")
            plt.close()
            buf.seek(0)

            image_base64 = base64.b64encode(buf.read()).decode("utf-8")
            data_uri = f"data:image/png;base64,{image_base64}"
            return (
                f'<div><img src="{data_uri}" alt="{plot_type} Plot" style="max-width:100%; height:auto;">'
                f'<div style="margin-top:10px;"><a href="{data_uri}" download="{plot_type.lower()}_plot.png" '
                f'class="btn" style="text-decoration:none; display:inline-flex;">'
                f'<i class="fas fa-download"></i> Download PNG</a></div></div>'
            )

        elif library == "Plotly":
            kwargs = {"title": f"{plot_type} Plot"}
            if hue:
                kwargs["color"] = hue
            if plot_type == "Scatter":
                fig = px.scatter(df, x=x, y=y, **kwargs)
            elif plot_type == "Line":
                fig = px.line(df, x=x, y=y, **kwargs)
            elif plot_type == "Bar":
                fig = px.bar(df, x=x, y=y, **kwargs)
            elif plot_type == "Histogram":
                fig = px.histogram(df, x=x, **kwargs)
            elif plot_type == "Box":
                fig = px.box(df, x=x, y=y, **kwargs)
            elif plot_type == "Heatmap":
                corr = df.select_dtypes(include='number').corr()
                fig = px.imshow(corr, text_auto=".2f", title="Heatmap Plot")

            if overlay and plot_type in ("Scatter", "Line"):
                if overlay["type"] == "trendline":
                    fig.add_trace(go.Scatter(
                        x=overlay["x"], y=overlay["y"], mode="lines",
                        name=f"Trend (R²={overlay['r2']:.2f})",
                        line=dict(color="#c026d3", dash="dash", width=3)
                    ))
                elif overlay["type"] in ("best_max", "best_min"):
                    label = "Best (max)" if overlay["type"] == "best_max" else "Best (min)"
                    fig.add_trace(go.Scatter(
                        x=[overlay["x"]], y=[overlay["y"]], mode="markers",
                        name=label,
                        marker=dict(color="#22ffcc", size=16, symbol="star",
                                    line=dict(color="black", width=1))
                    ))
                elif overlay["type"] == "cluster_center":
                    centers = overlay["centers"]
                    best_idx = overlay["best_idx"]
                    for i, c in enumerate(centers):
                        is_best = i == best_idx
                        fig.add_trace(go.Scatter(
                            x=[c[0]], y=[c[1]], mode="markers",
                            name="Best cluster" if is_best else "Cluster center",
                            marker=dict(color="#22ffcc" if is_best else "#c026d3",
                                        size=18 if is_best else 12, symbol="x",
                                        line=dict(color="black", width=1))
                        ))

            return fig.to_html(full_html=False, include_plotlyjs='cdn')

    except Exception as e:
        return f"<p style='color:red;'>Error generating plot: {str(e)}. Make sure axis columns are compatible with this plot type.</p>"

@app.route('/', methods=['GET', 'POST'])
def index():
    cleanup_old_uploads()
    context = {
        'columns': [], 'column_types': [], 'filename': None, 'dataset_info': None, 'dataset_head': None,
        'dataset_rows': None, 'dataset_cols': None,
        'plot_html': None, 'selected_x': None, 'selected_y': None, 'selected_hue': None,
        'selected_plot': 'Scatter', 'selected_lib': 'Matplotlib', 'selected_ml': '',
        'upload_history': get_upload_history()
    }

    if request.method == 'POST':
        if 'file' in request.files and request.files['file'].filename != '':
            file = request.files['file']
            ext = os.path.splitext(file.filename)[1].lower()
            if ext in ALLOWED_EXT:
                unique_name = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
                filepath = safe_filepath(unique_name)
                if filepath is None:
                    flash("Invalid filename.", "error")
                else:
                    file.save(filepath)
                    context['filename'] = unique_name
                    remember_upload(unique_name, file.filename)
                    context['upload_history'] = get_upload_history()
                    flash("Dataset loaded successfully!", "success")
            else:
                flash("Please upload a .csv, .xlsx, .xls, or .json file.", "error")

        filename = context['filename'] or request.form.get('history_file') or request.form.get('filename')
        filepath = safe_filepath(filename)

        if filepath and os.path.isfile(filepath):
            context['filename'] = os.path.basename(filepath)
            try:
                df = load_dataframe(filepath)
                context['columns'] = df.columns.tolist()
                context['column_types'] = get_column_types(df)
                context['dataset_info'] = get_dataset_info(df)
                context['dataset_head'] = df.head().to_html(classes="table", index=False)
                context['dataset_rows'] = df.shape[0]
                context['dataset_cols'] = df.shape[1]

                if 'generate_plot' in request.form:
                    x = request.form.get('x_axis')
                    y = request.form.get('y_axis')
                    hue = request.form.get('hue') or None
                    plot_type = request.form.get('plot_type')
                    library = request.form.get('library')
                    ml_mode = request.form.get('ml_mode') or None
                    if ml_mode not in ALLOWED_ML_MODES:
                        ml_mode = None

                    context['selected_x'] = x
                    context['selected_y'] = y
                    context['selected_hue'] = hue
                    context['selected_plot'] = plot_type
                    context['selected_lib'] = library
                    context['selected_ml'] = ml_mode

                    if x and (y or plot_type in ("Histogram", "Heatmap")):
                        bad_cols = [c for c in (x, y, hue) if c and c not in df.columns]
                        if bad_cols:
                            flash("Selected column no longer in dataset.", "error")
                        else:
                            context['plot_html'] = generate_plot(df, x, y, plot_type, library, hue, ml_mode)

            except Exception as e:
                flash(f"Error reading dataset: {e}", "error")
        elif filename:
            flash("Dataset file not found — please re-upload.", "error")

    return render_template('index.html', **context)

if __name__ == '__main__':
    debug_mode = os.environ.get('FLASK_DEBUG', '0') == '1'
    host = os.environ.get('FLASK_HOST', '127.0.0.1')
    port = int(os.environ.get('FLASK_PORT', '5000'))
    app.run(debug=debug_mode, host=host, port=port)

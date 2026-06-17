# ========== Import Library ==========
from flask import Flask, render_template, request, jsonify, Response, send_file
from flask_cors import CORS

import os
import io
import locale
import csv
import json
import math
import base64
import random

import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

from scipy.stats import zscore, kstest, norm, skew, kurtosis

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ========== Set Random Seed ==========
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
import tensorflow as tf
tf.random.set_seed(SEED)
# =====================================
from reportlab.lib.utils import ImageReader

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
REPORT_FOLDER = "reports"
os.makedirs(REPORT_FOLDER, exist_ok=True)

last_analysis_result = {}

model_path = "bestlstmmodel.h5"
scaler_path = "scaler_y.save"

try:
    model = load_model(model_path)
    scaler_y = joblib.load(scaler_path)
    model_loaded = True
except Exception as e:
    print(f"Model/scaler load error: {e}")
    model = None
    scaler_y = None
    model_loaded = False


# ---------------------- Helper ----------------------
def convert_numpy(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def preprocess_close_series(series):
    series = pd.to_numeric(pd.Series(series), errors='coerce')
    median_value = series.median()
    mean_value = series.mean()
    series.fillna(median_value, inplace=True)
    z_scores = zscore(series)
    outlier_mask = np.abs(z_scores) > 3
    series[outlier_mask] = mean_value
    return series.values.reshape(-1, 1)


def fuzzify_intervals(series, k=12):
    y = series.flatten()
    t = np.arange(1, len(y) + 1)
    t_mean, y_mean = np.mean(t), np.mean(y)
    slope = np.sum((t - t_mean) * (y - y_mean)) / np.sum((t - t_mean) ** 2)
    intercept = y_mean - slope * t_mean
    Ut = intercept + slope * t
    Vt = y / Ut * 100

    medianv = np.median(Vt)
    P = Vt[Vt <= medianv]
    Q = Vt[Vt > medianv]
    Pd = np.abs(np.diff(P))
    Qd = np.abs(np.diff(Q))

    Pv = Pd.mean() if len(Pd) > 0 else 0.01
    Qv = Qd.mean() if len(Qd) > 0 else 0.01
    e = Pv / Qv
    e_floor = math.floor(e)
    theta = 10 ** e_floor * (Pv / Qv)

    U_min, U_max = np.min(y) - theta, np.max(y) + theta
    boundaries = np.linspace(U_min, U_max, k + 1)
    intervals = [(boundaries[i], boundaries[i + 1]) for i in range(k)]

    fuzzified = np.digitize(y, boundaries) - 1
    fuzzified = np.clip(fuzzified, 0, k - 1)
    return fuzzified, intervals


def create_flr(fuzzified_series, lag=1):
    flrs = []
    for i in range(lag, len(fuzzified_series)):
        lhs = tuple(fuzzified_series[i - lag:i])
        rhs = fuzzified_series[i]
        flrs.append((lhs, rhs))
    return flrs


def predict_fuzzy_lstm(series, days=5, window=7):
    fuzzified_data, intervals = fuzzify_intervals(series)
    fuzzy_midpoints = {i: (l + u)/2 for i, (l, u) in enumerate(intervals)}
    flrs = create_flr(fuzzified_data, lag=1)
    rhs = [r for _, r in flrs if r is not None]

    midpoint_values = np.array([fuzzy_midpoints[r] for r in rhs]).reshape(-1, 1)
    from sklearn.preprocessing import MinMaxScaler
    temp_scaler = MinMaxScaler()
    temp_scaler.fit(series)
    y_scaled = temp_scaler.transform(midpoint_values)

    if len(y_scaled) < window:
        raise ValueError("Data terlalu pendek untuk prediksi")

    input_seq = y_scaled[-window:].reshape(1, window, 1)
    preds_scaled = []

    for _ in range(days):
        pred_scaled = model.predict(input_seq, verbose=0)[0, 0]
        preds_scaled.append(pred_scaled)
        input_seq = np.append(input_seq[:, 1:, :], [[[pred_scaled]]], axis=1)

    preds = temp_scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    return preds


def monte_carlo_var(predictions, capital, simulations=5000, confidence=0.95):
    predictions = np.array(predictions).flatten()
    log_returns = np.diff(np.log(predictions))
    t = len(predictions)
    W0 = capital

    mu = np.mean(log_returns)
    sigma = np.std(log_returns)
    ks_stat, ks_pvalue = kstest(log_returns, 'norm', args=(mu, sigma))
    alpha = 1 - confidence
    z_alpha = norm.ppf(alpha)

    if ks_pvalue <= 0.05:
        skewness = skew(log_returns)
        excess_kurt = kurtosis(log_returns, fisher=True)
        z_alpha_cf = (
            z_alpha +
            (1/6)*(z_alpha**2 - 1)*skewness +
            (1/24)*(z_alpha**3 - 3*z_alpha)*excess_kurt -
            (1/36)*(2*z_alpha**3 - 5*z_alpha)*(skewness**2)
        )
    else:
        z_alpha_cf = z_alpha

    simulated_returns = np.random.normal(mu * t, sigma * np.sqrt(t), size=simulations)
    final_capitals = W0 * np.exp(simulated_returns)

    risk_metrics = {
        'var_cf': W0 - np.percentile(final_capitals, (1 - confidence) * 100),
        'expected_return': (np.mean(final_capitals) - W0) / W0 * 100,
        'max_loss': W0 - np.min(final_capitals),
        'max_gain': np.max(final_capitals) - W0,
        'prob_loss': np.sum(final_capitals < W0) / simulations * 100
    }
    return final_capitals.tolist(), risk_metrics['var_cf'], risk_metrics


# ---------------------- ROUTES ----------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", model_loaded=model_loaded)


@app.route("/analyze", methods=["POST"])
def analyze():
    global last_analysis_result

    if not model_loaded:
        return jsonify({"error": "Model belum dimuat", "status": "fail"}), 500

    if "file" not in request.files:
        return jsonify({"error": "File tidak ditemukan", "status": "fail"}), 400

    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"error": "Nama file tidak valid", "status": "fail"}), 400

    try:
        sniffed = csv.Sniffer().sniff(file.stream.read(1024).decode(), delimiters=",;")
        file.stream.seek(0)
        df = pd.read_csv(file, sep=sniffed.delimiter)
        df.columns = [col.strip().capitalize() for col in df.columns]
    except Exception as e:
        return jsonify({"error": f"Gagal membaca CSV: {str(e)}", "status": "fail"}), 400

    if "Close" not in df.columns:
        return jsonify({"error": "File CSV harus memiliki kolom 'Close'", "status": "fail"}), 400

    try:
        capital_raw = request.form.get("capital", "10000").replace(".", "")
        capital = float(capital_raw)
        days = int(request.form.get("prediction-days", 5))
        conf = int(request.form.get("confidence-level", 95))
    except Exception as e:
        return jsonify({"error": f"Input form tidak valid: {str(e)}", "status": "fail"}), 400

    close = df["Close"].values
    if len(close) < 15:
        return jsonify({"error": "Data terlalu sedikit. Minimal 15 baris diperlukan.", "status": "fail"}), 400

    try:
        original_scaled = preprocess_close_series(close)
        pred = predict_fuzzy_lstm(original_scaled, days=days, window=7)
        simulated_capitals, var_value, _ = monte_carlo_var(pred, capital, confidence=conf/100.0)

        # Tentukan tanggal terakhir
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            last_date = df["Date"].dropna().iloc[-1] if not df["Date"].dropna().empty else pd.Timestamp.today()
        else:
            last_date = pd.Timestamp.today()

        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=len(pred), freq='B')
        future_labels = [d.strftime("%d-%m-%Y") for d in future_dates]

        rounded = round(var_value, 2)          
        parts = f"{abs(rounded):,.2f}".split('.') 

        thousand = parts[0].replace(',', '.')
        decimal = parts[1]

        formatted_capital = f"{int(capital):,}".replace(",", ".")
        formatted_var_value = f"-{thousand},{decimal}" if rounded < 0 else f"{thousand},{decimal}"
        last_analysis_result = {
            "capital_amount": formatted_capital,
            "var_amount": formatted_var_value,
            "predicted_data": pred.tolist(),
            "labels": future_labels
        }

    except Exception as e:
        return jsonify({"error": f"Kesalahan saat analisis: {str(e)}", "status": "fail"}), 500

    json_data = {
        "labels": future_labels,
        "predicted_data": pred.tolist(),
        "var_amount": formatted_var_value,
        "capital_amount": formatted_capital,
        "risk_data": simulated_capitals,
        "status": "success"
    }
    return Response(json.dumps(json_data, default=convert_numpy), mimetype="application/json")


from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.charts.barcharts import VerticalBarChart

def format_idr(value):
    return f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")

def to_float(val):
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        # buang titik ribuan, ubah koma jadi titik
        cleaned = val.replace(".", "").replace(",", ".")
        try:
            return float(cleaned)
        except ValueError:
            return 0.0
    return 0.0

@app.route("/download-report", methods=["GET"])
def download_report():
    global last_analysis_result
    if not last_analysis_result:
        return jsonify({"status": "fail", "error": "Belum ada hasil analisis"}), 400

    # gunakan to_float, bukan float()
    capital_amount = to_float(last_analysis_result.get("capital_amount", 0))
    var_amount = to_float(last_analysis_result.get("var_amount", 0))
    labels = last_analysis_result.get("labels", [])
    predictions = last_analysis_result.get("predicted_data", [])
    chart_prediksi = last_analysis_result.get("chart_prediksi", None)
    chart_simulasi = last_analysis_result.get("chart_simulasi", None)

    # Buat PDF di memory
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    # Judul
    elements.append(Paragraph("<b>Laporan Analisis Prediksi Saham</b>", styles["Title"]))
    elements.append(Spacer(1, 12))

    # Info Modal & VaR
    elements.append(Paragraph(f"<b>Modal Investasi:</b> Rp {format_idr(capital_amount)}", styles["Normal"]))
    elements.append(Paragraph(f"<b>Value at Risk (VaR):</b> Rp {format_idr(var_amount)}", styles["Normal"]))
    elements.append(Spacer(1, 12))

    # Tabel Prediksi
    data_table = [["Tanggal", "Harga Prediksi (Rp)"]]
    for label, price in zip(labels, predictions):
        data_table.append([label, f"Rp {format_idr(float(price))}"])

    table = Table(data_table, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#667eea")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("ALIGN", (0,0), (-1,-1), "CENTER"),
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("BOTTOMPADDING", (0,0), (-1,0), 8),
    ]))
    elements.append(table)
    elements.append(Spacer(1, 20))

    # Tambahkan Grafik Prediksi
    if chart_prediksi:
        img_bytes = base64.b64decode(chart_prediksi)
        img_reader = ImageReader(io.BytesIO(img_bytes))  # gunakan ImageReader
        elements.append(Paragraph("<b>Grafik Prediksi Harga Saham</b>", styles["Heading2"]))
        elements.append(Image(img_reader, width=400, height=200))
        elements.append(Spacer(1, 12))

    # Tambahkan Grafik Simulasi Monte Carlo
    if chart_simulasi:
        img_bytes2 = base64.b64decode(chart_simulasi)
        img_reader2 = ImageReader(io.BytesIO(img_bytes2))  # gunakan ImageReader
        elements.append(Paragraph("<b>Distribusi Risiko (Monte Carlo Simulation)</b>", styles["Heading2"]))
        elements.append(Image(img_reader2, width=400, height=200))
        elements.append(Spacer(1, 12))


    # Build PDF
    doc.build(elements)
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="laporan_prediksi_saham.pdf",
        mimetype="application/pdf"
    )
if __name__ == "__main__":
    app.run(debug=True)

import math
from datetime import date
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy.stats import norm

# ---------- Financial calculation helpers ----------
def periods_per_year(frequency_label: str) -> int:
    mapping = {
        "Diaria": 252,
        "Semanal": 52,
        "Mensual": 12,
    }
    if frequency_label not in mapping:
        raise ValueError(f"Periodicidad no soportada: {frequency_label}")
    return mapping[frequency_label]

def annualized_return(prices: pd.Series, periods_per_year_: int) -> float:
    s = prices.dropna()
    if len(s) < 2:
        return np.nan
    initial = float(s.iloc[0])
    final = float(s.iloc[-1])
    n_periods = len(s) - 1
    if initial <= 0 or final <= 0 or n_periods <= 0:
        return np.nan
    return (final / initial) ** (periods_per_year_ / n_periods) - 1.0

def annualized_volatility(returns: pd.Series, periods_per_year_: int) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return np.nan
    return float(r.std(ddof=1) * math.sqrt(periods_per_year_))

def pearson_corr(asset_returns: pd.Series, market_returns: pd.Series) -> float:
    pair = pd.concat([asset_returns, market_returns], axis=1).dropna()
    if len(pair) < 2:
        return np.nan
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))

def beta(asset_returns: pd.Series, market_returns: pd.Series) -> float:
    pair = pd.concat([asset_returns, market_returns], axis=1).dropna()
    if len(pair) < 2:
        return np.nan
    market_var = float(pair.iloc[:, 1].var(ddof=1))
    if market_var == 0:
        return np.nan
    cov = float(pair.iloc[:, 0].cov(pair.iloc[:, 1]))
    return cov / market_var

def sharpe_ratio(asset_ann_return: float, rf_annual: float, ann_vol: float) -> float:
    if ann_vol is None or np.isnan(ann_vol) or ann_vol == 0:
        return np.nan
    return (asset_ann_return - rf_annual) / ann_vol

def treynor_ratio(asset_ann_return: float, rf_annual: float, beta_: float) -> float:
    if beta_ is None or np.isnan(beta_) or abs(beta_) < 1e-12:
        return np.nan
    return (asset_ann_return - rf_annual) / beta_

def capm_return(rf_annual: float, beta_: float, market_ann_return: float) -> float:
    if any(np.isnan(x) for x in [rf_annual, beta_, market_ann_return]):
        return np.nan
    return rf_annual + beta_ * (market_ann_return - rf_annual)

def jensen_alpha(asset_ann_return: float, capm_expected_return: float) -> float:
    if any(np.isnan(x) for x in [asset_ann_return, capm_expected_return]):
        return np.nan
    return asset_ann_return - capm_expected_return

def value_at_risk_parametric(
    returns: pd.Series,
    capital: float,
    confidence: float = 0.95,
    horizon_periods: int = 1,
):
    r = returns.dropna()
    if len(r) < 2:
        return {"z": np.nan, "var_pct": np.nan, "var_money": np.nan}

    alpha = 1.0 - confidence
    z = float(norm.ppf(alpha))  # negative left-tail z
    mu = float(r.mean())
    sigma = float(r.std(ddof=1))

    horizon_mu = mu * horizon_periods
    horizon_sigma = sigma * math.sqrt(horizon_periods)
    quantile_return = horizon_mu + z * horizon_sigma

    var_pct = max(0.0, -quantile_return)
    var_money = float(capital) * var_pct

    return {
        "z": z,
        "var_pct": var_pct,
        "var_money": var_money,
        "quantile_return": quantile_return,
    }


st.set_page_config(
    page_title="Asset Metrics | Fintech Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Fintech theme ----------
st.markdown(
    """
    <style>
    html, body, [class*="css"]  {
        font-family: Arial, sans-serif;
    }
    .stApp {
        background: #05080F;
        color: #FFFFFF;
    }
    [data-testid="stSidebar"] {
        background: #071426;
        border-right: 1px solid #123B73;
    }
    h1, h2, h3, h4, h5, h6, p, label, div, span {
        color: #FFFFFF;
    }
    .metric-card {
        background: linear-gradient(145deg, #071426 0%, #0A2342 100%);
        border: 1px solid #174A8B;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 10px;
        min-height: 112px;
    }
    .metric-label {
        color: #8FB9F2;
        font-size: 0.82rem;
        margin-bottom: 6px;
    }
    .metric-value {
        color: #FFFFFF;
        font-size: 1.55rem;
        font-weight: 700;
    }
    .metric-sub {
        color: #9AA8B8;
        font-size: 0.76rem;
        margin-top: 4px;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #174A8B;
        border-radius: 10px;
    }
    .stButton>button {
        background-color: #0B5ED7;
        color: white;
        border: 1px solid #2A7FFF;
        border-radius: 8px;
        font-weight: 700;
    }
    .stButton>button:hover {
        background-color: #164F9E;
        color: white;
        border-color: #5AA0FF;
    }
    .small-note {
        color: #9AA8B8;
        font-size: 0.80rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PERIOD_MAP = {
    "5 días": "5d",
    "3 meses": "3mo",
    "6 meses": "6mo",
    "YTD": "ytd",
    "12 meses": "1y",
    "1 año": "1y",
    "5 años": "5y",
}
INTERVAL_MAP = {
    "Diaria": "1d",
    "Semanal": "1wk",
    "Mensual": "1mo",
}

# Risk-free defaults. Rates can be manually overridden.
# Yahoo symbols are used as market proxies when available; not all markets publish
# a clean sovereign yield ticker on Yahoo. Therefore manual override is always available.
RF_SYMBOLS = {
    "Estados Unidos": "^IRX",   # 13-week Treasury Bill yield, quoted in %
    "México": None,
    "Canadá": None,
    "Reino Unido": None,
    "Zona Euro": None,
    "Japón": None,
    "Otro / Manual": None,
}

def _safe_float(x, default=np.nan):
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default

@st.cache_data(ttl=3600, show_spinner=False)
def download_prices(tickers: Tuple[str, ...], benchmark: str, period: str, interval: str) -> pd.DataFrame:
    symbols = list(dict.fromkeys([*tickers, benchmark]))
    data = yf.download(
        tickers=symbols,
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    if data is None or len(data) == 0:
        return pd.DataFrame()

    # Prefer adjusted close when Yahoo provides it; fall back to close.
    if isinstance(data.columns, pd.MultiIndex):
        level0 = list(data.columns.get_level_values(0).unique())
        field = "Adj Close" if "Adj Close" in level0 else "Close"
        px_df = data[field].copy()
    else:
        field = "Adj Close" if "Adj Close" in data.columns else "Close"
        px_df = data[[field]].copy()
        px_df.columns = symbols[:1]

    if isinstance(px_df, pd.Series):
        px_df = px_df.to_frame()

    # Normalize columns and retain requested order when possible.
    px_df.columns = [str(c).upper() for c in px_df.columns]
    px_df = px_df.sort_index().dropna(how="all")
    return px_df

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_risk_free_yahoo(symbol: str) -> float:
    if not symbol:
        return np.nan
    df = yf.download(
        symbol,
        period="5d",
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if df is None or len(df) == 0:
        return np.nan
    field = "Adj Close" if "Adj Close" in df.columns else "Close"
    s = df[field].dropna()
    if len(s) == 0:
        return np.nan
    value = float(np.asarray(s.iloc[-1]).squeeze())
    return value / 100.0

def metric_card(label: str, value: str, sub: str = ""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def format_pct(x):
    return "N/D" if pd.isna(x) else f"{x:.2%}"

def format_num(x, digits=3):
    return "N/D" if pd.isna(x) else f"{x:.{digits}f}"

def compute_results(
    prices: pd.DataFrame,
    assets: List[str],
    benchmark: str,
    frequency_label: str,
    rf_annual: float,
    capital: float,
    confidence: float,
    var_horizon: int,
):
    ppy = periods_per_year(frequency_label)
    rets = prices.pct_change(fill_method=None).dropna(how="all")
    rows = []

    if benchmark not in rets.columns:
        raise ValueError(f"No se encontraron retornos suficientes para el benchmark {benchmark}.")

    market_ret = rets[benchmark].dropna()
    market_ann = annualized_return(prices[benchmark].dropna(), ppy)

    for ticker in assets:
        if ticker not in prices.columns:
            rows.append({"Activo": ticker, "Error": "Sin datos"})
            continue

        pair = rets[[ticker, benchmark]].dropna()
        asset_prices = prices[ticker].dropna()

        if len(pair) < 3 or len(asset_prices) < 2:
            rows.append({"Activo": ticker, "Error": "Datos insuficientes"})
            continue

        ann_ret = annualized_return(asset_prices, ppy)
        ann_vol = annualized_volatility(pair[ticker], ppy)
        b = beta(pair[ticker], pair[benchmark])
        corr = pearson_corr(pair[ticker], pair[benchmark])
        capm = capm_return(rf_annual, b, market_ann)
        alpha = jensen_alpha(ann_ret, capm)
        sharpe = sharpe_ratio(ann_ret, rf_annual, ann_vol)
        treynor = treynor_ratio(ann_ret, rf_annual, b)
        var = value_at_risk_parametric(
            returns=pair[ticker],
            capital=capital,
            confidence=confidence,
            horizon_periods=var_horizon,
        )

        rows.append({
            "Activo": ticker,
            "Rentabilidad anualizada": ann_ret,
            "Volatilidad anualizada": ann_vol,
            "Sharpe": sharpe,
            "Correlación Pearson": corr,
            "Beta": b,
            "Treynor": treynor,
            "CAPM": capm,
            "Alpha": alpha,
            "Tasa libre de riesgo": rf_annual,
            "Capital": capital,
            "Nivel significancia": 1-confidence,
            "Valor z": var["z"],
            "VaR": var["var_money"],
            "VaR %": var["var_pct"],
            "Observaciones": len(pair),
        })
    return pd.DataFrame(rows), rets, market_ann

# ---------- Header ----------
st.title("Asset Metrics")
st.caption("Indicadores de desempeño, riesgo y valoración relativa de activos financieros")

with st.sidebar:
    st.header("Configuración")

    n_assets = st.number_input(
        "Número de activos a valuar",
        min_value=1,
        max_value=12,
        value=3,
        step=1,
    )

    default_tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META"]
    assets = []
    for i in range(int(n_assets)):
        default = default_tickers[i] if i < len(default_tickers) else ""
        t = st.text_input(f"Ticker activo {i+1}", value=default, key=f"ticker_{i}").strip().upper()
        if t:
            assets.append(t)

    benchmark = st.text_input("Índice bursátil de referencia", value="^GSPC").strip().upper()

    frequency_label = st.selectbox("Periodicidad de precios", list(INTERVAL_MAP.keys()), index=0)
    analysis_horizon = st.selectbox("Plazo a calcular", list(PERIOD_MAP.keys()), index=6)

    st.divider()
    st.subheader("VaR")
    capital = st.number_input(
        "Monto de capital a invertir",
        min_value=0.0,
        value=1_000_000.0,
        step=10_000.0,
        format="%.2f",
    )
    confidence = st.select_slider(
        "Intervalo de confianza",
        options=[0.90, 0.95, 0.975, 0.99],
        value=0.95,
        format_func=lambda x: f"{x:.1%}",
    )
    var_horizon = st.number_input(
        "Plazo para VaR (periodos)",
        min_value=1,
        max_value=252,
        value=1,
        step=1,
        help="El periodo corresponde a la periodicidad elegida: días, semanas o meses.",
    )

    st.divider()
    st.subheader("Tasa libre de riesgo")
    rf_country = st.selectbox("País / mercado", list(RF_SYMBOLS.keys()), index=0)
    auto_rf = st.checkbox("Intentar obtener tasa automáticamente", value=True)

    detected_rf = np.nan
    if auto_rf and RF_SYMBOLS.get(rf_country):
        detected_rf = fetch_risk_free_yahoo(RF_SYMBOLS[rf_country])

    default_rf_pct = 4.0 if pd.isna(detected_rf) else detected_rf * 100
    rf_pct = st.number_input(
        "Tasa libre de riesgo anual (%)",
        min_value=-10.0,
        max_value=50.0,
        value=float(round(default_rf_pct, 4)),
        step=0.05,
        format="%.4f",
        help="Editable. La tasa debe ser anual y consistente con el mercado analizado.",
    )
    rf_annual = rf_pct / 100.0

    run = st.button("Calcular métricas", use_container_width=True)

st.info(
    "La aplicación usa cierre ajustado cuando está disponible en Yahoo Finance. "
    "Para horizontes muy cortos, una rentabilidad anualizada puede ser estadísticamente inestable."
)

if not run:
    st.markdown(
        """
        ### Qué calcula
        Rentabilidad anualizada, volatilidad anualizada, Sharpe, correlación de Pearson,
        Beta, Treynor, CAPM, Alpha y VaR paramétrico, además de regresión de cada activo
        contra el índice de referencia y matriz de correlaciones.
        """
    )
    st.stop()

if len(assets) == 0:
    st.error("Ingresa al menos un ticker válido.")
    st.stop()

period = PERIOD_MAP[analysis_horizon]
interval = INTERVAL_MAP[frequency_label]

with st.spinner("Descargando precios y calculando métricas..."):
    prices = download_prices(tuple(assets), benchmark, period, interval)

if prices.empty:
    st.error("Yahoo Finance no devolvió precios para la selección indicada.")
    st.stop()

missing = [s for s in [*assets, benchmark] if s not in prices.columns]
if missing:
    st.warning("Sin datos completos para: " + ", ".join(missing))

try:
    results, returns, market_ann = compute_results(
        prices=prices,
        assets=assets,
        benchmark=benchmark,
        frequency_label=frequency_label,
        rf_annual=rf_annual,
        capital=capital,
        confidence=confidence,
        var_horizon=int(var_horizon),
    )
except Exception as e:
    st.error(f"No fue posible completar los cálculos: {e}")
    st.stop()

valid = results[results.get("Error").isna()] if "Error" in results.columns else results.copy()
if valid.empty:
    st.error("No existen observaciones suficientes para calcular las métricas.")
    st.stop()

# ---------- Executive dashboard ----------
st.subheader("Resumen ejecutivo")

best_sharpe = valid.loc[valid["Sharpe"].idxmax()] if valid["Sharpe"].notna().any() else None
highest_ret = valid.loc[valid["Rentabilidad anualizada"].idxmax()] if valid["Rentabilidad anualizada"].notna().any() else None
highest_var = valid.loc[valid["VaR"].idxmax()] if valid["VaR"].notna().any() else None

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("Retorno anualizado del benchmark", format_pct(market_ann), benchmark)
with c2:
    metric_card(
        "Mejor Sharpe",
        "N/D" if best_sharpe is None else format_num(best_sharpe["Sharpe"]),
        "" if best_sharpe is None else str(best_sharpe["Activo"]),
    )
with c3:
    metric_card(
        "Mayor retorno anualizado",
        "N/D" if highest_ret is None else format_pct(highest_ret["Rentabilidad anualizada"]),
        "" if highest_ret is None else str(highest_ret["Activo"]),
    )
with c4:
    metric_card(
        "Mayor VaR monetario",
        "N/D" if highest_var is None else f"${highest_var['VaR']:,.2f}",
        "" if highest_var is None else str(highest_var["Activo"]),
    )

display_cols = [
    "Activo", "Rentabilidad anualizada", "Volatilidad anualizada", "Sharpe",
    "Correlación Pearson", "Beta", "Treynor", "CAPM", "Alpha",
    "Tasa libre de riesgo", "Capital", "Nivel significancia", "Valor z",
    "VaR", "VaR %", "Observaciones"
]
table = results[[c for c in display_cols if c in results.columns]].copy()

pct_cols = [
    "Rentabilidad anualizada", "Volatilidad anualizada", "CAPM", "Alpha",
    "Tasa libre de riesgo", "Nivel significancia", "VaR %"
]
formatters = {c: "{:.2%}" for c in pct_cols if c in table.columns}
formatters.update({
    "Capital": "${:,.2f}",
    "VaR": "${:,.2f}",
    "Sharpe": "{:.3f}",
    "Correlación Pearson": "{:.3f}",
    "Beta": "{:.3f}",
    "Treynor": "{:.3f}",
    "Valor z": "{:.4f}",
})

st.dataframe(
    table.style.format(formatters, na_rep="N/D"),
    use_container_width=True,
    hide_index=True,
)

csv = table.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "Descargar resultados CSV",
    data=csv,
    file_name="asset_metrics_results.csv",
    mime="text/csv",
)

# ---------- Price performance ----------
st.subheader("Desempeño normalizado")
norm_prices = prices[[c for c in [*assets, benchmark] if c in prices.columns]].dropna(how="all")
if not norm_prices.empty:
    normalized = norm_prices / norm_prices.apply(lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan) * 100
    fig = px.line(
        normalized,
        x=normalized.index,
        y=normalized.columns,
        labels={"value": "Índice base 100", "variable": "Activo", "Date": "Fecha"},
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#05080F",
        plot_bgcolor="#05080F",
        legend_title_text="",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------- Correlation ----------
st.subheader("Matriz de correlación")
corr_data = returns[[c for c in [*assets, benchmark] if c in returns.columns]].corr()
fig_corr = px.imshow(
    corr_data,
    text_auto=".2f",
    zmin=-1,
    zmax=1,
    aspect="auto",
    labels=dict(color="Correlación"),
)
fig_corr.update_layout(template="plotly_dark", paper_bgcolor="#05080F")
st.plotly_chart(fig_corr, use_container_width=True)

# ---------- Regression charts ----------
st.subheader(f"Regresión de retornos vs {benchmark}")
st.caption("La pendiente de la regresión equivale a la Beta estimada por covarianza/varianza.")

for ticker in assets:
    if ticker not in returns.columns or benchmark not in returns.columns:
        continue
    pair = returns[[ticker, benchmark]].dropna()
    if len(pair) < 3:
        continue

    x = pair[benchmark].to_numpy()
    y = pair[ticker].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    xline = np.linspace(x.min(), x.max(), 100)
    yline = intercept + slope * xline

    fig_reg = go.Figure()
    fig_reg.add_trace(go.Scatter(
        x=x, y=y, mode="markers",
        name="Observaciones",
        marker=dict(size=7, opacity=0.65),
    ))
    fig_reg.add_trace(go.Scatter(
        x=xline, y=yline, mode="lines",
        name=f"Regresión | β={slope:.3f}",
    ))
    fig_reg.update_layout(
        title=f"{ticker} vs {benchmark}",
        xaxis_title=f"Retorno {benchmark}",
        yaxis_title=f"Retorno {ticker}",
        template="plotly_dark",
        paper_bgcolor="#05080F",
        plot_bgcolor="#05080F",
    )
    st.plotly_chart(fig_reg, use_container_width=True)

# ---------- Methodology ----------
with st.expander("Metodología y fórmulas"):
    st.markdown(
        r"""
        **Rentabilidad anualizada**  
        Se calcula con crecimiento compuesto:
        \[
        R_a=\left(\frac{P_f}{P_i}\right)^{N_{año}/N_{periodos}}-1
        \]

        **Volatilidad anualizada**  
        \[
        \sigma_a=\sigma_p\sqrt{N_{año}}
        \]

        **Sharpe**
        \[
        S=\frac{R_a-R_f}{\sigma_a}
        \]

        **Beta**
        \[
        \beta=\frac{Cov(R_i,R_m)}{Var(R_m)}
        \]

        **Treynor**
        \[
        T=\frac{R_a-R_f}{\beta}
        \]

        **CAPM**
        \[
        E(R_i)=R_f+\beta(E(R_m)-R_f)
        \]

        **Alpha de Jensen**
        \[
        \alpha=R_i-[R_f+\beta(R_m-R_f)]
        \]

        **VaR paramétrico**
        La cuantila de retorno del horizonte se estima como:
        \[
        q_\alpha=\mu h + z_\alpha \sigma\sqrt{h}
        \]
        con \(\alpha=1-\text{confianza}\). La aplicación reporta el VaR como pérdida positiva:
        \[
        VaR\%=\max(0,-q_\alpha)
        \]
        y
        \[
        VaR_{\$}=Capital\times VaR\%
        \]

        Para retornos diarios se usan 252 periodos/año; semanales 52; mensuales 12.
        """
    )

st.warning(
    "El VaR paramétrico supone una aproximación normal de los retornos y no representa "
    "la peor pérdida posible. Beta, Alpha, Sharpe y Treynor son sensibles al benchmark, "
    "ventana temporal, periodicidad y calidad de la tasa libre de riesgo."
)

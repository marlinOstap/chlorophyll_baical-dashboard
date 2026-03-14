import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

# Настройка страницы
st.set_page_config(
    page_title="Байкал: Модель хлорофилла", page_icon="🌊", layout="wide"
)

st.title("🌊 Прогнозирование хлорофилла в озере Байкал")
st.markdown(
    "Точка 1 (глубина 0м) | Модель: HistGradientBoosting | Кросс-валидация: Leave-One-Year-Out"
)

# =================================================================
# ВАШ КОД ЗАГРУЗКИ ДАННЫХ И ОБУЧЕНИЯ МОДЕЛИ
# =================================================================

# --- Пути к данным ---
y1_path = "C:/Users/fusb1/Desktop/После Рыбки/Y_глубины/Y1_(глубина_=_0).csv"
r1_path = "C:/Users/fusb1/Desktop/После Рыбки/R_хлорофилл_спутник/Sputnik_radius_3_daily_Mean_Chla.csv"
r2_path = "C:/Users/fusb1/Desktop/После Рыбки/R_хлорофилл_спутник/Sputnik_radius_4.5_daily_Mean_Chla.csv"
r3_path = "C:/Users/fusb1/Desktop/После Рыбки/R_хлорофилл_спутник/Sputnik_radius_6_daily_Mean_Chla.csv"
s1_path = "C:/Users/fusb1/Desktop/Для диплома/Для_диплома_комп/ОЧИЩЕНО_3000_матрица_из_ячеек_все_годы.csv"
s2_path = "C:/Users/fusb1/Desktop/Для диплома/Для_диплома_комп/ОЧИЩЕНО_4500_матрица_из_ячеек_все_годы.csv"
s3_path = "C:/Users/fusb1/Desktop/Для диплома/Для_диплома_комп/ОЧИЩЕНО_6000_матрица_из_ячеек_все_годы.csv"

# --- Загрузка y1 ---
df_y = pd.read_csv(y1_path)
df_y.columns = ["date", "chlorophyll"]
df_y["date"] = pd.to_datetime(df_y["date"])
df_y["chlorophyll"] = (
    df_y["chlorophyll"]
    .astype(str)
    .str.replace(r"[^0-9,\.]", "", regex=True)
    .str.replace(",", ".")
)
df_y["chlorophyll"] = pd.to_numeric(df_y["chlorophyll"], errors="coerce")


# --- Загрузка R1, R2, R3 ---
def load_r(path, name):
    df = pd.read_csv(path)
    df = df[["date", "chla_mean"]]
    df = df.rename(columns={"chla_mean": name})
    df["date"] = pd.to_datetime(df["date"])
    return df


r1 = load_r(r1_path, "R1")
r2 = load_r(r2_path, "R2")
r3 = load_r(r3_path, "R3")


# --- Загрузка S1, S2, S3 ---
def load_s(path, name):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    df.columns = [f"{name}_{col}" for col in df.columns]
    return df


s1 = load_s(s1_path, "S1")
s2 = load_s(s2_path, "S2")
s3 = load_s(s3_path, "S3")

# --- Объединение всех X ---
df_x = r1.merge(r2, on="date").merge(r3, on="date")
df_x = df_x.set_index("date")
df_x = df_x.join([s1, s2, s3])
df_x = df_x.reset_index()

# --- Слияние с y по дате ---
df = pd.merge(df_x, df_y, on="date", how="inner")
df = df.dropna(subset=["chlorophyll"])

# --- Подготовка признаков и групп ---
X = df.drop(columns=["date", "chlorophyll"])
y = df["chlorophyll"]
groups = df["date"].dt.year

# --- Leave-One-Year-Out кросс-валидация ---
model = HistGradientBoostingRegressor(random_state=42, max_iter=100)
logo = LeaveOneGroupOut()
y_pred = cross_val_predict(model, X, y, cv=logo, groups=groups)

# --- Метрики ---
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y, y_pred)

# --- Данные по годам ---
df_result = df.copy()
df_result["y_true"] = y
df_result["y_pred"] = y_pred
df_result["year"] = df_result["date"].dt.year

r2_by_year = (
    df_result.groupby("year")
    .apply(lambda d: r2_score(d["y_true"], d["y_pred"]))
    .reset_index()
)
r2_by_year.columns = ["year", "R2"]
r2_by_year["R2"] = r2_by_year["R2"].round(3)

mse_by_year = (
    df_result.groupby("year")
    .apply(lambda d: mean_squared_error(d["y_true"], d["y_pred"]))
    .reset_index()
)
mse_by_year.columns = ["year", "MSE"]
mse_by_year["MSE"] = mse_by_year["MSE"].round(4)

# =================================================================
# ДАШБОРД
# =================================================================

# --- САЙДБАР С ИНФОРМАЦИЕЙ ---
st.sidebar.header("📊 О датасете")
st.sidebar.metric("Количество наблюдений", f"{len(df)}")
st.sidebar.metric("Количество признаков", f"{X.shape[1]:,}")
st.sidebar.metric("Период", f"{df['date'].dt.year.min()} - {df['date'].dt.year.max()}")
st.sidebar.metric("Годы с данными", f"{len(df['date'].dt.year.unique())}")

st.sidebar.header("🎯 Метрики модели")
st.sidebar.metric("R²", f"{r2:.3f}")
st.sidebar.metric("RMSE", f"{rmse:.3f} мг/м³")
st.sidebar.metric("MSE", f"{mse:.4f}")

st.sidebar.header("📅 Распределение по годам")
year_counts = df["date"].dt.year.value_counts().sort_index()
for year, count in year_counts.items():
    st.sidebar.text(f"{year}: {count} точек")

# --- ОСНОВНАЯ ЧАСТЬ ---

# 1. Временной ряд
st.subheader("📈 Динамика: реальные vs предсказанные значения")

fig1 = go.Figure()
fig1.add_trace(
    go.Scatter(
        x=df["date"],
        y=y,
        mode="lines+markers",
        name="Реальные",
        line=dict(color="royalblue", width=2),
        marker=dict(size=8),
    )
)
fig1.add_trace(
    go.Scatter(
        x=df["date"],
        y=y_pred,
        mode="lines+markers",
        name="Предсказанные",
        line=dict(color="coral", width=2, dash="dot"),
        marker=dict(size=8),
    )
)

# Вертикальные линии для разделения по годам
years_list = sorted(df["date"].dt.year.unique())
for year in years_list[1:]:
    year_start = pd.Timestamp(f"{year}-01-01")
    if year_start > df["date"].min() and year_start < df["date"].max():
        fig1.add_vline(x=year_start, line_width=1, line_dash="dash", line_color="gray")

fig1.update_layout(
    xaxis_title="Дата",
    yaxis_title="Хлорофилл (мг/м³)",
    hovermode="x unified",
    height=500,
)
st.plotly_chart(fig1, use_container_width=True, key="fig1_timeseries")

# 2. Два графика в колонках
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Реальные vs Предсказанные")

    fig2 = px.scatter(x=y, y=y_pred, labels={"x": "Реальные", "y": "Предсказанные"})

    # Линия идеала
    max_val = max(y.max(), y_pred.max())
    min_val = min(y.min(), y_pred.min())
    fig2.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Идеал (1:1)",
            line=dict(color="red", dash="dash"),
        )
    )

    fig2.update_layout(height=400)
    st.plotly_chart(fig2, use_container_width=True, key="fig2_scatter")

with col2:
    st.subheader("📅 Качество по годам")

    fig3 = px.bar(
        r2_by_year,
        x="year",
        y="R2",
        text=r2_by_year["R2"].round(2),
        title="R² по годам",
        color="R2",
        color_continuous_scale=["red", "yellow", "green"],
        range_color=[-1, 1],
    )
    fig3.update_traces(texttemplate="%{text}", textposition="outside")
    fig3.update_layout(height=400)
    st.plotly_chart(fig3, use_container_width=True, key="fig3_bars")

# 3. Важность признаков
st.subheader("🌟 Важность признаков (топ-15)")

# Обучаем модель на всех данных
model.fit(X, y)

# Для HistGradientBoostingRegressor используем permutation importance
with st.spinner("Вычисление важности признаков..."):
    # Используем permutation importance для вычисления важности
    perm_importance = permutation_importance(
        model,
        X,
        y,
        n_repeats=5,  # количество повторений
        random_state=42,
        n_jobs=-1,  # использовать все ядра
    )
    importances = perm_importance.importances_mean

feature_imp = (
    pd.DataFrame({"Признак": X.columns, "Важность": importances})
    .sort_values("Важность", ascending=False)
    .head(15)
)

# Убираем признаки с нулевой важностью
feature_imp = feature_imp[feature_imp["Важность"] > 0].head(15)

if len(feature_imp) == 0:
    st.warning(
        "Не удалось вычислить важность признаков. Возможно, все признаки имеют низкую важность."
    )
else:
    # Укорачиваем длинные названия
    feature_imp["Признак_короткий"] = feature_imp["Признак"].apply(
        lambda x: x[:30] + "..." if len(x) > 30 else x
    )

    fig4 = px.bar(
        feature_imp.sort_values("Важность", ascending=True),
        x="Важность",
        y="Признак_короткий",
        orientation="h",
        title="Топ-15 самых важных признаков",
        color="Важность",
        color_continuous_scale="viridis",
    )
    fig4.update_layout(height=500, yaxis_title="")
    st.plotly_chart(fig4, use_container_width=True, key="fig4_importance")

# 4. Детальная таблица
st.subheader("📋 Данные по всем наблюдениям")

display_df = df.copy()
display_df["predicted"] = y_pred
display_df["error"] = display_df["chlorophyll"] - y_pred
display_df["abs_error"] = np.abs(display_df["error"])
display_df["error_percent"] = (
    display_df["abs_error"] / display_df["chlorophyll"] * 100
).round(1)

display_cols = [
    "date",
    "chlorophyll",
    "predicted",
    "error",
    "abs_error",
    "error_percent",
]
display_df = display_df[display_cols].round(3)
display_df.columns = [
    "Дата",
    "Реальный",
    "Предсказанный",
    "Ошибка",
    "|Ошибка|",
    "Ошибка %",
]

st.dataframe(display_df, use_container_width=True, height=400)

# 5. Статистика ошибок
st.subheader("📊 Статистика ошибок")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Средняя ошибка", f"{display_df['Ошибка'].mean():.3f}")
col2.metric("MAE", f"{display_df['|Ошибка|'].mean():.3f}")
col3.metric("Макс. ошибка", f"{display_df['|Ошибка|'].max():.3f}")
col4.metric("Ср. ошибка %", f"{display_df['Ошибка %'].mean():.1f}%")

# 6. Распределение ошибок
fig5 = px.histogram(
    display_df, x="Ошибка", nbins=20, title="Распределение ошибок", marginal="box"
)
st.plotly_chart(fig5, use_container_width=True, key="fig5_histogram")

# 7. Итоговые метрики по годам
st.subheader("📈 Метрики по годам")

years_metrics = pd.merge(r2_by_year, mse_by_year, on="year")
years_metrics["RMSE"] = np.sqrt(years_metrics["MSE"]).round(3)
years_metrics = years_metrics.round(3)

st.dataframe(years_metrics, use_container_width=True)

# 8. Заключение
st.markdown("---")
best_year = r2_by_year.loc[r2_by_year["R2"].idxmax(), "year"]
worst_year = r2_by_year.loc[r2_by_year["R2"].idxmin(), "year"]

st.markdown(
    f"""
### 📌 Выводы
- Модель обучена на **{len(df)} высококачественных наблюдениях** с **{X.shape[1]:,} пространственными признаками**
- Использована кросс-валидация **Leave-One-Year-Out** для честной оценки
- **R² = {r2:.3f}**, **RMSE = {rmse:.3f}** мг/м³
- Лучший год для прогноза: **{best_year}** (R² = {r2_by_year[r2_by_year['year']==best_year]['R2'].values[0]:.3f})
- Худший год: **{worst_year}** (R² = {r2_by_year[r2_by_year['year']==worst_year]['R2'].values[0]:.3f})
"""
)

st.markdown("---")
st.caption(
    "Дашборд для проекта: Калибровка спутниковых данных хлорофилла (озеро Байкал)"
)

"""Observed PM2.5 and modeled context for a selected three-hour window."""
import altair as alt
import pandas as pd
import streamlit as st

from src.air_context import CONTEXT


@st.cache_data(max_entries=2)
def load_context(version):
    return pd.read_csv(CONTEXT, index_col="time", parse_dates=True).tz_convert("Asia/Baku")


def direction(degrees, speed):
    if pd.isna(degrees) or pd.isna(speed):
        return "—"
    if speed == 0:
        return "Küləksiz"
    names = ["Şimal", "Şimal-şərq", "Şərq", "Cənub-şərq", "Cənub", "Cənub-qərb", "Qərb", "Şimal-qərb"]
    return names[int((degrees + 22.5) % 360 // 45)]


def change_card(conditions, at):
    hours = pd.date_range(end=at, periods=4, freq="h")
    df = conditions.reindex(hours)
    before, now = df.iloc[0], df.iloc[-1]
    start, end = before.pm25_observed, now.pm25_observed
    st.subheader("Havada nə dəyişdi?")
    st.caption(f"{hours[0]:%d.%m %H:%M} → {at:%d.%m %H:%M}  ·  Bakı vaxtı")
    if pd.isna(start) or pd.isna(end):
        st.info("Üç saatlıq müqayisə üçün stansiya ölçməsi çatışmır.")
    else:
        delta = end - start
        amount = f"{abs(delta/start):.0%}" if start else f"{end:.1f} µg/m³"
        change = f"{amount} artıb" if delta > 0 else f"{amount} azalıb"
        if delta == 0:
            change = "dəyişməyib"
        st.markdown(f"**PM2.5 üç saatda {change}**  ·  {start:.1f} → {end:.1f} µg/m³")
    bars = pd.DataFrame({"Saat": hours.strftime("%H:%M"), "pm25": df.pm25_observed.to_numpy()})
    chart = alt.Chart(bars).mark_bar(cornerRadiusEnd=5, size=34).encode(
        x=alt.X("Saat:N", sort=hours.strftime("%H:%M").tolist(), title=None,
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y("pm25:Q", title="µg/m³"),
        color=alt.condition(alt.datum.Saat == at.strftime("%H:%M"), alt.value("#008579"),
                            alt.value("#78b9b4")),
        tooltip=["Saat:N", alt.Tooltip("pm25:Q", title="PM2.5", format=".1f")])
    st.altair_chart(chart.properties(height=115), width="stretch")
    def weather(row):
        return [f"{row.wind_speed_10m:.1f} km/saat", direction(row.wind_direction_10m, row.wind_speed_10m),
                f"{row.relative_humidity_2m:.0f}%", f"{row.temperature_2m:.1f} °C",
                f"{row.precipitation:.1f} mm"]
    table = pd.DataFrame({"Hava şəraiti": ["Küləyin sürəti", "Küləyin gəldiyi tərəf", "Rütubət",
                                         "Temperatur", "Yağıntı"],
                          hours[0].strftime("%H:%M"): weather(before),
                          at.strftime("%H:%M"): weather(now)})
    st.dataframe(table.replace(r"^nan.*", "—", regex=True), hide_index=True, width="stretch")
    if end > start and now.wind_speed_10m < before.wind_speed_10m:
        st.write("Külək zəifləyib. Bu, hissəciklərin dağılmasını çətinləşdirmiş ola bilər.")
    elif end < start and now.wind_speed_10m > before.wind_speed_10m:
        st.write("Külək güclənib. Bu, hissəciklərin dağılmasına kömək etmiş ola bilər.")
    st.markdown("**Tozun rolu ola bilərmi?**")
    st.caption("CAMS · Model hesablaması · µg/m³")
    cams = load_context(CONTEXT.stat().st_mtime_ns) if CONTEXT.exists() else pd.DataFrame()
    values = cams.reindex(index=hours, columns=["dust", "pm10"])
    for col, name, field in zip(st.columns(2), ["Mineral toz", "PM10"], ["dust", "pm10"]):
        first, last = values[field].iloc[[0, -1]]
        col.metric(name, "—" if pd.isna(last) else f"{last:.1f}",
                   delta=None if pd.isna(first+last) else f"{last-first:+.1f} · 3 saat",
                   delta_color="off")
    if values.dust.isna().iloc[[0, -1]].any():
        st.write("Tozun dəyişməsini müqayisə etmək üçün məlumat çatışmır.")
    elif end > start and values.dust.iloc[-1] > values.dust.iloc[0]:
        st.write("Toz hesablaması və stansiyanın PM2.5 ölçməsi eyni vaxtda artıb.")
    st.caption("CAMS regional modeldir. Rəqəmlər stansiya ölçməsi ilə birbaşa müqayisə edilmir. "
               "Toz, nəqliyyat və sənayenin ayrı-ayrı payını bu məlumatlardan müəyyən etmək olmur.")

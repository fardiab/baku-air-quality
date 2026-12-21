"""Streamlit interface for the local PM2.5 archive."""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.conditions import change_card
from src import agent
from src.predict import SAVED, current_predictor, freshness

st.set_page_config(page_title="Bakı · PM2.5", page_icon="🌬️", layout="wide")
TEAL, ORANGE = "#008579", "#cc591d"

st.markdown("""
<style>
.block-container {max-width:1280px;padding-top:3.7rem}
.baku {background:linear-gradient(112deg,#09283e,#124b58);color:#fff;
       border-radius:18px;padding:24px 28px;position:relative;overflow:hidden;margin-bottom:8px}
.baku strong {font-size:clamp(24px,4vw,36px);letter-spacing:-1px;display:block;margin:6px 0}
.baku small {color:#90e8d8;font-weight:650;letter-spacing:2px}
.baku svg {position:absolute;right:0;bottom:0;width:36%;max-height:100%}
@media(max-width:760px){.baku svg{display:none}}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;font-weight:650}
</style>
<div class="baku">
<small>BAKI &nbsp; / &nbsp; OPENAQ 353013 &nbsp; · &nbsp; ARXİV</small>
<strong>Hava keyfiyyəti</strong>
PM2.5 &nbsp; · &nbsp; 24 saatlıq proqnoz &nbsp; · &nbsp; Bakı vaxtı
<svg aria-hidden="true" viewBox="0 0 450 150" fill="none" stroke="#77dbcb">
<g stroke-width="1.5" opacity=".65">
<path d="M5 125H55V110H78V116H96V100H115V123H132Q109 70 170 16Q147 67 174 123H181Q166 74 210 38Q193 76 221 123H226Q210 85 247 62Q239 90 266 123H290V96H304V109H338V83H366V123H450"/>
<path d="M300 108L348 34L380 110M348 34V0M326 69H373M50 135H389M104 144H440"/>
<circle cx="75" cy="56" r="28" fill="#9becce" stroke="none"/>
</g></svg></div>
""", unsafe_allow_html=True)


@st.fragment(run_every="5m")
def watch_updates():
    current = current_predictor()
    if current is not st.session_state.get("snapshot"):
        st.rerun()


try:
    predictor = current_predictor()
    st.session_state.snapshot = predictor
    watch_updates()
except (FileNotFoundError, ValueError) as error:
    st.error("Arxiv və ya model yüklənmədi. README-dəki hazırlıq addımlarını yoxlayın.")
    st.stop()

obs = predictor.observations
last = obs.index[-1]
if SAVED.exists():
    updated = pd.Timestamp(SAVED.stat().st_mtime, unit="s", tz="Asia/Baku")
    st.caption(f"Son yeniləmə · {updated:%d.%m.%Y %H:%M}  |  Son stansiya ölçməsi · {last:%d.%m.%Y %H:%M}")
mode_col, interval_col = st.columns([1.3, 1])
mode = mode_col.radio("Baxış", ["Son ölçmə", "Tarix seç"], horizontal=True)
follow = mode == "Son ölçmə"
period = interval_col.radio("Qrafikdə keçmiş dövr", [1, 3, 7], index=2, horizontal=True,
                            format_func=lambda n: f"{n} gün")
if follow:
    at = last
    if freshness(last):
        st.warning(f"**Son ölçmə · {last:%d.%m.%Y %H:%M}** — {freshness(last)}")
    else:
        st.success(f"Son ölçmə · {last:%d.%m.%Y %H:%M}")
else:
    date_col, hour_col = st.columns(2)
    days = obs.index.normalize().unique()[::-1]
    day = date_col.selectbox("Ölçmə tarixi", list(days), format_func=lambda x: x.strftime("%d.%m.%Y"))
    available = obs.index[obs.index.normalize() == day][::-1]
    at = hour_col.selectbox("Ölçmə saatı", list(available), format_func=lambda x: x.strftime("%H:%M"))
    st.caption(f"Arxivə baxış · Son stansiya ölçməsi {last:%d.%m.%Y %H:%M}")
result = predictor.predict(at, explain=True) if at in predictor.inputs.index else None
target = at + pd.Timedelta(hours=24)
actual = obs.get(target)
prediction = result["predicted_pm25"] if result else None

main, chat = st.columns([2.2, 1], gap="large")
with main:
    with st.container(border=True):
        a, b, c = st.columns(3)
        a.metric("Stansiya · PM2.5", f"{obs.loc[at]:.1f}")
        b.metric("Proqnoz · +24 saat", "—" if prediction is None else f"{prediction:.1f}")
        c.metric("Real ölçmə · +24 saat", "—" if actual is None else f"{actual:.1f}")
        st.caption(f"µg/m³  ·  {at:%d.%m.%Y %H:%M} → {target:%d.%m.%Y %H:%M}")
        if not result:
            st.info("Bu saat üçün proqnoza lazım olan məlumatlar tam deyil. Stansiya ölçmələri göstərilir.")
        elif actual is None:
            st.caption("Proqnozun aid olduğu saatın real ölçməsi hələ arxivdə yoxdur.")
        else:
            st.caption(f"Proqnozla ölçmə arasındakı fərq · {abs(actual-prediction):.2f} µg/m³")

        hours = pd.date_range(end=at, periods=period * 24, freq="h")
        series = obs.reindex(hours)
        # Vega's UTC scale preserves the displayed Baku wall clock in every browser.
        def wall_time(index):
            return index.tz_localize(None).tz_localize("UTC")

        frame = pd.DataFrame({"time": wall_time(hours), "pm25": series.to_numpy(),
                              "segment": series.isna().cumsum().to_numpy()})
        points = pd.DataFrame({"time": wall_time(pd.DatetimeIndex([target])),
                               "pm25": [prediction], "kind": ["Prediction"]})
        if actual is not None:
            points.loc[1] = [points.time.iloc[0], actual, "Actual"]
        points = points.dropna()
        x = alt.X("time:T", scale=alt.Scale(type="utc"),
                  axis=alt.Axis(title=None, format="%d.%m %H:%M", tickCount=5))
        y = alt.Y("pm25:Q", title="PM2.5 (µg/m³)", scale=alt.Scale(zero=True))
        frame["baku_time"] = hours.strftime("%d.%m %H:%M")
        points["baku_time"] = target.strftime("%d.%m %H:%M")
        tip = [alt.Tooltip("baku_time:N", title="Bakı"),
               alt.Tooltip("pm25:Q", title="PM2.5", format=".2f")]
        frame["slot"] = range(len(frame))
        focus_key = f"focus_{at.value}_{period}"
        slots = frame.loc[frame.pm25.notna(), "slot"].tolist()[::-1]

        def select_hour():
            selected = st.session_state[chart_key]["selection"].get("picked", [])
            point = selected[0] if isinstance(selected, list) and selected else selected
            slot = point.get("slot") if isinstance(point, dict) else None
            if isinstance(slot, list):
                slot = slot[0] if slot else None
            if isinstance(slot, (int, float)) and slot in slots:
                st.session_state[focus_key] = int(slot)

        if st.session_state.get(focus_key) not in slots:
            st.session_state[focus_key] = slots[0]
        # Clear Vega's last click when the dropdown changes the active hour.
        chart_key = f"history_{at.value}_{period}_{st.session_state[focus_key]}"
        active = alt.datum.slot == st.session_state[focus_key]
        pick = alt.selection_point(name="picked", fields=["slot"], toggle=False, on="click", empty=False)
        history = alt.Chart(frame.dropna()).encode(x=x, y=y, tooltip=tip, detail="slot:O")
        line = history.mark_line(color=TEAL, strokeWidth=2.5).encode(detail="segment:N")
        dots = history.mark_circle(cursor="pointer", color=TEAL, stroke="white", opacity=1).encode(
            size=alt.condition(active, alt.value(230), alt.value({1: 110, 3: 66, 7: 38}[period])),
            strokeWidth=alt.condition(active, alt.value(2.5), alt.value(0.7))
        ).add_params(pick)
        markers = alt.Chart(points).mark_point(size=140, filled=True).encode(
            x=x, y=y, color=alt.Color("kind:N", scale=alt.Scale(
                domain=["Prediction", "Actual"], range=[ORANGE, TEAL]), legend=None),
            shape=alt.Shape("kind:N", scale=alt.Scale(domain=["Prediction", "Actual"],
                            range=["diamond", "circle"]), legend=None), tooltip=["kind:N", *tip])
        rule = alt.Chart(points.head(1)).mark_rule(color=ORANGE, strokeDash=[4, 5]).encode(x=x)
        chart = line + dots
        if not points.empty:
            chart = chart + rule + markers
        st.caption("Firuzəyi dairələr stansiya ölçmələridir. Üç saatlıq müqayisə üçün dairəyə bas və ya aşağıdan saat seç.")
        st.altair_chart(chart.properties(height=255), width="stretch",
                        key=chart_key, on_select=select_hour)
        st.caption(f"Ölçmə olan saatlar · {series.count()}/{len(hours)}" +
                   ("   ·   Narıncı romb 24 saat sonrakı proqnozdur." if result else ""))
        choose, export = st.columns([3, 1], vertical_alignment="bottom")
        slot = choose.selectbox("“Havada nə dəyişdi?” üçün saat seç", slots, key=focus_key,
                                format_func=lambda i: f"{hours[i]:%d.%m.%Y · %H:%M}   —   {series.iloc[i]:.1f} µg/m³")
        focus = hours[slot]
        export.download_button("CSV-ni endir", series.rename("pm25_observed").to_csv(index_label="time"),
                           file_name=f"baku-{at:%Y%m%d-%H}-{period}d.csv", mime="text/csv")
    with st.container(border=True):
        change_card(predictor.conditions, focus)
    if result:
        with st.expander("Model necə hesabladı?"):
            st.caption(f"{result['model']} · {at:%d.%m.%Y %H:%M} · Ən təsirli 6 feature")
            effects = pd.Series(result["contributions"], name="SHAP")
            top = effects.loc[effects.abs().nlargest(6).index].rename_axis("feature").reset_index()
            bars = alt.Chart(top).mark_bar(cornerRadius=3).encode(
                x=alt.X("SHAP:Q", title="SHAP (µg/m³)"),
                y=alt.Y("feature:N", sort=top.feature.tolist(), title=None),
                color=alt.condition("datum.SHAP > 0", alt.value(ORANGE), alt.value(TEAL)),
                tooltip=["feature:N", alt.Tooltip("SHAP:Q", format="+.3f")])
            st.altair_chart(bars.properties(height=190), width="stretch")
            st.caption(f"Base value {result['base_value']:.2f} · Bütün SHAP values cəmi {effects.sum():+.2f} µg/m³. "
                       "Müsbət dəyər prediction-ı artırır, mənfi dəyər azaldır.")
            if st.checkbox("Bütün feature-ləri göstər"):
                st.dataframe(pd.DataFrame({"Input": predictor.forecast_inputs(at).iloc[0], "SHAP": effects}).round(3))

with chat, st.container(border=True):
    st.subheader("Bakı AI Agent")
    st.caption(f"Arxiv · {at:%d.%m.%Y %H:%M} · Hər sual ayrıca cavablandırılır.")
    if st.session_state.get("archive_time") != at:
        st.session_state.archive_time = at
        st.session_state.messages = []
    messages = st.session_state.messages
    prompt = None
    for suggestion in ("PM2.5 ölçməsini göstər", "24 saatlıq proqnoz", "Proqnozu izah et",
                       "Son 7 günün statistikası"):
        if st.button(suggestion, width="stretch", disabled=not result and suggestion in {"24 saatlıq proqnoz", "Proqnozu izah et"}):
            prompt = suggestion
    if messages and st.button("Söhbəti təmizlə"):
        messages.clear()
        st.rerun()
    with st.container(height=350):
        if not messages and not prompt:
            st.caption("Hazır suallardan birini seç və ya aşağıda öz sualını yaz.")
        for message in messages:
            with st.chat_message(message["role"]):
                st.text(message["text"])
                if "source" in message:
                    st.caption(message["source"])
    typed = st.chat_input("PM2.5 haqqında sual ver", max_chars=1000)
    prompt = (typed or prompt or "").strip()
    if prompt:
        with st.spinner("Arxivə baxılır…"):
            mode, tool = agent.route(prompt)
            if tool in {"predict", "explain"} and not result:
                reply = "Bu saat üçün proqnoz məlumatları tam deyil."
            elif tool:
                when = last if follow and tool in {"latest", "history"} else at
                data = agent.run_tool(predictor, tool, when)
                reply = agent.answer(tool, data)
            else:
                reply = "Ölçmə, 24 saatlıq proqnoz, həftəlik statistika və ya SHAP izahı barədə soruş."
        messages.extend([{"role": "user", "text": prompt},
                         {"role": "assistant", "text": reply, "source": f"{mode} · {tool or '—'}"}])
        del messages[:-30]
        st.rerun()

st.caption("OpenAQ / AirNow · Open-Meteo · XGBoost  |  Bir stansiyanın arxiv məlumatları. "
           "Model yüksək PM2.5 səviyyələrini aşağı qiymətləndirə bilər.")

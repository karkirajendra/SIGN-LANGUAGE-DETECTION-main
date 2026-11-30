"""Visual theme and small reusable components for the web app."""

import altair as alt
import streamlit as st

ACCENT = "#0F766E"  # teal
ACCENT_SOFT = "#CCFBF1"
OK = "#15803D"
WARN = "#B45309"
BAD = "#B91C1C"

CSS = """
<style>
  .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }
  h1, h2, h3 { letter-spacing: -0.01em; }
  h1 { font-weight: 700; }
  .sl-subtitle { color: rgba(128,128,128,0.95); margin-top: -0.6rem; margin-bottom: 1.4rem; font-size: 1.02rem; }
  .sl-badge { display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: 0.78rem;
              font-weight: 600; letter-spacing: 0.01em; border: 1px solid transparent; }
  .sl-badge-ok { background: #DCFCE7; color: #166534; border-color: #BBF7D0; }
  .sl-badge-warn { background: #FEF3C7; color: #92400E; border-color: #FDE68A; }
  .sl-badge-bad { background: #FEE2E2; color: #991B1B; border-color: #FECACA; }
  .sl-badge-info { background: #E0F2FE; color: #075985; border-color: #BAE6FD; }
  .sl-sentence { font-size: 2rem; font-weight: 700; line-height: 1.3; min-height: 2.6rem; }
  .sl-muted { color: rgba(128,128,128,0.95); font-size: 0.9rem; }
  .sl-brand { font-size: 1.15rem; font-weight: 700; margin-bottom: 0; }
  .sl-brand-sub { color: rgba(128,128,128,0.95); font-size: 0.8rem; margin-top: 0; }
  div[data-testid="stMetric"] { background: rgba(128,128,128,0.06); border: 1px solid rgba(128,128,128,0.18);
                                border-radius: 12px; padding: 0.8rem 1rem; }
  div[data-testid="stSidebar"] { border-right: 1px solid rgba(128,128,128,0.15); }
  .stButton > button[kind="primary"] { border-radius: 8px; font-weight: 600; }
  .stButton > button { border-radius: 8px; }
  footer { visibility: hidden; }
</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title, subtitle):
    st.title(title)
    st.markdown(f'<div class="sl-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def badge(text, kind="info"):
    return f'<span class="sl-badge sl-badge-{kind}">{text}</span>'


def show_badge(text, kind="info"):
    st.markdown(badge(text, kind), unsafe_allow_html=True)


def empty_state(title, message):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.markdown(f'<span class="sl-muted">{message}</span>', unsafe_allow_html=True)


def confusion_chart(rows, names):
    """Heatmap of actual vs predicted counts, with the number printed in each cell."""
    base = alt.Chart(alt.Data(values=rows)).encode(
        x=alt.X("predicted:N", sort=names, title="Predicted", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("actual:N", sort=names, title="Actual"),
    )
    heat = base.mark_rect().encode(
        color=alt.Color("count:Q", scale=alt.Scale(range=["#F0FDFA", ACCENT]), legend=None),
        tooltip=[alt.Tooltip("actual:N"), alt.Tooltip("predicted:N"), alt.Tooltip("count:Q")],
    )
    top = max((r["count"] for r in rows), default=0) or 1
    text = base.mark_text(fontSize=15, fontWeight="bold").encode(
        text="count:Q",
        color=alt.condition(alt.datum.count > 0.5 * top, alt.value("white"), alt.value("#1F2937")),
    )
    return (heat + text).properties(height=240)


def bar_chart(rows, x, y, height=260):
    """Simple vertical bar chart in the theme colour."""
    chart = (
        alt.Chart(alt.Data(values=rows))
        .mark_bar(color=ACCENT, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(f"{x}:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{y}:Q", title=None),
            tooltip=[alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{y}:Q")],
        )
        .properties(height=height)
    )
    return chart

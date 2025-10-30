import pandas as pd
import numpy as np
from dash import Dash, dcc, html, Input, Output
import plotly.graph_objects as go

# ===================== Base settings =====================
DATA_FILE = "GPG_23_24_clean.csv"
COL_INDUSTRY = "Industry"
COL_SIZE     = "SizeRange"

# Colors
CLR_WOM, CLR_NEU, CLR_MEN = "#ea6a3a", "#f2c94c", "#5b8def"
CLR_AMT, CLR_LINE, CLR_EDGE = "#f2c94c", "black", "#666666"

# Typography and sizes
FS_SITE_TITLE   = 30
FS_SECTION_TITLE= 26
FS_AXIS_TITLE   = 18
FS_TICK         = 16
FS_LEGEND       = 14
FS_FIG_TITLE    = 22

# Part 1: bars and gaps
BAR_WIDTH_WIDE  = 0.90
BAR_WIDTH_STACK = 0.90
BARGAP_WIDE     = 0.85

# Part 1 chart height
H_PART1 = "900px"
# Part 2 chart height
H_PART2 = "580px"

def load_data(source_key: str) -> pd.DataFrame:
    return pd.read_csv(DATA_FILE)

df0 = load_data("2023-2023")

def opts_with_all(series: pd.Series):
    vals = sorted({str(v) for v in series.dropna() if str(v).strip()})
    return [{"label":"All","value":"All"}] + [{"label":v,"value":v} for v in vals]

industry_opts_all = opts_with_all(df0[COL_INDUSTRY]) if COL_INDUSTRY in df0.columns else [{"label":"All","value":"All"}]
size_opts_all     = opts_with_all(df0[COL_SIZE])     if COL_SIZE in df0.columns     else [{"label":"All","value":"All"}]

# ===================== Part 1: Industry GPG overview =====================
METRIC_OPTIONS = [
    "AverageTotalRemunerationGPG",
    "AverageBaseSalaryGPG",
    "MedianTotalRemunerationGPG",
    "MedianBaseSalaryGPG",
]

def make_figs_industry_overview(data: pd.DataFrame, selected_inds, metric_for_left):
    # Filter industries
    if (not selected_inds) or ("All" in selected_inds):
        d = data.copy()
    else:
        d = data[data[COL_INDUSTRY].astype(str).isin(selected_inds)].copy()

    # Left chart order: industries sorted by mean of the selected metric (ascending)
    left_series = (
        d.groupby(COL_INDUSTRY)[metric_for_left]
         .mean()
         .rename("value")
         .dropna()
         .sort_values(ascending=True)
    )
    order = left_series.index

    # Right chart bins: categorize by ±5% thresholds
    cuts = pd.cut(
        d[metric_for_left],
        bins=[-np.inf, -5, 5, np.inf],
        labels=["women", "neutral", "men"],
        right=True,
    )
    dist = (pd.crosstab(d[COL_INDUSTRY], cuts, normalize="index")
              .reindex(index=order, columns=["women", "neutral", "men"])
              .fillna(0.0))

    # Left chart
    fig_l = go.Figure(go.Bar(
        x=left_series.values,
        y=left_series.index.tolist(),
        orientation="h",
        width=[BAR_WIDTH_WIDE] * len(left_series),
        marker_color=CLR_MEN,
        hovertemplate="%{y}<br>%{x:.1f}%<extra></extra>",
        name=metric_for_left,
    ))
    fig_l.update_layout(title=dict(text=f"Industry {metric_for_left} (%)", font=dict(size=FS_FIG_TITLE)),
        margin=dict(l=10, r=10, t=100, b=20),
        bargap=BARGAP_WIDE, bargroupgap=BARGAP_WIDE,
        xaxis=dict(
            title=dict(text="Average total remuneration GPG (%)", font=dict(size=FS_AXIS_TITLE)),
            tickformat=",.0f", zeroline=False, gridcolor="rgba(0,0,0,.1)",
            tickfont=dict(size=FS_TICK),
        ),
        yaxis=dict(
            categoryorder="array", categoryarray=left_series.index.tolist(),
            tickfont=dict(size=FS_TICK),
        ),
        showlegend=False
    )

    # Right chart
    fig_r = go.Figure()
    # Trace order: Women Neutral Men
    fig_r.add_trace(go.Bar(
        x=(dist["women"] * 100).values, y=dist.index.tolist(),
        orientation="h",
        width=[BAR_WIDTH_STACK] * len(dist),
        marker_color=CLR_WOM, name="GPG favours women",
        hovertemplate="%{y}<br>%{x:.0f}%<extra></extra>",
    ))
    fig_r.add_trace(go.Bar(
        x=(dist["neutral"] * 100).values, y=dist.index.tolist(),
        orientation="h",
        width=[BAR_WIDTH_STACK] * len(dist),
        marker_color=CLR_NEU, name="Neutral (±5%)",
        hovertemplate="%{y}<br>%{x:.0f}%<extra></extra>",
    ))
    fig_r.add_trace(go.Bar(
        x=(dist["men"] * 100).values, y=dist.index.tolist(),
        orientation="h",
        width=[BAR_WIDTH_STACK] * len(dist),
        marker_color=CLR_MEN, name="GPG favours men",
        hovertemplate="%{y}<br>%{x:.0f}%<extra></extra>",
    ))
    fig_r.update_layout(barmode="stack",
        title=dict(text="Employer shares by GPG category (±5%)", font=dict(size=FS_FIG_TITLE)),
        margin=dict(l=10, r=10, t=100, b=20),
        bargap=BARGAP_WIDE, bargroupgap=BARGAP_WIDE,
        xaxis=dict(
            title=dict(text="Share of employers (%)", font=dict(size=FS_AXIS_TITLE)),
            range=[0, 100], tickformat=",.0f", zeroline=False, gridcolor="rgba(0,0,0,.1)",
            tickfont=dict(size=FS_TICK),
        ),
        yaxis=dict(
            categoryorder="array", categoryarray=left_series.index.tolist(),
            showticklabels=False, tickfont=dict(size=FS_TICK),
        ),

        legend=dict(
            orientation="h",
            x=1, xanchor="right",
            y=1.02, yanchor="bottom"
        )
    )

    return fig_l, fig_r

# ===================== Part 2: Gender composition by pay quartile =====================
PCT_COLS = ["TotalWorkforcePct","UpperQuartilePct","UpperMiddleQuartilePct",
            "LowerMiddleQuartilePct","LowerQuartilePct"]
AMT_COLS = ["TotalWorkforceRemuneration","UpperQuartileRemuneration",
            "UpperMiddleQuartileRemuneration","LowerMiddleQuartileRemuneration",
            "LowerQuartileRemuneration"]
QUARTILE_LABELS = ["Total workforce","Upper quartile","Upper-middle quartile","Lower-middle quartile","Lower quartile"]
Y_POS = list(range(5))

def make_figs_quartile(data: pd.DataFrame, div_val: str, size_val: str):
    f = data.copy()
    if COL_INDUSTRY in f.columns and div_val and div_val != "All":
        f = f[f[COL_INDUSTRY].astype(str) == div_val]
    if COL_SIZE in f.columns and size_val and size_val != "All":
        f = f[f[COL_SIZE].astype(str) == size_val]

    pw = f[PCT_COLS].mean(skipna=True).to_numpy(float)
    if np.nanmax(pw) > 1.01: pw = pw / 100.0
    pw = np.clip(pw, 0, 1)
    pm = 1 - pw
    am = f[AMT_COLS].mean(skipna=True).to_numpy(float)

    SZ_LEFT = 24
    SZ_RIGHT = 28

    # Left: proportion dumbbell plot
    fig_l = go.Figure()
    for i in range(5):
        fig_l.add_trace(go.Scatter(
            x=[pw[i]*100, pm[i]*100], y=[Y_POS[i], Y_POS[i]],
            mode="lines", line=dict(color=CLR_LINE, width=4),
            showlegend=False, hoverinfo="skip"
        ))
    fig_l.add_trace(go.Scatter(
        x=pw*100, y=Y_POS, mode="markers",
        marker=dict(size=SZ_LEFT, color=CLR_WOM, line=dict(color=CLR_EDGE, width=1.6)),
        name="Women", hovertemplate="%{x:.0f}%<extra>Women</extra>"
    ))
    fig_l.add_trace(go.Scatter(
        x=pm*100, y=Y_POS, mode="markers",
        marker=dict(size=SZ_LEFT, color=CLR_MEN, line=dict(color=CLR_EDGE, width=1.6)),
        name="Men", hovertemplate="%{x:.0f}%<extra>Men</extra>"
    ))
    fig_l.update_yaxes(tickmode="array", tickvals=Y_POS, ticktext=QUARTILE_LABELS,
                       tickfont=dict(size=FS_TICK))
    fig_l.update_xaxes(range=[-2, 102],
                       title=dict(text="Proportion (%)", font=dict(size=FS_AXIS_TITLE)),
                       zeroline=False, gridcolor="rgba(0,0,0,0.1)",
                       tickfont=dict(size=FS_TICK))
    fig_l.update_layout(
        margin=dict(l=10,r=10,t=60,b=10),
        legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98, font=dict(size=FS_LEGEND)),
        title=dict(text="Gender composition by pay quartile", font=dict(size=FS_FIG_TITLE))
    )

    # Right: remuneration lollipop chart
    fig_r = go.Figure()
    for i in range(5):
        fig_r.add_trace(go.Scatter(
            x=[0, am[i]], y=[Y_POS[i], Y_POS[i]],
            mode="lines", line=dict(color=CLR_LINE, width=3),
            showlegend=False, hoverinfo="skip"
        ))
        fig_r.add_trace(go.Scatter(
            x=[am[i]], y=[Y_POS[i]], mode="markers",
            marker=dict(size=SZ_RIGHT, color=CLR_AMT, line=dict(color=CLR_EDGE, width=1.8)),
            showlegend=False, hovertemplate="$%{x:,.0f}<extra></extra>"
        ))
    fig_r.update_yaxes(tickmode="array", tickvals=Y_POS, ticktext=QUARTILE_LABELS,
                       showticklabels=False, tickfont=dict(size=FS_TICK))
    fig_r.update_xaxes(title=dict(text="Average total remuneration ($)", font=dict(size=FS_AXIS_TITLE)),
                       tickformat=",.0f", zeroline=False, gridcolor="rgba(0,0,0,0.1)",
                       tickfont=dict(size=FS_TICK))
    fig_r.update_layout(margin=dict(l=10,r=10,t=60,b=10),
                        title=dict(text="Remuneration by quartile", font=dict(size=FS_FIG_TITLE)))
    return fig_l, fig_r

# ===================== Dash layout (full width) =====================
app = Dash(__name__)
app.layout = html.Div([
    html.H2("WGEA Gender Pay Gap Explorer",
            style={"textAlign":"center", "marginTop":"8px", "fontSize":f"{FS_SITE_TITLE}px"}),

    html.Div([
        html.Label("Data source", style={"fontSize": f"{FS_AXIS_TITLE}px", "marginRight":"8px"}),
        dcc.Dropdown(
            id="source",
            options=[{"label":"2023–2023","value":"2023-2023"}],
            value="2023-2023",
            clearable=False,
            style={"width":"260px","fontSize":"14px"}
        ),
    ], style={"display":"flex", "justifyContent":"center", "marginBottom":"12px", "width":"100%"}),

    html.H3("Industry GPG overview", style={"marginTop":"6px", "fontSize":f"{FS_SECTION_TITLE}px"}),

    html.Div([
        html.Div([
            html.Label("Industry division (multi-select)", style={"fontSize": f"{FS_AXIS_TITLE}px"}),
            dcc.Dropdown(id="inds", options=industry_opts_all, value=["All"],
                         multi=True, clearable=False, style={"fontSize":"14px", "width":"100%"})
        ], style={"flex":"1.8", "marginRight":"14px"}),
        html.Div([
            html.Label("Metric for left chart", style={"fontSize": f"{FS_AXIS_TITLE}px"}),
            dcc.RadioItems(
                id="metric", value=METRIC_OPTIONS[0],
                options=[{"label":m, "value":m} for m in METRIC_OPTIONS],
                labelStyle={"display":"block", "fontSize":"15px"}
            )
        ], style={"flex":"1"})
    ], style={"display":"flex","alignItems":"flex-start","marginBottom":"8px","width":"100%"}),

    html.Div([
        dcc.Graph(id="ind-left",  style={"flex":"2","height":H_PART1,"width":"100%"}),
        dcc.Graph(id="ind-right", style={"flex":"1","height":H_PART1,"width":"100%"})
    ], style={"display":"flex","gap":"16px","width":"100%"}),

    html.H3("Gender composition by pay quartile", style={"marginTop":"18px", "fontSize":f"{FS_SECTION_TITLE}px"}),

    html.Div([
        html.Label("Industry division", style={"fontSize": f"{FS_AXIS_TITLE}px"}),
        dcc.Dropdown(id="div", options=industry_opts_all, value="All", clearable=False,
                     style={"maxWidth":"420px","fontSize":"14px","marginBottom":"10px","width":"100%"}),
        html.Label("Employer size", style={"fontSize": f"{FS_AXIS_TITLE}px"}),
        dcc.Dropdown(id="size", options=size_opts_all, value="All", clearable=False,
                     style={"maxWidth":"420px","fontSize":"14px","width":"100%"}),
    ], style={"display":"block","marginBottom":"10px","width":"100%"}),

    html.Div([
        dcc.Graph(id="q-left",  style={"flex":"2","height":H_PART2,"width":"100%"}),
        dcc.Graph(id="q-right", style={"flex":"1","height":H_PART2,"width":"100%"}),
    ], style={"display":"flex","gap":"16px","width":"100%", "marginBottom":"16px"})
], style={"margin":"0", "padding":"0", "width":"100%"})

# ===================== Callbacks =====================
@app.callback(
    Output("ind-left","figure"), Output("ind-right","figure"),
    Input("source","value"), Input("inds","value"), Input("metric","value")
)
def update_industry(source, inds, metric):
    d = load_data(source)
    if isinstance(inds, str):
        inds = [inds]
    return make_figs_industry_overview(d, inds, metric)

@app.callback(
    Output("q-left","figure"), Output("q-right","figure"),
    Input("source","value"), Input("div","value"), Input("size","value")
)
def update_quartile(source, div_val, size_val):
    d = load_data(source)
    return make_figs_quartile(d, div_val, size_val)

# ===================== Main =====================
if __name__ == "__main__":
    app.run(debug=True)

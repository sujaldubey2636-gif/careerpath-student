import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from .feature_engineering import projection
from .data_processing import NUM

TEAL = "#087566"
BLUE = "#5265B5"


def radar(table):
    fig = go.Figure()
    for field, color in [("Target", BLUE), ("Current", TEAL)]:
        labels = table.index.str.replace("Problem solving", "Problem<br>solving")
        fig.add_trace(go.Scatterpolar(r=table[field], theta=labels, name=field,
                                     fill="toself", line_color=color))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 5], dtick=1)),
                      height=425, legend_orientation="h", margin=dict(t=35, b=35, l=75, r=75))
    return fig


def bars(values, label):
    fig = px.bar(x=values.values, y=values.index, orientation="h",
                 labels={"x": label, "y": ""}, color_discrete_sequence=[TEAL])
    fig.update_layout(margin=dict(t=10, b=35), height=max(315, len(values)*31))
    return fig


def heatmap(df):
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(df[NUM].corr(), ax=ax, cmap="vlag", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 8})
    fig.tight_layout()
    return fig


def histogram(series):
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(series.dropna(), bins=[i-.5 for i in range(7)], color=TEAL, rwidth=.82)
    ax.set(xlabel=series.name, ylabel="Students", xticks=range(6))
    fig.tight_layout()
    return fig


def scatter(df):
    points, ratio = projection(df)
    plot = pd.DataFrame(points, columns=["PC1", "PC2"])
    plot["Career"] = df.Career.to_numpy()
    return px.scatter(plot, x="PC1", y="PC2", color="Career", opacity=.65,
                      color_discrete_sequence=px.colors.qualitative.Dark2), ratio.sum()

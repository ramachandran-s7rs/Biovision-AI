from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


def show_distributions(table: pd.DataFrame) -> None:
    if table.empty:
        st.info("No objects are available to plot.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].hist(table["Area (px^2)"], bins="auto", color="#397a8a", edgecolor="white")
    axes[0].set(title="Object area distribution", xlabel="Area (px²)", ylabel="Count")
    axes[1].hist(table["Equivalent diameter (px)"], bins="auto", color="#cf8051", edgecolor="white")
    axes[1].set(title="Object size distribution", xlabel="Equivalent diameter (px)", ylabel="Count")
    fig.patch.set_facecolor("#1F1F1F")
    for axis in axes:
        axis.set_facecolor("#1F1F1F")
        axis.tick_params(colors="#B8B8B8")
        axis.xaxis.label.set_color("#F5F5F5")
        axis.yaxis.label.set_color("#F5F5F5")
        axis.title.set_color("#F5F5F5")
        for spine in axis.spines.values():
            spine.set_color("#555555")
        axis.grid(axis="y", color="#333333", linewidth=0.6)
        axis.set_axisbelow(True)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)

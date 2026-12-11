"""Plot generation utilities for the Neuro-Urbanism corpus analysis."""

import csv
import re
from io import StringIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from scipy import stats

# Reporting completeness labels used by reporting-rate plots.
NECESSARY_COLS: dict[str, str] = {
    "SR_in_Hz": "Sample rate",
    "offline_filters": "Offline filters applied",
    "num_channels": "Number of channels",
    "electrode_locations": "Electrode locations",
    "reference": "Reference scheme",
    "artifact_rejection": "Artifact rejection",
}

mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

EXPORT_DIR = Path("exports")
EXPORT_DIR.mkdir(exist_ok=True)

FONT_STACK = [
    "Neue Haas Grotesk Text Pro",
    "Neue Haas Grotesk Display Pro",
    "Neue Haas Grotesk",
    "Avenir Next",
    "Helvetica Neue",
    "Futura",
    "DejaVu Sans",
]


MAX_WIDTH_MM = 180
EXPORT_DPI = 300


def export_figure(fig: plt.Figure, stem: str) -> None:
    """Export a figure as SVG and PNG (300 dpi, at most 180 mm wide)."""
    max_width_in = MAX_WIDTH_MM / 25.4
    width, height = fig.get_size_inches()
    if width > max_width_in:
        fig.set_size_inches(max_width_in, height * max_width_in / width)
    fig.savefig(
        EXPORT_DIR / f"{stem}.svg", format="svg", bbox_inches="tight", facecolor="white"
    )
    # fig.savefig(EXPORT_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight", facecolor="white")
    # fig.savefig(EXPORT_DIR / f"{stem}.eps", format="eps", bbox_inches="tight", facecolor="white")
    fig.savefig(
        EXPORT_DIR / f"{stem}.png",
        format="png",
        dpi=EXPORT_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    print(f"  Saved plot: {stem}")


def split_values(text: object) -> list[str]:
    if pd.isna(text):
        return []
    row = next(csv.reader(StringIO(str(text)), skipinitialspace=True))
    return [item.strip().strip('"').strip("'").strip() for item in row if item.strip()]


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "mathtext.fontset": "stix",
            "font.sans-serif": FONT_STACK,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
        }
    )


def plot_research_topic(df: pd.DataFrame) -> None:
    broad_values = []
    for raw in df["Research Topic"].dropna():
        broad_values.extend(split_values(raw))

    broad_counts = pd.Series(broad_values).value_counts()

    set_plot_style()

    viridis = plt.get_cmap("viridis")
    family_palette = {
        "nature": "#4C9A74",
        "architectural": viridis(0.18),
        "urban": viridis(0.42),
        "ambient": viridis(0.68),
        "methods": viridis(0.90),
        "other": "#7C817A",
    }
    category_color_map = {
        "Nature & restorative environments": family_palette["nature"],
        "Architectural & built interior spaces": family_palette["architectural"],
        "Urban outdoor environments": family_palette["urban"],
        "Multisensory & environmental stimuli": family_palette["ambient"],
        "Methods & technology": family_palette["methods"],
    }

    def color_for_category(cat: str):
        return category_color_map.get(cat, family_palette["other"])

    pie_counts = broad_counts
    pie_colors = [color_for_category(cat) for cat in pie_counts.index]

    fig2, ax2 = plt.subplots(figsize=(6.8, 4.8), dpi=300)
    wedges, _texts, autotexts = ax2.pie(
        pie_counts.values,
        labels=pie_counts.index,
        colors=pie_colors,
        startangle=105,
        autopct=lambda p: f"{p:.1f}%" if p >= 4 else "",
        pctdistance=0.78,
        labeldistance=1.04,
        wedgeprops={"linewidth": 0.8, "edgecolor": "white"},
        textprops={"color": "#2A2A2A", "fontsize": 5.5},
    )
    for wedge, t in zip(wedges, autotexts):
        r, g, b, _ = wedge.get_facecolor()
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        t.set_color("white" if luminance < 0.52 else "#3A3A3A")
        t.set_fontsize(5.5)
    ax2.set_title("Research Topic Distribution", loc="left", pad=8, color="#1F1F1F")
    fig2.tight_layout()
    export_figure(fig2, "fig3b_research_topic_distribution")
    plt.close(fig2)


def plot_motivation(df: pd.DataFrame) -> None:
    motivation_values = []
    for raw in df["Motivation"].dropna():
        motivation_values.extend(split_values(raw))

    motivation_counts = pd.Series(motivation_values).value_counts()

    set_plot_style()

    palette = [
        "#16324F",
        "#1D5F7A",
        "#2A9D8F",
        "#4CC9A6",
        "#6ED8B5",
        "#A8E6CF",
        "#D4F1EF",
        "#8AC6E8",
        "#5E8CA8",
        "#C8DDE8",
    ]
    pie_counts = motivation_counts
    pie_colors = [palette[i % len(palette)] for i in range(len(pie_counts))]

    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=300)
    wedges, _, autotexts = ax.pie(
        pie_counts.values,
        labels=pie_counts.index,
        colors=pie_colors,
        startangle=105,
        autopct=lambda p: f"{p:.1f}%" if p >= 4 else "",
        pctdistance=0.78,
        labeldistance=1.04,
        wedgeprops={"linewidth": 0.8, "edgecolor": "white"},
        textprops={"color": "#2A2A2A", "fontsize": 8},
    )
    for wedge, t in zip(wedges, autotexts):
        r, g, b, _ = wedge.get_facecolor()
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        t.set_color("white" if luminance < 0.55 else "#1F1F1F")
        t.set_fontsize(8)
    ax.set_title("Motivation Distribution", loc="left", pad=8, color="#1F1F1F")
    plt.tight_layout()
    export_figure(fig, "fig9_motivation_distribution")
    plt.close(fig)


def plot_study_design(df: pd.DataFrame) -> None:
    total = len(df)
    design_counts = pd.Series(
        {
            "Lab (incl. HMD/VR)": df["lab_realworld_binary"].eq(1).sum(),
            "Real-world (mobile)": df["lab_realworld_binary"].eq(2).sum(),
            "Combined lab+field": df["lab_realworld_binary"].eq(3).sum(),
        }
    )

    if design_counts.sum() == 0:
        print("  No study design data found; skipping study_design plot.")
        return

    set_plot_style()

    palette = ["#0B3C5D", "#2A9D8F", "#A8E6CF"]
    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=300)
    wedges, _, autotexts = ax.pie(
        design_counts.values,
        labels=design_counts.index,
        colors=palette,
        startangle=105,
        autopct=lambda p: f"{p:.1f}%" if p >= 4 else "",
        pctdistance=0.78,
        labeldistance=1.04,
        wedgeprops={"linewidth": 0.8, "edgecolor": "white"},
        textprops={"color": "#2A2A2A", "fontsize": 8},
    )
    for wedge, t in zip(wedges, autotexts):
        r, g, b, _ = wedge.get_facecolor()
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        t.set_color("white" if luminance < 0.55 else "#1F1F1F")
        t.set_fontsize(8)

    ax.set_title("Study Design Distribution", loc="left", pad=8, color="#1F1F1F")
    ax.text(
        0.5,
        -0.08,
        f"N = {total}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
        color="#555555",
    )
    plt.tight_layout()
    export_figure(fig, "fig3a_study_design_distribution")
    plt.close(fig)


def plot_paradigm_by_research_object(df: pd.DataFrame) -> None:
    topic_labels = [
        "Nature & restorative environments",
        "Architectural & built interior spaces",
        "Urban outdoor environments",
        "Multisensory & environmental stimuli",
        "Methods & technology",
    ]

    rows = []
    for _, row in df.iterrows():
        raw_topics = split_values(row.get("Research Topic"))
        mapped_topics = [topic for topic in raw_topics if topic in topic_labels]
        if not mapped_topics:
            continue

        mobility = str(row.get("EEG_system_mobile_stationary", "")).strip().lower()
        for topic in mapped_topics:
            rows.append({"topic": topic, "mobility": mobility})

    if not rows:
        print(
            "  No research-object paradigm data found; skipping paradigm_by_research_object plot."
        )
        return

    topic_frame = pd.DataFrame(rows)
    summary = topic_frame.groupby("topic", sort=False).agg(
        total=("mobility", "size"),
        stationary=("mobility", lambda s: s.eq("stat").sum()),
        hmd=("mobility", lambda s: s.eq("stat - hmd").sum()),
        mobile=("mobility", lambda s: s.str.contains("mobile", na=False).sum()),
    )

    summary = summary.reindex(
        [topic for topic in topic_labels if topic in summary.index]
    )
    summary = summary.dropna(subset=["total"])

    if summary.empty:
        print(
            "  No research-object paradigm data found; skipping paradigm_by_research_object plot."
        )
        return

    count_table = pd.DataFrame(
        {
            "Stationary": summary["stationary"],
            "HMD/VR": summary["hmd"],
            "Mobile": summary["mobile"],
            "NA": (
                summary["total"]
                - (summary["stationary"] + summary["hmd"] + summary["mobile"])
            ).clip(lower=0),
        }
    )
    count_table["NA"] = (
        summary["total"] - (summary["stationary"] + summary["hmd"] + summary["mobile"])
    ).clip(lower=0)

    set_plot_style()

    colors = {
        "Stationary": "#0B3C5D",
        "HMD/VR": "#2A9D8F",
        "Mobile": "#A8E6CF",
        "NA": "#D7DEE3",
    }

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=300)
    left = np.zeros(len(count_table))
    y_labels = count_table.index.tolist()
    totals = summary["total"].to_numpy()
    percentage_labels = []

    for column in ["Stationary", "HMD/VR", "Mobile", "NA"]:
        values = count_table[column].to_numpy()
        bars = ax.barh(
            y_labels, values, left=left, color=colors[column], height=0.62, label=column
        )
        for bar, value, total in zip(bars, values, totals):
            pct_value = (value / total * 100) if total > 0 else 0
            if pct_value >= 9:
                label = ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{pct_value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if column in {"Stationary", "HMD/VR"} else "#1F1F1F",
                )
                percentage_labels.append((label, bar))
        left += values

    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)

    ax.set_title(
        "Paradigm Choice by Research Object", loc="left", pad=8, color="#1F1F1F"
    )
    ax.set_xlabel("Number of studies", color="#3A3A3A", labelpad=6)
    ax.set_ylabel("")
    max_total = int(summary["total"].max())
    ax.set_xlim(0, max_total * 1.12)
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#2A2A2A", length=0, pad=6)

    for i, (topic, total) in enumerate(summary["total"].items()):
        ax.text(
            total + max_total * 0.01,
            i,
            f"n={int(total)}",
            va="center",
            ha="left",
            fontsize=8,
            color="#555555",
        )

    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label, bar in percentage_labels:
        label_width = label.get_window_extent(renderer).width
        bar_width = bar.get_window_extent(renderer).width
        if label_width + 4 > bar_width:
            label.remove()

    ax.legend(frameon=False, loc="upper right", ncol=2)
    export_figure(fig, "fig3c_paradigm_by_research_object")
    plt.close(fig)


def plot_study_design_by_research_object(df: pd.DataFrame) -> None:
    topic_labels = [
        "Nature & restorative environments",
        "Architectural & built interior spaces",
        "Urban outdoor environments",
        "Multisensory & environmental stimuli",
        "Methods & technology",
    ]

    design_map = {
        1: "Lab",
        2: "Real-world",
        3: "Combined lab+field",
    }

    rows = []
    for _, row in df.iterrows():
        raw_topics = split_values(row.get("Research Topic"))
        mapped_topics = [topic for topic in raw_topics if topic in topic_labels]
        if not mapped_topics:
            continue

        design_code = pd.to_numeric(row.get("lab_realworld_binary"), errors="coerce")
        if pd.notna(design_code):
            design_label = design_map.get(int(design_code), "NA")
        else:
            design_label = "NA"

        for topic in mapped_topics:
            rows.append({"topic": topic, "design": design_label})

    if not rows:
        print(
            "  No research-object study-design data found; skipping study_design_by_research_object plot."
        )
        return

    topic_frame = pd.DataFrame(rows)
    summary = topic_frame.groupby("topic", sort=False).agg(
        total=("design", "size"),
        lab=("design", lambda s: s.eq("Lab").sum()),
        real_world=("design", lambda s: s.eq("Real-world").sum()),
        combined=("design", lambda s: s.eq("Combined lab+field").sum()),
    )

    summary = summary.reindex(
        [topic for topic in topic_labels if topic in summary.index]
    )
    summary = summary.dropna(subset=["total"])

    if summary.empty:
        print(
            "  No research-object study-design data found; skipping study_design_by_research_object plot."
        )
        return

    count_table = pd.DataFrame(
        {
            "Lab": summary["lab"],
            "Real-world": summary["real_world"],
            "Combined lab+field": summary["combined"],
        }
    )
    count_table["NA"] = (
        summary["total"]
        - (summary["lab"] + summary["real_world"] + summary["combined"])
    ).clip(lower=0)

    set_plot_style()

    colors = {
        "Lab": "#0B3C5D",
        "Real-world": "#2A9D8F",
        "Combined lab+field": "#A8E6CF",
        "NA": "#D7DEE3",
    }

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=300)
    left = np.zeros(len(count_table))
    y_labels = count_table.index.tolist()
    totals = summary["total"].to_numpy()

    for column in ["Lab", "Real-world", "Combined lab+field", "NA"]:
        values = count_table[column].to_numpy()
        bars = ax.barh(
            y_labels, values, left=left, color=colors[column], height=0.62, label=column
        )
        for bar, value, total in zip(bars, values, totals):
            pct_value = (value / total * 100) if total > 0 else 0
            if pct_value >= 9:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{pct_value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if column in {"Lab", "Real-world"} else "#1F1F1F",
                )
        left += values

    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)

    ax.set_title("Study Design by Research Object", loc="left", pad=8, color="#1F1F1F")
    ax.set_xlabel("Number of studies", color="#3A3A3A", labelpad=6)
    ax.set_ylabel("")
    max_total = int(summary["total"].max())
    ax.set_xlim(0, max_total * 1.12)
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#2A2A2A", length=0, pad=6)

    for i, (topic, total) in enumerate(summary["total"].items()):
        ax.text(
            total + max_total * 0.01,
            i,
            f"n={int(total)}",
            va="center",
            ha="left",
            fontsize=8,
            color="#555555",
        )

    ax.legend(frameon=False, loc="lower right", ncol=2)
    fig.tight_layout()
    export_figure(fig, "study_design_by_research_object")
    plt.close(fig)


def plot_non_reporting_completeness_by_topic(df: pd.DataFrame) -> None:
    topic_labels = {
        "Nature & restorative environments",
        "Architectural & built interior spaces",
        "Urban outdoor environments",
        "Multisensory & environmental stimuli",
        "Methods & technology",
    }

    topic_rows = []
    for _, row in df.iterrows():
        raw_topics = split_values(row.get("Research Topic"))
        mapped_topics = [topic for topic in raw_topics if topic in topic_labels]
        if not mapped_topics:
            continue
        for topic in mapped_topics:
            topic_rows.append(
                {
                    "topic": topic,
                    "reporting complete": bool(row.get("reporting complete", False)),
                }
            )

    if not topic_rows:
        print(
            "  No research topic data found; skipping non_reporting_completeness_by_topic plot."
        )
        return

    topic_frame = pd.DataFrame(topic_rows)
    summary = topic_frame.groupby("topic", sort=False).agg(
        total=("reporting complete", "size"),
        non_reporting_complete=("reporting complete", lambda s: (~s).sum()),
    )
    summary["non_reporting_completeness_pct"] = (
        summary["non_reporting_complete"] / summary["total"] * 100
    )
    summary = summary.sort_values("non_reporting_completeness_pct", ascending=True)

    set_plot_style()

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=300)
    bars = ax.barh(
        summary.index,
        summary["non_reporting_completeness_pct"],
        color="#0B3C5D",
        height=0.62,
    )

    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)

    ax.set_title(
        "Non-reporting completeness by Research Topic",
        loc="left",
        pad=8,
        color="#1F1F1F",
    )
    ax.set_xlabel("Non-reporting complete share (%)", color="#3A3A3A", labelpad=6)
    ax.set_ylabel("")
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#2A2A2A", length=0, pad=6)

    max_pct = (
        float(summary["non_reporting_completeness_pct"].max())
        if not summary.empty
        else 0.0
    )
    for bar, (_, row) in zip(bars, summary.iterrows()):
        ax.text(
            bar.get_width() + max_pct * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{row['non_reporting_completeness_pct']:.1f}%",
            va="center",
            ha="left",
            fontsize=8,
            color="#4A4A4A",
        )

    fig.tight_layout()
    export_figure(fig, "fig_non_reporting_completeness_by_topic")
    plt.close(fig)


def plot_analytic_domain(df: pd.DataFrame) -> None:
    total = len(df)
    domain_counts = pd.Series(
        {
            "Frequency domain": df["EEG_parameter_space"]
            .astype(str)
            .str.contains(r"frequency", case=False, regex=True, na=False)
            .sum(),
            "Time domain (ERP)": df["EEG_parameter_space"]
            .astype(str)
            .str.contains(r"time", case=False, regex=True, na=False)
            .sum(),
            "Functional connectivity": df["EEG_parameter_space"]
            .astype(str)
            .str.contains(r"connectivity", case=False, regex=True, na=False)
            .sum(),
            "ERSP": df["EEG_parameter_space"]
            .astype(str)
            .str.contains(r"ERD", case=False, regex=True, na=False)
            .sum(),
            "Proprietary output": df["EEG_parameter_space"]
            .astype(str)
            .str.contains(r"proprietary", case=False, regex=True, na=False)
            .sum(),
        }
    ).sort_values(ascending=True)

    if domain_counts.sum() == 0:
        print("  No EEG feature data found; skipping analytic_domain plot.")
        return

    set_plot_style()

    palette = {
        "Frequency domain": "#0B3C5D",
        "Time domain (ERP)": "#2A9D8F",
        "Functional connectivity": "#4CC9A6",
        "ERSP": "#6BA8B8",
        "Proprietary output": "#A8E6CF",
    }

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=300)
    bars = ax.barh(
        domain_counts.index,
        domain_counts.values,
        color=[palette[k] for k in domain_counts.index],
        height=0.62,
    )
    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.set_title("Analytic Domain Distribution", loc="left", pad=8, color="#1F1F1F")
    ax.set_xlabel("Number of papers", color="#3A3A3A", labelpad=6)
    ax.set_ylabel("")
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#2A2A2A", length=0, pad=6)

    max_count = int(domain_counts.max()) if not domain_counts.empty else 0
    for bar, count in zip(bars, domain_counts.values):
        ax.text(
            bar.get_width() + max_count * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{count / total * 100:.1f}%",
            va="center",
            ha="left",
            fontsize=8,
            color="#4A4A4A",
        )

    fig.tight_layout()
    export_figure(fig, "fig4a_analytic_domain_distribution")
    plt.close(fig)


def plot_frequency_bands(df: pd.DataFrame) -> None:
    freq_mask = (
        df["EEG_parameter_space"]
        .astype(str)
        .str.contains(r"frequency", case=False, regex=True, na=False)
    )
    ps_freq = df.loc[freq_mask, "EEG_parameter_space"].astype(str)
    freq_total = len(ps_freq)

    band_patterns = [
        ("Alpha", r"[⍺α]|alpha"),
        ("Beta", r"[𝛽β]|beta"),
        ("Theta", r"[𝜃θ]|theta"),
        ("Gamma", r"[λγ]|gamma"),
        ("Delta", r"[δ]|delta"),
    ]
    band_counts = pd.Series(
        {
            label: ps_freq.str.contains(pattern, case=False, regex=True, na=False).sum()
            for label, pattern in band_patterns
        }
    ).sort_values(ascending=True)

    if band_counts.sum() == 0:
        print("  No EEG parameter-space data found; skipping frequency_bands plot.")
        return

    set_plot_style()

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=300)
    bars = ax.barh(band_counts.index, band_counts.values, color="#0B7285", height=0.62)
    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.set_title("Frequency Band Prevalence", loc="left", pad=8, color="#1F1F1F")
    ax.set_xlabel("Number of frequency-domain papers", color="#3A3A3A", labelpad=6)
    ax.set_ylabel("")
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#2A2A2A", length=0, pad=6)

    max_count = int(band_counts.max()) if not band_counts.empty else 0
    for bar, count in zip(bars, band_counts.values):
        ax.text(
            bar.get_width() + max_count * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{count / freq_total * 100:.1f}%",
            va="center",
            ha="left",
            fontsize=8,
            color="#4A4A4A",
        )

    fig.tight_layout()
    export_figure(fig, "fig4b_frequency_band_prevalence")
    plt.close(fig)


def plot_multimodal_prevalence(df: pd.DataFrame) -> None:
    multimodal_df = df[df["other_measures"].notna()].copy()
    multimodal_total = len(multimodal_df)

    if multimodal_total == 0:
        print("  No multimodal studies found; skipping multimodal_prevalence plot.")
        return

    om = multimodal_df["other_measures"].astype(str).str.lower()
    modalities = {
        "ECG/PPG/BVP": om.str.contains(r"ecg|hrv|ppg|bvp", na=False),
        "EDA": om.str.contains(r"\beda\b|galvanic|gsr|skin conduct", na=False),
        "Eye-tracking": om.str.contains(r"eye.?track|eyetrack|pupillometry", na=False),
        "Blood pressure": om.str.contains(r"blood pressure", na=False),
        "Skin temperature": om.str.contains(r"skin temp|temperature", na=False),
        "Respiration": om.str.contains(r"resp", na=False),
        "EMG": om.str.contains(r"emg", na=False),
        "Motion/GPS": om.str.contains(r"gps|mocap", na=False),
        "EOG": om.str.contains(r"eog|electrooculo", na=False),
        "Biochemical/Wet Markers": om.str.contains(
            r"cortisol|alpha amylase|blood glucose|cytokines|cytokenes|genetics|wet markers",
            na=False,
        ),
        "fNIRS": om.str.contains(r"fnirs|fNIRS", na=False),
    }
    modality_counts = pd.Series(
        {name: mask.sum() for name, mask in modalities.items() if mask.sum() > 0}
    ).sort_values(ascending=True)

    if modality_counts.empty:
        print(
            "  No multimodal modality matches found; skipping multimodal_prevalence plot."
        )
        return

    set_plot_style()

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=300)
    bars = ax.barh(
        modality_counts.index, modality_counts.values, color="#2A9D8F", height=0.62
    )
    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)

    ax.set_title(
        "Modality Prevalence in Multimodal Studies", loc="left", pad=8, color="#1F1F1F"
    )
    ax.set_xlabel("Number of multimodal studies", color="#3A3A3A", labelpad=6)
    ax.set_ylabel("")
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#2A2A2A", length=0, pad=6)

    max_count = int(modality_counts.max()) if not modality_counts.empty else 0
    for bar, count in zip(bars, modality_counts.values):
        ax.text(
            bar.get_width() + max_count * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{count / multimodal_total * 100:.1f}%",
            va="center",
            ha="left",
            fontsize=8,
            color="#4A4A4A",
        )

    fig.tight_layout()
    export_figure(fig, "fig5a_multimodal_modality_prevalence")
    plt.close(fig)


def plot_multimodal_integration_pie(df: pd.DataFrame) -> None:
    eeg_only = df["other_measures"].isna().sum()
    multimodal = len(df) - eeg_only
    integrated = df["Fusion EEG-Other Modalities"].eq(1.0).sum()
    non_integrated = multimodal - integrated

    if multimodal == 0:
        print("  No multimodal studies found; skipping multimodal_integration plot.")
        return

    counts = pd.Series(
        {
            "EEG only": eeg_only,
            "Multimodal without integration": non_integrated,
            "Integrated multimodal": integrated,
        }
    )

    set_plot_style()

    palette = ["#16324F", "#A8E6CF", "#2A9D8F"]
    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=300)
    wedges, _, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        colors=palette,
        startangle=105,
        autopct=lambda p: f"{p:.1f}%" if p >= 4 else "",
        pctdistance=0.78,
        labeldistance=1.04,
        wedgeprops={"linewidth": 0.8, "edgecolor": "white"},
        textprops={"color": "#2A2A2A", "fontsize": 8},
    )
    for wedge, t in zip(wedges, autotexts):
        r, g, b, _ = wedge.get_facecolor()
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        t.set_color("white" if luminance < 0.55 else "#1F1F1F")
        t.set_fontsize(8)

    ax.set_title(
        "EEG-only vs Multimodal Integration", loc="left", pad=8, color="#1F1F1F"
    )
    ax.text(
        0.5,
        -0.08,
        f"N = {len(df)}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
        color="#555555",
    )
    plt.tight_layout()
    export_figure(fig, "fig5b_multimodal_integration_pie")
    plt.close(fig)


def plot_consumer_grade_distribution(df: pd.DataFrame) -> None:
    total = len(df)
    grade_col = "System grade (research vs consumer)"
    if grade_col not in df.columns:
        print(
            f"  Column '{grade_col}' not found; skipping consumer_grade_distribution plot."
        )
        return

    grades = (
        df[grade_col].fillna("NA").astype(str).str.strip().str.lower().value_counts()
    )
    counts = pd.Series(
        {
            "Consumer-grade": int(grades.get("consumer", 0)),
            "Research-grade": int(grades.get("research", 0)),
            "NA / Not reported": int(grades.get("na", 0) + grades.get("nan", 0)),
        }
    )

    if counts.sum() == 0:
        print(
            "  No EEG system grade data found; skipping consumer_grade_distribution plot."
        )
        return

    set_plot_style()
    plt.rcParams.update(
        {
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )

    colors = ["#0B3C5D", "#2A9D8F", "#D7DEE3"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=300)
    bars = ax.barh(counts.index, counts.values, color=colors, height=0.62)

    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)

    ax.set_title("EEG System Grade Distribution", loc="left", pad=8, color="#1F1F1F")
    ax.set_xlabel("Number of studies", color="#3A3A3A", labelpad=6)
    ax.set_ylabel("")
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#2A2A2A", length=0, pad=6)

    max_count = int(counts.max()) if not counts.empty else 0
    for bar, count in zip(bars, counts.values):
        pct_value = (count / total * 100) if total > 0 else 0
        ax.text(
            bar.get_width() + max_count * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{pct_value:.1f}%",
            va="center",
            ha="left",
            fontsize=10,
            color="#4A4A4A",
        )

    fig.tight_layout()
    export_figure(fig, "fig6a_consumer_grade_distribution")
    plt.close(fig)


def plot_top_eeg_systems(df: pd.DataFrame, top_n: int = 12) -> None:
    sys_counts = df["EEG_system"].dropna().astype(str).str.strip()
    sys_counts = sys_counts[sys_counts != ""].value_counts()

    if sys_counts.empty:
        print("  No EEG system data found; skipping top_eeg_systems plot.")
        return

    top_counts = sys_counts.head(top_n).sort_values(ascending=True)
    total = len(df)

    set_plot_style()
    plt.rcParams.update(
        {
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 10,
        }
    )

    fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=300)
    bars = ax.barh(top_counts.index, top_counts.values, color="#5E8CA8", height=0.62)

    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)

    ax.set_title("Top EEG Systems", loc="left", pad=8, color="#1F1F1F")
    ax.set_xlabel("Number of studies", color="#3A3A3A", labelpad=6)
    ax.set_ylabel("")
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#2A2A2A", length=0, pad=6)

    max_count = int(top_counts.max()) if not top_counts.empty else 0
    for bar, count in zip(bars, top_counts.values):
        pct_value = (count / total * 100) if total > 0 else 0
        ax.text(
            bar.get_width() + max_count * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{pct_value:.1f}%",
            va="center",
            ha="left",
            fontsize=10,
            color="#4A4A4A",
        )

    fig.tight_layout()
    export_figure(fig, "fig_top_eeg_systems")
    plt.close(fig)


def plot_eeg_company_by_grade(df: pd.DataFrame, top_n: int = 12) -> None:
    grade_col = "System grade (research vs consumer)"
    if grade_col not in df.columns or "EEG_company" not in df.columns:
        print("  EEG company or system grade column missing; skipping plot.")
        return

    company = df["EEG_company"].fillna("").astype(str).str.strip()
    grade = df[grade_col].fillna("").astype(str).str.strip().str.lower()
    grade = grade.where(grade.isin(["consumer", "research"]), "not reported")
    data = pd.DataFrame({"company": company, "grade": grade})
    data = data[data["company"] != ""]
    if data.empty:
        print("  No EEG company data found; skipping eeg_company_by_grade plot.")
        return

    ct = pd.crosstab(data["company"], data["grade"]).reindex(
        columns=["consumer", "research", "not reported"], fill_value=0
    )
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).head(top_n).index]
    ct = ct.iloc[::-1]

    set_plot_style()
    plt.rcParams.update(
        {
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 10,
        }
    )

    colors = {"consumer": "#0B3C5D", "research": "#2A9D8F", "not reported": "#D7DEE3"}
    labels = {
        "consumer": "Consumer-grade",
        "research": "Research-grade",
        "not reported": "Model not reported",
    }
    fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=300)
    left = pd.Series(0, index=ct.index)
    for g in ct.columns:
        if ct[g].sum() == 0:
            continue
        ax.barh(
            ct.index,
            ct[g],
            left=left,
            color=colors[g],
            height=0.62,
            label=labels[g],
        )
        left = left + ct[g]

    max_total = int(left.max())
    for y, total_n in enumerate(left):
        ax.text(
            total_n + max_total * 0.015,
            y,
            str(int(total_n)),
            va="center",
            ha="left",
            fontsize=10,
            color="#4A4A4A",
        )

    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)

    ax.set_title("EEG Companies by System Grade", loc="left", pad=8, color="#1F1F1F")
    ax.set_xlabel("Number of studies", color="#3A3A3A", labelpad=6)
    ax.set_ylabel("")
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#2A2A2A", length=0, pad=6)
    ax.legend(frameon=False, loc="lower right", fontsize=10)

    fig.tight_layout()
    export_figure(fig, "fig6b_eeg_company_by_grade")
    plt.close(fig)


def plot_data_availability(df: pd.DataFrame) -> None:
    availability_col = "Data Availability"
    year_col = "Year"
    availability_map = {
        0: "Not available",
        1: "Available upon request",
        2: "Openly available",
    }

    availability_frame = df[[year_col, availability_col]].copy()
    availability_frame[year_col] = pd.to_numeric(
        availability_frame[year_col], errors="coerce"
    )
    availability_frame = availability_frame.dropna(subset=[year_col])
    availability_frame = availability_frame[availability_frame[year_col] >= 2010]
    availability_frame[year_col] = availability_frame[year_col].astype(int)
    availability_frame[availability_col] = pd.to_numeric(
        availability_frame[availability_col], errors="coerce"
    )
    availability_frame["availability_label"] = availability_frame[availability_col].map(
        availability_map
    )
    availability_frame["availability_label"] = availability_frame[
        "availability_label"
    ].fillna("No statement")

    availability_counts = pd.crosstab(
        availability_frame[year_col],
        availability_frame["availability_label"],
    ).sort_index()

    category_order = [
        "Not available",
        "Available upon request",
        "Openly available",
        "No statement",
    ]
    availability_counts = availability_counts.reindex(
        columns=category_order, fill_value=0
    )
    availability_percent = (
        availability_counts.div(availability_counts.sum(axis=1), axis=0) * 100
    )

    set_plot_style()

    availability_palette = {
        "Not available": "#16324F",
        "Available upon request": "#2A9D8F",
        "Openly available": "#A8E6CF",
        "No statement": "#C8DDE8",
    }

    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=300)
    bottom = pd.Series(0, index=availability_percent.index, dtype=float)
    for category in category_order:
        values = availability_percent[category]
        bars = ax.bar(
            availability_percent.index,
            values,
            bottom=bottom,
            color=availability_palette[category],
            width=0.72,
            label=category,
        )
        for bar, value in zip(bars, values):
            if value >= 10:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white"
                    if category in {"Not available", "Available upon request"}
                    else "#1F1F1F",
                )
        bottom = bottom + values.fillna(0)

    year_totals = availability_counts.sum(axis=1)
    for year, n_papers in year_totals.items():
        ax.text(
            year,
            101,
            f"n={int(n_papers)}",
            ha="center",
            va="bottom",
            fontsize=7,
            color="#4A4A4A",
        )

    ax.set_title("Data Availability by Year", pad=8, loc="left", color="#1F1F1F")
    ax.set_xlabel("Year", color="#3A3A3A", labelpad=6)
    ax.set_ylabel("Within-year share (%)", color="#3A3A3A", labelpad=6)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#555555", length=0)
    ax.grid(axis="y", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)

    legend_handles = [
        mpatches.Patch(
            color=availability_palette["Not available"], label="Not available"
        ),
        mpatches.Patch(
            color=availability_palette["Available upon request"],
            label="Available upon request",
        ),
        mpatches.Patch(
            color=availability_palette["Openly available"], label="Openly available"
        ),
        mpatches.Patch(
            color=availability_palette["No statement"], label="No statement"
        ),
    ]
    ax.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=4,
        fontsize=7,
    )
    fig.tight_layout()
    export_figure(fig, "fig8_data_availability_by_year")
    plt.close(fig)


def plot_mean_age(df: pd.DataFrame) -> None:
    mean_age = pd.to_numeric(df["mean_age_participants"], errors="coerce").dropna()

    age_median = mean_age.median()
    age_q1 = mean_age.quantile(0.25)
    age_q3 = mean_age.quantile(0.75)

    set_plot_style()
    plt.rcParams.update(
        {
            "axes.titlesize": 16,
            "axes.labelsize": 14,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 15,
        }
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.hist(
        mean_age, bins=24, color="#6BA8B8", edgecolor="white", linewidth=0.8, alpha=0.9
    )
    ax.axvspan(
        age_q1,
        age_q3,
        alpha=0.15,
        color="#0B3C5D",
        label=f"IQR: {age_q1:.1f}–{age_q3:.1f}",
    )
    ax.axvline(
        age_median,
        color="#0B3C5D",
        linestyle="--",
        linewidth=1.5,
        label=f"Median: {age_median:.1f}",
        zorder=3,
    )

    ax.set_title(
        "Distribution of mean participant age", loc="left", pad=8, color="#1F1F1F"
    )
    ax.set_xlabel("Mean age participants", color="#3A3A3A")
    ax.set_ylabel("Number of studies", color="#3A3A3A")
    ax.grid(axis="y", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#555555", length=0)
    ax.legend(frameon=False, loc="upper right", fontsize=15)
    ax.set_ylim(0, 120)

    fig.tight_layout()
    export_figure(fig, "fig2b_mean_age_participants_distribution")
    plt.close(fig)


def plot_age_ranges(df: pd.DataFrame) -> None:
    def parse_age_interval(value: object):
        text = str(value).strip()
        if not text or text.upper() == "NA":
            return None
        if "-" in text:
            start_text, end_text = [p.strip() for p in text.split("-", 1)]
            start_match = re.search(r"\d+", start_text)
            end_match = re.search(r"\d+", end_text)
            if not start_match or not end_match:
                return None
            return {
                "label": f"{start_match.group(0)}-{end_match.group(0)}",
                "start": int(start_match.group(0)),
                "end": int(end_match.group(0)),
            }
        return None

    age_col = next(col for col in df.columns if col.lower() == "age_range")
    age_series = df[age_col].dropna().astype(str).str.strip()
    interval_records = [
        iv for iv in age_series.apply(parse_age_interval) if iv is not None
    ]

    if not interval_records:
        print("  No age interval data found; skipping age_ranges plot.")
        return

    study_intervals = pd.DataFrame(interval_records)
    interval_table = study_intervals.copy()
    interval_counts = interval_table["label"].value_counts().to_dict()
    interval_table = interval_table.drop_duplicates(subset=["label"]).copy()
    interval_table["count"] = (
        interval_table["label"].map(interval_counts).fillna(1).astype(int)
    )
    interval_table = interval_table.assign(
        midpoint=(interval_table["start"] + interval_table["end"]) / 2
    )
    interval_table = interval_table.sort_values(
        ["midpoint", "start", "end", "label"], ascending=[False, False, False, False]
    ).reset_index(drop=True)

    expanded_ages = []
    for _, row in interval_table.iterrows():
        expanded_ages.extend(range(int(row["start"]), int(row["end"]) + 1))

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    kde = stats.gaussian_kde(expanded_ages)
    x_range = np.linspace(min(expanded_ages) - 2, max(expanded_ages) + 2, 200)
    density = kde(x_range)
    num_ranges = len(interval_table)
    density_scaled = density / density.max() * max(1.0, num_ranges - 1)

    ax.fill_between(
        x_range,
        0,
        density_scaled,
        color="#d7dee8",
        alpha=0.65,
        label="Age density",
        zorder=0,
    )
    ax.plot(
        x_range, density_scaled, color="#a3b8c4", linewidth=1.2, alpha=0.75, zorder=1
    )

    x_left = min(expanded_ages) - 2
    x_right = max(expanded_ages) + 2
    y_top = num_ranges - 0.5
    ax.axvspan(x_left, 21, color="#cfcfcf", alpha=0.3, zorder=0.5)
    ax.axvspan(60, x_right, color="#c4c4c4", alpha=0.3, zorder=0.5)
    ax.text(
        (x_left + 21) / 2,
        y_top * 0.96,
        "<21",
        ha="center",
        va="top",
        fontsize=7,
        color="#6d6d6d",
    )
    ax.text(
        (60 + x_right) / 2,
        y_top * 0.96,
        ">60",
        ha="center",
        va="top",
        fontsize=7,
        color="#6d6d6d",
    )

    segments = [
        [(row["start"], idx), (row["end"], idx)]
        for idx, row in interval_table.iterrows()
    ]
    lc = LineCollection(
        segments, colors="#0b7285", linewidths=2.2, alpha=0.75, zorder=2
    )
    ax.add_collection(lc)

    ax.set_xlim(x_left, x_right)
    ax.set_ylim(-0.5, y_top)
    ax.set_yticks([])
    ax.set_xlabel("Age", fontsize=8)
    ax.set_ylabel("Reported age ranges", fontsize=8)
    ax.set_title("Age ranges with distribution", fontsize=10, pad=10)
    ax.grid(axis="x", color="#d9d9d9", linewidth=0.6, alpha=0.7)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        mpatches.Patch(color="#d7dee8", label="Age coverage density"),
        mpatches.Patch(color="#0b7285", label="Reported ranges"),
    ]
    ax.legend(handles=legend_handles, frameon=True, loc="upper right", fontsize=7)
    fig.tight_layout()
    export_figure(fig, "fig2c_age_ranges_distribution")
    plt.close(fig)


def plot_age_coverage(df: pd.DataFrame) -> None:
    def parse_age_interval(value: object):
        text = str(value).strip()
        if not text or text.upper() == "NA" or "-" not in text:
            return None
        start_text, end_text = [p.strip() for p in text.split("-", 1)]
        start_match = re.search(r"\d+", start_text)
        end_match = re.search(r"\d+", end_text)
        if not start_match or not end_match:
            return None
        return int(start_match.group(0)), int(end_match.group(0))

    age_col = next(col for col in df.columns if col.lower() == "age_range")
    age_series = df[age_col].dropna().astype(str).str.strip()
    intervals = [iv for iv in age_series.apply(parse_age_interval) if iv is not None]

    if not intervals:
        print("  No age interval data found; skipping age_coverage plot.")
        return

    ages = []
    for start, end in intervals:
        ages.extend(range(start, end + 1))

    coverage = pd.Series(ages).value_counts().sort_index()
    age_axis = np.arange(int(coverage.index.min()), int(coverage.index.max()) + 1)
    coverage = coverage.reindex(age_axis, fill_value=0)

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.fill_between(age_axis, coverage.values, color="#0b7285", alpha=0.18)
    ax.plot(age_axis, coverage.values, color="#0b7285", linewidth=2.0)
    ax.scatter(
        age_axis, coverage.values, s=10, color="#0b7285", alpha=0.65, linewidths=0
    )

    ax.set_title("Age coverage across reported ranges", fontsize=11, pad=10)
    ax.set_xlabel("Age", fontsize=8)
    ax.set_ylabel("Number of ranges covering age", fontsize=8)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.6, alpha=0.7)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    export_figure(fig, "age_coverage_curve")
    plt.close(fig)


def plot_publication_year(df: pd.DataFrame) -> None:
    set_plot_style()
    plt.rcParams.update(
        {
            "axes.titlesize": 16,
            "axes.labelsize": 14,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 15,
        }
    )

    years = pd.to_numeric(df["Year"], errors="coerce").dropna()
    if years.empty:
        print("  No year data found; skipping publication_year plot.")
        return
    year_median = years.median()

    BREAK_START = 1984
    BREAK_END = 2005

    years_left = years[years < BREAK_START]
    years_right = years[years >= BREAK_END]

    if years_left.empty or years_right.empty:
        print(
            "  Year distribution does not span the intended break; skipping publication_year plot."
        )
        return

    left_min, left_max = int(years_left.min()), BREAK_START - 1
    right_min, right_max = BREAK_END, int(years.max())

    bins_left = np.arange(left_min - 0.5, left_max + 1.5, 1)
    bins_right = np.arange(right_min - 0.5, right_max + 1.5, 1)

    left_span = left_max - left_min + 1
    right_span = right_max - right_min + 1

    fig, (ax_l, ax_r) = plt.subplots(
        1,
        2,
        figsize=(7.2, 4.6),
        dpi=300,
        gridspec_kw={"width_ratios": [left_span, right_span], "wspace": 0.04},
    )
    fig.patch.set_facecolor("white")

    bar_kw = {"color": "#5E8CA8", "edgecolor": "white", "linewidth": 0.8, "alpha": 0.9}
    ax_l.hist(years_left, bins=bins_left, **bar_kw)
    ax_r.hist(years_right, bins=bins_right, **bar_kw)

    if ax_r.patches:
        ax_r.patches[-1].set_hatch("///")

    y_max = 120
    ax_l.set_ylim(0, y_max)
    ax_r.set_ylim(0, y_max)
    ax_r.set_yticklabels([])
    ax_r.tick_params(axis="y", length=0)

    if year_median < BREAK_START:
        ax_l.axvline(
            year_median,
            color="#0B3C5D",
            linestyle="--",
            linewidth=1.5,
            label=f"Median: {int(year_median)}",
            zorder=3,
        )
    else:
        ax_r.axvline(
            year_median,
            color="#0B3C5D",
            linestyle="--",
            linewidth=1.5,
            label=f"Median: {int(year_median)}",
            zorder=3,
        )

    ax_l.set_ylabel("Number of studies", color="#3A3A3A")
    ax_l.set_xlabel("")
    ax_r.set_xlabel("")
    fig.text(0.5, 0.01, "Year", ha="center", va="bottom", fontsize=14, color="#3A3A3A")
    ax_l.set_title("Publication year distribution", loc="left", pad=8, color="#1F1F1F")
    ax_l.set_xticks([1981])

    ax_l.margins(y=0.12)
    ax_r.margins(y=0.12)
    ax_l.set_ylim(0, y_max)
    ax_r.set_ylim(0, y_max)

    for ax in (ax_l, ax_r):
        ax.grid(axis="y", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
        ax.set_axisbelow(True)
        for spine in ["top", "right", "left"]:
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", colors="#555555", length=0)
        ax.tick_params(axis="y", colors="#555555", length=0)

    ax_l.spines["right"].set_visible(False)
    ax_r.spines["left"].set_visible(False)

    ax_l.text(
        1981,
        8,
        "Ulrich, 1981",
        ha="center",
        va="bottom",
        fontsize=11,
        color="#555555",
        zorder=5,
        clip_on=False,
    )

    d_x, d_y = 0.008, 0.025

    def add_break_marks(ax, side):
        x_fig, _ = ax.transAxes.transform((1.0 if side == "right" else 0.0, 0.0))
        x_fig /= fig.bbox.width
        _, y_fig = ax.transAxes.transform((0.0, 0.0))
        y_fig /= fig.bbox.height
        for x_offset in (-0.012, 0.0):
            x0 = x_fig + x_offset - d_x
            x1 = x_fig + x_offset + d_x
            y0 = y_fig - d_y
            y1 = y_fig + d_y
            fig.lines.append(
                plt.Line2D(
                    [x0, x1],
                    [y0, y1],
                    transform=fig.transFigure,
                    color="#888888",
                    linewidth=1.1,
                    clip_on=False,
                    zorder=10,
                )
            )

    add_break_marks(ax_l, "right")
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.13, top=0.90, wspace=0.04)
    export_figure(fig, "fig2a_publication_year_distribution")
    plt.close(fig)


def plot_sex_split(df: pd.DataFrame) -> None:
    sex_raw = df["sex_perc_male"].astype(str).str.strip()
    sex_clean = sex_raw.str.replace("%", "", regex=False).str.strip()
    sex = pd.to_numeric(sex_clean, errors="coerce").dropna()

    if sex.empty:
        print("  No sex data found; skipping sex_split plot.")
        return

    sex_min = sex.min()
    sex_max = sex.max()

    set_plot_style()
    plt.rcParams.update(
        {
            "axes.titlesize": 16,
            "axes.labelsize": 14,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 15,
        }
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.hist(sex, bins=24, color="#2A9D8F", edgecolor="white", linewidth=0.8, alpha=0.9)
    ax.axvspan(sex_min - 5, 50, color="#E8D4D4", alpha=0.2, zorder=0)
    ax.axvspan(50, sex_max + 5, color="#D4E8E8", alpha=0.2, zorder=0)

    y_top = ax.get_ylim()[1]
    ax.text(
        25, y_top * 0.92, "Female majority", ha="center", fontsize=9, color="#8B5A5A"
    )
    ax.text(75, y_top * 0.92, "Male majority", ha="center", fontsize=9, color="#5A8B8B")

    ax.set_title(
        "Distribution of sex split (% male)", loc="left", pad=8, color="#1F1F1F"
    )
    ax.set_xlabel("Percentage male", color="#3A3A3A")
    ax.set_ylabel("Number of studies", color="#3A3A3A")
    ax.set_xlim(sex_min - 5, sex_max + 5)
    ax.grid(axis="y", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#555555", length=0)

    fig.tight_layout()
    export_figure(fig, "fig2d_sex_split_distribution")
    plt.close(fig)


def plot_reporting_criteria(df: pd.DataFrame) -> None:
    required_rates: list[tuple[str, float]] = []
    for col, label in NECESSARY_COLS.items():
        required_rates.append((label, df[f"rep_{col}"].mean()))
    required_rates.sort(key=lambda item: item[1])

    if not required_rates:
        print("  No reporting criteria found; skipping reporting_criteria plot.")
        return

    set_plot_style()

    labels = [label for label, _ in required_rates]
    values = [rate * 100 for _, rate in required_rates]
    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=300)
    bars = ax.barh(labels, values, color="#0B3C5D", height=0.62)
    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.set_title(
        "Reporting Completeness Criteria Reporting Rates",
        loc="left",
        pad=8,
        color="#1F1F1F",
    )
    ax.set_xlabel("Papers reporting the criterion (%)", color="#3A3A3A", labelpad=6)
    ax.set_ylabel("")
    ax.set_xlim(0, 100)
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#2A2A2A", length=0, pad=6)

    for bar, value in zip(bars, values):
        ax.text(
            min(bar.get_width() + 1.5, 99.0),
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            ha="left",
            fontsize=8,
            color="#4A4A4A",
        )

    fig.tight_layout()
    export_figure(fig, "fig7a_reporting_criteria_reporting")
    plt.close(fig)


def plot_reporting_summary(df: pd.DataFrame) -> None:
    if "reporting complete" not in df.columns:
        print(
            "  Reporting completeness scores not available; skipping reporting_summary plot."
        )
        return

    reporting_complete = int(df["reporting complete"].sum())
    non_reporting_complete = int(len(df) - reporting_complete)

    if len(df) == 0:
        print("  No studies found; skipping reporting_summary plot.")
        return

    set_plot_style()

    counts = pd.Series(
        {
            "Reporting complete": reporting_complete,
            "Non-reporting complete": non_reporting_complete,
        }
    )

    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=300)
    colors = ["#2A9D8F", "#16324F"]
    wedges, _, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        colors=colors,
        startangle=105,
        autopct=lambda p: f"{p:.1f}%" if p >= 4 else "",
        pctdistance=0.78,
        labeldistance=1.04,
        wedgeprops={"linewidth": 0.9, "edgecolor": "white"},
        textprops={"color": "#2A2A2A", "fontsize": 9},
    )
    for wedge, autotext in zip(wedges, autotexts):
        r, g, b, _ = wedge.get_facecolor()
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        autotext.set_color("white" if luminance < 0.52 else "#3A3A3A")
        autotext.set_fontsize(9)

    ax.set_title(
        "Reporting Complete vs Non-Reporting Complete Studies",
        loc="left",
        pad=8,
        color="#1F1F1F",
    )
    ax.text(
        0,
        -1.15,
        f"Reporting complete: {reporting_complete}  |  Non-reporting complete: {non_reporting_complete}",
        ha="center",
        va="top",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout()
    export_figure(fig, "fig_reporting_summary")
    plt.close(fig)


def plot_reporting_completeness_by_venue(df: pd.DataFrame) -> None:
    if "reporting complete" not in df.columns:
        print(
            "  Reporting completeness scores not available; skipping reporting_completeness_by_venue plot."
        )
        return

    venue_frame = df.copy()
    venue_counts = venue_frame["venue_domain"].value_counts()
    venue_summary = venue_frame.groupby("venue_domain")["reporting complete"].agg(
        total="size", reporting_complete="sum"
    )
    venue_summary["reporting_complete_pct"] = (
        venue_summary["reporting_complete"] / venue_summary["total"] * 100
    )
    venue_summary = venue_summary.reindex(venue_counts.index).dropna(
        subset=["reporting_complete_pct"]
    )

    if venue_summary.empty:
        print("  No venue groups found; skipping reporting_completeness_by_venue plot.")
        return

    venue_summary = venue_summary.sort_values("reporting_complete_pct", ascending=True)

    set_plot_style()

    palette = {
        "Architecture / Built-environment / Design": "#0B3C5D",
        "Nature / Environment / Landscape / Health": "#2A9D8F",
        "Engineering / Acoustics / Technology": "#4CC9A6",
        "Neuroscience / Psychology": "#6BA8B8",
        "Other / Unclassified": "#A8E6CF",
    }

    labels = venue_summary.index.tolist()
    values = venue_summary["reporting_complete_pct"].tolist()
    colors = [palette.get(label, "#7C817A") for label in labels]

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=300)
    bars = ax.barh(labels, values, color=colors, height=0.62)
    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)

    ax.set_title(
        "Reporting Complete Studies by Publishing Venue Domain",
        loc="left",
        pad=8,
        color="#1F1F1F",
    )
    ax.set_xlabel(
        "Reporting complete share within venue group (%)", color="#3A3A3A", labelpad=6
    )
    ax.set_ylabel("")
    ax.set_xlim(0, 100)
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#2A2A2A", length=0, pad=6)

    for bar, (_, row) in zip(bars, venue_summary.iterrows()):
        ax.text(
            min(bar.get_width() + 1.5, 99.0),
            bar.get_y() + bar.get_height() / 2,
            f"{row['reporting_complete_pct']:.1f}%",
            va="center",
            ha="left",
            fontsize=8,
            color="#4A4A4A",
        )

    fig.tight_layout()
    export_figure(fig, "fig_reporting_completeness_by_venue")
    plt.close(fig)


def plot_top_journals(df: pd.DataFrame, top_n: int = 10) -> None:
    journal_counts = df["Journal"].dropna().astype(str).str.strip()
    journal_counts = journal_counts[journal_counts != ""].value_counts()

    if journal_counts.empty:
        print("  No journal data found; skipping top_journals plot.")
        return

    top_counts = journal_counts.head(top_n)
    other_count = (
        int(journal_counts.iloc[top_n:].sum()) if len(journal_counts) > top_n else 0
    )
    if other_count > 0:
        top_counts.loc["Other"] = other_count

    top_counts = top_counts.sort_values(ascending=True)
    total = int(top_counts.sum())

    set_plot_style()

    colors = [
        "#6BA8B8" if label != "Other" else "#A8E6CF" for label in top_counts.index
    ]
    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=300)
    bars = ax.barh(top_counts.index, top_counts.values, color=colors, height=0.62)
    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)

    ax.set_title(
        "Top Journals (Remaining as Other)", loc="left", pad=8, color="#1F1F1F"
    )
    ax.set_xlabel("Number of papers", color="#3A3A3A", labelpad=6)
    ax.set_ylabel("")
    ax.tick_params(axis="x", colors="#555555", length=0)
    ax.tick_params(axis="y", colors="#2A2A2A", length=0, pad=6)

    max_count = int(top_counts.max())
    for bar, count in zip(bars, top_counts.values):
        pct_value = count / total * 100 if total > 0 else 0
        ax.text(
            bar.get_width() + max_count * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{pct_value:.1f}%",
            va="center",
            ha="left",
            fontsize=8,
            color="#4A4A4A",
        )

    fig.tight_layout()
    export_figure(fig, "top_journals_distribution")
    plt.close(fig)


def plot_journal_category_pie(df: pd.DataFrame) -> None:
    venue_labels = df["venue_domain"]
    venue_counts = venue_labels.value_counts()

    if venue_counts.empty:
        print("  No journal category data found; skipping journal_category_pie plot.")
        return

    set_plot_style()

    palette = {
        "Architecture / Design / Built Environment": "#0B3C5D",
        "Nature / Landscape / Environment / Ecology": "#2A9D8F",
        "Engineering / Technology / Acoustics / Thermal": "#4CC9A6",
        "Neuroscience / Psychology / Medicine": "#6BA8B8",
        "Multidisciplinary": "#A8E6CF",
    }
    colors = [palette.get(label, "#7C817A") for label in venue_counts.index]

    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=300)
    wedges, _, autotexts = ax.pie(
        venue_counts.values,
        labels=venue_counts.index,
        colors=colors,
        startangle=105,
        autopct=lambda p: f"{p:.1f}%" if p >= 4 else "",
        pctdistance=0.78,
        labeldistance=1.04,
        wedgeprops={"linewidth": 0.8, "edgecolor": "white"},
        textprops={"color": "#2A2A2A", "fontsize": 8},
    )
    for wedge, autotext in zip(wedges, autotexts):
        r, g, b, _ = wedge.get_facecolor()
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        autotext.set_color("white" if luminance < 0.52 else "#3A3A3A")
        autotext.set_fontsize(8)

    ax.set_title("Journal Category Distribution", loc="left", pad=8, color="#1F1F1F")
    fig.tight_layout()
    export_figure(fig, "journal_category_distribution")
    plt.close(fig)


def plot_sensitivity_loo(loo: pd.DataFrame) -> None:
    """Overall reporting-complete rate per leave-one-out scenario."""
    overall = loo[loo["metric"].eq("overall")].copy()
    if overall.empty:
        print("  No sensitivity results; skipping sensitivity_loo plot.")
        return
    headline = overall.iloc[0]
    others = overall.iloc[1:].sort_values("pct_complete")
    plot_rows = pd.concat([headline.to_frame().T, others])

    set_plot_style()
    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=300)
    y = np.arange(len(plot_rows))[::-1]
    values = plot_rows["pct_complete"].astype(float).to_numpy()
    colors = ["#2A9D8F"] + ["#0B3C5D"] * (len(plot_rows) - 1)

    ax.hlines(y, 0, values, color="#D9D7D0", linewidth=1.2)
    ax.scatter(values, y, color=colors, s=42, zorder=3)
    ax.axvline(
        float(headline["pct_complete"]), color="#2A9D8F", linestyle="--", linewidth=0.9
    )

    for yi, (_, r) in zip(y, plot_rows.iterrows()):
        ax.text(
            float(r["pct_complete"]) + 0.4,
            yi,
            f"{float(r['pct_complete']):.1f}%  ({int(r['n_complete'])}/{int(r['n'])})",
            va="center",
            ha="left",
            fontsize=8,
            color="#4A4A4A",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(plot_rows["scenario"])
    ax.set_xlim(0, max(values.max() * 1.35, 10))
    ax.set_xlabel("Reporting-complete studies (%)", color="#3A3A3A", labelpad=6)
    ax.set_title(
        "Sensitivity of reporting completeness to each criterion",
        loc="left",
        pad=8,
        color="#1F1F1F",
    )
    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="both", length=0)

    fig.tight_layout()
    export_figure(fig, "fig7b_sensitivity_loo_overall")
    plt.close(fig)


def plot_sensitivity_subgroups(summary: pd.DataFrame) -> None:
    """Headline value and leave-one-out range for every subgroup metric."""
    sub = summary[summary["metric"].ne("overall")].copy()
    if sub.empty:
        print("  No subgroup sensitivity results; skipping plot.")
        return

    metric_titles = {
        "venue_domain": "Publication venue",
        "research_topic": "Research topic",
        "country": "First-author country",
        "system_grade": "System grade",
        "study_design": "Study design",
    }

    set_plot_style()
    fig, ax = plt.subplots(figsize=(7.8, 0.28 * len(sub) + 1.6), dpi=300)

    labels: list[str] = []
    y_positions: list[float] = []
    y = 0.0
    section_breaks: list[tuple[float, str]] = []
    for metric, group_rows in sub.groupby("metric", sort=False):
        section_breaks.append((y, metric_titles.get(metric, metric)))
        y += 1.0
        for _, r in group_rows.iterrows():
            y_positions.append(y)
            labels.append(f"{str(r['group'])[:40]} (n={int(r['n'])})")
            ax.hlines(
                y,
                float(r["loo_min_pct_complete"]),
                float(r["loo_max_pct_complete"]),
                color="#9FB7C9",
                linewidth=3,
            )
            ax.scatter(
                float(r["headline_pct_complete"]), y, color="#2A9D8F", s=24, zorder=3
            )
            ax.scatter(
                float(r["loo_max_pct_complete"]), y, color="#0B3C5D", s=14, zorder=3
            )
            y += 1.0
        y += 0.4

    for yb, title in section_breaks:
        ax.text(
            0, yb, title, fontsize=8.5, fontweight="bold", color="#1F1F1F", va="center"
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    x_max = float(sub["loo_max_pct_complete"].max())
    ax.set_xlim(0, max(10.0, np.ceil(x_max * 1.15 / 5) * 5))
    ax.set_xlabel("Reporting-complete studies (%)", color="#3A3A3A", labelpad=6)
    ax.set_title(
        "Reporting completeness by subgroup: headline (teal) and leave-one-out range",
        loc="left",
        pad=8,
        color="#1F1F1F",
    )
    ax.grid(axis="x", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="both", length=0)

    fig.tight_layout()
    export_figure(fig, "figS_sensitivity_loo_subgroups")
    plt.close(fig)


def plot_sensitivity_threshold(threshold: pd.DataFrame) -> None:
    """Share of studies meeting at least k of the reporting criteria."""
    if threshold.empty:
        print("  No threshold results; skipping sensitivity_threshold plot.")
        return
    thr = threshold.sort_values("min_criteria_met")
    n_crit = int(thr["min_criteria_met"].max())

    set_plot_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
    x = thr["min_criteria_met"].astype(int).to_numpy()
    values = thr["pct_studies"].astype(float).to_numpy()
    colors = ["#2A9D8F" if k == n_crit else "#0B3C5D" for k in x]
    bars = ax.bar(x, values, color=colors, width=0.62)

    for bar, (_, r) in zip(bars, thr.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{float(r['pct_studies']):.1f}%\n({int(r['n_studies'])})",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#4A4A4A",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"≥{k}" if k < x[-1] else str(k) for k in x])
    ax.set_ylim(0, 115)
    ax.set_xlabel(
        f"Minimum number of criteria met (of {n_crit})", color="#3A3A3A", labelpad=6
    )
    ax.set_ylabel("Studies (%)", color="#3A3A3A")
    ax.set_title(
        "Graded reporting-completeness threshold", loc="left", pad=8, color="#1F1F1F"
    )
    ax.grid(axis="y", color="#D9D7D0", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="both", length=0)

    fig.tight_layout()
    export_figure(fig, "fig7c_sensitivity_threshold")
    plt.close(fig)

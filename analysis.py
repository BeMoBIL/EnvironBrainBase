"""
Corpus analysis for: "Before the evidence is built: A credibility crisis in
EEG Research in Environmental Neuroscience"

Computes every metric reported in the review paper, organised by section.
Reads papers.csv directly (raw column names, no rename map dependency).

Optionally generates plots for each analysis section if plots is True. Plots are saved to ./exports/ in SVG and PNG formats.

Usage:
    python analysis.py
    python analysis.py --csv path/to/papers.csv
    python analysis.py --rater1 path/to/rater1.csv --rater2 path/to/rater2.csv

Inter-rater analysis runs automatically using data/rater1.csv and data/rater2.csv
unless alternative paths are supplied.
Kappa intervals use 10,000 paired bootstrap resamples and a fixed random seed.
"""

# %% Imports

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from plots import (
    EXPORT_DIR,
    plot_age_coverage,
    plot_age_ranges,
    plot_analytic_domain,
    plot_consumer_grade_distribution,
    plot_data_availability,
    plot_eeg_company_by_grade,
    plot_frequency_bands,
    plot_journal_category_pie,
    plot_mean_age,
    plot_motivation,
    plot_multimodal_integration_pie,
    plot_multimodal_prevalence,
    plot_non_reporting_completeness_by_topic,
    plot_paradigm_by_research_object,
    plot_publication_year,
    plot_reporting_completeness_by_venue,
    plot_reporting_criteria,
    plot_reporting_summary,
    plot_research_topic,
    plot_sensitivity_loo,
    plot_sensitivity_subgroups,
    plot_sensitivity_threshold,
    plot_sex_split,
    plot_study_design,
    plot_study_design_by_research_object,
    plot_top_eeg_systems,
    plot_top_journals,
)

# %%
# =============================================================================
# CONFIGURATION
# =============================================================================


# --- Reporting completeness criteria (raw CSV column names) ---
NECESSARY_COLS: dict[str, str] = {
    "SR_in_Hz": "Sample rate",
    "online_filters": "Hardware filter settings",
    "offline_filters": "Offline filters applied",
    "num_channels": "Number of channels",
    "electrode_locations": "Electrode locations",
    "reference": "Reference scheme",
    "artifact_rejection": "Artifact rejection",
}
GOOD_COLS: dict[str, str] = {
    "channel_interpolation": "Channel interpolation",
    "Impedance": "Impedance",
    "EEG_company": "EEG company",
    "EEG_system": "EEG system",
    "electrode_type": "Electrode type",
}
N_MAX = len(NECESSARY_COLS)  # 9
DEFAULT_RATER1 = Path(__file__).resolve().parent / "data" / "rater1.csv"
DEFAULT_RATER2 = Path(__file__).resolve().parent / "data" / "rater2.csv"

ABSENT: frozenset[str] = frozenset(
    {
        "",
        "na",
        "n/a",
        "nan",
        "nr",
        "unknown",
        "none",
        "0",
        "0.0",
        "na / na",
        "na/na",
        "na-na",
        "not reported",
        "not available",
        "not applicable",
    }
)


# Western countries (for geographic analysis)
WESTERN = {
    "usa",
    "uk",
    "germany",
    "australia",
    "canada",
    "netherlands",
    "sweden",
    "norway",
    "denmark",
    "finland",
    "france",
    "italy",
    "spain",
    "portugal",
    "switzerland",
    "austria",
    "belgium",
    "new zealand",
    "ireland",
    "greece",
    "poland",
    "czech republic",
    "hungary",
    "israel",
}


# %%
# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def sep(title: str, width: int = 70) -> None:
    print(f"\n{'=' * width}")
    print(f"  {title}")
    print("=" * width)


def pct(n: int, total: int) -> str:
    return f"{n} ({100 * n / total:.1f}%)"


def is_present(val: object) -> bool:
    if pd.isna(val):
        return False
    return str(val).strip().lower() not in ABSENT


def score_row(row: pd.Series) -> dict:
    # Prefix with "rep_" to avoid colliding with original CSV columns
    flags = {f"rep_{col}": is_present(row.get(col, "")) for col in NECESSARY_COLS}
    good = {f"good_{col}": is_present(row.get(col, "")) for col in GOOD_COLS}
    n = sum(flags.values())
    g = sum(good.values())
    return {
        **flags,
        **good,
        "n_necessary": n,
        "n_good": g,
        "reporting complete": n == N_MAX,
    }


def parse_pct(val: object) -> float | None:
    """Parse '50%' or '0.5' style values to a 0–100 float."""
    if pd.isna(val):
        return None
    s = str(val).strip().replace("%", "")
    try:
        v = float(s)
        return v if v <= 100 else None
    except ValueError:
        return None


def parse_multicoded(val: object) -> list[str]:
    """Split '1, 2' or '1,2' style cells into a list of stripped tokens."""
    if pd.isna(val):
        return []
    return [t.strip() for t in re.split(r"[,;/]", str(val)) if t.strip()]


# %%
# =============================================================================
# ANALYSIS SECTIONS
# =============================================================================


def section_corpus_overview(df: pd.DataFrame) -> None:
    total = len(df)
    sep("1. CORPUS OVERVIEW")
    print(f"  Total papers (non-blank rows): {total}")
    print(f"  Year range: {int(df['Year'].min())} – {int(df['Year'].max())}")
    n_2020 = (df["Year"] >= 2020).sum()
    print(f"  Published 2020 onwards: {pct(n_2020, total)}")

    n_part = pd.to_numeric(df["num_participants"], errors="coerce")
    total_part = int(n_part.sum())
    print(
        f"\n  Total participants (sum): {total_part:,} "
        "-note that some studies included here might use the same "
        "participants across multiple papers-"
    )
    print(f"  Participant N reporting:  {n_part.notna().sum()} studies")
    print(f"  Median N per study:       {n_part.median():.0f}")
    print(
        f"  IQR:                      {n_part.quantile(0.25):.0f} – {n_part.quantile(0.75):.0f}"
    )
    print(f"  Range:                    {int(n_part.min())} – {int(n_part.max())}")


def section_study_design(df: pd.DataFrame) -> None:
    total = len(df)
    sep("2. STUDY DESIGN  (lab / real-world / combined)")
    lab = df["lab_realworld_binary"].eq(1).sum()
    realworld = df["lab_realworld_binary"].eq(2).sum()
    combined = df["lab_realworld_binary"].eq(3).sum()
    hmd = (
        df["EEG_system_mobile_stationary"]
        .str.lower()
        .str.strip()
        .eq("stat - hmd")
        .sum()
    )

    print(f"  Lab (incl. HMD/VR): {pct(lab, total)}")
    print(f"    of which HMD/VR:  {pct(hmd, lab)}")
    print(f"  Real-world:         {pct(realworld, total)}")
    print(f"  Combined lab+field: {pct(combined, total)}")

    # -------------------------------------------------------------------------------------
    lab_and_mobile = (
        df["lab_realworld_binary"].eq(1)
        & df["EEG_system_mobile_stationary"]
        .str.lower()
        .str.strip()
        .str.contains("mobile", na=False)
    ).sum()
    print(f"  Mobile protocols in lab: {pct(lab_and_mobile, total)}")

    real_world_and_mobile = (
        df["lab_realworld_binary"].eq(2)
        & df["EEG_system_mobile_stationary"]
        .str.lower()
        .str.strip()
        .str.contains("mobile", na=False)
    ).sum()
    print(f"  Mobile protocols in real-world: {pct(real_world_and_mobile, total)}")

    mobile_system_used_stat = (
        df["system_mobility_score"].astype(str).str.strip().str.match(r"^[12345]\s*-")
        & df["EEG_system_mobile_stationary"].str.lower().str.strip().eq("stat")
        & df["lab_realworld_binary"].eq(2)
    ).sum()
    print(
        f"  Mobile enabled systems used stationary outside lab: {pct(mobile_system_used_stat, total)}"
    )

    # -------------------------------------------------------------------------------------

    sep("  Mobility breakdown (EEG_system_mobile_stationary)")
    mob = (
        df["EEG_system_mobile_stationary"]
        .str.lower()
        .str.strip()
        .value_counts(dropna=False)
    )
    for val, cnt in mob.items():
        print(f"    {val!s:<30} {pct(cnt, total)}")


def section_demographics(df: pd.DataFrame) -> None:
    total = len(df)
    sep("3. PARTICIPANT DEMOGRAPHICS")

    # Age
    age = pd.to_numeric(df["mean_age_participants"], errors="coerce")
    age_n = age.notna().sum()
    print(f"  Mean age reported: {age_n} of {total} studies")
    print(
        f"  Median study mean age: {age.median():.1f} y  (range {age.min():.2f} – {age.max():.2f})"
    )
    age_valid = age.dropna()
    minors = (age_valid < 18).sum()
    ya = ((age_valid >= 18) & (age_valid < 30)).sum()
    adults = ((age_valid >= 30) & (age_valid < 50)).sum()
    older = (age_valid >= 50).sum()
    print(f"  Age groups (of {age_n} reporting):")
    print(f"    < 18:    {pct(minors, age_n)}")
    print(f"    18–29:   {pct(ya, age_n)}")
    print(f"    30–49:   {pct(adults, age_n)}")
    print(f"    50+:     {pct(older, age_n)}")

    # Sex
    sex_raw = df["sex_perc_male"].apply(parse_pct).dropna()
    sex_n = len(sex_raw)
    print(f"\n  Sex composition reported: {sex_n} of {total} studies")
    print(f"  Median % male: {sex_raw.median():.1f}%")
    balanced = ((sex_raw >= 40) & (sex_raw <= 60)).sum()
    maj_female = (sex_raw < 40).sum()
    maj_male = (sex_raw > 60).sum()
    print(f"  Balanced (40–60% male): {pct(balanced, sex_n)}")
    print(f"  Majority female (<40%): {pct(maj_female, sex_n)}")
    print(f"  Majority male   (>60%): {pct(maj_male, sex_n)}")


def section_reporting_completeness(df: pd.DataFrame) -> pd.DataFrame:
    total = len(df)
    sep("4. REPORTING COMPLETENESS")

    scored = df.apply(score_row, axis=1, result_type="expand")
    df = pd.concat([df, scored], axis=1)

    reporting_complete = df["reporting complete"].sum()
    non_reporting_complete = total - reporting_complete

    print(
        f"  Reporting complete (all {N_MAX} criteria): {pct(reporting_complete, total)}"
    )
    print(
        f"  Non-reporting complete:                   {pct(non_reporting_complete, total)}"
    )
    print(f"  Median criteria met: {df['n_necessary'].median():.1f} / {N_MAX}")
    print(f"  Mean criteria met:   {df['n_necessary'].mean():.2f} / {N_MAX}")

    sep("  Per-criterion reporting rates (sorted low → high)")
    rates: list[tuple[str, float, int]] = []
    for col, label in NECESSARY_COLS.items():
        col_bool = df[f"rep_{col}"]
        rates.append((label, col_bool.mean(), int(col_bool.sum())))
    rates.sort(key=lambda x: x[1])
    for label, rate, n_reported in rates:
        bar = "#" * round(rate * 30)
        print(f"  {label:<35} {100 * rate:5.1f}%  ({n_reported}/{total})  {bar}")

    sep("  Good-to-have reporting rates")
    for col, label in GOOD_COLS.items():
        rate = df[f"good_{col}"].mean()
        print(f"  {label:<35} {100 * rate:5.1f}%")

    sep("  Distribution of criteria met")
    dist = df["n_necessary"].value_counts().sort_index()
    for n, count in dist.items():
        bar = "#" * round(count / total * 50)
        print(f"  {int(n)}/{N_MAX}  {count:>4} papers  {bar}")

    sep("  Reporting complete papers")
    rep = df[df["reporting complete"]][["Authors", "Year", "Title"]]
    for _, row in rep.iterrows():
        print(
            f"  [{int(row['Year'])}] {str(row['Authors'])[:35]:<35} {str(row['Title'])[:55]}"
        )

    return df


def section_research_focus(df: pd.DataFrame) -> None:
    total = len(df)
    sep("5. RESEARCH FOCUS, DOMAIN & MOTIVATION")

    topic_labels = [
        "Nature & restorative environments",
        "Architectural & built interior spaces",
        "Urban outdoor environments",
        "Multisensory & environmental stimuli",
        "Methods & technology",
    ]

    # Build one row per (paper, mapped topic) using Research Topic instead of dom_col.
    rows = []
    for _, row in df.iterrows():
        mapped_topics = [
            t for t in parse_multicoded(row.get("Research Topic")) if t in topic_labels
        ]
        if not mapped_topics:
            continue

        mobility = str(row.get("EEG_system_mobile_stationary", "")).strip().lower()
        for topic in mapped_topics:
            rows.append(
                {
                    "topic": topic,
                    "mobility": mobility,
                    "reporting_complete": bool(row.get("reporting complete", False)),
                }
            )

    topic_frame = pd.DataFrame(rows)

    sep(" Research Topic")
    for topic, cnt in df["Research Topic"].value_counts(dropna=False).head(8).items():
        print(f"    {topic!s:<55} {pct(cnt, total)}")

    sep("  Motivation")
    mot = df["Motivation"].value_counts(dropna=False)
    for val, cnt in mot.items():
        print(f"    {val!s:<45} {pct(cnt, total)}")

    # Grouped motivation
    mot_lower = df["Motivation"].str.lower().str.strip().fillna("")
    design_policy = mot_lower.isin(
        ["design optimisation", "planning & policy evidence"]
    ).sum()
    print(
        f"    Grouped Percentage Design optimisation + planning/policy: {pct(design_policy, total)}"
    )

    if not topic_frame.empty:
        sep("  Mobility by topic")
        for topic in topic_labels:
            sub = topic_frame[topic_frame["topic"] == topic]
            if sub.empty:
                continue
            n_sub = len(sub)
            n_stat = sub["mobility"].eq("stat").sum()
            n_hmd = sub["mobility"].eq("stat - hmd").sum()
            n_mobile = sub["mobility"].str.contains("mobile", na=False).sum()
            print(f"  {topic} (n={n_sub}):")
            print(f"    Stationary: {pct(int(n_stat), n_sub)}")
            print(f"    HMD/VR:         {pct(int(n_hmd), n_sub)}")
            print(f"    Mobile:         {pct(int(n_mobile), n_sub)}")

        if "reporting complete" in df.columns:
            sep("  Non-reporting complete by topic")
            for topic in topic_labels:
                sub = topic_frame[topic_frame["topic"] == topic]
                if sub.empty:
                    continue
                nr = (~sub["reporting_complete"]).sum()
                print(f"  {topic:<42} {pct(int(nr), len(sub))}")


def section_eeg_features(df: pd.DataFrame) -> None:
    total = len(df)
    sep("6. EEG FEATURES & ANALYTIC DOMAIN")

    # Parse EEG_features_cat (may be multi-coded: "1, 2")
    feat_col = "EEG_parameter_space"
    has_erp = (
        df[feat_col]
        .astype(str)
        .str.contains(r"time", case=False, regex=True, na=False)
        .sum()
    )
    has_freq = (
        df[feat_col]
        .astype(str)
        .str.contains(r"frequency", case=False, regex=True, na=False)
        .sum()
    )
    has_conn = (
        df[feat_col]
        .astype(str)
        .str.contains(r"connectivity", case=False, regex=True, na=False)
        .sum()
    )
    has_erd = (
        df[feat_col]
        .astype(str)
        .str.contains(r"ERD", case=True, regex=True, na=False)
        .sum()
    )
    has_prop = (
        df[feat_col]
        .astype(str)
        .str.contains(r"proprietary", case=False, regex=True, na=False)
        .sum()
    )
    both_12 = df[feat_col].astype(str).str.contains(
        r"time", case=False, regex=True, na=False
    ) & df[feat_col].astype(str).str.contains(
        r"frequency", case=False, regex=True, na=False
    )
    n_both_12 = both_12.sum()

    print(f"  Frequency domain:           {pct(has_freq, total)}")
    print(f"  Time domain (ERP):          {pct(has_erp, total)}")
    print(f"  Functional connectivity:    {pct(has_conn, total)}")
    print(f"  ERSP:                       {pct(has_erd, total)}")
    print(f"  Proprietary output:         {pct(has_prop, total)}")
    print(f"  Both time + freq domain:    {pct(n_both_12, total)}")

    # Frequency bands from EEG_parameter_space
    sep("  Frequency band prevalence (EEG_parameter_space)")
    ps = df["EEG_parameter_space"].astype(str)
    # Unicode characters used in the CSV
    alpha_pat = r"[⍺α]|alpha"
    beta_pat = r"[𝛽β]|beta"
    theta_pat = r"[𝜃θ]|theta"
    gamma_pat = r"[γ]|gamma"
    delta_pat = r"[δ]|delta"

    freq_papers = df[
        df[feat_col]
        .astype(str)
        .str.contains(r"frequency", case=False, regex=True, na=False)
    ]
    ps_freq = freq_papers["EEG_parameter_space"].astype(str)

    for band, pat in [
        ("Alpha", alpha_pat),
        ("Beta", beta_pat),
        ("Theta", theta_pat),
        ("Gamma", gamma_pat),
        ("Delta", delta_pat),
    ]:
        n_band = ps_freq.str.contains(pat, case=False, regex=True, na=False).sum()
        n_all = ps.str.contains(pat, case=False, regex=True, na=False).sum()
        print(
            f"  {band:<12} in freq sub-corpus: {pct(n_band, has_freq)}  |  full corpus: {pct(n_all, total)}"
        )

    sep("  Processing pipeline prevalence (from EEG_processing_pipeline)")

    # ICA usage
    ica_yes = df["ica_used"].eq(1.0).sum()
    print(f"\n  ICA used: {pct(ica_yes, total)}")


def section_multimodal(df: pd.DataFrame) -> None:
    total = len(df)
    sep("7. MULTIMODAL ACQUISITION & INTEGRATION")

    eeg_only = df["other_measures"].isna().sum()
    multimodal = total - eeg_only
    print(f"  EEG only (no other_measures):  {pct(eeg_only, total)}")
    print(f"  Multimodal acquisition:        {pct(multimodal, total)}")

    # Parse modalities from free-text other_measures
    om = df["other_measures"].dropna().astype(str).str.lower()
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
    print(f"\n  Modality prevalence (of {multimodal} multimodal studies):")
    for mod, mask in modalities.items():
        n = mask.sum()
        print(f"    {mod:<22} {pct(n, multimodal)}")

    # Integration
    fusion = df["Fusion EEG-Other Modalities"].eq(1.0).sum()
    subj = df["Fusion EEG-Subjective"].eq(1.0).sum()
    print(
        f"\n  Cross-modal analytical integration (Fusion EEG-Other physiological measures): {pct(fusion, total)}"
    )
    print(
        f"  EEG + subjective/behavioral fusion:                                {pct(subj, total)}"
    )

    fusion_any = df["Fusion EEG-Other Modalities"].eq(1.0) | df[
        "Fusion EEG-Subjective"
    ].eq(1.0)
    print(
        f"  Any form of fusion:                                                {pct(fusion_any.sum(), total)}"
    )
    fusion_both = df["Fusion EEG-Other Modalities"].eq(1.0) & df[
        "Fusion EEG-Subjective"
    ].eq(1.0)
    print(
        f"  Both forms of fusion:                                              {pct(fusion_both.sum(), total)}"
    )

    if multimodal > 0:
        print(
            f"  Integration rate within multimodal studies (EEG + other physiological measures): {pct(fusion, multimodal)}"
        )


def section_hardware(df: pd.DataFrame) -> None:
    total = len(df)
    sep("8. EEG HARDWARE")

    # Channel counts
    ch = pd.to_numeric(df["num_channels"], errors="coerce")
    ch_n = ch.notna().sum()
    print(
        f"  Channel count reported: {ch_n} of {total} studies ({100 * ch_n / total:.1f}%)"
    )
    print(
        f"  Median channels: {ch.median():.0f}  IQR: {ch.quantile(0.25):.0f}–{ch.quantile(0.75):.0f}  Mean: {ch.mean():.2f}  Range: {int(ch.min())}–{int(ch.max())}"
    )
    ch_valid = ch.dropna()
    singlechan = (ch_valid == 1).sum()
    lt20 = (ch_valid < 20).sum()
    r2131 = ((ch_valid >= 21) & (ch_valid <= 31)).sum()
    r3263 = ((ch_valid >= 32) & (ch_valid <= 63)).sum()
    ge64 = (ch_valid >= 64).sum()
    print(f"  Single channel:  {pct(singlechan, ch_n)}")
    print(f"  < 20 channels:  {pct(lt20, ch_n)}")
    print(f"  21–31 channels: {pct(r2131, ch_n)}")
    print(f"  32–63 channels: {pct(r3263, ch_n)}")
    print(f"  64+ channels:   {pct(ge64, ch_n)}")

    # EEG company / device
    sep("  EEG company (top 12)")
    comp = df["EEG_company"].dropna().astype(str).str.strip()
    for company, cnt in comp.value_counts().head(12).items():
        print(f"  {company:<35} {pct(cnt, total)}")

    # Consumer vs research grade from explicit coding column
    grade_col = "System grade (research vs consumer)"
    if grade_col in df.columns:
        grades = (
            df[grade_col]
            .fillna("NA")
            .astype(str)
            .str.strip()
            .str.lower()
            .value_counts()
        )
        print(f"\n  Consumer-grade:     {pct(grades.get('consumer', 0), total)}")
        print(f"  Research-grade:      {pct(grades.get('research', 0), total)}")
        print(
            f"  NA / not reported:  {pct(grades.get('na', 0) + grades.get('nan', 0), total)}"
        )
    else:
        print(f"\n  System-grade column missing: '{grade_col}'")

    # Top EEG systems
    sep("  EEG system (top 12)")
    sys_col = df["EEG_system"].dropna().astype(str).str.strip()
    for sys, cnt in sys_col.value_counts().head(12).items():
        print(f"  {sys:<35} {pct(cnt, total)}")

    # Emotiv family specifically
    emotiv = comp.str.lower().str.contains("emotiv").sum()
    print(f"\n  Emotiv family total: {pct(emotiv, total)}")


def section_geography(df: pd.DataFrame) -> None:
    total = len(df)
    sep("9. GEOGRAPHY")

    country = df["Country first Author Affiliation"].str.lower().str.strip()
    print("  Top 15 countries:")
    for c, cnt in country.value_counts().head(15).items():
        print(f"    {c!s:<25} {pct(cnt, total)}")

    # Western vs non-Western
    western_n = country.isin(WESTERN).sum()
    non_west = total - western_n
    print(f"\n  Western (N.Am, W.Eur, Aus): {pct(western_n, total)}")
    print(f"  Non-Western:                {pct(non_west, total)}")

    # East Asian
    asian_countries = country.isin(
        {
            "china",
            "south korea",
            "japan",
            "taiwan",
            "iran",
            "saudi arabia",
            "india",
            "united arab emirates",
            "indonesia",
            "turkey",
            "russia",
            "singapore",
            "israel",
            "malaysia",
        }
    ).sum()
    east_asian = country.isin({"china", "south korea", "japan", "taiwan"}).sum()
    print(f"  Asian:                 {pct(asian_countries, total)}")
    print(f"  East Asian:                 {pct(east_asian, total)}")

    # Non-reporting complete by country (if reporting complete column present)
    if "reporting complete" in df.columns:
        sep("  Non-reporting complete by top countries")
        top_countries = country.value_counts().head(8).index
        for c in top_countries:
            sub = df[country == c]
            nr = (~sub["reporting complete"]).sum()
            print(f"  {str(c).title():<20} non-reporting complete: {pct(nr, len(sub))}")


def section_open_science(df: pd.DataFrame) -> None:
    total = len(df)
    sep("10. OPEN SCIENCE (data availability & pre-registration)")

    da = df["Data Availability"]
    open_repo = da.eq(2.0).sum()
    on_request = da.eq(1.0).sum()
    not_avail = da.eq(0.0).sum()
    no_stmt = da.isna().sum()
    prereg = df["Pre-Reg_Open-Data"].eq("Yes").sum()

    print(f"  Open repository:          {pct(open_repo, total)}")
    print(f"  Available on request:     {pct(on_request, total)}")
    print(f"  Not available:            {pct(not_avail, total)}")
    print(f"  No statement:             {pct(no_stmt, total)}")
    print(f"  Pre-registered:           {pct(prereg, total)}")


def section_publication_venue(df: pd.DataFrame) -> None:
    total = len(df)
    sep("11. PUBLICATION VENUE")

    df = df.copy()

    print("  Venue group counts:")
    venue_counts = df["venue_domain"].value_counts()
    for v, cnt in venue_counts.items():
        print(f"    {v:<50} {pct(cnt, total)}")

    if "reporting complete" in df.columns:
        sep("  Reporting completeness by venue group")
        rows = []
        for v in venue_counts.index:
            sub = df[df["venue_domain"] == v]
            rep = sub["reporting complete"].sum()
            nr = len(sub) - rep
            mean_score = (
                sub["n_necessary"].mean()
                if "n_necessary" in sub.columns
                else float("nan")
            )
            print(
                f"  {v:<50} n={len(sub):>3}  reporting complete: {pct(rep, len(sub))}  mean score: {mean_score:.2f}"
            )
            rows.append([rep, nr])

        # Chi-square test
        contingency = np.array(rows)
        # Drop rows with zero total to avoid degenerate cells
        contingency = contingency[contingency.sum(axis=1) > 0]
        if contingency.shape[0] >= 2:
            chi2, p, dof, _ = chi2_contingency(contingency)
            print(
                f"\n  Chi-square test (reporting complete vs not × venue): χ²({dof}) = {chi2:.2f}, p = {p:.3f}"
            )

    # Top journals overall
    sep("  Top journals (all)")
    for j, cnt in df["Journal"].value_counts().head(15).items():
        journal_rows = df[df["Journal"] == j]
        venue_values = journal_rows["venue_domain"].dropna().astype(str).str.strip()
        v = venue_values.mode().iat[0] if not venue_values.empty else "NA"
        print(f"  {j!s:<55} {cnt:>3}  [{v[:25]}]")

    if "reporting complete" in df.columns:
        sep("  Journals with reporting complete papers")
        rep_journals = df[df["reporting complete"]]["Journal"].value_counts()
        for j, cnt in rep_journals.items():
            print(f"  {j!s:<55} {cnt}")


# %%
# =============================================================================
# 12. SENSITIVITY ANALYSIS (leave-one-criterion-out, graded threshold)
# =============================================================================

# Criterion flags produced by score_row(), with display labels.
CRITERION_LABELS: dict[str, str] = {
    **{f"rep_{col}": label for col, label in NECESSARY_COLS.items()},
}

TOPIC_LABELS: list[str] = [
    "Nature & restorative environments",
    "Architectural & built interior spaces",
    "Urban outdoor environments",
    "Multisensory & environmental stimuli",
    "Methods & technology",
]

LAB_REALWORLD_LABELS: dict[int, str] = {
    1: "Laboratory",
    2: "Real world",
    3: "Combined lab + real world",
}


def _completeness_rows(
    df: pd.DataFrame, complete: pd.Series, scenario: str
) -> list[dict]:
    """Reporting-complete counts overall and per subgroup for one scenario.

    Covers every completeness-based result reported in the manuscript:
    overall, publication venue, research topic (multi-coded papers count in
    each of their topics), first-author country (top 8), system grade, and
    study design (lab / real world / combined).
    """
    rows: list[dict] = []

    def add(metric: str, group: str, mask: pd.Series) -> None:
        n = int(mask.sum())
        if n == 0:
            return
        k = int((complete & mask).sum())
        rows.append(
            {
                "scenario": scenario,
                "metric": metric,
                "group": group,
                "n_complete": k,
                "n": n,
                "pct_complete": 100 * k / n,
                "pct_incomplete": 100 * (n - k) / n,
            }
        )

    add("overall", "All studies", pd.Series(True, index=df.index))

    venue = df["venue_domain"]
    for v in venue.value_counts().index:
        add("venue_domain", str(v), venue.eq(v))

    topics = df["Research Topic"].apply(parse_multicoded)
    for t in TOPIC_LABELS:
        add("research_topic", t, topics.apply(lambda ts, t=t: t in ts))

    country = df["Country first Author Affiliation"].str.lower().str.strip()
    country_names = {"usa": "USA", "uk": "UK"}
    for c in country.value_counts().head(8).index:
        add("country", country_names.get(str(c), str(c).title()), country.eq(c))

    grade = (
        df["System grade (research vs consumer)"].astype(str).str.strip().str.lower()
    )
    for g in ("consumer", "research"):
        add("system_grade", f"{g.capitalize()} grade", grade.eq(g))

    design = df["lab_realworld_binary"]
    for code, label in LAB_REALWORLD_LABELS.items():
        add("study_design", label, design.eq(code))

    return rows


def section_sensitivity(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leave-one-criterion-out sensitivity analysis and graded threshold.

    Requires the rep_* columns added by section_reporting_completeness().
    Returns (long table, per-metric range summary, threshold table) and writes
    all three to ./exports/ as CSV.
    """
    total = len(df)
    crit_cols = list(CRITERION_LABELS)
    n_crit = len(crit_cols)
    met = df[crit_cols].astype(bool)

    headline = f"All {n_crit} criteria"
    scenarios: dict[str, list[str]] = {headline: crit_cols}
    for col in crit_cols:
        scenarios[f"Without {CRITERION_LABELS[col]}"] = [
            c for c in crit_cols if c != col
        ]

    rows: list[dict] = []
    for name, cols in scenarios.items():
        complete = met[cols].all(axis=1)
        rows.extend(_completeness_rows(df, complete, name))
    loo = pd.DataFrame(rows)

    sep("12. SENSITIVITY ANALYSIS (leave-one-criterion-out)")
    overall = loo[loo["metric"].eq("overall")]
    for _, r in overall.iterrows():
        print(
            f"  {r['scenario']:<40} {int(r['n_complete']):>4} / {int(r['n'])}"
            f"  ({r['pct_complete']:.1f}% complete, {r['pct_incomplete']:.1f}% incomplete)"
        )

    # Per metric/group: headline value and range across the LOO scenarios.
    summary_rows: list[dict] = []
    for (metric, group), sub in loo.groupby(["metric", "group"], sort=False):
        head = sub[sub["scenario"].eq(headline)].iloc[0]
        loo_sub = sub[sub["scenario"].ne(headline)]
        lo = loo_sub.loc[loo_sub["pct_complete"].idxmin()]
        hi = loo_sub.loc[loo_sub["pct_complete"].idxmax()]
        summary_rows.append(
            {
                "metric": metric,
                "group": group,
                "n": int(head["n"]),
                "headline_n_complete": int(head["n_complete"]),
                "headline_pct_complete": head["pct_complete"],
                "loo_min_pct_complete": lo["pct_complete"],
                "loo_min_scenario": lo["scenario"],
                "loo_max_pct_complete": hi["pct_complete"],
                "loo_max_n_complete": int(hi["n_complete"]),
                "loo_max_scenario": hi["scenario"],
            }
        )
    summary = pd.DataFrame(summary_rows)

    sep("  Range across leave-one-out scenarios (reporting-complete %)")
    for metric, sub in summary.groupby("metric", sort=False):
        print(f"  [{metric}]")
        for _, r in sub.iterrows():
            print(
                f"    {str(r['group'])[:42]:<42} n={r['n']:>3}  "
                f"headline {r['headline_pct_complete']:5.1f}%  "
                f"LOO range {r['loo_min_pct_complete']:5.1f}–{r['loo_max_pct_complete']:5.1f}%  "
                f"(max: {r['loo_max_scenario']})"
            )

    # Graded threshold: at least k of the criteria met.
    sep(f"  Graded threshold (at least k of {n_crit} criteria met)")
    n_met = met.sum(axis=1)
    thr_rows: list[dict] = []
    for k in range(n_crit, -1, -1):
        m = int((n_met >= k).sum())
        thr_rows.append(
            {"min_criteria_met": k, "n_studies": m, "pct_studies": 100 * m / total}
        )
        print(f"  >= {k}/{n_crit}: {pct(m, total)}")
    threshold = pd.DataFrame(thr_rows)

    loo.to_csv(EXPORT_DIR / "sensitivity_loo_long.csv", index=False)
    summary.to_csv(EXPORT_DIR / "sensitivity_loo_summary.csv", index=False)
    threshold.to_csv(EXPORT_DIR / "sensitivity_threshold.csv", index=False)
    print(
        "\n  Saved tables: sensitivity_loo_long.csv, sensitivity_loo_summary.csv, "
        "sensitivity_threshold.csv"
    )

    return loo, summary, threshold


# %%
# =============================================================================
# 13. Inter-rater reliability tests (Cohen's kappa, PABAK, % agreement)
# =============================================================================


def _normalize_rating(value: object) -> str:
    if pd.isna(value):
        return ""
    parts = [part.strip() for part in str(value).split(",") if part.strip()]
    return ", ".join(sorted(parts, key=lambda part: (part.lower(), part)))


def _load_ratings(path: Path) -> pd.DataFrame:
    ratings = pd.read_csv(path, dtype=str)
    if "Authors" not in ratings.columns:
        raise ValueError(f"'Authors' column not found in {path}")
    ratings["Authors"] = ratings["Authors"].fillna("").str.strip()
    if ratings["Authors"].eq("").any():
        raise ValueError(f"Blank Authors identifier in {path}")
    if ratings["Authors"].duplicated().any():
        duplicates = ratings.loc[ratings["Authors"].duplicated(), "Authors"].tolist()
        raise ValueError(f"Duplicate Authors identifiers in {path}: {duplicates}")
    ratings = ratings.set_index("Authors").drop(
        columns=["electrode_type"], errors="ignore"
    )
    for column in ratings.columns:
        ratings[column] = ratings[column].map(_normalize_rating)
    return ratings


def _kappa_bootstrap_ci(
    s1: pd.Series, s2: pd.Series, rng: np.random.Generator
) -> tuple[float, float, int]:
    """Percentile interval from paired resamples, conditional on defined kappas."""
    n = len(s1)
    n_resamples = 10_000
    codes, categories = pd.factorize(pd.concat([s1, s2], ignore_index=True))
    k = len(categories)
    first, second = codes[:n], codes[n:]
    kappas = []
    undefined = 0
    for start in range(0, n_resamples, 250):
        size = min(250, n_resamples - start)
        indices = rng.integers(0, n, size=(size, n))
        first_sample, second_sample = first[indices], second[indices]
        offsets = np.arange(size)[:, None] * k
        first_counts = np.bincount(
            (first_sample + offsets).ravel(), minlength=size * k
        ).reshape(size, k)
        second_counts = np.bincount(
            (second_sample + offsets).ravel(), minlength=size * k
        ).reshape(size, k)
        observed = (first_sample == second_sample).mean(axis=1)
        expected = (first_counts * second_counts).sum(axis=1) / n**2
        valid = expected < 1
        undefined += int((~valid).sum())
        kappas.extend(
            ((observed[valid] - expected[valid]) / (1 - expected[valid])).tolist()
        )

    # Substantial undefined resampling makes the conditional interval unreliable.
    if undefined > 0.05 * n_resamples:
        return float("nan"), float("nan"), undefined
    lower, upper = np.percentile(kappas, [2.5, 97.5])
    return round(float(lower), 4), round(float(upper), 4), undefined


def section_inter_rater(
    rater1_path: Path,
    rater2_path: Path,
    output: Path | None = None,
    disagreements_path: Path | None = None,
    drop_missing: bool = False,
) -> None:
    """Compare ratings for shared authors and criteria (binarized: present vs. absent)."""

    def _binarize_rating(value: str) -> str:
        """Binarize rating: 'present' if not empty/0/NA, else 'absent'."""
        value = value.strip() if isinstance(value, str) else str(value)
        if value.lower() in ("", "0", "na"):
            return "absent"
        return "present"

    df1, df2 = _load_ratings(rater1_path), _load_ratings(rater2_path)
    common_ids = df1.index.intersection(df2.index, sort=False)
    for path, missing in (
        (rater1_path, df1.index.difference(df2.index)),
        (rater2_path, df2.index.difference(df1.index)),
    ):
        if len(missing):
            print(f"Warning: IDs only in {path} (skipped): {missing.tolist()}")
    if common_ids.empty:
        raise ValueError("No matching Authors identifiers between the rater files")

    common_cols = [col for col in df1.columns if col in df2.columns]
    for path, missing in (
        (rater1_path, df1.columns.difference(df2.columns)),
        (rater2_path, df2.columns.difference(df1.columns)),
    ):
        if len(missing):
            print(f"Warning: columns only in {path} (skipped): {missing.tolist()}")
    if not common_cols:
        raise ValueError("No matching criterion columns between the rater files")

    df1, df2 = df1.loc[common_ids], df2.loc[common_ids]
    df1 = df1.map(_binarize_rating)
    df2 = df2.map(_binarize_rating)
    results = []
    disagreements = []
    rng = np.random.default_rng(42)
    for col in common_cols:
        s1, s2 = df1[col], df2[col]
        if drop_missing:
            mask = s1.ne("") & s2.ne("")
            s1, s2 = s1[mask], s2[mask]

        n = len(s1)
        kappa = pabak = agreement_pct = float("nan")
        ci_lower = ci_upper = float("nan")
        bootstrap_undefined = None
        if n:
            agreement = s1.eq(s2).mean()
            agreement_pct = round(100 * agreement, 2)
            table = pd.crosstab(s1, s2)
            categories = table.index.union(table.columns)
            table = table.reindex(index=categories, columns=categories, fill_value=0)
            expected = (table.sum(axis=1) * table.sum(axis=0)).sum() / n**2
            if expected < 1:
                kappa = round((agreement - expected) / (1 - expected), 4)
                if n >= 2:
                    ci_lower, ci_upper, bootstrap_undefined = _kappa_bootstrap_ci(
                        s1, s2, rng
                    )
            if len(categories) == 2:
                pabak = round(2 * agreement - 1, 4)
            for item_id in s1.index[s1.ne(s2)]:
                disagreements.append(
                    {
                        "item_id": item_id,
                        "criterion": col,
                        "rater1": s1.loc[item_id],
                        "rater2": s2.loc[item_id],
                    }
                )
        results.append(
            {
                "criterion": col,
                "n": n,
                "kappa": kappa,
                "kappa_ci_lower": ci_lower,
                "kappa_ci_upper": ci_upper,
                "bootstrap_undefined": bootstrap_undefined,
                "pabak": pabak,
                "agreement_pct": agreement_pct,
            }
        )

    results_df = pd.DataFrame(results)
    sep("13. INTER-RATER RELIABILITY:")
    print(results_df.to_string(index=False))
    print(
        "\nKappa 95% percentile bootstrap intervals: 10,000 paired resamples (seed 42)."
    )
    print(
        "Intervals use defined resamples only; they are omitted when more than "
        "5% of resamples have undefined kappa, or fewer than two ratings remain."
    )
    if results_df["bootstrap_undefined"].fillna(0).gt(0).any():
        print(
            "Warning: some bootstrap kappas were undefined; conditional intervals "
            "may be unreliable, especially for sparse or imbalanced ratings."
        )
    for column, label in (("kappa", "Kappa"), ("pabak", "PABAK")):
        valid = results_df[column].dropna()
        if valid.empty:
            print(f"\nNo valid {label} values to compute summary statistics.")
        else:
            print(
                f"\n{label} summary (n={len(valid)}): "
                f"mean={valid.mean():.4f}, median={valid.median():.4f}, "
                f"SD={valid.std():.4f}"
            )
    valid = results_df.dropna(subset=["kappa"]).sort_values("kappa")
    print("\nLowest-agreement criteria:")
    print(valid.head(3).to_string(index=False) if not valid.empty else "  (none)")
    flagged = valid[valid["kappa"] < 0.60]
    print("\nCriteria below kappa = 0.60:")
    print(flagged.to_string(index=False) if not flagged.empty else "  (none)")
    undefined = results_df[results_df["kappa"].isna()]
    if not undefined.empty:
        print("\nCriteria with undefined kappa:")
        print(undefined.to_string(index=False))
    print("\nKappa interpretation (Landis & Koch, 1977):")
    print("  < 0: poor; 0–0.20: slight; 0.21–0.40: fair;")
    print("  0.41–0.60: moderate; 0.61–0.80: substantial; 0.81–1: almost perfect.")
    print(
        "PABAK = 2 × observed agreement − 1; reported for binary (present/absent) ratings."
    )
    print("Kappa is undefined when expected agreement is 100% or no ratings remain.")
    print(
        "\nNote: All ratings are binarized to 'present' (non-zero, non-NA) or 'absent'."
    )

    if output is not None:
        results_df.to_csv(output, index=False)
        print(f"\nResults saved to {output}")
    if disagreements_path is not None:
        disagreement_df = pd.DataFrame(
            disagreements, columns=["item_id", "criterion", "rater1", "rater2"]
        ).sort_values(["criterion", "item_id"])
        disagreement_df.to_csv(disagreements_path, index=False)
        print(f"\n{len(disagreement_df)} disagreements saved to {disagreements_path}")


# %%
# =============================================================================
# MAIN
# =============================================================================


def main(
    csv_path: Path,
    plots: bool = True,
    rater1: Path = DEFAULT_RATER1,
    rater2: Path = DEFAULT_RATER2,
    kappa_output: Path | None = None,
    disagreements: Path | None = None,
    kappa_drop_missing: bool = False,
) -> None:
    for rater_path in (rater1, rater2):
        if not rater_path.is_file():
            raise FileNotFoundError(f"Rater CSV not found: {rater_path}")
    df_raw = pd.read_csv(csv_path)
    df = df_raw.dropna(subset=["Title"]).copy()
    # Drop rows where Title is whitespace only
    df = df[df["Title"].str.strip().ne("")]

    print("=" * 70)
    print("  NEURO-URBANISM CORPUS ANALYSIS")
    print("  Gramann, Wieske, Estudillo López & Sander (2027)")
    print("=" * 70)

    section_corpus_overview(df)
    if plots:
        plot_publication_year(df)
    section_study_design(df)
    if plots:
        plot_study_design(df)
    section_demographics(df)
    if plots:
        plot_mean_age(df)
        plot_age_ranges(df)
        plot_age_coverage(df)
        plot_sex_split(df)
    df = section_reporting_completeness(
        df
    )  # adds reporting complete / n_necessary columns
    if plots:
        plot_reporting_criteria(df)
        plot_reporting_summary(df)
    section_research_focus(df)
    if plots:
        plot_paradigm_by_research_object(df)
        plot_study_design_by_research_object(df)
        plot_research_topic(df)
        plot_non_reporting_completeness_by_topic(df)
        plot_motivation(df)
    section_eeg_features(df)
    if plots:
        plot_analytic_domain(df)
        plot_frequency_bands(df)
    section_multimodal(df)
    if plots:
        plot_multimodal_prevalence(df)
        plot_multimodal_integration_pie(df)
    section_hardware(df)
    if plots:
        plot_consumer_grade_distribution(df)
        plot_top_eeg_systems(df)
        plot_eeg_company_by_grade(df)
    section_geography(df)
    section_open_science(df)
    if plots:
        plot_data_availability(df)
    section_publication_venue(df)
    if plots:
        plot_top_journals(df)
        plot_journal_category_pie(df)
        plot_reporting_completeness_by_venue(df)
    loo, loo_summary, threshold = section_sensitivity(df)
    if plots:
        plot_sensitivity_loo(loo)
        plot_sensitivity_subgroups(loo_summary)
        plot_sensitivity_threshold(threshold)

    section_inter_rater(rater1, rater2, kappa_output, disagreements, kappa_drop_missing)

    print("\n" + "=" * 70)
    print("  DONE")
    print("=" * 70)


# %% Main
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neuro-Urbanism corpus analysis")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(__file__).parent.parent
        / "EnvironBrainBase"
        / "data"
        / "papers.csv",
        help="Path to papers.csv  (default: ../EnvironBrainBase/data/papers.csv)",
    )
    parser.add_argument(
        "--plots",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate plots alongside the textual analysis (use --no-plots to skip them)",
    )
    parser.add_argument(
        "--rater1",
        type=Path,
        default=DEFAULT_RATER1,
        help="First rater's CSV (default: data/rater1.csv)",
    )
    parser.add_argument(
        "--rater2",
        type=Path,
        default=DEFAULT_RATER2,
        help="Second rater's CSV (default: data/rater2.csv)",
    )
    parser.add_argument(
        "--kappa-output", type=Path, help="Save per-criterion kappa results"
    )
    parser.add_argument("--disagreements", type=Path, help="Save disagreements as CSV")
    parser.add_argument(
        "--kappa-drop-missing",
        action="store_true",
        help="Exclude pairs with blank ratings (default: blanks are a category)",
    )
    args = parser.parse_args()
    if not args.csv.exists():
        raise FileNotFoundError(f"CSV not found: {args.csv}")
    main(
        args.csv,
        plots=args.plots,
        rater1=args.rater1,
        rater2=args.rater2,
        kappa_output=args.kappa_output,
        disagreements=args.disagreements,
        kappa_drop_missing=args.kappa_drop_missing,
    )

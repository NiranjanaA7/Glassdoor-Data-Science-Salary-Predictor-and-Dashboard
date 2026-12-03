"""
Data Science Jobs Dashboard (Glassdoor data)

Streamlit app. It reads notebook/featured_jobs.csv and the two model files
made by 04_model_training.py (salary_prediction_model.pkl and
salary_prediction_meta.json).

Run:  python -m streamlit run app.py
"""

# ---- Imports ----

import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


# ---- Page config ----

st.set_page_config(
    page_title="Data Science Jobs Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---- Theme and colors ----

PURPLE = {
    "dark": "#4B0082",
    "mauve": "#9370DB",
    "light": "#C8A2C8",
    "very_light": "#F5F0FA",
}

# Order for the experience buckets. Sorting the strings alphabetically puts
# '10+ Years' before '3-5 Years', so I sort against this list instead.
EXPERIENCE_ORDER = [
    "0-2 Years",
    "3-5 Years",
    "6-10 Years",
    "10+ Years",
    "Unknown",
]


def sort_by_experience_order(values):
    """Sort values into EXPERIENCE_ORDER. Anything unexpected goes at the end."""
    known = [v for v in EXPERIENCE_ORDER if v in values]
    unknown = sorted(v for v in values if v not in EXPERIENCE_ORDER)
    return known + unknown


# Small to large, instead of alphabetical order.
SIZE_ORDER = [
    "1 to 50 employees",
    "51 to 200 employees",
    "201 to 500 employees",
    "501 to 1000 employees",
    "1001 to 5000 employees",
    "5001 to 10000 employees",
    "10000+ employees",
    "Unknown",
]

REVENUE_ORDER = [
    "Less than $1 million (USD)",
    "$1 to $5 million (USD)",
    "$5 to $10 million (USD)",
    "$10 to $25 million (USD)",
    "$25 to $50 million (USD)",
    "$50 to $100 million (USD)",
    "$100 to $500 million (USD)",
    "$500 million to $1 billion (USD)",
    "$1 to $2 billion (USD)",
    "$2 to $5 billion (USD)",
    "$5 to $10 billion (USD)",
    "$10+ billion (USD)",
    "Unknown / Non-Applicable",
]


def sort_by_order(values, order):
    """Same idea for any order list. Unknown values go last."""
    known = [v for v in order if v in values]
    unknown = sorted(v for v in values if v not in order)
    return known + unknown


def default_index(options, preferred):
    """Index of `preferred` in `options`, or 0 if it is missing."""
    return options.index(preferred) if preferred in options else 0


def build_model_row(
    role,
    state,
    experience,
    sector,
    size,
    ownership,
    revenue,
    rating,
    company_age,
    remote,
    senior,
    manager,
    skill_columns,
    selected_skills,
):
    """Dict of inputs for the model (used for the preview and the prediction).

    Extra keys are fine, the model only reads the columns it was trained on.
    """
    row = {
        "Job_Simplified": role,
        "Job_State": state,
        "Experience_Group": experience,
        "Sector": sector,
        "Size": size,
        "Type of ownership": ownership,
        "Revenue": revenue,
        "Rating": rating,
        "Company_Age": company_age,
        "Remote_Job": int(remote),
        "Senior_Flag": int(senior),
        "Manager_Flag": int(manager),
    }

    for skill_column in skill_columns:
        skill_name = skill_column.replace("_yn", "")
        row[skill_column] = 1 if skill_name in selected_skills else 0

    return row

# State codes to full names for display. The model and filters still use the codes.
US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas",
    "CA": "California", "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho",
    "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah",
    "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming", "DC": "District of Columbia",
    "PR": "Puerto Rico",
}


def state_full_name(code):
    """Full state name for a code, or the code itself if unknown."""
    code = str(code).strip().upper()
    return US_STATES.get(code, code)


sns.set_theme(style="whitegrid")

plt.rcParams["axes.titlecolor"] = PURPLE["dark"]
plt.rcParams["axes.labelcolor"] = "#333333"
plt.rcParams["xtick.color"] = "#444444"
plt.rcParams["ytick.color"] = "#444444"


# ---- Custom CSS ----
# Keep these lines at column 0. Markdown treats lines indented 4+ spaces
# as a code block, so the CSS would show up as plain text.

st.markdown(
f"""
<style>
.main {{
padding-top: 1rem;
}}
.hero {{
padding: 2rem 2.2rem;
border-radius: 18px;
margin-bottom: 1.5rem;
background: linear-gradient(135deg, #4B0082 0%, #6A3D9A 50%, #9370DB 100%);
color: white;
}}
.hero-title {{
font-size: 2.7rem;
font-weight: 800;
margin-bottom: 0.3rem;
}}
.hero-subtitle {{
font-size: 1.05rem;
opacity: 0.92;
margin-bottom: 0;
}}
.prediction-card {{
padding: 2rem;
border-radius: 18px;
background: {PURPLE["very_light"]};
border: 1px solid {PURPLE["light"]};
text-align: center;
margin-top: 1rem;
margin-bottom: 1.5rem;
}}
.prediction-label {{
font-size: 1rem;
color: #666666;
}}
.prediction-value {{
font-size: 3.2rem;
font-weight: 800;
color: {PURPLE["dark"]};
margin: 0.2rem 0;
}}
.prediction-range {{
font-size: 0.95rem;
color: #666666;
}}
.section-title {{
font-size: 1.4rem;
font-weight: 700;
color: {PURPLE["mauve"]};
margin-top: 0.8rem;
margin-bottom: 0.8rem;
}}
.skill-tag {{
display: inline-block;
padding: 0.35rem 0.7rem;
margin: 0.2rem;
border-radius: 999px;
background: {PURPLE["light"]};
color: #ffffff;
font-size: 0.85rem;
font-weight: 600;
}}
.footer {{
text-align: center;
color: #777777;
font-size: 0.85rem;
padding: 1.5rem;
}}
</style>
""",
unsafe_allow_html=True,
)


# ---- File paths ----

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "notebook" / "featured_jobs.csv"
MODEL_PATH = BASE_DIR / "salary_prediction_model.pkl"

META_PATH = BASE_DIR / "salary_prediction_meta.json"


# ---- Loading data ----

@st.cache_data
def load_data(path):
    """Load the featured dataset."""
    return pd.read_csv(path)


@st.cache_resource
def load_model(model_path, meta_path):
    """Load the model and its metadata.

    Returns (model, metadata), or (None, None) if either file is missing.
    """

    if not model_path.exists():
        return None, None

    if not meta_path.exists():
        return None, None

    model = joblib.load(model_path)

    with open(
        meta_path,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    return model, metadata


# ---- Load the dataset ----

if not DATA_PATH.exists():

    st.error(
        "❌ Dataset not found."
    )

    st.code(
        str(DATA_PATH)
    )

    st.info(
        "Make sure `featured_jobs.csv` is inside the `notebook` "
        "folder, next to your notebooks (it is created by "
        "`02_feature_engineering.ipynb`)."
    )

    st.stop()


try:

    df = load_data(DATA_PATH)

except Exception as error:

    st.error(
        "❌ Could not load the dataset."
    )

    st.exception(error)

    st.stop()


# ---- Load the model ----

try:

    model, model_meta = load_model(
        MODEL_PATH,
        META_PATH,
    )

except Exception as error:

    model = None
    model_meta = None

    st.sidebar.warning(
        "⚠️ Model could not be loaded."
    )


# ---- Header ----
# Keep this at column 0 with no blank line inside. A blank line or a
# 4-space indent makes markdown show the divs as plain code.

st.markdown(
"""
<div class="hero">
<div class="hero-title">📊 Data Science Jobs Dashboard</div>
<div class="hero-subtitle">
Explore salaries, job roles, experience,
technical skills, locations, and hiring trends.
<br>
Use the machine learning salary predictor to estimate compensation for a hypothetical job posting.
</div>
</div>
""",
unsafe_allow_html=True,
)

# ---- Sidebar ----

st.sidebar.title("🔎 Dashboard Filters")

st.sidebar.caption(
    "Use the filters below to explore the job market."
)


# ---- Job role filter ----

if "Job_Simplified" in df.columns:

    job_roles = sorted(
        df["Job_Simplified"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_roles = st.sidebar.multiselect(
        "Job Role",
        options=job_roles,
        default=job_roles,
    )

else:

    selected_roles = []


# ---- State filter ----

if "Job_State" in df.columns:

    states = sorted(
        df["Job_State"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_states = st.sidebar.multiselect(
        "State",
        options=states,
        default=states,
        format_func=state_full_name,
    )

else:

    selected_states = []


# ---- Remote filter ----

remote_option = st.sidebar.radio(
    "Work Type",
    options=[
        "All",
        "Remote Only",
        "In-Person Only",
    ],
    index=0,
)


# ---- Salary filter ----

salary_min = int(
    df["Avg_Salary"].min()
)

salary_max = int(
    df["Avg_Salary"].max()
)

salary_range = st.sidebar.slider(
    "Average Salary Range (K USD)",
    min_value=salary_min,
    max_value=salary_max,
    value=(
        salary_min,
        salary_max,
    ),
)


# ---- Sidebar info ----

st.sidebar.markdown("---")

st.sidebar.subheader("📁 Dataset")

st.sidebar.write(
    f"Rows: **{len(df):,}**"
)

st.sidebar.write(
    f"Columns: **{len(df.columns):,}**"
)

st.sidebar.caption(
    "Source: Glassdoor Data Science Jobs"
)


# ---- Apply the filters ----

filtered = df.copy()


if selected_roles:

    filtered = filtered[
        filtered["Job_Simplified"]
        .astype(str)
        .isin(selected_roles)
    ]

else:

    filtered = filtered.iloc[0:0]


if selected_states:

    filtered = filtered[
        filtered["Job_State"]
        .astype(str)
        .isin(selected_states)
    ]

else:

    filtered = filtered.iloc[0:0]


filtered = filtered[
    filtered["Avg_Salary"].between(
        salary_range[0],
        salary_range[1],
    )
]


if remote_option == "Remote Only":

    filtered = filtered[
        filtered["Remote_Job"] == 1
    ]

elif remote_option == "In-Person Only":

    filtered = filtered[
        filtered["Remote_Job"] == 0
    ]


# ---- Nothing matches the filters ----

if filtered.empty:

    st.warning(
        "⚠️ No postings match the current filters."
    )

    st.info(
        "Try selecting more job roles, states, "
        "or widening the salary range."
    )

    st.stop()


# ---- Key metrics ----

skill_cols_all = [
    column
    for column in filtered.columns
    if column.strip().lower().endswith("_yn")
]


if skill_cols_all:

    skill_totals = (
        filtered[skill_cols_all]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    if len(skill_totals) > 0:

        top_skill = (
            skill_totals.index[0]
        )

        top_skill = top_skill[: -len("_yn")] if top_skill.lower().endswith("_yn") else top_skill

    else:

        top_skill = "N/A"

else:

    top_skill = "N/A"


st.markdown(
    '<div class="section-title">📌 Market Overview</div>',
    unsafe_allow_html=True,
)


k1, k2, k3, k4, k5 = st.columns(5)


with k1:

    st.metric(
        "Job Postings",
        f"{len(filtered):,}",
    )


with k2:

    st.metric(
        "Avg. Salary",
        f"${filtered['Avg_Salary'].mean():.0f}K",
    )


with k3:

    st.metric(
        "Avg. Rating",
        f"{filtered['Rating'].mean():.1f} ⭐",
    )


with k4:

    st.metric(
        "Remote Share",
        f"{filtered['Remote_Job'].mean() * 100:.0f}%",
    )


with k5:

    st.metric(
        "Top Skill",
        top_skill,
    )


st.markdown("---")


# ---- Tabs ----

(
    tab_salary,
    tab_roles,
    tab_skills,
    tab_geo,
    tab_predict,
    tab_data,
) = st.tabs(
    [
        "💰 Salary",
        "👩‍💻 Roles & Experience",
        "🛠️ Skills",
        "🗺️ Geography",
        "🔮 Predict Salary",
        "📄 Raw Data",
    ]
)


# ---- Salary tab ----

with tab_salary:

    st.subheader(
        "💰 Salary Analysis"
    )

    # ---- Insight text ----
    # Built from `filtered`, so the text changes with the sidebar filters.

    role_salary_avg = (
        filtered
        .groupby("Job_Simplified")["Avg_Salary"]
        .mean()
        .sort_values(ascending=False)
    )

    if len(role_salary_avg) > 0:

        highest_role = role_salary_avg.index[0]
        highest_role_salary = role_salary_avg.iloc[0]

        lowest_role = role_salary_avg.index[-1]
        lowest_role_salary = role_salary_avg.iloc[-1]

        salary_spread = (
            filtered["Avg_Salary"].max()
            - filtered["Avg_Salary"].min()
        )

        # Skip 'Unknown' and groups under 15 postings, so a tiny group
        # can't come out as the top payer.
        _known_exp = filtered[filtered["Experience_Group"] != "Unknown"]
        _exp_counts = _known_exp["Experience_Group"].value_counts()
        _big_exp_groups = _exp_counts[_exp_counts >= 15].index

        exp_salary_avg = (
            _known_exp[_known_exp["Experience_Group"].isin(_big_exp_groups)]
            .groupby("Experience_Group")["Avg_Salary"]
            .mean()
            .sort_values(ascending=False)
        )

        if len(exp_salary_avg) > 0:
            exp_sentence = (
                f"Postings requiring **{exp_salary_avg.index[0]}** of "
                f"experience command the highest average pay. "
            )
        else:
            exp_sentence = ""

        if len(role_salary_avg) > 1:
            role_sentence = (
                f"**{highest_role}** roles pay the most in the current "
                f"selection, averaging **\\${highest_role_salary:.0f}K** — "
                f"compared to **\\${lowest_role_salary:.0f}K** for "
                f"**{lowest_role}**, the lowest-paying role shown. "
            )
        else:
            role_sentence = (
                f"**{highest_role}** postings average "
                f"**\\${highest_role_salary:.0f}K** in the current "
                f"selection. "
            )

        st.info(
            f"💡 {role_sentence}"
            f"{exp_sentence}Salaries in this view "
            f"range across **\\${salary_spread:.0f}K**."
        )

    col1, col2 = st.columns(2)


    # ---- Salary distribution ----

    with col1:

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        sns.histplot(
            filtered["Avg_Salary"],
            bins=25,
            kde=True,
            color=PURPLE["light"],
            ax=ax,
        )

        # Mean and median lines on the chart, so you don't have to guess them
        # from the shape.
        salary_mean = filtered["Avg_Salary"].mean()
        salary_median = filtered["Avg_Salary"].median()

        ax.axvline(
            salary_mean,
            color=PURPLE["dark"],
            linewidth=2,
            linestyle="--",
            label=f"Mean: ${salary_mean:,.0f}K",
        )

        ax.axvline(
            salary_median,
            color="gray",
            linewidth=2,
            linestyle=":",
            label=f"Median: ${salary_median:,.0f}K",
        )

        ax.legend(
            loc="upper right",
            fontsize=9,
        )

        # Put n in the title. A histogram of a few rows looks very different
        # from one of the full data.
        ax.set_title(
            f"Salary Distribution (n = {len(filtered)})"
        )

        ax.set_xlabel(
            "Average Salary (K USD)"
        )

        ax.set_ylabel(
            "Number of Postings"
        )

        plt.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True,
        )

        plt.close(fig)


    # ---- Salary by role ----

    with col2:

        order = (
            filtered
            .groupby("Job_Simplified")[
                "Avg_Salary"
            ]
            .median()
            .sort_values(
                ascending=False
            )
            .index
        )

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        sns.boxplot(
            data=filtered,
            x="Job_Simplified",
            y="Avg_Salary",
            order=order,
            color=PURPLE["light"],
            showmeans=True,
            meanprops={
                "marker": "D",
                "markerfacecolor": PURPLE["dark"],
                "markeredgecolor": "white",
                "markersize": 6,
                "zorder": 5,
            },
            ax=ax,
        )

        ax.set_title(
            "Salary by Job Role"
        )

        ax.set_xlabel(
            "Job Role"
        )

        ax.set_ylabel(
            "Average Salary (K USD)"
        )

        # ---- Median labels and low-sample flag ----
        # Print the median above each box so you can read the number straight off
        # the chart. Roles with very few postings (like Director, n=8) get hatching
        # and a lighter fill, so they aren't trusted as much as roles with 100+.

        overall_median = filtered["Avg_Salary"].median()

        ax.axhline(
            overall_median,
            color="gray",
            linewidth=1.2,
            linestyle=":",
            zorder=0,
        )

        role_counts = filtered["Job_Simplified"].value_counts()

        LOW_SAMPLE_THRESHOLD = 15

        low_sample_roles = []

        # Keep all median labels in one row above the highest salary so they
        # don't overlap the boxes or outlier dots.
        label_y = filtered["Avg_Salary"].max() * 1.04

        for i, role in enumerate(order):

            role_data = filtered.loc[
                filtered["Job_Simplified"] == role,
                "Avg_Salary",
            ]

            role_median = role_data.median()
            role_n = role_counts.get(role, 0)
            is_low_sample = role_n < LOW_SAMPLE_THRESHOLD

            if is_low_sample:
                low_sample_roles.append(role)

            # Hatching and a lighter fill for low-sample boxes.
            if i < len(ax.patches):

                box_patch = ax.patches[i]

                if is_low_sample:
                    box_patch.set_hatch("///")
                    box_patch.set_alpha(0.55)
                    box_patch.set_edgecolor(PURPLE["dark"])

            label_text = f"${role_median:,.0f}K"
            if is_low_sample:
                label_text += "*"

            ax.text(
                i,
                label_y,
                label_text,
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color=PURPLE["dark"],
            )

        # Leave room at the top so the labels don't get cut off.
        ax.set_ylim(
            ax.get_ylim()[0],
            label_y * 1.10,
        )

        # Put n on each x-axis label, so you can see how many postings are behind each box.
        ax.set_xticks(
            range(len(order))
        )

        ax.set_xticklabels(
            [
                f"{role}\n(n={role_counts.get(role, 0)})"
                for role in order
            ]
        )

        plt.xticks(
            rotation=45,
            ha="right",
        )

        plt.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True,
        )

        plt.close(fig)

        # Caption under the chart: explains the dotted line, the mean marker and
        # (only if needed) the hatching.
        caption_text = (
            f"Dotted line = overall median (**${overall_median:,.0f}K**) · "
            "diamond ◆ = mean · bold number = per-role median · "
            "boxes sorted by median."
        )

        if low_sample_roles:

            caption_text += (
                f" *Hatched boxes ({', '.join(low_sample_roles)}) are "
                f"built from fewer than {LOW_SAMPLE_THRESHOLD} postings "
                "— treat those medians as rough, not precise."
            )

        st.caption(caption_text)


# ---- Roles and experience tab ----

with tab_roles:

    st.subheader(
        "👩‍💻 Roles & Experience"
    )

    # ---- Insight text ----

    role_counts = filtered["Job_Simplified"].value_counts()

    if len(role_counts) > 0:

        top_role_name = role_counts.index[0]
        top_role_count = role_counts.iloc[0]
        top_role_pct = (top_role_count / len(filtered)) * 100

        exp_mode_counts = (
            filtered.loc[
                filtered["Experience_Group"] != "Unknown",
                "Experience_Group",
            ]
            .value_counts()
        )

        top_exp_name = (
            exp_mode_counts.index[0]
            if len(exp_mode_counts) > 0
            else "N/A"
        )

        n_stated_exp = int(exp_mode_counts.sum())

        top_exp_pct = (
            (exp_mode_counts.iloc[0] / n_stated_exp) * 100
            if n_stated_exp > 0
            else 0
        )

        pct_no_exp = (
            (1 - n_stated_exp / len(filtered)) * 100
        )

        remote_pct = filtered["Remote_Job"].mean() * 100

        if len(role_counts) > 1:
            role_text = (
                f"**{top_role_name}** is the most common role in the "
                f"current selection, making up **{top_role_pct:.0f}%** "
                f"of postings. "
            )
        else:
            role_text = (
                f"The current selection contains only "
                f"**{top_role_name}** postings. "
            )

        if n_stated_exp > 0:
            exp_text = (
                f"Among postings that state an experience requirement, "
                f"**{top_exp_name}** is the most common "
                f"(**{top_exp_pct:.0f}%** of those); "
                f"**{pct_no_exp:.0f}%** of postings do not state one. "
            )
        else:
            exp_text = "No posting in this selection states an experience requirement. "

        st.info(
            f"💡 {role_text}{exp_text}"
            f"Remote postings make up **{remote_pct:.0f}%** of this selection."
        )

    col1, col2, col3 = st.columns(3)


    # ---- Job role distribution ----

    with col1:

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        job_role_counts_ordered = (
            filtered["Job_Simplified"]
            .value_counts()
        )

        sns.countplot(
            data=filtered,
            y="Job_Simplified",
            order=job_role_counts_ordered.index,
            color=PURPLE["light"],
            ax=ax,
        )

        ax.set_title(
            "Job Role Distribution"
        )

        ax.set_xlabel(
            "Number of Postings"
        )

        ax.set_ylabel(
            "Job Role"
        )

        # Count and % at the end of each bar.
        total_roles = len(filtered)

        ax.bar_label(
            ax.containers[0],
            labels=[
                f"{count} ({count / total_roles * 100:.0f}%)"
                for count in job_role_counts_ordered.values
            ],
            padding=3,
        )

        # Extra space on the right so the labels fit.
        ax.set_xlim(
            0,
            ax.get_xlim()[1] * 1.18,
        )

        plt.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True,
        )

        plt.close(fig)


    # ---- Experience ----

    with col2:

        exp_order = EXPERIENCE_ORDER

        exp_counts = (
            filtered[
                "Experience_Group"
            ]
            .value_counts()
            .reindex(exp_order)
            .fillna(0)
        )

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        bar = sns.barplot(
            x=exp_counts.index,
            y=exp_counts.values,
            color=PURPLE["light"],
            ax=ax,
        )

        total_exp = len(filtered)

        for i, value in enumerate(
            exp_counts.values
        ):

            pct = (value / total_exp * 100) if total_exp else 0

            bar.text(
                i,
                value,
                f"{int(value)}\n({pct:.0f}%)",
                ha="center",
                va="bottom",
            )

        ax.set_ylim(
            0,
            ax.get_ylim()[1] * 1.15,
        )

        ax.set_title(
            "Experience Required"
        )

        ax.set_xlabel(
            "Experience"
        )

        ax.set_ylabel(
            "Number of Postings"
        )

        plt.xticks(
            rotation=30,
            ha="right",
        )

        plt.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True,
        )

        plt.close(fig)


    # ---- Remote vs in-person ----

    with col3:

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        # Count by hand and reindex to [0, 1]. countplot drops a category that has
        # no rows, and then its label has no bar to sit on.
        remote_counts = (
            filtered["Remote_Job"]
            .value_counts()
            .reindex([0, 1])
            .fillna(0)
        )

        remote_bars = sns.barplot(
            x=["In-Person", "Remote"],
            y=remote_counts.values,
            color=PURPLE["light"],
            ax=ax,
        )

        # Count and % on each bar. This also writes '0 (0%)' when a category is empty.
        total_remote_chart = len(filtered)

        for i, count in enumerate(remote_counts.values):

            pct = (count / total_remote_chart * 100) if total_remote_chart else 0

            ax.text(
                i,
                count,
                f"{int(count)}\n({pct:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        ax.set_ylim(
            0,
            ax.get_ylim()[1] * 1.15,
        )

        ax.set_title(
            "Remote vs In-Person"
        )

        ax.set_xlabel(
            "Work Type"
        )

        ax.set_ylabel(
            "Number of Postings"
        )

        plt.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True,
        )

        plt.close(fig)


# ---- Skills tab ----

with tab_skills:

    st.subheader("🛠️ Technical Skills")

    if skill_cols_all:

        skill_counts = (
            filtered[skill_cols_all]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
        )

        skill_counts.columns = ["Skill", "Count"]

        skill_counts["Skill"] = (
            skill_counts["Skill"]
            .str.replace(
                r"_yn$",
                "",
                regex=True,
                flags=re.IGNORECASE,
            )
        )

        # ---- Insight text ----

        if len(skill_counts) > 0:

            top_3 = skill_counts.head(3)

            top_3_text = ", ".join(
                f"**{row.Skill}** ({row.Count} postings)"
                for row in top_3.itertuples()
            )

            rarest_skill_row = skill_counts.iloc[-1]

            rarest_pct = (
                rarest_skill_row["Count"] / len(filtered)
            ) * 100

            st.info(
                f"💡 The most in-demand skills in the current "
                f"selection are {top_3_text}. At the other end, "
                f"**{rarest_skill_row['Skill']}** is the rarest, "
                f"appearing in only **{rarest_pct:.0f}%** of postings."
            )

        # ---- Skill bar chart ----

        n_skills = len(skill_counts)
        fig_height = max(6, 0.45 * n_skills)

        fig, ax = plt.subplots(figsize=(10, fig_height))

        bar = sns.barplot(
            data=skill_counts,
            x="Count",
            y="Skill",
            color=PURPLE["light"],
            ax=ax,
        )

        total_skills = len(filtered)

        for i, value in enumerate(skill_counts["Count"]):
            pct = (value / total_skills * 100) if total_skills else 0
            bar.text(
                value + (ax.get_xlim()[1] * 0.01),
                i,
                f"{int(value)} ({pct:.0f}%)",
                va="center",
                fontsize=8.5,
            )

        ax.set_xlim(
            0,
            ax.get_xlim()[1] * 1.15,
        )

        ax.set_title("Most Requested Skills & Tools")
        ax.set_xlabel("Number of Postings")
        ax.set_ylabel("Skill")

        plt.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True,
        )

        plt.close(fig)

    else:

        st.info("No `*_yn` skill columns were found.")
# ---- Geography tab ----

with tab_geo:

    st.subheader(
        "🗺️ Hiring Geography"
    )

    full_state_counts = filtered["Job_State"].value_counts()

    state_counts = full_state_counts.head(15)

    state_counts.index = [
        state_full_name(code)
        for code in state_counts.index
    ]

    # ---- Insight text ----

    if len(full_state_counts) > 0:

        top_state_name = state_full_name(full_state_counts.index[0])
        top_state_pct = (
            full_state_counts.iloc[0] / len(filtered)
        ) * 100

        top_3_states_pct = (
            full_state_counts.head(3).sum() / len(filtered)
        ) * 100

        st.info(
            f"💡 **{top_state_name}** leads hiring in the current "
            f"selection with **{top_state_pct:.0f}%** of postings. "
            f"The top 3 states together account for "
            f"**{top_3_states_pct:.0f}%** of all postings shown, "
            f"showing how concentrated hiring is geographically."
        )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    sns.barplot(
        x=state_counts.values,
        y=state_counts.index,
        color=PURPLE["mauve"],
        ax=ax,
    )

    # Count and % at the end of each bar.
    total_states = len(filtered)

    ax.bar_label(
        ax.containers[0],
        labels=[
            f"{count} ({count / total_states * 100:.0f}%)"
            for count in state_counts.values
        ],
        padding=3,
    )

    # Extra space on the right so the labels fit.
    ax.set_xlim(
        0,
        ax.get_xlim()[1] * 1.18,
    )

    # Say 'top 15 of N' in the title, so it's clear when fewer than 15 states are shown.
    n_states_total = len(full_state_counts)
    n_states_shown = len(state_counts)

    if n_states_total > n_states_shown:
        title = (
            f"Top Hiring States "
            f"(top {n_states_shown} of {n_states_total})"
        )
    else:
        title = (
            f"Top Hiring States (all {n_states_total} shown)"
        )

    ax.set_title(title)

    ax.set_xlabel(
        "Number of Postings"
    )

    ax.set_ylabel(
        "State"
    )

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True,
    )

    plt.close(fig)


# ---- Predict salary tab ----

with tab_predict:

    st.subheader(
        "🔮 Salary Predictor"
    )

    st.write(
        "Enter job characteristics and technical skills "
        "to estimate the average salary predicted by the "
        "trained machine-learning model."
    )


    # ---- No model found ----

    if model is None:

        st.warning(
            "⚠️ Trained salary prediction model not found."
        )

        st.markdown(
            """
            ### Generate the model first

            Run your training script from the `notebook` folder:

            ```bash
            cd notebook
            python 04_model_training.py
            ```

            This should create:

            ```text
            salary_prediction_model.pkl
            salary_prediction_meta.json
            ```

            Both files should be located next to `app.py`.
            """
        )


    # ---- Model found ----

    else:

        # ---- Model info ----

        model_name = model_meta.get(
            "model_name",
            "Unknown",
        )

        test_mae = float(
            model_meta.get(
                "test_mae",
                0,
            )
        )

        test_rmse = float(
            model_meta.get(
                "test_rmse",
                0,
            )
        )

        test_r2 = float(
            model_meta.get(
                "test_r2",
                0,
            )
        )

        n_rows = int(
            model_meta.get(
                "n_train",
                model_meta.get("n_rows", len(df)),
            )
        )

        st.markdown(
            "### 📊 Model Performance"
        )

        m1, m2, m3, m4 = st.columns(4)

        with m1:

            st.metric(
                "Model",
                model_name,
            )

        with m2:

            st.metric(
                "Test MAE",
                f"${test_mae:.1f}K",
            )

        with m3:

            st.metric(
                "Test RMSE",
                f"${test_rmse:.1f}K",
            )

        with m4:

            st.metric(
                "R² Score",
                f"{test_r2:.3f}",
            )


        st.caption(
            f"The model was trained using {n_rows:,} "
            "records. MAE represents the average absolute "
            "prediction error on the holdout test set."
        )


        st.markdown("---")


        # ---- Inputs ----

        st.markdown(
            "### 📝 Job Information"
        )

        input_col1, input_col2 = st.columns(2)


        # ---- Left inputs ----

        with input_col1:

            job_options = model_meta[
                "categorical_options"
            ].get(
                "Job_Simplified",
                [],
            )

            state_options = model_meta[
                "categorical_options"
            ].get(
                "Job_State",
                [],
            )

            experience_options = sort_by_experience_order(
                model_meta[
                    "categorical_options"
                ].get(
                    "Experience_Group",
                    [],
                )
            )


            role_input = st.selectbox(
                "Job Role",
                options=job_options,
            )


            state_input = st.selectbox(
                "State",
                options=state_options,
                format_func=state_full_name,
            )


            experience_input = st.selectbox(
                "Experience Required",
                options=experience_options,
            )


        # ---- Right inputs ----

        with input_col2:

            rating_range = model_meta[
                "numeric_ranges"
            ].get(
                "Rating",
                [1.0, 5.0],
            )

            rating_min = float(
                rating_range[0]
            )

            rating_max = float(
                rating_range[1]
            )

            default_rating = min(
                max(
                    3.5,
                    rating_min,
                ),
                rating_max,
            )

            rating_input = st.slider(
                "Company Rating",
                min_value=rating_min,
                max_value=rating_max,
                value=default_rating,
                step=0.1,
            )


            age_range = model_meta[
                "numeric_ranges"
            ].get(
                "Company_Age",
                [0.0, 100.0],
            )

            age_min = float(
                age_range[0]
            )

            age_max = float(
                age_range[1]
            )

            default_age = min(
                max(
                    15.0,
                    age_min,
                ),
                age_max,
            )


            age_input = st.number_input(
                "Company Age (years)",
                min_value=age_min,
                max_value=age_max,
                value=default_age,
                step=1.0,
            )


            remote_input = st.checkbox(
                "🏠 Remote position"
            )


        # ---- Seniority and company ----

        has_company_inputs = "Sector" in model_meta.get(
            "categorical_features",
            [],
        )

        sector_input = size_input = ownership_input = revenue_input = None
        senior_input = manager_input = False

        if has_company_inputs:

            st.markdown(
                "### 🏢 Seniority and Company"
            )

            cat_options = model_meta["categorical_options"]

            sector_options = cat_options.get("Sector", [])
            size_options = sort_by_order(
                cat_options.get("Size", []),
                SIZE_ORDER,
            )
            ownership_options = cat_options.get("Type of ownership", [])
            revenue_options = sort_by_order(
                cat_options.get("Revenue", []),
                REVENUE_ORDER,
            )

            # Default to the most common value in the data, so the starting
            # combination looks like a normal posting.
            def most_common(column):
                if column in df.columns and df[column].notna().any():
                    return df[column].mode().iloc[0]
                return None

            company_col1, company_col2 = st.columns(2)

            with company_col1:

                sector_input = st.selectbox(
                    "Sector",
                    options=sector_options,
                    index=default_index(sector_options, most_common("Sector")),
                )

                ownership_input = st.selectbox(
                    "Type of ownership",
                    options=ownership_options,
                    index=default_index(
                        ownership_options,
                        most_common("Type of ownership"),
                    ),
                )

                senior_input = st.checkbox(
                    "Senior / lead title"
                )

            with company_col2:

                size_input = st.selectbox(
                    "Size",
                    options=size_options,
                    index=default_index(size_options, most_common("Size")),
                )

                revenue_input = st.selectbox(
                    "Revenue",
                    options=revenue_options,
                    index=default_index(
                        revenue_options,
                        most_common("Revenue"),
                    ),
                )

                manager_input = st.checkbox(
                    "Manager / director title"
                )

            st.caption(
                "Tip: choose realistic combinations (for example, a very "
                "small company is unlikely to have billions in revenue). "
                "The model only learned from combinations that appear in "
                "the dataset."
            )


        # ---- Skills ----

        st.markdown(
            "### 🛠️ Technical Skills"
        )

        st.caption(
            "Select the technical skills relevant to this "
            "job posting."
        )

        skill_columns = model_meta.get(
            "skill_features",
            [],
        )

        skill_labels = [
            column.replace(
                "_yn",
                "",
            )
            for column in skill_columns
        ]

        selected_skills = st.multiselect(
            "Skills / Tools",
            options=skill_labels,
        )


        # ---- Input preview ----

        with st.expander(
            "🔍 Preview model input"
        ):

            preview_row = build_model_row(
                role_input,
                state_input,
                experience_input,
                sector_input,
                size_input,
                ownership_input,
                revenue_input,
                rating_input,
                age_input,
                remote_input,
                senior_input,
                manager_input,
                skill_columns,
                selected_skills,
            )

            preview_df = pd.DataFrame(
                [preview_row]
            )


            st.dataframe(
                preview_df,
                use_container_width=True,
                hide_index=True,
            )


        # ---- Predict button ----

        st.markdown("")


        predict_clicked = st.button(
            "🚀 Predict Salary",
            type="primary",
            use_container_width=True,
        )


        if predict_clicked:

            try:

                # ---- Build the input row ----

                row = build_model_row(
                    role_input,
                    state_input,
                    experience_input,
                    sector_input,
                    size_input,
                    ownership_input,
                    revenue_input,
                    rating_input,
                    age_input,
                    remote_input,
                    senior_input,
                    manager_input,
                    skill_columns,
                    selected_skills,
                )


                # ---- Make the dataframe ----

                input_df = pd.DataFrame(
                    [row]
                )


                # ---- Same column order as training ----

                expected_features = model_meta.get(
                    "all_features",
                    list(
                        input_df.columns
                    ),
                )


                missing_features = [
                    feature
                    for feature
                    in expected_features
                    if feature
                    not in input_df.columns
                ]


                if missing_features:

                    raise ValueError(
                        "The following model features "
                        "are missing: "
                        + str(
                            missing_features
                        )
                    )


                input_df = input_df[
                    expected_features
                ]


                # ---- Prediction ----

                prediction = float(
                    model.predict(
                        input_df
                    )[0]
                )


                # Salary can't be negative.
                prediction = max(
                    prediction,
                    0,
                )


                # ---- Error band ----

                lower = max(
                    prediction - test_mae,
                    0,
                )

                upper = (
                    prediction + test_mae
                )


                # ---- Result ----

                st.markdown("---")

                st.markdown(
                    "### 🎯 Prediction Result"
                )

                # Keep this HTML at column 0 with no blank lines, same reason as the hero header.
                st.markdown(
f"""
<div class="prediction-card">
<div class="prediction-label">Estimated Average Salary</div>
<div class="prediction-value">${prediction:,.1f}K</div>
<div class="prediction-range">
Approximate MAE-based range:
<strong>${lower:,.1f}K – ${upper:,.1f}K</strong>
</div>
</div>
""",
unsafe_allow_html=True,
                )

                # ---- Insight text ----
                # Compare with the average of the filtered postings, so the number has some context.

                filtered_avg_salary = filtered["Avg_Salary"].mean()

                diff_from_avg = prediction - filtered_avg_salary

                if abs(diff_from_avg) < 1:

                    comparison_text = (
                        "in line with the average salary "
                        f"(\\${filtered_avg_salary:.0f}K) across the "
                        "postings currently shown."
                    )

                else:

                    direction = (
                        "above" if diff_from_avg > 0 else "below"
                    )

                    comparison_text = (
                        f"**\\${abs(diff_from_avg):.0f}K {direction}** "
                        "the average salary "
                        f"(\\${filtered_avg_salary:.0f}K) across the "
                        "postings currently shown."
                    )

                st.info(
                    f"💡 This estimate of **\\${prediction:,.0f}K** is "
                    f"{comparison_text}"
                )


                # ---- Prediction chart ----
                # Plot the prediction on the salary histogram to show whether it's typical
                # or at one extreme.

                st.markdown(
                    "#### 📊 Your Prediction In Context"
                )

                fig, ax = plt.subplots(
                    figsize=(9, 5)
                )

                sns.histplot(
                    filtered["Avg_Salary"],
                    bins=25,
                    kde=True,
                    color=PURPLE["light"],
                    ax=ax,
                )

                ax.axvspan(
                    lower,
                    upper,
                    color=PURPLE["mauve"],
                    alpha=0.18,
                    label=f"Estimated range (±MAE): \\${lower:,.0f}K–\\${upper:,.0f}K",
                )

                ax.axvline(
                    prediction,
                    color=PURPLE["dark"],
                    linewidth=2.5,
                    linestyle="--",
                    label=f"Your prediction: ${prediction:,.0f}K",
                )

                ax.axvline(
                    filtered_avg_salary,
                    color="gray",
                    linewidth=1.5,
                    linestyle=":",
                    label=f"Filtered avg: ${filtered_avg_salary:,.0f}K",
                )

                ax.set_title(
                    f"Predicted Salary vs. Current Postings (n = {len(filtered)})"
                )

                ax.set_xlabel(
                    "Average Salary (K USD)"
                )

                ax.set_ylabel(
                    "Number of Postings"
                )

                ax.legend(
                    loc="upper right",
                    fontsize=9,
                )

                plt.tight_layout()

                st.pyplot(
                    fig,
                    use_container_width=True,
                )

                plt.close(fig)


                # ---- Result metrics ----

                r1, r2, r3 = st.columns(3)


                with r1:

                    st.metric(
                        "Estimated Salary",
                        f"${prediction:,.1f}K",
                    )


                with r2:

                    st.metric(
                        "Lower Estimate",
                        f"${lower:,.1f}K",
                    )


                with r3:

                    st.metric(
                        "Upper Estimate",
                        f"${upper:,.1f}K",
                    )


                # ---- Job details ----
                # Show the inputs the prediction was based on.

                st.markdown(
                    "#### 📋 Based On These Job Details"
                )

                d1, d2, d3 = st.columns(3)

                with d1:

                    st.metric(
                        "Job Role",
                        role_input,
                    )

                    st.metric(
                        "State",
                        state_full_name(state_input),
                    )

                with d2:

                    st.metric(
                        "Experience",
                        experience_input,
                    )

                    st.metric(
                        "Company Rating",
                        f"{rating_input:.1f} ⭐",
                    )

                with d3:

                    st.metric(
                        "Company Age",
                        f"{age_input:.0f} yrs",
                    )

                    st.metric(
                        "Work Type",
                        "Remote" if remote_input else "In-Person",
                    )


                if has_company_inputs:

                    st.caption(
                        f"Company: {sector_input} · {size_input} · "
                        f"{ownership_input} · {revenue_input}  |  "
                        f"Senior / lead title: "
                        f"{'yes' if senior_input else 'no'}  ·  "
                        f"Manager / director title: "
                        f"{'yes' if manager_input else 'no'}"
                    )


                # ---- Selected skills ----

                st.markdown(
                    "#### 💻 Selected Skills"
                )


                if selected_skills:

                    skills_html = ""

                    for skill in selected_skills:
                        skills_html += f'<span class="skill-tag">{skill}</span>'


                    st.markdown(
                        skills_html,
                        unsafe_allow_html=True,
                    )

                else:

                    st.caption(
                        "No technical skills selected."
                    )


                # ---- Disclaimer ----

                st.info(
                    "The range above is based on the model's "
                    "test MAE. It is an approximate indication "
                    "of typical prediction error, not a "
                    "statistical confidence interval or a "
                    "guaranteed salary range."
                )


            except Exception as error:

                st.error(
                    "❌ Prediction failed."
                )

                st.exception(error)


# ---- Raw data tab ----

with tab_data:

    st.subheader(
        "📄 Filtered Dataset"
    )

    st.write(
        f"Showing **{len(filtered):,}** postings "
        "matching the current filters."
    )


    st.dataframe(
        filtered,
        use_container_width=True,
        height=500,
    )


    # ---- CSV download ----

    csv = (
        filtered
        .to_csv(
            index=False
        )
        .encode("utf-8")
    )


    st.download_button(
        label="⬇️ Download Filtered Data as CSV",
        data=csv,
        file_name="filtered_jobs.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ---- Footer ----
# Keep this at column 0, same reason as above.

st.markdown(
"""
<div class="footer">
<hr>
<strong>Data Science Jobs Dashboard</strong>
<br>
Built with Streamlit · pandas · Matplotlib · Seaborn · Scikit-learn
<br>
Data cleaning and feature engineering performed through the project notebooks.
</div>
""",
unsafe_allow_html=True,
)

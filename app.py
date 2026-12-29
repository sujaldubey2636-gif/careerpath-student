"""Run with streamlit run app.py from the project directory."""
import pandas as pd
import streamlit as st
import plotly.express as px
import matplotlib.pyplot as plt
from src.data_processing import DATA, DEMOS, INTERESTS, ROLES, SKILLS, load, validate
from src.recommender import rank
from src.skill_gap import gaps, roadmap
from src.model_evaluation import evaluate
from src.final_dataset import final_table, kaggle_table
from src import visualization as viz

st.set_page_config(page_title="CareerPath", page_icon="🧭", layout="wide")
st.markdown("""<style>
.block-container{max-width:1210px;padding:3.3rem 4% 3rem}
[data-testid=stSidebar] [data-testid=stVerticalBlock]{gap:.55rem}
[data-testid=stVerticalBlockBorderWrapper], [data-testid=stLayoutWrapper] > div[style*="border: 1px"]{background:white}
h1,h2,h3{letter-spacing:-.035em}
.brand{display:flex;align-items:center;gap:10px;font-size:24px;font-weight:750;letter-spacing:-1px;margin-bottom:30px}
.brand b{background:#087566;color:white;border-radius:12px;padding:0 10px;font-size:26px}
.eyebrow{font-size:12px;font-weight:700;letter-spacing:1.6px;color:#087566;margin:8px 0}
.hero{padding:30px 34px;background:#103d40;color:white;border-radius:18px;display:flex;
justify-content:space-between;align-items:center;flex-wrap:wrap;gap:20px;margin:6px 0}
.hero strong{display:block;font-size:clamp(30px,4vw,44px);letter-spacing:-1.4px}
.hero .eyebrow{color:#94e6c7}.hero span{color:#dbefed}
.ring{border-radius:50%;padding:10px}.score{background:#103d40;border-radius:50%;
width:124px;height:124px;text-align:center;display:grid;align-content:center;font-size:12px}
.score b{font-size:30px}.hint{color:#536b77;font-size:14px}
[data-testid="stSlider"] [role="group"][data-orientation="horizontal"] {
    padding-inline: 13px;
}
[data-testid="stSlider"] div:has(> [data-testid="stSliderThumbValue"]):not([data-disabled]) {
    box-sizing: border-box;
    width: 26px;
    height: 26px;
    border: 3px solid transparent;
    background-clip: padding-box;
    cursor: grab;
    transition: left 75ms ease-out, box-shadow 120ms ease-out, background-color 120ms ease-out;
}
[data-testid="stSlider"] div:has(> [data-testid="stSliderThumbValue"]):not([data-disabled]):is(:hover, [data-focus-visible], [data-dragging]) {
    box-shadow: 0 0 0 3px #08756640;
}
[data-testid="stSlider"] div:has(> [data-testid="stSliderThumbValue"]):not([data-disabled])[data-dragging] {
    background-color: #055c50;
    cursor: grabbing;
}
@media (prefers-reduced-motion: reduce) {
    [data-testid="stSlider"] div:has(> [data-testid="stSliderThumbValue"]) {
        transition: none;
    }
}
</style>""", unsafe_allow_html=True)
state = st.session_state
state.setdefault("profile", DEMOS["AI & data"].copy())
state.setdefault("label", "AI & data")
state.setdefault("page", "Home")
profile = state.profile
scores = rank(profile)
best = scores.index[0]


def go(page):
    state.page = page


def heading(label, title, subtitle):
    st.markdown(f'<div class="eyebrow">{label}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)


def home():
    heading("OVERVIEW", "Your career snapshot", "Explore your strengths and choose what to practise next.")
    table, coverage = gaps(profile, best)
    pct = scores.iloc[0]
    st.markdown(f"""<div class="hero"><div style="flex:1 1 290px">
    <div class="eyebrow">01 &nbsp; / &nbsp; TOP MATCH</div><strong>{best}</strong>
    <span>{ROLES.at[best,'Description']}</span></div>
    <div class="ring" style="background:conic-gradient(#91e5c4 {pct}%,#355c60 0)">
    <div class="score"><b>{pct:.1f}%</b>Compatibility</div></div></div>""", unsafe_allow_html=True)
    left, right = st.columns([1.15, 1])
    with left.container(border=True):
        st.subheader("Top career matches")
        st.caption("Similarity across 11 skills and one interest")
        for name, value in scores.head(3).items():
            st.markdown(f"**{name}** &nbsp; · &nbsp; {value:.1f}%")
            st.progress(min(1., value/100))
        st.button("Explore matches and gaps", icon=":material/arrow_forward:", type="primary",
                  on_click=go, args=("Career matches",), width="stretch")
    with right.container(border=True):
        st.subheader("Skill coverage")
        st.caption(f"Progress toward {best} targets")
        st.metric("Required points covered", f"{coverage:.0f}%")
        st.write(f"**{(table.Gap == 0).sum()} of {len(table)}** skills meet the target.")
        todo = table[table.Gap > 0]
        st.write("Focus next · " + (", ".join(todo.index[:3]) or "Build a portfolio project"))
        st.button("Edit student profile", icon=":material/edit:", on_click=go,
                  args=("Student profile",), width="stretch")
    st.caption("Compatibility compares the pattern of your skills. Coverage measures how far you have progressed. Neither predicts employment.")


@st.fragment
def assessment():
    heading("ASSESSMENT", "Student profile", "Start with a sample or enter your own levels. No name or contact details needed.")
    revision = state.get("reset", 0)
    choice = st.selectbox("Starting profile", ["Current profile", *DEMOS], key=f"sample-{revision}")
    base = DEMOS.get(choice, profile)
    if st.button("Reset to beginner", icon=":material/restart_alt:"):
        state.profile = DEMOS["Beginner"].copy()
        state.label = "Beginner"
        state.reset = revision + 1
        state.fresh = True
        st.rerun()
    if state.pop("fresh", False):
        st.success("Beginner profile restored.")
    draft_key = f"assessment-{choice}-{revision}"
    with st.container(border=True):
        a, b = st.columns(2)
        interest = b.selectbox("Primary interest", INTERESTS, INTERESTS.index(base["Interest"]),
                               key=f"{draft_key}-interest")
        draft = {"CGPA": a.slider("CGPA out of 10", 0., 10., base["CGPA"], .1,
                                  key=f"{draft_key}-cgpa"),
                 "Interest": interest}
        targets = ROLES.loc[ROLES["Interest"] == interest, SKILLS].mean()
        # A level of 3 is independent practice on the assessment scale.
        focus_skills = targets[targets >= 3].sort_values(ascending=False, kind="stable").index.tolist()
        other_skills = [skill for skill in SKILLS if skill not in focus_skills]

        st.subheader(f"{interest} focus skills")
        st.caption("0 New · 1 Aware · 2 Guided practice · 3 Independent · 4 Proficient · 5 Can teach")
        columns = st.columns(2)
        for index, skill in enumerate(focus_skills):
            label = "Machine learning" if skill == "ML" else skill
            draft[skill] = columns[index % 2].slider(label, 0, 5, base[skill], key=f"{draft_key}-{skill}")
        with st.expander(f"Other technical skills ({len(other_skills)})"):
            columns = st.columns(2)
            for index, skill in enumerate(other_skills):
                label = "Machine learning" if skill == "ML" else skill
                draft[skill] = columns[index % 2].slider(label, 0, 5, base[skill], key=f"{draft_key}-{skill}")
        if st.button("Save and view matches", type="primary"):
            validate(draft)
            state.profile = draft
            state.label = next((n for n, p in DEMOS.items() if p == draft), "Custom")
            state.saved = True
            go("Career matches")
            st.rerun()


def matches():
    heading("RECOMMENDATIONS", "Career matches & skill gaps", "Compare your overall matches, then explore skill gaps for a role in your primary interest.")
    if state.pop("saved", False):
        st.success("Profile saved for this session.")
    if not any(profile[s] for s in SKILLS):
        st.warning("Only your interest contributes so far. Add skills for a fuller comparison.")
    for col, (name, pct) in zip(st.columns(3), scores.head(3).items()):
        table, coverage = gaps(profile, name)
        with col.container(border=True):
            st.caption(f"{pct:.1f}% COMPATIBLE  ·  {coverage:.0f}% COVERED")
            st.subheader(name)
            st.write(ROLES.at[name, "Description"])
            strongest = (table.Current.clip(upper=table.Target)*table.Target).sort_values(ascending=False)
            st.write("**Why**  " + ("Shared interest in " + profile["Interest"] + ". " if ROLES.at[name,"Interest"] == profile["Interest"] else "") +
                     ("Strongest overlap in " + ", ".join(strongest[strongest>0].index[:2]) if strongest.any() else "Limited evidence from skills."))
            st.write("**Met**  " + (", ".join(table[table.Gap == 0].index) or "None yet"))
            st.write("**Improve**  " + (", ".join(table[table.Gap > 0].index[:3]) or "All targets met"))
    with st.expander("How the score works · compare all eight"):
        st.write("Multiply corresponding levels, add the products and divide by the product of the two vector lengths. For [3,4] and [0,5] this gives 20 / (5 × 5) = 80%. Each interest gets a separate position worth 4 when active. CGPA is used only in the classification experiment.")
        st.plotly_chart(viz.bars(scores[::-1], "Compatibility (%)"))
    interest = profile["Interest"]
    domain_careers = scores.index[ROLES.loc[scores.index, "Interest"].eq(interest)]
    career = st.selectbox("Explore a career", domain_careers, key=f"career-explorer-{interest}",
                          help=f"Showing roles in your primary interest: {interest}.")
    table, coverage = gaps(profile, career)
    st.subheader(f"{coverage:.1f}% skill coverage")
    st.caption("Each skill counts up to its target. A gap of two or more levels is high priority. Zero targets are excluded.")
    a, b = st.columns([1.2, 1])
    a.dataframe(table, height="content")
    b.plotly_chart(viz.radar(table))
    st.subheader("Your learning roadmap")
    for stage, tasks in roadmap(table).items():
        unit = "step" if len(tasks) == 1 else "steps"
        with st.expander(f"{stage} · {len(tasks)} {unit}", expanded=bool(tasks)):
            for task in tasks:
                st.markdown("- " + task)
            if not tasks:
                st.write("No gaps at this stage. Demonstrate your skills in a project.")


def analytics():
    df = load()
    raw = pd.read_csv(DATA / "students.csv")
    heading("EXPLORATION", "Data analytics", "Synthetic profiles only. Missing entries stay blank in summaries and are imputed inside model pipelines.")
    for col, (key, value) in zip(st.columns(4), {"Profiles": len(df), "Careers": df.Career.nunique(),
        "Duplicates removed": len(raw)-len(df), "Missing cells": df.isna().sum().sum()}.items()):
        col.metric(key, int(value))
    a, b = st.columns(2)
    a.subheader("Career distribution")
    a.plotly_chart(viz.bars(df.Career.value_counts(), "Students"))
    b.subheader("Skill distribution")
    skill = b.selectbox("Skill", SKILLS)
    fig = viz.histogram(df[skill])
    b.pyplot(fig)
    plt.close(fig)
    with st.expander("Summary statistics and missing values"):
        st.dataframe(df.describe().T.assign(Missing=df.isna().sum()))
        st.write(df.isna().sum())
    st.subheader("Numeric correlations")
    st.caption("Pearson correlation ranges from −1 to +1. Each pair uses available observations. Association alone cannot establish cause.")
    fig = viz.heatmap(df)
    st.pyplot(fig)
    plt.close(fig)
    st.subheader("PCA · two-dimensional view")
    chart, variance = viz.scatter(df)
    st.plotly_chart(chart)
    st.write(f"Two axes retain {variance:.1%} of standardised numeric variation. Overlap and discarded information limit individual interpretation. The classifiers keep the original features.")
    st.subheader("Final dataset explorer")
    final_path = DATA / "final_dataset.csv"
    final = pd.read_csv(final_path) if final_path.exists() else final_table()
    selected = st.selectbox("Filter final dataset by career", ["All careers", *sorted(final.Career.unique())])
    view = final if selected == "All careers" else final[final.Career == selected]
    st.metric("Rows in selection", len(view))
    st.dataframe(view, height=260)
    st.download_button("Download filtered final dataset", view.to_csv(index=False), "final_dataset.csv", "text/csv")
    st.caption("This complete descriptive export uses full-sample median and mode filling. Classification still learns preprocessing within each training fold.")
    st.subheader("Kaggle career aspirations")
    external = kaggle_table()
    st.caption("Supplementary fictional student dataset from DevilDyno on Kaggle (CC BY-NC-SA 4.0). Career aspirations and categorical skill ratings have a different schema.")
    st.metric("Kaggle student profiles", len(external))
    st.plotly_chart(viz.bars(external["Future Career"].value_counts(), "Student aspirations"))
    st.plotly_chart(px.histogram(external, x="Python", color="SQL", barmode="group",
                                 labels={"count": "Students"}))
    st.dataframe(external, height=260)
    st.markdown("[Original Kaggle dataset](https://www.kaggle.com/datasets/devildyno/computer-science-students-career-prediction)")


@st.cache_resource
def experiment(df):
    return evaluate(df)


def evaluation():
    heading("CLASSIFICATION", "Model evaluation", "Synthetic labels · 80/20 stratified split · five training folds · seed 42")
    scores_ml, matrices, weights, fitted, winner = experiment(load())
    st.subheader(f"Selected by mean validation F1 · {winner}")
    st.dataframe(scores_ml.style.format("{:.2%}"))
    st.plotly_chart(px.bar(scores_ml.iloc[:, :6].T, barmode="group", labels={"value":"Score","index":"Metric"},
                           color_discrete_sequence=[viz.TEAL, viz.BLUE]))
    st.write("Accuracy counts correct predictions. Precision asks how often a predicted class was right. Recall asks how many actual members were found. F1 balances both using their harmonic mean. Macro scores average classes equally. CV F1 averages validation folds and SD shows variation across folds.")
    for name, row in scores_ml.iterrows():
        diff = row["Train accuracy"] - row["Test accuracy"]
        st.write(f"{name} · training minus test accuracy is {diff:.1%}. " + ("This suggests possible overfitting." if diff > .1 else "Check both levels for underfitting."))
    name = st.selectbox("Inspect a model", list(fitted), index=list(fitted).index(winner))
    pred = fitted[name].predict(pd.DataFrame([profile]))[0]
    st.info(f"Experimental class for this profile (including CGPA) · {pred}. This prediction does not change your career matches.")
    st.subheader("Confusion matrix")
    st.plotly_chart(px.imshow(matrices[name], text_auto=True, color_continuous_scale="Teal",
                             labels={"x":"Predicted", "y":"Actual"}, aspect="auto", height=500))
    st.caption("Diagonal counts are correct. Other cells show which labels were confused.")
    st.subheader("Feature importance")
    st.plotly_chart(viz.bars(weights[name], "Share of impurity reduction"))
    st.caption("These values describe how the model split the synthetic data. They can favour features with many possible splits and do not measure causal effects or hiring value.")


pages = {"Home": (home,"home"), "Student profile": (assessment,"person"),
         "Career matches": (matches,"explore"), "Data analytics": (analytics,"bar_chart"),
         "Model evaluation": (evaluation,"science")}
with st.sidebar:
    st.markdown('<div class="brand"><b>↗</b>CareerPath</div>', unsafe_allow_html=True)
    st.caption("WORKSPACE")
    for title, (_, icon) in pages.items():
        st.button(title, icon=f":material/{icon}:", width="stretch",
                  type="primary" if title == state.page else "tertiary", on_click=go, args=(title,))
    st.divider()
    st.caption("ACTIVE PROFILE")
    st.markdown(f"**{state.label}** · {'Demo' if state.label != 'Custom' else 'Session only'}")
    st.caption(f"{profile['Interest']} interest  ·  {profile['CGPA']:.1f} CGPA")
    st.divider()
    st.caption("Educational guidance only. Career targets are illustrative and student records are synthetic.")
try:
    pages[state.page][0]()
except (ValueError, KeyError, OSError) as error:
    st.error(f"Check the profile or restore the original CSV files. {error}")

import pandas as pd
from .data_processing import ROLES, SKILLS, validate

TASKS = {
    "Python": "Write a script to clean a CSV and test it on blank rows.",
    "Programming": "Split a command-line expense tracker into functions and test edge cases.",
    "SQL": "Join two tables and verify grouped totals by hand.",
    "Databases": "Design a library schema with keys and reject duplicate loans.",
    "Analysis": "Summarise a dataset and explain three unusual observations.",
    "Statistics": "Compare means and medians before and after adding an outlier.",
    "ML": "Train a small tree and explain two held-out mistakes.",
    "Web": "Build a responsive form with keyboard navigation and input checks.",
    "Networking": "Diagram a browser request from name lookup to response.",
    "Cloud": "Plan a service deployment with access controls and a rollback checklist.",
    "Problem solving": "Solve a search problem and test empty and repeated inputs."
}


def gaps(profile, career):
    validate(profile)
    targets = ROLES.loc[career, SKILLS].astype(int)
    table = pd.DataFrame({"Current": pd.Series(profile)[SKILLS].astype(int), "Target": targets})
    table = table[table.Target > 0].copy()
    table["Gap"] = (table.Target - table.Current).clip(lower=0)
    table["Status"] = "Improve"
    table.loc[table.Current == 0, "Status"] = "Missing"
    table.loc[table.Gap == 0, "Status"] = "Met"
    table["Priority"] = table.Gap.map(lambda n: "High" if n >= 2 else "Normal" if n else "Done")
    coverage = 100 * (1 - table.Gap.sum() / table.Target.sum())
    return table.sort_values("Gap", ascending=False, kind="stable"), coverage


def roadmap(table):
    stages = {}
    for title, low, high, instruction in [
        ("Foundational", 0, 2, "Follow a worked example"),
        ("Intermediate", 2, 4, "Build independently and test"),
        ("Advanced", 4, 5, "Review failures and document trade-offs")
    ]:
        steps = []
        for skill, row in table.iterrows():
            start, end = max(low, row.Current), min(high, row.Target)
            if start < end:
                steps.append(f"**{skill} · {start} → {end}** — {instruction}. {TASKS[skill]}")
        stages[title] = steps
    return stages

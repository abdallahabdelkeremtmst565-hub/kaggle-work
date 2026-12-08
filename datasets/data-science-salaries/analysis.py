"""What data roles pay: analysis of the Kaggle Data Science Job Salaries dataset.

Download ds_salaries.csv from
https://www.kaggle.com/datasets/ruchi798/data-science-job-salaries
and run this next to it.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

d = pd.read_csv("ds_salaries.csv").drop(columns=["Unnamed: 0"])
d["title"] = d["job_title"].str.replace("Machine Learning", "ML").str.replace("Data Science", "DS")

order = ["EN", "MI", "SE", "EX"]
labels = {"EN": "Entry", "MI": "Mid", "SE": "Senior", "EX": "Executive"}

by_exp = d.groupby("experience_level")["salary_in_usd"].agg(["count", "median"]).reindex(order)
by_title = d.groupby("title")["salary_in_usd"].agg(["count", "median"])
by_title = by_title[by_title["count"] >= 15].sort_values("median", ascending=False)
by_remote = d.groupby("remote_ratio")["salary_in_usd"].agg(["count", "median"])
by_size = d.groupby("company_size")["salary_in_usd"].agg(["count", "median"])
us = d[d["company_location"] == "US"]["salary_in_usd"]
non_us = d[d["company_location"] != "US"]["salary_in_usd"]

# log-salary regression, coefficients read as approximate percentage effects
X = pd.get_dummies(d[["experience_level", "remote_ratio", "company_size", "work_year"]],
                   drop_first=True).astype(float)
X["is_us"] = (d["company_location"] == "US").astype(float)
X["const"] = 1.0
y = np.log(d["salary_in_usd"])
beta, *_ = np.linalg.lstsq(X.values, y.values, rcond=None)
fit = X.values @ beta
r2 = 1 - ((y.values - fit) ** 2).sum() / ((y.values - y.mean()) ** 2).sum()
effects = {k: round(float(np.exp(v) - 1) * 100, 1) for k, v in pd.Series(beta, index=X.columns).items()}

summary = {
    "rows": len(d),
    "years": [int(d.work_year.min()), int(d.work_year.max())],
    "median_by_experience": {labels[k]: int(v) for k, v in by_exp["median"].items()},
    "count_by_experience": {labels[k]: int(v) for k, v in by_exp["count"].items()},
    "median_by_role": {k: int(v) for k, v in by_title["median"].items()},
    "median_by_remote": {int(k): int(v) for k, v in by_remote["median"].items()},
    "median_by_company_size": {k: int(v) for k, v in by_size["median"].items()},
    "us_median": int(us.median()),
    "non_us_median": int(non_us.median()),
    "regression_r2": round(float(r2), 3),
    "effects_pct": effects,
    "records_from_egypt": int((d.company_location == "EG").sum()),
}
print(json.dumps(summary, indent=2))

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
med = [summary["median_by_experience"][labels[k]] for k in order]
n = [summary["count_by_experience"][labels[k]] for k in order]
ax[0].bar([labels[k] for k in order], med, color="#2f6f8f", width=0.6)
ax[0].set_title("Median salary by experience level (USD)")
for i, (m, c) in enumerate(zip(med, n)):
    ax[0].text(i, m + 3000, f"${m/1000:.0f}k\n(n={c})", ha="center", va="bottom", fontsize=8.5)
ax[0].set_ylim(0, max(med) * 1.28)
ax[0].spines[["top", "right"]].set_visible(False)

t = by_title["median"].sort_values()
ax[1].barh(t.index, t.values, color="#8f5a2f", height=0.6)
ax[1].set_title("Median salary by role (roles with 15+ records)")
ax[1].set_xlabel("USD")
for i, (name, v) in enumerate(t.items()):
    ax[1].text(v + 1500, i, f"${int(v/1000)}k (n={by_title.loc[name,'count']})", va="center", fontsize=8)
ax[1].set_xlim(0, max(t.values) * 1.30)
ax[1].spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("salaries_by_role.png", dpi=140)
print("wrote salaries_by_role.png")

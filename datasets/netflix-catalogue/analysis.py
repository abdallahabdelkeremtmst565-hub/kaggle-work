"""What the Netflix catalogue looks like, from the public Kaggle snapshot.

Dataset: shivamb/netflix-shows (netflix_titles.csv), a snapshot that stops in
2021, so everything here describes the catalogue up to that date, not today.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = "/home/sandbox/.cache/kagglehub/datasets/shivamb/netflix-shows/versions/5/netflix_titles.csv"
df = pd.read_csv(CSV)
print("rows", len(df), "columns", list(df.columns))

df["date_added"] = pd.to_datetime(df["date_added"].str.strip(), errors="coerce")
df["year_added"] = df["date_added"].dt.year.astype("Int64")
df["country_first"] = df["country"].fillna("Unknown").str.split(",").str[0].str.strip()

movies = df[df["type"] == "Movie"].copy()
movies["minutes"] = pd.to_numeric(movies["duration"].str.extract(r"(\d+)")[0], errors="coerce")
tv = df[df["type"] == "TV Show"].copy()
tv["seasons"] = pd.to_numeric(tv["duration"].str.extract(r"(\d+)")[0], errors="coerce")

print("\nshare by type:\n", df["type"].value_counts(normalize=True).round(3).to_dict())
print("median movie length:", round(movies["minutes"].median(), 1), "minutes")
print("median TV seasons:", round(tv["seasons"].median(), 1))
print("\ntop countries:\n", df["country_first"].value_counts().head(10).to_dict())

added = df.dropna(subset=["year_added"]).copy()
added["year_added"] = added["year_added"].astype(int)
by_year = added.pivot_table(index="year_added", columns="type", values="show_id", aggfunc="count").fillna(0)
by_year = by_year[by_year.index >= 2015]
print("\ntitles added per year (2015+):\n", by_year.astype(int).to_string())

genres = df["listed_in"].fillna("").str.split(", ").explode()
print("\ntop genres:\n", genres.value_counts().head(10).to_dict())

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
by_year.plot(kind="bar", stacked=True, ax=ax[0], color=["#b81d24", "#221f1f"])
ax[0].set_title("Titles added per year, by type")
ax[0].set_xlabel("year added")
ax[0].set_ylabel("titles")
ax[0].legend(title="")
ax[0].tick_params(axis="x", rotation=0)
ax[0].set_xticklabels([str(int(float(t.get_text()))) for t in ax[0].get_xticklabels()])

ax[1].hist(movies["minutes"].dropna(), bins=40, color="#b81d24")
ax[1].set_title("Movie length")
ax[1].set_xlabel("minutes")
ax[1].set_ylabel("movies")
fig.tight_layout()
fig.savefig("netflix_catalogue.png", dpi=150)
print("\nwrote netflix_catalogue.png")

recent = added[added["year_added"] >= 2019]
print("\ncountry share of titles added 2019+:\n",
      recent["country_first"].value_counts(normalize=True).head(5).round(3).to_dict())

# What data roles actually pay - a look at 607 salary records

**Abdullah Abdel-karim**

A short analysis of the Kaggle dataset [Data Science Job Salaries](https://www.kaggle.com/datasets/ruchi798/data-science-job-salaries)
(607 records, 2020-2022, all salaries converted to USD by the dataset author).
The question I care about: what does a data role pay, and what moves the number
most.

![Median salary by experience and role](salaries_by_role.png)

## The headline numbers

| Experience | Records | Median salary |
|---|---|---|
| Entry | 88 | $56,500 |
| Mid | 213 | $76,940 |
| Senior | 280 | $135,500 |
| Executive | 26 | $171,437 |

| Role (15+ records) | Records | Median salary |
|---|---|---|
| Data Engineer | 132 | $105,500 |
| Data Scientist | 143 | $103,691 |
| Data Analyst | 97 | $90,320 |
| ML Engineer | 47 | $87,425 |
| Research Scientist | 16 | $76,263 |

The step that pays is entry to mid (+36% in this sample) and mid to senior
(+76%). Senior is where the money is; the jump from senior to executive is
smaller in percentage terms than the jump into senior.

## What moves the number

A plain least-squares model on log salary, with experience, year, remote ratio,
company size and US location, explains 46% of the variation. Reading the
coefficients as approximate percentage effects on salary:

| Factor | Effect |
|---|---|
| Executive level | +197% |
| Working for a US company | +95% |
| Senior level | +95% |
| Mid level | +37% |
| Later year (per year) | +8% |
| Company size medium | -15% |
| Company size small | -24% |

Two things stand out. Location beats seniority: being paid by a US company is
worth about as much as going from mid to senior. And remote ratio has no
measurable effect once the other factors are in - the raw gap between fully
remote and hybrid work is a composition effect, not a remote premium.

## Where this dataset is weak, honestly

- 607 rows is small, and 355 of them are US companies. Only three records come
  from the whole of Africa and none from Egypt, so nothing here says what a
  data role pays in Cairo. That question needs a different source.
- It stops in 2022. Salaries have moved since.
- The USD conversion is the author's, so currency swings are baked in.
- "ML Engineer" sitting below "Data Analyst" is a small-sample artefact (47
  records), not a market fact.
- Company size medium out-earning large is also sample noise.

## Files

- `analysis.py` - the whole analysis, from the raw CSV to the numbers above.
- `salaries_by_role.png` - the chart.

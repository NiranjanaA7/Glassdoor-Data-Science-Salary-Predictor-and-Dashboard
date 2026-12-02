# Data Science Jobs: Salary Dashboard & Predictor

I took a public Glassdoor dataset of data science job postings, cleaned it up, explored it, and built a dashboard where you can browse the job market and get a rough salary estimate for a job you describe.

The postings come from an older snapshot (around 2021), so this shows how the data looks, not today's market.

## 🚀 Live Demo

**[Open the dashboard →](https://glassdoor-data-science-salary-predictor-and-dashboard-uawjgzvh.streamlit.app/)**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://glassdoor-data-science-salary-predictor-and-dashboard-uawjgzvh.streamlit.app/)

---

## What you can do in the dashboard

- **Filter the jobs** by role, state, remote or in-person, and salary range
- **See the big picture:** salary spread, pay by role, most common roles, experience asked for, the skills employers want, and where the jobs are
- **Predict a salary:** pick a role, state, company details, and skills, and the model gives an estimate with an error range
- **Download** the filtered data as a CSV

## What I found

- Typical pay is around **$98K** (median), with a few very high salaries pulling the average up to **$102K**.
- **Directors** have the highest median pay (about **$167K**), but there are only 8 of them in the data, so take that with a grain of salt. **ML Engineers** (about $120K) and **Data Scientists** (about $112K) come next. **Data Analysts** are lowest at about **$62K**.
- **Python (54%)** and **SQL (52%)** show up in the most postings, then **Machine Learning (45%)** and **R (36%)**.
- **California, Massachusetts and New York** have 44% of all the jobs.
- About 35% of postings don't state any experience. Of the ones that do, about half ask for **3 to 5 years**.
- Only about **1%** of postings (6 of 466) clearly say the job is remote.

## How good is the salary predictor?

It is a **rough guide, not an exact number.**

- On jobs it had never seen, it is off by about **$19K** on average, and it explains about **43%** of the differences in salary (R² 0.43).
- About **36%** of its guesses are within $10K of the real salary, **61%** within $20K, and **83%** within $30K.
- It uses 31 inputs: role, state, experience, company sector / size / ownership / revenue, rating, company age, remote, senior or manager in the title, and 19 skill and tool flags.
- Adding the seniority and company details cut the average error from about $21.5K to about $19K.
- A simple linear model (Ridge) did almost as well as the fancier Gradient Boosting model I ended up using, which tells me the signal in this data is fairly simple.

One more thing to know: most salaries in this dataset are **Glassdoor's own estimates**, not what people were actually paid. So the model is mostly learning to predict Glassdoor's estimates.

## How I built it

| Step | File | What it does |
|---|---|---|
| 1 | `01_data_cleaning.ipynb` | Removes duplicate postings and postings with no salary, turns the salary text into numbers, converts hourly pay to yearly pay, fixes missing ratings, and drops one impossible salary |
| 2 | `02_feature_engineering.ipynb` | Creates the useful columns: job role, state, company age, seniority, years of experience asked for, remote flag, and yes/no flags for 19 skills and tools |
| 3 | `03_eda_visualization.ipynb` | Explores the data and picks the charts for the dashboard |
| 4 | `04_model_training.py` | Compares three models with cross-validation, tunes the best one, and saves it |
| 5 | `app.py` | The Streamlit dashboard |

**What happened to the rows:** 956 postings in the raw file, 600 after removing duplicates, 467 after removing the ones with no salary (about 22% of the unique postings), and **466** after dropping one impossible estimate. I also tested filling in the missing salaries instead of dropping them, and it made the model worse, so I dropped them. (I ran that test on an early version of the project and did not repeat it after the later fixes.)

## Project layout

```text
dsjob_eda/
├── app.py
├── requirements.txt
├── salary_prediction_model.pkl
├── salary_prediction_meta.json
├── data/
│   └── data_csv/glassdoor_jobs.csv      (raw data)
└── notebook/
    ├── 01_data_cleaning.ipynb
    ├── 02_feature_engineering.ipynb
    ├── 03_eda_visualization.ipynb
    ├── 04_model_training.py
    ├── cleaned_jobs.csv
    └── featured_jobs.csv
```

## Run it yourself

```bash
pip install -r requirements.txt
```

1. Run the notebooks in the `notebook` folder in order: `01_data_cleaning.ipynb`, `02_feature_engineering.ipynb`, `03_eda_visualization.ipynb`
2. Train the model: `python notebook/04_model_training.py`
3. Start the dashboard: `python -m streamlit run app.py`

The raw data goes in `data/data_csv/glassdoor_jobs.csv`. If you skip step 2, the dashboard still works, but the Predict Salary tab will ask you to train the model first.

The saved model only works with the scikit-learn version it was trained with (see `requirements.txt`). If you use a different version, run step 2 again.

## Things to keep in mind

- The data is an older snapshot (around 2021), so salaries do not reflect today's market.
- The model learned from only **466 postings**, and I tested it on just 94 of them, so the accuracy numbers are a bit shaky.
- Some categories are tiny (for example only 8 Directors), so results for them are not reliable.
- Job titles are sorted into roles with simple keyword rules, and skills and years of experience are found by searching the job text. I did not check any of these against hand-labelled examples.
- The "Other" role includes some postings that are not really data science jobs (lab and engineering roles, for example).
- Hourly pay is converted to yearly pay assuming 2,080 hours a year.
- "Remote" is a keyword guess, and I kept it strict, so it probably misses a few remote jobs. With only 6 remote postings, I would not draw conclusions about remote pay.
- The dropdowns let you pick odd combinations (a tiny company with billions in revenue). The model only learned from combinations that exist in the data.
- If you change the data, rerun the notebooks and `04_model_training.py` so the model matches.

## Next ideas

- Try a newer dataset and compare the results
- Take out the postings that are not data science jobs and retest
- Check whether the postings with no salary are different from the ones with a salary
- Try using the job description text itself as a model input
- Group very small categories together to make the model steadier

## Data

The "Glassdoor Data Science Jobs" dataset is a public dataset (956 scraped postings). I did not collect the data. The work here is the cleaning, feature building, analysis, modeling, and the dashboard.

## Built with

Python, pandas, scikit-learn, Matplotlib, Seaborn, Streamlit

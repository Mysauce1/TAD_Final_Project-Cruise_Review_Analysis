# A Trip to Paradise: Sentiment Analysis on Western Caribbean Ports

**When one cruise review covers three ports, which port does each opinion belong to, and how do guests feel about each one?**

Myla Simmons · IDS 570, Text as Data · Duke University · Spring 2026

📄 [Final report (PDF)](Text%20as%20Data%20-%20Final%20Report.pdf) · 🗂️ [Data generation prompt](https://github.com/Mysauce1/processed_cruise_data_setup/blob/HEAD/data/raw/raw_cruise_data_generation_prompt.docx) · 🔎 [Follow-up project: port attribution, rules vs BERT](https://github.com/Mysauce1/XAI_Port_Attribution-Project)

> *"Costa Maya was my least favorite. The port area is basically a shopping complex, and the beach clubs all felt similar… **That freedom made a big difference.**"*
>
> The last sentence is praise, and it names no port. It belongs to Cozumel, which the reviewer had moved on to by then. Credit it to the wrong port and the averages are wrong too.

This project scores the sentiment of 600 synthetic cruise reviews toward three ports: **Roatan** (Honduras), **Costa Maya** (Mexico) and **Cozumel** (Mexico). It compares three rule-based ways of assigning each sentence or clause to a port, then averages VADER sentiment per port under each one.

**Research question.** How do Royal Caribbean guests feel about the ports in this Western Caribbean itinerary?

**Methodological sub-question.** How much does the answer depend on the rule used to assign sentiment to a port?

> ⚠️ **Read this first.** The reviews are **LLM-generated, not written by real guests**. The results show how the methods behave on a controlled corpus. They are not evidence about actual guest opinion. There are also known issues in the code and the sentiment lexicon that affect interpretation; see [Notes for reviewers](#notes-for-reviewers).

## Contents

- [Results at a glance](#results-at-a-glance)
- [Why this matters](#why-this-matters)
- [Contribution](#contribution)
- [Data](#data)
- [Methodology](#methodology)
- [Findings](#findings)
- [Notes for reviewers](#notes-for-reviewers)
- [Setup and usage](#setup-and-usage)
- [Reproducibility](#reproducibility)
- [Repository layout](#repository-layout)
- [Outputs](#outputs)
- [Limitations](#limitations)
- [Responsible use](#responsible-use)
- [Future work](#future-work)
- [Related repositories](#related-repositories)
- [References](#references)

## Results at a glance

Average VADER compound score per port, from −1 (most negative) to +1 (most positive):

| Assignment method | Costa Maya | Cozumel | Roatan |
|---|---|---|---|
| Until Next Port | **0.089** | 0.224 | 0.219 |
| Forward Window | **0.132** | 0.394 | 0.331 |
| Asymmetric Window | **0.166** | 0.208 | 0.207 |

1. **All three ports average above zero** under every method.
2. **Costa Maya is lowest under every method.** The ranking is stable, but the size of the gap is not: it ranges from about 0.04 to 0.23.
3. **The assignment rule changes the scores.** Cozumel's average runs from 0.21 to 0.39 on the same reviews.
4. **Part of Costa Maya's deficit comes from the lexicon.** VADER scores the word "ruins" as negative, and Mayan ruins are Costa Maya's signature excursion. Neutralising that one word shrinks the gap by about a fifth. Costa Maya still ranks last.

![Average sentiment by method and port](results/plots/avg_sentiment_by_method.png)

## Why this matters

Cruise lines compete partly on where their ships go. An itinerary has to be appealing, safe, varied and financially workable, and traveller comments are a common first source of evidence on whether a port is delivering. Port-level sentiment can feed decisions about keeping a port, changing its excursions or replacing it.

Reviews rarely come one port at a time. In this corpus, 587 of 600 reviews name all three ports. One score per review would blend them together, so each opinion has to be assigned to a port first. Mistakes at that step are easy to miss: a complaint credited to the wrong port makes that port look worse and the real one look better, and nothing in the final average reveals it.

**Who could use or be affected by this kind of analysis:**

- **Itinerary planners and analysts**, who read port-level summaries;
- **Port communities and local businesses**, whose income can depend on those summaries;
- **Guests**, whose opinions are being summarised.

## Contribution

- **A side-by-side comparison of three port-assignment rules** on the same corpus, with the same port detector and the same sentiment scorer.
- **An inspectable pipeline.** Every assignment is saved with its review ID, port, text and score, so any average can be traced back to the sentences behind it.
- **A demonstration of sensitivity.** The port *ranking* holds across methods while the *magnitudes* do not. Reporting one method alone would hide that.

VADER, spaCy and context windows are all existing tools. The asymmetric window is inspired by Lai and Yan (2022), but it is a simple positional rule, not an implementation of their neural attention model.

## Data

`data/cruise_reviews.jsonl` contains 600 synthetic reviews, one JSON object per line:

| Field | Type | Notes |
|---|---|---|
| `review_id` | integer | 1–600, unique |
| `name` | string | Invented reviewer name; never used in the analysis |
| `review` | string | Review text |

**Why synthetic?** Internal guest surveys are proprietary, and collecting real posts raises privacy concerns.

**How it was generated** (April 17–20, 2026):

- The same prompt was given to **Gemini 3 Flash** and **GPT-5.3 Instant**, the default models in the free versions of the Gemini app and ChatGPT at the time. Each wrote 300 reviews; two models were used to increase variety.
- Reviews were generated in batches of 20, with a new conversation opened every two batches to limit repetition.
- The prompt included 15 comments from r/royalcaribbean as examples of tone, length and activities.
- The prompt fixed the setting (same ship and itinerary, adult guests, English) and asked for a port focus and varied sentiment, traveller types and perspectives.

> **Correction to the report.** The report and the prompt file say "GPT-3". That is an error: the model was GPT-5.3 Instant.

The full prompt is [`raw_cruise_data_generation_prompt.docx`](https://github.com/Mysauce1/processed_cruise_data_setup/blob/HEAD/data/raw/raw_cruise_data_generation_prompt.docx), stored in a separate repository. It is the only file there that was used for this project.

**What the corpus looks like:**

| Property | Value |
|---|---|
| Reviews usable after loading | 599 of 600 (review 121 loads blank; see [note 4](#4-review-121-is-silently-lost)) |
| Reviews naming all three ports / two ports | 587 / 12 |
| Sentences (spaCy) | 3,886 |
| Sentences containing "but" between spaces | 721 |
| Median review length | 83 words |

The reviews came out **shorter than the prompt asked for**:

| Length | Prompt target | Actual (599 usable reviews) |
|---|---|---|
| Under 50 words | none | 135 (23%) |
| 50–99 words | 35% | 238 (40%) |
| 100–199 words | 60% | 224 (37%) |
| 200–300 words | 5% | 2 (<1%) |

The file does not record which model wrote which review, so results cannot be split by generator.

## Methodology

```text
cruise_reviews.jsonl
      │  load and clean (JSON parsing with regex fallback, encoding, quotes, dashes)
      ▼
Sentences (spaCy en_core_web_sm)
      │  split on "but" (Until Next Port and Forward Window only)
      ▼
Port detection (regex)  +  VADER compound score
      │
      ├── Until Next Port
      ├── Forward Window
      └── Asymmetric Window
      ▼
Average sentiment and assignment counts per port → CSVs and plots
```

### Shared steps (`scripts/utils.py`)

1. **Load and clean.** Each line is parsed as JSON, with regex extraction as a fallback for malformed lines. `ftfy` repairs encoding errors; dashes and smart quotes are normalised.
2. **Split into sentences** with spaCy's `en_core_web_sm`.
3. **Split into clauses** at the first "but" in a sentence, so that "Roatan was great but Costa Maya was dull" becomes two units. Other contrast words, such as "however" and "although", do not trigger a split.
4. **Detect ports** with a case-insensitive match on the three names, including possessives ("Cozumel's"). Local place names such as Mahahual or West Bay are not recognised.
5. **Score sentiment** with VADER's compound score. No custom lexicon is used.

### The three assignment methods

| | Until Next Port | Forward Window | Asymmetric Window |
|---|---|---|---|
| **Idea** | A port stays active until another is named | A port stays active for a short distance | Context on both sides of a mention counts |
| **Reach** | Unlimited, forward only | Mention sentence + next 2 | Designed as 1 sentence before and 2 after; **the code does the reverse** ([note 1](#1-the-asymmetric-window-runs-in-the-opposite-direction)) |
| **Unit** | Clause | Clause | Sentence |
| **Weak sentiment** | Kept | Dropped if \|compound\| < 0.05 | Kept |
| **Can one unit go to several ports?** | Only if several ports are active together | Only if several ports are active together | Yes, whenever windows overlap |
| **Main strength** | Keeps the most text; suits reviews that cover one port at a time | Stays close to the mention | Can capture lead-in sentences |
| **Main risk** | Closing remarks about the whole trip stick to the last port | Loses sentiment outside the window | Credits neighbouring ports' sentiment |

The methods differ in unit and filtering as well as in window shape. Differences between their averages therefore cannot be credited to the window alone.

### Worked example (review 1)

The review opens with Roatan, then moves to Costa Maya and Cozumel. Its third sentence is about a Roatan excursion:

> "The sloth interaction felt a little touristy but still memorable, and the guides were genuinely funny and engaging."

| Method | What it does |
|---|---|
| Until Next Port | Splits at "but"; credits both clauses to Roatan (0.00 and 0.65) ✅ |
| Forward Window | Credits the second clause to Roatan (0.65); drops the first as neutral ✅ |
| Asymmetric Window | Credits the whole sentence to **Costa Maya** (0.79), which is named two sentences later ❌ |

## Findings

### Costa Maya scores lowest under all three methods

| Method | Costa Maya | Mean of Cozumel and Roatan | Gap |
|---|---|---|---|
| Until Next Port | 0.089 | 0.221 | 0.132 |
| Forward Window | 0.132 | 0.362 | 0.231 |
| Asymmetric Window | 0.166 | 0.207 | 0.041 |

Cozumel and Roatan are nearly tied under two methods; Cozumel leads by 0.06 under Forward Window.

The report links Costa Maya's lower score to limited activities near the port, long bus rides to the ruins and excursion cost. That explanation is an **interpretation** based on reading reviews and subreddit comments. The pipeline does not measure *why* a score is low.

### How the methods compare

| Method | Assignments | Distinct text units | Reviews represented |
|---|---|---|---|
| Until Next Port | 4,558 | 4,220 | 599 |
| Forward Window | 2,193 | 2,009 | 583 |
| Asymmetric Window | 6,651 | 3,562 | 599 |

- **Until Next Port fits this corpus best, judged by inspection.** The generated reviews usually finish one port before starting the next, which is what the rule assumes. There are no gold labels here, so this is a qualitative judgement and not a measured accuracy.
- **Forward Window's higher averages come mostly from its filter.** About 39% of Until Next Port's units score below the 0.05 threshold, and these near-zero values pull its averages down. Applying the same filter to Until Next Port gives 0.148 / 0.384 / 0.335 (Costa Maya / Cozumel / Roatan), close to Forward Window's 0.132 / 0.394 / 0.331.
- **Asymmetric Window blurs the ports together.** Of the 3,664 sentences it assigns, 58% go to more than one port. That pulls the averages toward each other and raises Costa Maya's score, which nearly doubles relative to Until Next Port.

### Assignment shares

| Method | Costa Maya | Cozumel | Roatan |
|---|---|---|---|
| Until Next Port | 33.3% | 33.0% | 33.7% |
| Forward Window | 31.8% | 30.1% | 38.1% |
| Asymmetric Window | 33.2% | 33.4% | 33.3% |

The near-even split reflects a prompt-controlled corpus in which almost every review covers all three ports. It says nothing about how popular each port is, and an even split does not mean the assignments are correct.

![Port assignment proportions by method](results/plots/port_proportions_by_method.png)

### What the report recommends

1. Move to **aspect-based sentiment analysis** to learn what drives each port's score (transport, price, safety, excursion variety).
2. **Promote excursions other than the ruins**, especially ones near the Costa Maya port.
3. **Develop more options close to the port.**
4. **Survey guests** about the private excursions they book themselves.

Because the data is synthetic, treat recommendations 2–4 as hypotheses to test with real guest feedback.

## Notes for reviewers

These points came from checking the code and results against the report. The committed code and results have **not** been changed, so they still match the report. The figures in notes 1–3 come from separate diagnostic runs and are not in `results/`.

### 1. The asymmetric window runs in the opposite direction

The report describes one sentence *before* a mention and two *after*. The code loops over `range(i - BEFORE, i + AFTER + 1)` looking for **mentions** around each **sentence**, which flips the window. Each port actually receives the **two sentences before** its mention and **one after**. The worked example above shows the effect.

| Version | Costa Maya | Cozumel | Roatan |
|---|---|---|---|
| Committed (2 before, 1 after) | 0.166 | 0.208 | 0.207 |
| As described (1 before, 2 after) | 0.163 | 0.211 | 0.212 |

The averages barely move and Costa Maya stays last, but the individual assignments in `results/asymmetric_window/detailed_output.csv` do not follow the method the report describes. The fix in `scripts/asymmetric_window.py` is `range(i - AFTER, i + BEFORE + 1)`.

The method also counts a sentence more than once for the same port when that port is named several times nearby (297 of 6,651 rows).

### 2. VADER treats "ruins" as a negative word

VADER's lexicon gives "ruins" a score of −1.9, so a neutral mention of visiting Mayan ruins counts as a complaint. The word is concentrated in Costa Maya text: 116 of its 137 rows under Until Next Port. "Stop" is also negative (−1.2), which affects phrases like "beach stop".

Costa Maya's gap to the mean of the other two ports, with "ruins" removed from the lexicon:

| Method | Gap as reported | Gap without "ruins" |
|---|---|---|
| Until Next Port | 0.132 | 0.104 |
| Forward Window | 0.231 | 0.182 |
| Asymmetric Window | 0.041 | 0.032 |

About a fifth of the gap comes from this one word. The ranking survives, but the reported size of Costa Maya's deficit is overstated.

<details>
<summary>Check this yourself (run from the repository root)</summary>

```python
import pandas as pd
from scripts.utils import get_sentiment, vader

df = pd.read_csv("results/until_next_port/detailed_output.csv")
print(df.groupby("port")["sentiment"].mean())

del vader.lexicon["ruins"]
df["sentiment"] = df["sentence"].map(get_sentiment)
print(df.groupby("port")["sentiment"].mean())
```

</details>

### 3. Forward Window ignores neutral port mentions

The weak-sentiment filter runs *before* the port check. A neutral clause such as "In Costa Maya, we tried to explore on foot" is skipped entirely, so it never opens Costa Maya's window or closes the previous port's. This affects 664 clauses and leaves 57 assignments credited to a port the reviewer had already moved on from. It is also part of why 17 reviews have no assignments.

Letting neutral mentions open the window raises the assignments from 2,193 to 2,612 and changes the averages very little (Costa Maya 0.132 → 0.138).

### 4. Review 121 is silently lost

Line 121 is not valid JSON. The regex fallback expects `review` to come before `name`, but this record has them the other way round, so the review loads as an empty string with no warning. Every method therefore covers at most 599 reviews, although the report refers to 600.

### 5. The generation prompt may have built in the result

Several of the subreddit examples in the prompt are critical of Costa Maya; one calls its port area a tourist trap. The models may have reproduced that view. Agreement between these results and the subreddit is therefore **not independent confirmation**.

### 6. No accuracy or uncertainty estimates

This repository has no human labels, so neither port assignment nor sentiment is validated here. The averages come without confidence intervals, and rows are not independent, because one review contributes many of them.

## Setup and usage

### Requirements

- **Python 3.11** (the version used for the original run). The pipeline was also checked on 3.13.
- About 30 seconds of run time on a laptop-class CPU. No GPU, API key or paid service is needed.
- Internet access for installation only.

### 1. Get the code

```bash
git clone https://github.com/Mysauce1/TAD_Final_Project-Cruise_Review_Analysis.git
cd TAD_Final_Project-Cruise_Review_Analysis
```

### 2. Create and activate a virtual environment

| OS / terminal | Create | Activate |
|---|---|---|
| Windows PowerShell | `py -3.11 -m venv .venv` | `.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `py -3.11 -m venv .venv` | `.venv\Scripts\activate.bat` |
| Windows Git Bash | `py -3.11 -m venv .venv` | `source .venv/Scripts/activate` |
| macOS / Linux | `python3.11 -m venv .venv` | `source .venv/bin/activate` |

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

`requirements.txt` pins versions that reproduce the committed results. The matching spaCy model version is `en_core_web_sm` 3.8.0. The versions used for the original April 2026 run were not recorded.

### 4. Run the pipeline

Run from the **repository root**, as a module:

```bash
python -m scripts.run_all
```

This runs all three methods, then the plots, and **overwrites** the files in `results/`. It prints nothing when it succeeds.

To run one part:

```bash
python -m scripts.until_next_port
python -m scripts.forward_window
python -m scripts.asymmetric_window
python -m scripts.plots              # needs the CSVs from all three methods
```

### Settings

There are no command-line options. Edit these constants to experiment:

| Setting | File | Default |
|---|---|---|
| `WINDOW` | `scripts/forward_window.py` | 2 sentences |
| `MIN_SENTIMENT` | `scripts/forward_window.py` | 0.05 |
| `BEFORE`, `AFTER` | `scripts/asymmetric_window.py` | 1, 2 (see [note 1](#1-the-asymmetric-window-runs-in-the-opposite-direction)) |
| `PORTS` | `scripts/utils.py` | Roatan, Costa Maya, Cozumel |

To analyse other reviews, replace `data/cruise_reviews.jsonl` with a file that has the same fields, and update `PORTS`.

### Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'scripts'` | Use `python -m scripts.run_all` from the repository root, not `python scripts/run_all.py` |
| `Can't find model 'en_core_web_sm'` | Run `python -m spacy download en_core_web_sm` in the activated environment |
| PowerShell blocks the activation script | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again |

## Reproducibility

With the versions in `requirements.txt`, a fresh run on Python 3.11 reproduced every committed average, count and proportion exactly.

- **No randomness in the method.** Nothing is sampled or trained, so there is no seed to set.
- **Row order can vary.** In `detailed_output.csv`, rows for sentences naming several ports may swap places between runs, because `detect_ports` returns an unordered set. The contents and averages are the same. Set the environment variable `PYTHONHASHSEED=0` for a fixed order.
- **Line endings can look like changes.** After a run, use `git diff --ignore-cr-at-eol` to see only real differences.
- **spaCy versions matter.** A different model version may split sentences differently and shift the results slightly.
- **The corpus cannot be regenerated exactly**, because LLM output varies. Use the committed file.

## Repository layout

```text
TAD_Final_Project-Cruise_Review_Analysis/
├── README.md
├── requirements.txt                  # pinned Python dependencies
├── Text as Data - Final Report.pdf   # full write-up with literature review
├── data/
│   └── cruise_reviews.jsonl          # 600 synthetic reviews
├── scripts/
│   ├── __init__.py
│   ├── utils.py                      # loading, cleaning, splitting, port detection, VADER
│   ├── until_next_port.py            # method 1
│   ├── forward_window.py             # method 2
│   ├── asymmetric_window.py          # method 3
│   ├── plots.py                      # both figures
│   └── run_all.py                    # runs everything in order
└── results/
    ├── until_next_port/              # four CSVs per method
    ├── forward_window/
    ├── asymmetric_window/
    └── plots/                        # two PNG figures
```

`scripts/__pycache__/` holds compiled files, including one from an earlier symmetric-window version, and is safe to ignore.

## Outputs

Each method folder contains:

| File | Contents |
|---|---|
| `avg_sentiment_by_port.csv` | Mean compound score per port |
| `port_proportions.csv` | Number and share of assignments per port |
| `method_summary.csv` | Total assignments, distinct text units, reviews represented |
| `detailed_output.csv` | One row per assignment: `review_id`, `port`, `sentence`, `sentiment` |

`results/plots/` holds `avg_sentiment_by_method.png` and `port_proportions_by_method.png`.

**Suggested reading order:** the averages, then `detailed_output.csv` filtered to a few reviews across all three methods, then the report's discussion. Comparing one review across methods is the quickest way to see how they differ.

## Limitations

**Data**

- **Synthetic reviews.** LLM text is tidier and more predictable than real reviews. The corpus follows one itinerary on one cruise line, and some repetition is inevitable: reviews 358 and 398, for example, are identical.
- **Structure favours one method.** Reviews that cover ports one at a time suit Until Next Port. Its advantage may not carry over to messier writing, where a two-sided window could do better.

**Assignment**

- **No general or multi-port category.** Comments about the ship, the whole trip or "all three ports" are credited to whichever port is active.
- **Exact names only.** A place name or nickname does not count as a port mention.
- **Limited clause splitting.** Only the first "but" in a sentence is used, and the asymmetric method does not split at all.

**Sentiment**

- **A general-purpose lexicon.** "Touristy", "rushed", "crowded" and "overpriced" are not in VADER's lexicon and score zero, while "ruins" scores as negative.
- **Sarcasm and irony** are not handled reliably.
- **Averages hide mixed opinions.** A port with strong praise and strong complaints can look the same as one nobody feels strongly about.

**Evaluation**

- No gold labels, confidence intervals or significance tests (see [note 6](#6-no-accuracy-or-uncertainty-estimates)).

## Responsible use

- **Do not use these scores to make decisions about real ports.** They describe generated text. A low score could unfairly harm local businesses that depend on cruise visits.
- **Do not present the corpus as real guest feedback.** Label it as synthetic wherever it is reused.
- **Real reviews need more care.** An extension to real data should check platform terms, remove personal details and have a person review low-scoring ports before anyone acts on them.

## Future work

**Fixes to this repository**

- Correct the asymmetric window's direction and remove its duplicate rows.
- Let neutral port mentions open the forward window.
- Repair line 121, and make the loader warn when a review is empty.
- Add a `.gitignore` and a few unit tests for window boundaries.

**Extensions**

- **Aspect-based sentiment**, to find out *what* drives each port's score. This is the report's top recommendation.
- **A travel-specific lexicon** that neutralises "ruins" and "stop" and adds terms such as "touristy" and "overpriced", or a comparison with a transformer sentiment model.
- **Real guest reviews**, collected with appropriate permissions.
- **Gold labels**, to measure assignment and sentiment accuracy directly.
- **A controlled comparison** with the same unit and filter for every method, so that only the window differs.
- **Review-level bootstrap intervals** for the averages and the gaps between ports.
- **"General cruise" and "multiple ports" categories**, port aliases and broader clause splitting.

## Related repositories

- **[XAI_Port_Attribution-Project](https://github.com/Mysauce1/XAI_Port_Attribution-Project)** is the follow-up project on **port attribution**: deciding which port each clause is about. It compares a revised forward-window rule system with a fine-tuned DistilBERT model on labelled clauses from the same corpus, and adds "General Cruise" and "Multiple Destinations" labels. Its rule system is different from the one here, so its accuracy figures do not apply to this repository.
- **[processed_cruise_data_setup](https://github.com/Mysauce1/processed_cruise_data_setup)** mainly supports that follow-up project (review sampling, clause splitting and annotation guidelines). The only part used here is the [data generation prompt](https://github.com/Mysauce1/processed_cruise_data_setup/blob/HEAD/data/raw/raw_cruise_data_generation_prompt.docx).

## References

- Akter, S., & Romanoff, J. (2024). Cruise passengers' internal reactions to onboard environmental attributes. *Ocean Engineering*, 307, 118112. https://doi.org/10.1016/j.oceaneng.2024.118112
- Coelho, J. V., & Barbosa, L. da C. (2026). Enhancing public healthcare through VADER sentiment analysis: A case study on patient complaints. *Journal of Patient Experience*, 13. https://doi.org/10.1177/23743735251413861
- Enache, M. (2020). Sentiment analysis in tourism. *Annals of Dunarea de Jos University of Galati. Fascicle I: Economics and Applied Informatics*, 26, 81–85. https://doi.org/10.35219/eai1584040999
- Hutto, C. J., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *ICWSM*.
- Lai, H., & Yan, X. (2022). Multimodal sentiment analysis with asymmetric window multi-attentions. *Multimedia Tools and Applications*, 81, 19415–19428. https://doi.org/10.1007/s11042-021-11234-y

The [report](Text%20as%20Data%20-%20Final%20Report.pdf) explains how the first, second, third and fifth of these shaped the project.

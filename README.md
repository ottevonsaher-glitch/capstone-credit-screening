# Can Machine Learning Screen Corporate Borrowers Better than the Altman Z-Score?

Capstone project (Type A) for *AI for Finance*, Master in Finance AG-1, IE University, December 2026. Author: **Otte von Saher**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ottevonsaher-glitch/capstone-credit-screening/blob/main/capstone.ipynb)

## Question and answer

Once a year a lender decides which US listed firms get a one-year loan. Does a model trained on recent data build a better loan book than Altman's formula from 1968?

**Yes, and a simple model is enough.** Final test on fiscal years 2015 to 2018, 10,750 firm-years with 104 bankruptcies. Every forecast uses earlier years only:

| Model | AUC | Failures among the riskiest 10% of firms | Log-loss x 1,000 | Gain over lending to everyone (bp per applicant) |
|---|---|---|---|---|
| Z-score (as a probability for the gain) | 0.839 | 45% | 49.9 | -2.3 |
| **Logit on the same five ratios, market leverage in logs (recommended)** | 0.951 | 88% | 35.5 | +16.3 |
| Random forest, ten ratios | 0.947 | 86% | 33.5 | +19.0 |
| Gradient boosting, ten ratios | 0.944 | 85% | 34.8 | +16.7 |

- Loan terms: margin 3%, loss given default 45%. The classic rule "refuse below 1.81" earns 68 bp per applicant **less** than lending to everyone.
- The gain of the recommended model has a 95% interval of 11 to 22 bp. The extra profit of the forest is 2.7 bp and not significant (interval -0.6 to 6.4).
- The model needs a current stock price. With accounts that are one year older it still earns 16 bp in the test years (10.5 instead of 14.0 bp over all years since 2006). If the price is one year old too, 4 bp are left in the test years and 1 bp since 2006.

## How to run

**In the browser (easiest).** Click the Colab button above, then `Runtime > Run all`. Nothing has to be installed or uploaded. The notebook downloads the data itself and takes 10 to 30 minutes, about 25 in a free Colab session.

**On your own computer** (Python 3.12 or newer). Download the repository with `Code > Download ZIP`, unpack it, open a terminal in the folder and run:

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 capstone.ipynb
```

The last line of the notebook should read:

```
CHECK LINE | test opened 2015-2018 | AUC 0.8392 0.9095 0.9514 0.9513 0.9472 0.9443 0.9113 | gain 16.30 bp | scikit-learn 1.9.1
```

All random steps use the seed 42. I used Python 3.13.18, pandas 3.0.5, numpy 2.5.3 and scikit-learn 1.9.1. With other versions the tree models can change slightly. The notebook was also run in Google Colab on 8 December 2026 (scikit-learn 1.6.1). The check line was the same, except for the AUC of the random forest (0.9475 instead of 0.9472).

## What is in this repository

| Path | Content |
|---|---|
| `capstone.ipynb` | The whole project in one notebook, with all outputs |
| `credit_screener.html` | Small offline tool: type in eight numbers from an annual report and compare the Z-score with the recommended model. Download it and open it in any browser |
| `frozen_choices_before_test.json` | Model settings and loan terms, written on 7 December 2026 before the test years were opened |
| `data/` | The dataset, the authors' second file used as a check, and their licence |
| `results/results.json` | Every number quoted in the manuscript |
| `results/tables/`, `results/figures/` | Every table and figure. The file name carries the number in the manuscript, files with `extra_` are not shown there |
| `requirements.txt` | Package versions |

Where to find the exhibits of the manuscript:

| Manuscript | Notebook section | Files in `results/` |
|---|---|---|
| Table 1, decimal repair | 2.1 and 2.2 | `table1_decimal_repair.csv` |
| Table 2, sample | 2.6 | `table2_sample.csv` |
| Table 3, quality of the forecasts | 6 and 11.1 | `table3_scorecard_validation.csv`, `table3_scorecard_test.csv`, `table3_intervals_test.csv`, `table3_complexity_test.csv` |
| Table 4, lending results | 11.2 | `table4_money_test.csv`, `table4_money_intervals_test.csv` |
| Table 5, two lenders | 11.2 | `table5_two_lenders_test.csv` |
| Table 6, price of mistakes | 9.3 | `table6_mistakes.csv` |
| Table 7, age of the information | 9.2 and 11.3 | `table7_timing.csv` |
| Figures 1 to 4 | 11.1, 10.1, 11.3, 11.4 | `figure1_power_curve`, `figure2_market_leverage`, `figure3_yearly_gain`, `figure4_credit_memo` |
| Tables A1 to A9, Figures A1 and A2 | 2.5, 3, 5, 10.2, 11 | `tableA1_...` to `tableA9_...`, `figureA1_...`, `figureA2_...` |

## Data, licence and changes

American bankruptcy dataset by Lombardo et al. (2022) and Pellegrino et al. (2024), [github.com/sowide/bankruptcy_dataset](https://github.com/sowide/bankruptcy_dataset), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in `data/` are unchanged copies. The notebook makes three changes in memory:

1. **Lost decimal points.** 64.5% of all values lost their decimal point. Values without a point are divided by 1,000. Afterwards all 18,570 firm-years in the authors' second file are identical to mine.
2. **Label.** The file marks a failed firm as "failed" in every year. The target is 1 only in the last fiscal year before the filing (5,220 marked rows become 609 failures).
3. **Early years.** Fiscal years 1999 to 2002 miss most failures and are not used.

- Lombardo, G., Pellegrino, M., Adosoglou, G., Cagnoni, S., Pardalos, P. M., & Poggi, A. (2022). Machine learning for bankruptcy prediction in the American stock market: Dataset and benchmarks. *Future Internet, 14*(8), 244. https://doi.org/10.3390/fi14080244
- Pellegrino, M., Lombardo, G., Adosoglou, G., Cagnoni, S., Pardalos, P. M., & Poggi, A. (2024). A multi-head LSTM architecture for bankruptcy prediction with time series accounting data. *Future Internet, 16*(3), 79. https://doi.org/10.3390/fi16030079

## Use of generative AI

I used Claude (model Opus 5.5, by Anthropic) for the plan, most of the code, the checks and the drafts. The manuscript has the full statement.

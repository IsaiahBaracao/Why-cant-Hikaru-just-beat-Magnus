# Magnus vs Hikaru — Visual Results and Interpretations

These figures are generated from the processed CSV files already included in this repository. Run `python -m visualization.generate_charts` from the repository root to rebuild them. The script does not rerun PGN parsing or Stockfish.

**Dataset:** 412 completed head-to-head games. Interpretations are descriptive unless a statistical test or confidence interval is explicitly mentioned. Association is not causation.

## 01 | Head-to-head outcomes (412 games)

![01 | Head-to-head outcomes (412 games)](output/01_overall_outcomes.png)

**What it means:** Magnus won 145 games, Hikaru won 83, and 184 were drawn. Counting a win as one point and a draw as half a point, Magnus scored 57.52% of available points. This establishes the overall descriptive advantage in the recorded sample.

**Important limitation:** The chart describes the observed head-to-head record; it does not by itself explain why the difference occurred.

## 02 | Magnus's score by playing color

![02 | Magnus's score by playing color](output/02_color_performance.png)

**What it means:** Magnus scored 63.38% with White and 51.26% with Black. The descriptive difference is substantial in this sample and suggests playing color is an important correlate of the results.

**Important limitation:** The color comparison is observational. The regression results also support a White association after adjustment, but this chart alone is unadjusted.

## 03 | Head-to-head score across eras

![03 | Head-to-head score across eras](output/03_era_performance.png)

**What it means:** Magnus's observed score was 64.29% in the early era, 59.72% in the middle era, and 54.57% in the recent era. The point estimates decline over time.

**Important limitation:** The overall era test in the saved analysis was not statistically significant (p≈0.270). The apparent decline should therefore be treated as descriptive, not a proven trend. Error bars are the saved score confidence intervals.

## 04 | Results by opening family

![04 | Results by opening family](output/04_opening_families.png)

**What it means:** Among the five broad ECO families, family D has the highest observed Magnus score (64.47%), while family E has the lowest (48.96%).

**Important limitation:** These are descriptive group averages with uneven sample sizes. They do not establish that an opening family causes better results or that the differences are statistically reliable.

## 05 | Stockfish error rates

![05 | Stockfish error rates](output/05_stockfish_error_rates.png)

**What it means:** Hikaru's classified error rate was 11.08 per 100 moves versus 10.05 for Magnus. For the narrower mistakes-plus-blunders measure, the rates were 4.90 and 4.42, respectively.

**Important limitation:** The average centipawn losses were close (109.14 for Hikaru and 107.79 for Magnus). These engine-based measures depend on Stockfish version, depth, and classification thresholds; the small difference does not justify a strong claim that one player is dramatically more accurate.

## 06 | Serious errors by game phase

![06 | Serious errors by game phase](output/06_errors_by_phase.png)

**What it means:** Both players' serious-error rates are lowest in the opening and higher in the middlegame and late game. Hikaru's rates exceed Magnus's in all three phases in this dataset, with the largest displayed gap in the late game.

**Important limitation:** Phase labels use the project's move-number proxy, not a chess-engine understanding of strategic phase. Rates are descriptive and are not adjusted for position difficulty.

## 07 | Creation of winning opportunities

![07 | Creation of winning opportunities](output/07_opportunity_creation.png)

**What it means:** Magnus created at least one qualifying opportunity in 55.21% of eligible games, compared with 34.04% for Hikaru. The saved event-cluster bootstrap estimated a Magnus-minus-Hikaru difference of +21.19 percentage points (95% CI +11.94 to +30.29).

**Important limitation:** This is the clearest opportunity-related difference in the current analysis. The result is conditional on the project's definition of a qualifying Stockfish-detected opportunity.

## 08 | Preservation and winning after opportunities

![08 | Preservation and winning after opportunities](output/08_opportunity_conversion.png)

**What it means:** Once a qualifying opportunity existed, the two players' estimated preservation rates were similar. The saved bootstrap difference for preservation was −0.94 percentage points (95% CI −10.59 to +8.62); the intervals for win-after-opportunity and win-after-preservation also crossed zero.

**Important limitation:** The conditional samples are smaller than the full 412-game dataset. The analysis does not establish a reliable difference in conversion once an opportunity has been created.

## 09 | Results across time-control categories

![09 | Results across time-control categories](output/09_time_control_scores.png)

**What it means:** Observed scores vary across the classified categories, but category sample sizes and event concentration differ substantially. Some groups include mixed or uncertain formats, so these figures should be read as a map of the available data rather than a clean comparison of clock speeds.

**Important limitation:** The adjusted time-control models did not identify a convincing independent time-control effect. The PGNs lacked usable individual TimeControl headers, making event-based classification imperfect.

## 10 | Adjusted Magnus-win probabilities by color and format

![10 | Adjusted Magnus-win probabilities by color and format](output/10_adjusted_color_time_control.png)

**What it means:** The fitted additive model produces a higher predicted Magnus-win probability for White than Black in each listed time-control group. This is consistent with the overall color association.

**Important limitation:** These are model-based predictions, not raw win percentages. The interaction tests did not conclusively show that the color association differs by time-control category; groups are not equally certain or well represented.

## 11 | Color difference with bootstrap intervals

![11 | Color difference with bootstrap intervals](output/11_color_bootstrap_intervals.png)

**What it means:** The additive model's estimated White-minus-Black difference in Magnus-win probability is positive across all six categories. The pointwise bootstrap intervals shown here quantify uncertainty under the saved resampling procedure.

**Important limitation:** These are pointwise intervals, not simultaneous intervals; no multiple-comparison correction is applied. They should not be interpreted as proof that color effects are identical across formats.

## 12 | Tests of color-by-time-control interaction

![12 | Tests of color-by-time-control interaction](output/12_interaction_tests.png)

**What it means:** The saved interaction tests report p=0.068 for the likelihood-ratio test and p=0.058 for the event-clustered joint Wald test. Neither is below the conventional 0.05 threshold.

**Important limitation:** The evidence does not establish that Magnus's color association changes by time-control category. This is not proof that all categories have identical effects.

## 13 | Historical Elo coefficient estimates

![13 | Historical Elo coefficient estimates](output/13_elo_coefficients.png)

**What it means:** The Elo-difference coefficients in the saved multinomial model have wide confidence intervals that include an odds ratio of 1. The model comparison also did not show improved fit from adding Elo (saved likelihood-ratio p-value≈0.881 in the main research results).

**Important limitation:** Rating pools and time controls may not be directly comparable. This model does not prove that Elo is irrelevant; it indicates that Elo did not add clear explanatory value in this specification.

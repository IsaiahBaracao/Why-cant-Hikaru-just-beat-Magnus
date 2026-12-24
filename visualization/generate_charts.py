
"""Generate publication-style charts and an interpretation report from saved CSVs.

Run from the repository root:
    python -m visualization.generate_charts

This module does not rerun PGN parsing or Stockfish. It visualizes existing outputs.
"""
from pathlib import Path
import html
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "visualization" / "output"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.figsize": (9, 5.2), "figure.dpi": 120,
                     "savefig.dpi": 220, "font.size": 10,
                     "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "axes.axisbelow": True})

def read(name):
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(f"Required processed file is missing: {path}")
    return pd.read_csv(path)

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)

def pct(x):
    return f"{x:.2f}%"

def make_chart(title, filename, interpretation, caveat, plotter):
    fig, ax = plt.subplots()
    plotter(ax)
    ax.set_title(title, loc="left", pad=14, fontsize=14)
    save(fig, filename)
    return {"file": filename, "title": title, "interpretation": interpretation, "caveat": caveat}

items=[]

# 01 Overall outcome distribution
s=read("head_to_head_summary.csv").iloc[0]
def p1(ax):
    labels=["Magnus wins","Draws","Hikaru wins"]
    vals=[s.magnus_wins,s.draws,s.hikaru_wins]
    bars=ax.bar(labels, vals)
    ax.set_ylabel("Number of games"); ax.set_ylim(0,max(vals)*1.2)
    for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+3,str(int(v)),ha="center",weight="bold")
items.append(make_chart("01 | Head-to-head outcomes (412 games)","01_overall_outcomes.png",
 f"Magnus won {int(s.magnus_wins)} games, Hikaru won {int(s.hikaru_wins)}, and {int(s.draws)} were drawn. Counting a win as one point and a draw as half a point, Magnus scored {s.magnus_score_percentage:.2f}% of available points. This establishes the overall descriptive advantage in the recorded sample.",
 "The chart describes the observed head-to-head record; it does not by itself explain why the difference occurred.",p1))

# 02 Color
c=read("head_to_head_by_color.csv").copy()
c["games"]=c[["Draw","Hikaru win","Magnus win"]].sum(axis=1)
c["score"]=(c["Magnus win"]+.5*c["Draw"])/c["games"]*100
def p2(ax):
    bars=ax.bar(c.magnus_color,c.score)
    ax.axhline(50,ls="--",lw=1,label="50% reference")
    ax.set_ylabel("Magnus score (%)"); ax.set_ylim(0,100); ax.legend()
    for b,v,n in zip(bars,c.score,c.games): ax.text(b.get_x()+b.get_width()/2,v+2,f"{v:.2f}%\n(n={n})",ha="center")
items.append(make_chart("02 | Magnus's score by playing color","02_color_performance.png",
 f"Magnus scored {c.loc[c.magnus_color.eq('White'),'score'].iloc[0]:.2f}% with White and {c.loc[c.magnus_color.eq('Black'),'score'].iloc[0]:.2f}% with Black. The descriptive difference is substantial in this sample and suggests playing color is an important correlate of the results.",
 "The color comparison is observational. The regression results also support a White association after adjustment, but this chart alone is unadjusted.",p2))

# 03 era
e=read("head_to_head_by_era.csv")
def p3(ax):
    bars=ax.bar(e.era,e.magnus_score_percent,yerr=[e.magnus_score_percent-e.score_ci_lower,e.score_ci_upper-e.magnus_score_percent],capsize=4)
    ax.axhline(50,ls="--",lw=1); ax.set_ylabel("Magnus score (%)"); ax.set_ylim(0,100)
    for b,v,n in zip(bars,e.magnus_score_percent,e.games): ax.text(b.get_x()+b.get_width()/2,v+2,f"{v:.2f}%\n(n={n})",ha="center")
items.append(make_chart("03 | Head-to-head score across eras","03_era_performance.png",
 f"Magnus's observed score was {e.magnus_score_percent.iloc[0]:.2f}% in the early era, {e.magnus_score_percent.iloc[1]:.2f}% in the middle era, and {e.magnus_score_percent.iloc[2]:.2f}% in the recent era. The point estimates decline over time.",
 "The overall era test in the saved analysis was not statistically significant (p≈0.270). The apparent decline should therefore be treated as descriptive, not a proven trend. Error bars are the saved score confidence intervals.",p3))

# 04 opening family
o=read("opening_by_family.csv").sort_values("eco_family")
def p4(ax):
    bars=ax.bar(o.eco_family,o.magnus_score_percentage)
    ax.axhline(50,ls="--",lw=1); ax.set_xlabel("ECO opening family"); ax.set_ylabel("Magnus score (%)"); ax.set_ylim(0,100)
    for b,v,n in zip(bars,o.magnus_score_percentage,o.games): ax.text(b.get_x()+b.get_width()/2,v+2,f"{v:.1f}%\n(n={n})",ha="center")
items.append(make_chart("04 | Results by opening family","04_opening_families.png",
 f"Among the five broad ECO families, family {o.loc[o.magnus_score_percentage.idxmax(),'eco_family']} has the highest observed Magnus score ({o.magnus_score_percentage.max():.2f}%), while family {o.loc[o.magnus_score_percentage.idxmin(),'eco_family']} has the lowest ({o.magnus_score_percentage.min():.2f}%).",
 "These are descriptive group averages with uneven sample sizes. They do not establish that an opening family causes better results or that the differences are statistically reliable.",p4))

# 05 overall engine indicators
er=read("error_summary_by_player.csv").set_index("player")
names=["Hikaru Nakamura","Magnus Carlsen"]
def p5(ax):
    x=np.arange(2); w=.36
    a=[er.loc[n,"errors_per_100_moves"] for n in names]
    b=[er.loc[n,"mistakes_and_blunders_per_100_moves"] for n in names]
    ax.bar(x-w/2,a,w,label="All classified errors / 100 moves")
    ax.bar(x+w/2,b,w,label="Mistakes + blunders / 100 moves")
    ax.set_xticks(x,["Hikaru","Magnus"]); ax.set_ylabel("Rate per 100 moves"); ax.legend()
    for xx,v in zip(x-w/2,a): ax.text(xx,v+.15,f"{v:.2f}",ha="center")
    for xx,v in zip(x+w/2,b): ax.text(xx,v+.15,f"{v:.2f}",ha="center")
items.append(make_chart("05 | Stockfish error rates","05_stockfish_error_rates.png",
 f"Hikaru's classified error rate was {er.loc[names[0],'errors_per_100_moves']:.2f} per 100 moves versus {er.loc[names[1],'errors_per_100_moves']:.2f} for Magnus. For the narrower mistakes-plus-blunders measure, the rates were {er.loc[names[0],'mistakes_and_blunders_per_100_moves']:.2f} and {er.loc[names[1],'mistakes_and_blunders_per_100_moves']:.2f}, respectively.",
 "The average centipawn losses were close (109.14 for Hikaru and 107.79 for Magnus). These engine-based measures depend on Stockfish version, depth, and classification thresholds; the small difference does not justify a strong claim that one player is dramatically more accurate.",p5))

# 06 phase
ph=read("error_summary_by_phase.csv")
order=["Opening","Middlegame","Late Game"]
def p6(ax):
    pv=ph.pivot(index="phase",columns="player",values="serious_errors_per_100_moves").reindex(order)
    pv.plot(kind="bar",ax=ax)
    ax.set_ylabel("Serious errors per 100 moves"); ax.set_xlabel(""); ax.tick_params(axis="x",rotation=0); ax.legend(["Hikaru","Magnus"])
items.append(make_chart("06 | Serious errors by game phase","06_errors_by_phase.png",
 "Both players' serious-error rates are lowest in the opening and higher in the middlegame and late game. Hikaru's rates exceed Magnus's in all three phases in this dataset, with the largest displayed gap in the late game.",
 "Phase labels use the project's move-number proxy, not a chess-engine understanding of strategic phase. Rates are descriptive and are not adjusted for position difficulty.",p6))

# 07 opportunity creation
g=read("opportunity_conditions_game_level.csv")
gg=g.groupby("beneficiary").agg(eligible=("game_id","nunique"),created=("had_opportunity","sum"),preserved=("had_preserved_opportunity","sum"))
gg["creation"]=gg.created/gg.eligible*100
def p7(ax):
    vals=[gg.loc["Hikaru Nakamura","creation"],gg.loc["Magnus Carlsen","creation"]]
    bars=ax.bar(["Hikaru","Magnus"],vals)
    ax.set_ylabel("Eligible games with ≥1 opportunity (%)"); ax.set_ylim(0,100)
    for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+2,f"{v:.2f}%",ha="center")
items.append(make_chart("07 | Creation of winning opportunities","07_opportunity_creation.png",
 f"Magnus created at least one qualifying opportunity in {gg.loc['Magnus Carlsen','creation']:.2f}% of eligible games, compared with {gg.loc['Hikaru Nakamura','creation']:.2f}% for Hikaru. The saved game-cluster bootstrap estimated a Magnus-minus-Hikaru difference of +23.63 percentage points (95% CI +14.13 to +32.99).",
 "This is the clearest opportunity-related difference in the current analysis. The result is conditional on the project's definition of a qualifying Stockfish-detected opportunity.",p7))

# 08 opportunity conditional rates
stats=read("opportunity_statistics_summary.csv")
def p8(ax):
    metrics=["Opportunity preservation","Win after opportunity","Win after preservation"]
    subset=stats[stats.metric.isin(metrics)]
    pv=subset.pivot(index="metric",columns="player",values="rate_percent").reindex(metrics)
    pv.plot(kind="bar",ax=ax)
    ax.set_ylabel("Rate (%)"); ax.set_ylim(0,100); ax.set_xlabel(""); ax.tick_params(axis="x",rotation=12)
items.append(make_chart("08 | Preservation and winning after opportunities","08_opportunity_conversion.png",
 "Once a qualifying opportunity existed, the two players' estimated preservation rates were similar. The saved bootstrap difference for preservation was -2.91 percentage points (95% CI -11.90 to +6.48); the bootstrap differences for win-after-opportunity (+5.43 points, 95% CI -6.65 to +17.64) and win-after-preservation (+7.64 points, 95% CI -3.60 to +19.18) also crossed zero.",
 "The conditional samples are smaller than the full 412-game dataset. The analysis does not establish a reliable difference in conversion once an opportunity has been created.",p8))

# 09 time control score
tc=read("time_control_sensitivity_groups.csv")
tc=tc[tc.analysis_group.isin(["Blitz (inclusive)","Bullet (inclusive)","Mixed format","Other / unclassified","Rapid (verified)","Rapid-dominant (uncertain)"])]
def p9(ax):
    x=tc.sort_values("magnus_score_percent")
    bars=ax.barh(x.analysis_group,x.magnus_score_percent)
    ax.axvline(50,ls="--",lw=1); ax.set_xlabel("Magnus score (%)"); ax.set_xlim(0,100)
    for b,v,n in zip(bars,x.magnus_score_percent,x.games): ax.text(v+1,b.get_y()+b.get_height()/2,f"{v:.1f}% (n={n})",va="center")
items.append(make_chart("09 | Results across time-control categories","09_time_control_scores.png",
 "Observed scores vary across the classified categories, but category sample sizes and event concentration differ substantially. Some groups include mixed or uncertain formats, so these figures should be read as a map of the available data rather than a clean comparison of clock speeds.",
 "The adjusted time-control models did not identify a convincing independent time-control effect. The PGNs lacked usable individual TimeControl headers, making event-based classification imperfect.",p9))

# 10 color x time-control predicted Magnus win probability
pred=read("time_control_color_adjusted_predictions.csv")
def p10(ax):
    pv=pred.pivot(index="analysis_group",columns="magnus_color",values="magnus_win_probability")*100
    pv.plot(kind="bar",ax=ax)
    ax.set_ylabel("Adjusted predicted Magnus-win probability (%)"); ax.set_xlabel(""); ax.set_ylim(0,75); ax.tick_params(axis="x",rotation=18)
    ax.legend(title="Magnus color")
items.append(make_chart("10 | Adjusted Magnus-win probabilities by color and format","10_adjusted_color_time_control.png",
 "The fitted additive model produces a higher predicted Magnus-win probability for White than Black in each listed time-control group. This is consistent with the overall color association.",
 "These are model-based predictions, not raw win percentages. The interaction tests did not conclusively show that the color association differs by time-control category; groups are not equally certain or well represented.",p10))

# 11 bootstrap differences
ci=read("time_control_color_bootstrap_ci.csv")
ci=ci[ci.outcome.eq("Magnus win")]
def p11(ax):
    y=np.arange(len(ci))
    ax.errorbar(ci.white_minus_black*100,y,xerr=[(ci.white_minus_black-ci.ci_lower)*100,(ci.ci_upper-ci.white_minus_black)*100],fmt="o",capsize=4)
    ax.axvline(0,ls="--",lw=1); ax.set_yticks(y,ci.analysis_group); ax.set_xlabel("White minus Black difference in predicted probability (pp)")
items.append(make_chart("11 | Color difference with bootstrap intervals","11_color_bootstrap_intervals.png",
 "The additive model's estimated White-minus-Black difference in Magnus-win probability is positive across all six categories. The pointwise bootstrap intervals shown here quantify uncertainty under the saved resampling procedure.",
 "These are pointwise intervals, not simultaneous intervals; no multiple-comparison correction is applied. They should not be interpreted as proof that color effects are identical across formats.",p11))

# 12 interaction tests
it=read("time_control_color_interaction_tests.csv")
def p12(ax):
    vals=it.p_value*100
    bars=ax.barh(it.test,vals)
    ax.axvline(5,ls="--",lw=1,label="5% reference"); ax.set_xlabel("p-value (%)"); ax.legend()
    for b,v in zip(bars,vals): ax.text(v+.2,b.get_y()+b.get_height()/2,f"{v:.2f}%",va="center")
items.append(make_chart("12 | Tests of color-by-time-control interaction","12_interaction_tests.png",
 f"The saved interaction tests report p={it.p_value.iloc[0]:.3f} for the likelihood-ratio test and p={it.p_value.iloc[1]:.3f} for the event-clustered joint Wald test. Neither is below the conventional 0.05 threshold.",
 "The evidence does not establish that Magnus's color association changes by time-control category. This is not proof that all categories have identical effects.",p12))

# 13 Elo coefficient
elo=read("head_to_head_elo_coefficients.csv")
elo=elo[elo.variable.eq("elo_difference_100")]
def p13(ax):
    y=np.arange(len(elo))
    ax.errorbar(elo.odds_ratio,y,xerr=[elo.odds_ratio-elo.ci_lower,elo.ci_upper-elo.odds_ratio],fmt="o",capsize=4)
    ax.axvline(1,ls="--",lw=1); ax.set_yticks(y,elo.comparison); ax.set_xlabel("Odds ratio per 100 Elo points (95% CI)")
items.append(make_chart("13 | Historical Elo coefficient estimates","13_elo_coefficients.png",
 "The Elo-difference coefficients in the saved multinomial model have wide confidence intervals that include an odds ratio of 1. The model comparison also did not show improved fit from adding Elo (saved likelihood-ratio p-value≈0.881 in the main research results).",
 "Rating pools and time controls may not be directly comparable. This model does not prove that Elo is irrelevant; it indicates that Elo did not add clear explanatory value in this specification.",p13))

# markdown report
lines=["# Magnus vs Hikaru — Visual Results and Interpretations","",
"These figures are generated from the processed CSV files already included in this repository. Run `python -m visualization.generate_charts` from the repository root to rebuild them. The script does not rerun PGN parsing or Stockfish.","",
"**Dataset:** 412 completed head-to-head games. Interpretations are descriptive unless a statistical test or confidence interval is explicitly mentioned. Association is not causation.",""]
for i,item in enumerate(items,1):
    lines += [f"## {item['title']}","",f"![{item['title']}]({item['file']})","",f"**What it means:** {item['interpretation']}","",f"**Important limitation:** {item['caveat']}",""]
(OUT/"CHART_INTERPRETATIONS.md").write_text("\n".join(lines),encoding="utf-8")

# HTML side-by-side report
cards=[]
for item in items:
    cards.append(f"""<section class="card"><div class="chart"><img src="{html.escape(item['file'])}" alt="{html.escape(item['title'])}"></div><div class="words"><h2>{html.escape(item['title'])}</h2><h3>What it means</h3><p>{html.escape(item['interpretation'])}</p><h3>Important limitation</h3><p>{html.escape(item['caveat'])}</p></div></section>""")
page="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Magnus vs Hikaru — Visual Research Report</title>
<style>body{font:16px/1.55 Arial,sans-serif;max-width:1200px;margin:32px auto;padding:0 18px;color:#20242a}h1{line-height:1.2}.intro{background:#f2f4f7;padding:16px;border-radius:8px;margin:20px 0}.card{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(280px,0.85fr);gap:24px;align-items:center;padding:24px 0;border-bottom:1px solid #ddd}.chart img{width:100%;height:auto}.words h2{font-size:1.2rem;margin-top:0}.words h3{font-size:.95rem;margin-bottom:4px}.words p{margin-top:0}@media(max-width:760px){.card{grid-template-columns:1fr;gap:8px}}</style></head><body><h1>Magnus vs Hikaru: Visual Research Report</h1><div class="intro"><b>Dataset:</b> 412 completed head-to-head games across the processed research outputs.<br>Each chart is paired with an interpretation and a limitation. The report uses existing CSV results and does not rerun the Stockfish analysis.</div>"""+"".join(cards)+"</body></html>"
(OUT/"index.html").write_text(page,encoding="utf-8")
print(f"Generated {len(items)} charts and two reports in {OUT}")

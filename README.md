# Trader Performance vs Market Sentiment — Primetrade.ai Intern Assignment

**Author:** [Your Name]  
**Dataset period:** Jan 2023 – May 2025  
**Tools:** Python · pandas · scikit-learn · matplotlib · seaborn

---

## Setup

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Place the two dataset CSVs in the same folder as the script:
- `fear_greed_index.csv` — Bitcoin Fear/Greed Index
- `hyperliquid_trades.csv` — Hyperliquid historical trader data

Then run:
```bash
python trader_sentiment_analysis.py
# or open as a Jupyter notebook by renaming .py → .ipynb and using jupytext
```

---

## Methodology

### Data Preparation
- **Fear/Greed Index**: 2,644 daily records (Feb 2018 – May 2025). Timestamp converted to date; classification mapped to binary: `Fear` (Fear + Extreme Fear), `Greed` (Greed + Extreme Greed), `Neutral`.
- **Hyperliquid Trader Data**: ~295K trade records across 200 accounts. Timestamps parsed from milliseconds. Deduplicated on `[account, time, symbol, side]`.
- **Alignment**: Both datasets merged on `date` (daily granularity) using an inner join, restricting to Jan 2023–May 2025 where both datasets overlap.

### Key Metrics Created
| Metric | Description |
|---|---|
| `daily_pnl` | Sum of `closedPnL` per account per day |
| `win_rate` | Fraction of profitable trades per account-day |
| `avg_lev` | Mean leverage per account-day |
| `n_trades` | Trade count per account-day |
| `ls_ratio` | Long trades / (Long + Short) trades |
| `avg_size` | Mean trade size in USD |

### Segmentation
Three complementary segmentations were applied at the **account level**:
1. **Leverage segment**: High (above median avg leverage) vs Low
2. **Frequency segment**: Frequent (above median trades/day) vs Infrequent
3. **Performance segment**: Consistent Winner (top-quartile win rate AND positive total PnL) vs Other

---

## Insights

### Insight 1 — Fear Destroys PnL, Especially for Risk-Takers
| Sentiment | Mean Daily PnL | Win Rate | Avg Leverage |
|---|---|---|---|
| Fear | **–$5.88** | 51.5% | **14.85×** |
| Neutral | +$7.45 | 53.2% | 13.39× |
| Greed | +$6.92 | 53.2% | 13.35× |

On Fear days, traders not only lose money on average — they *increase* their leverage (+11% vs Greed days), amplifying losses. This is the opposite of rational risk management.

> **Chart:** `fig1_pnl_distribution.png` — PnL distributions show left-skew and fat tails on Fear days.

### Insight 2 — Behaviour Shifts Predictably with Sentiment
- **Short bias surges**: Long/Short ratio drops from **0.62** (Greed) to **0.38** (Fear) — traders aggressively go short on fear days.
- **Leverage spikes in high-risk traders**: High-leverage traders increase to ~41× on Fear vs ~32× on Greed.
- **Trade frequency is stable** (~4.6 trades/day) — traders don't trade less, they just trade worse.

> **Chart:** `fig2_behaviour_metrics.png` — Box plots across all 5 sentiment classes. `fig6_longshort.png` — Long/Short ratio bar chart.

### Insight 3 — Consistent Winners Behave Differently
Consistent Winners are the **only segment** that stays profitable on Fear days (+$6.1/day), compared to High-Leverage traders (–$16.2/day) and Frequent traders (–$22.2/day).

Their secret: on Fear days, Consistent Winners *reduce* leverage from 6.5× to 4.7× — a deliberate 28% reduction — while everyone else ramps up.

> **Chart:** `fig3_segment_analysis.png` — PnL by segment across sentiments. `fig5_winrate_sentiment_arch.png` — Win rate curves.

### Insight 4 — Sentiment Predicts Profitability (Model)
A Random Forest classifier predicting next-day profitability (profitable vs not) achieves:
- **Accuracy: 76.4%** | **ROC-AUC: 0.84**
- Top features: `win_rate` (rolling), `avg_lev`, `sent_enc` (Fear/Greed encoding)
- Sentiment encoding ranks #3 in feature importance, confirming it adds real predictive signal beyond just past performance.

> **Chart:** `fig7_feature_importance.png`

---

## Strategy Recommendations

### Strategy 1 — "Fear Day Risk-Off" (for High-Leverage & Frequent Traders)
> **Rule:** When the Fear/Greed Index < 40 (Fear zone), cap leverage at 8–10× and reduce position sizes by 40–50%.

**Evidence:** High-leverage traders lose –$16.2/day on Fear days with avg leverage 41×, but earn +$6.2/day on Greed days at 32×. The leverage spike on fear days is the core problem — it turns normal volatility into outsized drawdowns.

**Who it applies to:** Traders with historical avg leverage > 15× (top quartile).

---

### Strategy 2 — "Infrequent Engagement on Fear" (for Frequent Traders)
> **Rule:** During Fear regimes, reduce trade count by ≥50% — only execute trades with confluence of 3+ signals. Avoid reactive short-selling as the first move.

**Evidence:** Frequent traders lose –$22.2/day on Fear days (worst of all segments), yet trade at the same pace (9.5 trades/day) regardless of sentiment. This pattern is consistent with impulsive counter-trend trading driven by anxiety.

**Who it applies to:** Traders with historical avg > 7 trades/day.

---

## Output Files
| File | Description |
|---|---|
| `trader_sentiment_analysis.py` | Full analysis script |
| `fig1_pnl_distribution.png` | PnL distribution: Fear vs Neutral vs Greed |
| `fig2_behaviour_metrics.png` | Leverage, trades, LS-ratio, win-rate box plots |
| `fig3_segment_analysis.png` | PnL by trader segment × sentiment |
| `fig4_leverage_heatmap.png` | Leverage over time by sentiment |
| `fig5_winrate_sentiment_arch.png` | Win rate curves by segment |
| `fig6_longshort.png` | Long/Short ratio by sentiment |
| `fig7_feature_importance.png` | RF model feature importance |
| `summary_table.csv` | Quantitative summary table |
| `archetype_performance.csv` | Full segment × sentiment performance table |

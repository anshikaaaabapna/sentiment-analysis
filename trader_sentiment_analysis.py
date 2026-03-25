"""
=============================================================================
Primetrade.ai – Data Science Intern Assignment
Trader Performance vs Market Sentiment (Fear/Greed)
=============================================================================
Author  : [Your Name]
Dataset : Bitcoin Fear/Greed Index  +  Hyperliquid Historical Trader Data
=============================================================================
"""

# %% [markdown]
# ## Setup & Imports

# %%
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='darkgrid', font_scale=1.05)
PALETTE = {'Fear':'#E74C3C','Extreme Fear':'#C0392B',
           'Neutral':'#95A5A6','Greed':'#2ECC71','Extreme Greed':'#27AE60'}
FEAR_CLR, GREED_CLR, NEU_CLR = '#E74C3C', '#2ECC71', '#95A5A6'

# %% [markdown]
# ## Part A – Data Preparation

# %% [markdown]
# ### A1 – Load Datasets

# %%
# ── Fear/Greed Index ──────────────────────────────────────────────────────────
fg_raw = pd.read_csv('fear_greed_index.csv')
print("Fear/Greed raw shape:", fg_raw.shape)
print(fg_raw.dtypes)
print(fg_raw.head())
print("\nMissing values:\n", fg_raw.isnull().sum())
print("Duplicates:", fg_raw.duplicated().sum())

# %%
# ── Trader Data ───────────────────────────────────────────────────────────────
tr_raw = pd.read_csv('historical_data.csv')
print("\nTrader data raw shape:", tr_raw.shape)
print(tr_raw.dtypes)
print(tr_raw.head())
print("\nMissing values:\n", tr_raw.isnull().sum())
print("Duplicates:", tr_raw.duplicated().sum())

# %% [markdown]
# ### A2 – Clean & Align by Date

# %%
# Fear/Greed cleaning
fg = fg_raw.copy()
fg['date'] = pd.to_datetime(fg['date'])
fg = fg.drop_duplicates(subset='date').sort_values('date').reset_index(drop=True)
fg['sentiment_binary'] = fg['classification'].apply(
    lambda x: 'Fear' if 'Fear' in x else ('Greed' if 'Greed' in x else 'Neutral'))

print(f"\nFear/Greed: {fg.shape}  |  Date range: {fg['date'].min().date()} -> {fg['date'].max().date()}")
print(fg['classification'].value_counts())

# %%
# ── Trader data cleaning — mapped to actual column names ─────────────────────
tr = tr_raw.copy()

# Rename to standard internal names
tr = tr.rename(columns={
    'Account':          'account',
    'Coin':             'symbol',
    'Execution Price':  'execution_price',
    'Size USD':         'size',
    'Size Tokens':      'size_tokens',
    'Side':             'side',
    'Timestamp IST':    'time_str',
    'Timestamp':        'timestamp_raw',
    'Start Position':   'start_position',
    'Direction':        'direction',
    'Closed PnL':       'closedPnL',
    'Fee':              'fee',
    'Transaction Hash': 'tx_hash',
    'Order ID':         'order_id',
    'Trade ID':         'trade_id',
    'Crossed':          'crossed',
})

# Parse date from 'Timestamp IST' string (format like "25-03-2024 14:30")
tr['date'] = pd.to_datetime(tr['time_str'], dayfirst=True, errors='coerce').dt.normalize()

# Fallback: use numeric Timestamp column (milliseconds) if string parse failed
null_count = tr['date'].isnull().sum()
if null_count > 0:
    print(f"  Using numeric Timestamp fallback for {null_count} rows...")
    fallback = pd.to_datetime(tr['timestamp_raw'], unit='ms', errors='coerce').dt.normalize()
    tr['date'] = tr['date'].fillna(fallback)

# Normalise side to lowercase buy/sell
tr['side'] = tr['side'].str.strip().str.lower()

# Drop rows with missing essentials
tr = tr.dropna(subset=['account', 'closedPnL', 'date'])
tr = tr.drop_duplicates()

print(f"\nTrader data (cleaned): {tr.shape}")
print(f"Date range : {tr['date'].min().date()} -> {tr['date'].max().date()}")
print(f"Accounts   : {tr['account'].nunique()}")
print(f"Symbols    : {tr['symbol'].nunique()}")
print(f"Side dist  : {tr['side'].value_counts().to_dict()}")

# %% [markdown]
# ### A3 – Create Key Metrics (Daily per Account)

# %%
daily = tr.groupby(['account','date']).agg(
    daily_pnl  = ('closedPnL', 'sum'),
    n_trades   = ('closedPnL', 'count'),
    avg_size   = ('size',      'mean'),
    long_cnt   = ('side',  lambda s: (s=='buy').sum()),
    short_cnt  = ('side',  lambda s: (s=='sell').sum()),
    wins       = ('closedPnL', lambda x: (x>0).sum()),
).reset_index()

daily['win_rate'] = daily['wins'] / daily['n_trades']
daily['ls_ratio'] = daily['long_cnt'] / (daily['long_cnt'] + daily['short_cnt'])

# Merge with sentiment
daily = daily.merge(fg[['date','classification','sentiment_binary','value']], on='date', how='inner')

print(f"\nDaily (account x date) metrics: {daily.shape}")
print(daily[['daily_pnl','win_rate','n_trades','ls_ratio']].describe().round(3))

# %% [markdown]
# ## Part B – Analysis

# %% [markdown]
# ### B1 – Performance: Fear vs Greed vs Neutral

# %%
perf_summary = daily.groupby('sentiment_binary').agg(
    Trader_Days        = ('date',      'count'),
    Avg_Daily_PnL      = ('daily_pnl', 'mean'),
    Median_PnL         = ('daily_pnl', 'median'),
    Std_PnL            = ('daily_pnl', 'std'),
    Avg_Win_Rate       = ('win_rate',  'mean'),
    Avg_Drawdown_Proxy = ('daily_pnl', lambda x: x[x<0].mean()),
).round(3)
print("\nPerformance by Sentiment:")
print(perf_summary)

# %%
# ── Figure 1: PnL distribution ───────────────────────────────────────────────
clip_val = daily['daily_pnl'].quantile(0.99)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle('Figure 1 - Daily PnL Distribution by Sentiment', fontsize=14, fontweight='bold')

for ax, seg in zip(axes, ['Fear','Neutral','Greed']):
    sub = daily[daily['sentiment_binary']==seg]['daily_pnl'].clip(-clip_val, clip_val)
    c   = FEAR_CLR if seg=='Fear' else (GREED_CLR if seg=='Greed' else NEU_CLR)
    sns.histplot(sub, bins=60, kde=True, ax=ax, color=c, alpha=0.75)
    ax.axvline(sub.mean(), color='white', ls='--', lw=1.5, label=f'Mean: {sub.mean():.1f}')
    ax.set_title(f'{seg} Days  (n={len(sub):,})')
    ax.set_xlabel('Daily PnL (USD)')
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig('fig1_pnl_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig1_pnl_distribution.png")

# %% [markdown]
# ### B2 – Behavioural Shifts

# %%
# ── Figure 2: Behaviour box plots ────────────────────────────────────────────
sent_order = ['Extreme Fear','Fear','Neutral','Greed','Extreme Greed']
clrs = [PALETTE[s] for s in sent_order]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Figure 2 - Trader Behaviour Across Sentiment Regimes', fontsize=14, fontweight='bold')

for col, label, ax in [
    ('n_trades', 'Trades per Day',   axes[0]),
    ('ls_ratio', 'Long/Short Ratio', axes[1]),
    ('win_rate', 'Win Rate',         axes[2]),
]:
    data_by_sent = [daily[daily['classification']==s][col].dropna() for s in sent_order]
    bp = ax.boxplot(data_by_sent, patch_artist=True, notch=False,
                    medianprops=dict(color='white', linewidth=2),
                    whiskerprops=dict(color='grey'), capprops=dict(color='grey'),
                    flierprops=dict(marker='o', markersize=2, alpha=0.3))
    for patch, c in zip(bp['boxes'], clrs):
        patch.set_facecolor(c); patch.set_alpha(0.8)
    ax.set_xticklabels([s.replace(' ','\n') for s in sent_order], fontsize=8)
    ax.set_title(label); ax.set_ylabel(label)

plt.tight_layout()
plt.savefig('fig2_behaviour_metrics.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig2_behaviour_metrics.png")

# %%
# Behaviour table
behav = daily.groupby('sentiment_binary').agg(
    Avg_Trades_Day = ('n_trades', 'mean'),
    Avg_LS_Ratio   = ('ls_ratio', 'mean'),
    Avg_Win_Rate   = ('win_rate', 'mean'),
    Avg_Size_USD   = ('avg_size', 'mean'),
).round(3)
print("\nBehaviour by Sentiment:")
print(behav)

# %%
# ── Figure 6: Long/Short ratio bar chart ─────────────────────────────────────
ls_agg = daily.groupby('sentiment_binary').agg(
    longs  = ('long_cnt', 'sum'),
    shorts = ('short_cnt','sum')
).reset_index()
ls_agg['ls_ratio'] = ls_agg['longs'] / ls_agg['shorts']

fig, ax = plt.subplots(figsize=(7, 4.5))
clrs6 = [PALETTE.get(s, NEU_CLR) for s in ls_agg['sentiment_binary']]
bars  = ax.bar(ls_agg['sentiment_binary'], ls_agg['ls_ratio'],
               color=clrs6, edgecolor='white', lw=0.5, width=0.6)
ax.axhline(1.0, color='white', ls='--', lw=1.2, label='Balanced (1.0)')
for bar, v in zip(bars, ls_agg['ls_ratio']):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
            f'{v:.2f}', ha='center', fontsize=11, fontweight='bold')
ax.set_ylabel('Long / Short Ratio')
ax.set_title('Figure 6 - Long/Short Ratio by Sentiment', fontsize=13, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('fig6_longshort.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig6_longshort.png")

# %% [markdown]
# ### B3 – Trader Segmentation

# %%
acc_stats = daily.groupby('account').agg(
    total_pnl   = ('daily_pnl', 'sum'),
    avg_winrate = ('win_rate',  'mean'),
    avg_trades  = ('n_trades',  'mean'),
    avg_size    = ('avg_size',  'mean'),
).reset_index()

# Segment 1: Frequent vs Infrequent traders
trade_cut = acc_stats['avg_trades'].median()
acc_stats['freq_segment'] = acc_stats['avg_trades'].apply(
    lambda x: 'Frequent' if x > trade_cut else 'Infrequent')

# Segment 2: Large vs Small position size
size_cut = acc_stats['avg_size'].median()
acc_stats['size_segment'] = acc_stats['avg_size'].apply(
    lambda x: 'Large Size' if x > size_cut else 'Small Size')

# Segment 3: Consistent Winners vs Others
wr_q3 = acc_stats['avg_winrate'].quantile(0.75)
acc_stats['winner_segment'] = acc_stats.apply(
    lambda r: 'Consistent Winner' if (r['avg_winrate'] >= wr_q3 and r['total_pnl'] > 0)
              else 'Other', axis=1)

print("\nSegment counts:")
print(acc_stats[['freq_segment','size_segment','winner_segment']].apply(pd.value_counts))

daily = daily.merge(
    acc_stats[['account','freq_segment','size_segment','winner_segment']],
    on='account', how='left')

# ── Figure 3: Segment PnL ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Figure 3 - Segment PnL: Fear vs Greed vs Neutral', fontsize=14, fontweight='bold')

for ax, (seg_col, title) in zip(axes, [
    ('freq_segment',   'Trade Frequency'),
    ('size_segment',   'Position Size'),
    ('winner_segment', 'Performance Type'),
]):
    grp = daily.groupby([seg_col,'sentiment_binary'])['daily_pnl'].mean().unstack(fill_value=0)
    x   = np.arange(len(grp)); w = 0.25
    for i, (sent, clr) in enumerate(zip(['Fear','Neutral','Greed'],[FEAR_CLR,NEU_CLR,GREED_CLR])):
        vals = grp[sent] if sent in grp.columns else pd.Series([0]*len(grp))
        ax.bar(x + (i-1)*w, vals, w, label=sent, color=clr, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(grp.index, rotation=10, fontsize=8)
    ax.axhline(0, color='white', lw=0.8, ls='--')
    ax.set_title(title); ax.set_ylabel('Mean Daily PnL (USD)'); ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('fig3_segment_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig3_segment_analysis.png")

# ── Figure 4: Trade frequency heatmap over time ───────────────────────────────
daily['month'] = daily['date'].dt.to_period('M').astype(str)
pivot = daily.groupby(['month','sentiment_binary'])['n_trades'].mean().unstack(fill_value=np.nan)

fig, ax = plt.subplots(figsize=(14, 4))
sns.heatmap(pivot.T, ax=ax, cmap='YlOrRd', linewidths=0.3,
            cbar_kws={'label':'Avg Trades / Day'})
ax.set_title('Figure 4 - Avg Trades per Day Over Time by Sentiment', fontsize=13, fontweight='bold')
ax.set_xlabel('Month'); ax.set_ylabel('Sentiment')
plt.tight_layout()
plt.savefig('fig4_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig4_heatmap.png")

# ── Figure 5: Win rate by sentiment per segment ───────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Figure 5 - Win Rate by Sentiment x Trader Segment', fontsize=13, fontweight='bold')
sent_num = {'Extreme Fear':1,'Fear':2,'Neutral':3,'Greed':4,'Extreme Greed':5}

for ax, (seg_col, segs, title) in zip(axes, [
    ('freq_segment',   ['Frequent','Infrequent'],     'Frequency'),
    ('size_segment',   ['Large Size','Small Size'],   'Position Size'),
    ('winner_segment', ['Consistent Winner','Other'], 'Performance'),
]):
    for seg in segs:
        sub = daily[daily[seg_col]==seg].groupby('classification')['win_rate'].mean().reset_index()
        sub['sn'] = sub['classification'].map(sent_num)
        sub = sub.sort_values('sn')
        ax.plot(sub['sn'], sub['win_rate'], marker='o', lw=2, label=seg)
    ax.set_xticks(list(sent_num.values()))
    ax.set_xticklabels(list(sent_num.keys()), rotation=20, fontsize=7)
    ax.set_ylabel('Win Rate'); ax.set_title(title); ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('fig5_winrate_by_segment.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig5_winrate_by_segment.png")

# %% [markdown]
# ## Bonus – Predictive Model

# %%
model_df = daily.copy()
model_df['profit_bucket'] = (model_df['daily_pnl'] > 0).astype(int)
model_df['sent_enc']  = model_df['classification'].map(
    {'Extreme Fear':0,'Fear':1,'Neutral':2,'Greed':3,'Extreme Greed':4})
model_df['freq_enc']  = (model_df['freq_segment']   == 'Frequent').astype(int)
model_df['size_enc']  = (model_df['size_segment']   == 'Large Size').astype(int)

feats = ['n_trades','avg_size','ls_ratio','win_rate','sent_enc','value','freq_enc','size_enc']
mdf   = model_df[feats+['profit_bucket']].dropna()

X = mdf[feats]; y = mdf['profit_bucket']
X_tr,X_te,y_tr,y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=30,
                             random_state=42, n_jobs=-1)
clf.fit(X_tr, y_tr)

print("\n-- Model Report --")
print(classification_report(y_te, clf.predict(X_te)))
try:
    print(f"ROC-AUC: {roc_auc_score(y_te, clf.predict_proba(X_te)[:,1]):.3f}")
except Exception:
    pass

# ── Figure 7: Feature importance ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8,4))
pd.Series(clf.feature_importances_, index=feats).sort_values().plot.barh(
    ax=ax, color='#3498DB', edgecolor='white')
ax.set_title('Figure 7 - Feature Importance: Profitability Prediction', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance')
plt.tight_layout()
plt.savefig('fig7_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig7_feature_importance.png")

# %% [markdown]
# ## Summary Tables

# %%
summary = daily.groupby('sentiment_binary').agg(
    Num_Trader_Days  = ('date',      'count'),
    Avg_Daily_PnL    = ('daily_pnl', 'mean'),
    Median_Daily_PnL = ('daily_pnl', 'median'),
    Avg_Win_Rate     = ('win_rate',  'mean'),
    Avg_Trades_Day   = ('n_trades',  'mean'),
    Avg_LS_Ratio     = ('ls_ratio',  'mean'),
).round(3)

print("\n====  Final Summary by Sentiment  ====")
print(summary.to_string())
summary.to_csv('summary_table.csv')
print("\nSaved: summary_table.csv")

arch_perf = daily.groupby(['winner_segment','sentiment_binary']).agg(
    avg_pnl  = ('daily_pnl','mean'),
    win_rate = ('win_rate', 'mean'),
    n_trades = ('n_trades', 'mean'),
).round(3).reset_index()
arch_perf.to_csv('archetype_performance.csv', index=False)
print("Saved: archetype_performance.csv")

print("""
=============================================================
ANALYSIS COMPLETE
Output: fig1-fig7 PNGs + summary_table.csv + archetype_performance.csv
=============================================================
""")
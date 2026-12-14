"""T1: customer churn in October 2026. Output: submission_t1.csv"""
import os
import subprocess

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

S3 = 's3://odc-hackathon-tn-2026-assets/Data/competition/t1_churn/'
D = 'data/t1/'
if not os.path.exists(D + 'bss_history.csv'):
    subprocess.run(['aws', 's3', 'cp', S3, D, '--recursive', '--region', 'eu-north-1'], check=True)

key = ['msisdn', 'ligne_pdt']
cats = ['offer_name', 'type_offre', 'prgname', 'contract_status',
        'localisation', 'site', 'entity_type_name']
cols = pd.read_csv(D + 'bss_history.csv', nrows=0).columns
nums = [c for c in cols if c not in ['month', 'entity_name'] + key + cats]

print('reading history...', flush=True)
parts = []
for ch in pd.read_csv(D + 'bss_history.csv', chunksize=200_000, low_memory=False):
    ch = ch[ch.month <= 202609].drop(columns='entity_name')  # no October: no leak
    ch[nums] = ch[nums].apply(pd.to_numeric, errors='coerce').astype('float32')
    parts.append(ch)
h = pd.concat(parts, ignore_index=True).sort_values(key + ['month'])
del parts
h['churn_any'] = h[['churn_max', 'churn_mobile']].max(axis=1)
nums.append('churn_any')

print('features...', flush=True)
g = h.groupby(key, sort=False)
F = g.tail(1).set_index(key)[nums + cats + ['month']]
F['gap'] = 202609 - F.pop('month')
F['n_months'] = g.size()
agg = g[nums].agg(['mean', 'max', 'min']).astype('float32')
agg.columns = ['_'.join(c) for c in agg.columns]
last3 = h[h.month >= 202607].groupby(key)[nums].mean().add_suffix('_3m')
F = F.join(agg).join(last3)
for c in ['revenu_total', 'total_recharge', 'usage_voix', 'total_usage_data']:
    F[c + '_trend'] = F[c] - F[c + '_mean']
del h, g, agg, last3

train, test = pd.read_csv(D + 'train.csv'), pd.read_csv(D + 'test.csv')
data = pd.concat([train, test], ignore_index=True).join(F, on=key)
for c in cats + ['ligne_pdt']:
    data[c] = data[c].astype('category')
X = data.drop(columns=['msisdn', 'churn_oct'])
Xtr, Xte = X.iloc[:len(train)], X.iloc[len(train):]
y = train.churn_oct.astype(int)

p, scores = np.zeros(len(test)), []
folds = StratifiedKFold(5, shuffle=True, random_state=42).split(Xtr, y)
for i, (tr, va) in enumerate(folds):
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.02, num_leaves=31,
                           min_child_samples=100, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.6, reg_lambda=5, verbose=-1)
    m.fit(Xtr.iloc[tr], y.iloc[tr], eval_set=[(Xtr.iloc[va], y.iloc[va])],
          eval_metric='average_precision',
          callbacks=[lgb.early_stopping(100, verbose=False)])
    s = average_precision_score(y.iloc[va], m.predict_proba(Xtr.iloc[va])[:, 1])
    scores.append(s)
    print('fold', i, round(s, 4), flush=True)
    p += m.predict_proba(Xte)[:, 1] / 5
print('CV PR-AUC:', round(np.mean(scores), 4))

test['score'] = p
sub = pd.read_csv(D + 'sample_submission.csv')[['msisdn']]
sub = sub.merge(test[['msisdn', 'score']], on='msisdn', how='left')
assert len(sub) == len(test) and sub.score.notna().all()
sub.to_csv('submission_t1.csv', index=False)
print(sub.head())
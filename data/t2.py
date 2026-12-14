"""T2: typology of a customer contact. Output: submission_t2.csv"""
import os
import subprocess

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

S3 = 's3://odc-hackathon-tn-2026-assets/Data/'
D = 'data/t2/'
BSS = ['bss_mobile_2026.csv', 'bss_maxbox_2026.csv']


def aws_cp(*args):
    subprocess.run(['aws', 's3', 'cp', *args, '--region', 'eu-north-1'], check=True)


if not os.path.exists(D + 'train.csv'):
    aws_cp(S3 + 'competition/t2_typology/', D, '--recursive')
for f in ['bss/' + x for x in BSS] + ['incidents/incidents_sites_2026.csv']:
    if not os.path.exists(D + os.path.basename(f)):
        aws_cp(S3 + 'lot_teams/' + f, D)

train, test = pd.read_csv(D + 'train.csv'), pd.read_csv(D + 'test.csv')
data = pd.concat([train, test], ignore_index=True)
data['creation_date'] = pd.to_datetime(data.creation_date)
ids = set(data.msisdn)

print('reading BSS...', flush=True)
parts = []
for f in BSS:
    for ch in pd.read_csv(D + f, chunksize=100_000, dtype=str):
        parts.append(ch[ch.msisdn.isin(ids)].drop(columns='entity_name', errors='ignore'))
h = pd.concat(parts, ignore_index=True)
del parts
cats = ['offer_name', 'type_offre', 'prgname', 'contract_status', 'localisation',
        'site', 'ligne_pdt', 'entity_type_name']
nums = [c for c in h.columns if c not in cats + ['msisdn', 'month']]
h[nums] = h[nums].apply(pd.to_numeric, errors='coerce').astype('float32')
h['month'] = h.month.astype('int64')
h = h.drop_duplicates(['msisdn', 'month'], keep='last').sort_values('month')

print('features...', flush=True)
prev = data.creation_date.dt.to_period('M') - 1  # only months before the contact
data['cut'] = (prev.dt.year * 100 + prev.dt.month).astype('int64')
data = data.sort_values(['msisdn', 'creation_date'])
data['n_prev'] = data.groupby('msisdn').cumcount()
data['days_prev'] = data.groupby('msisdn').creation_date.diff().dt.total_seconds() / 86400
data = pd.merge_asof(data.sort_values('cut'), h, left_on='cut', right_on='month', by='msisdn')
data['age'] = data.cut - data.pop('month')
t = data.creation_date
data['cmonth'], data['dow'] = t.dt.month, t.dt.dayofweek
data['hour'], data['day'] = t.dt.hour, t.dt.day

inc = pd.read_csv(D + 'incidents_sites_2026.csv', parse_dates=['date_debut'])
m = data[['contact_id', 'site', 'creation_date']].dropna()
m = m.merge(inc, left_on='site', right_on='site_code')
age = (m.creation_date - m.date_debut).dt.total_seconds() / 86400
for n in [1, 7, 30]:
    counts = m[(age > 0) & (age <= n)].groupby('contact_id').size()
    data[f'inc_{n}d'] = data.contact_id.map(counts).fillna(0)

drop = ['contact_id', 'msisdn', 'creation_date', 'typologie', 'type_reclamation', 'cut']
feats = [c for c in data.columns if c not in drop]
for c in feats:
    if not pd.api.types.is_numeric_dtype(data[c]):
        data[c] = data[c].astype('category')
data = data.set_index('contact_id')
tr, te = data.loc[train.contact_id], data.loc[test.contact_id]

code = tr.typologie.str.split('-').str[0].str.strip()
n = code.value_counts()
y, names = pd.factorize(code.where(code.map(n) >= 100, 'OTHER'))  # group rare codes


def decode(q):
    s = pd.Series(np.asarray(names)[q.argmax(1)])
    return s.replace('OTHER', n.index[0]).values


oof, p = np.zeros((len(tr), len(names))), 0
for i, (a, b) in enumerate(GroupKFold(3).split(tr, y, tr.msisdn)):
    mod = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=15,
                             min_child_samples=100, reg_lambda=10, colsample_bytree=0.7,
                             cat_smooth=50, min_data_per_group=100,
                             max_cat_threshold=16, verbose=-1)
    mod.fit(tr[feats].iloc[a], y[a])
    oof[b] = mod.predict_proba(tr[feats].iloc[b])
    p = p + mod.predict_proba(te[feats]) / 3
    print('fold', i, 'done', flush=True)
print('CV weighted F1:', round(f1_score(code, decode(oof), average='weighted'), 4))

test['typologie'] = decode(p)
sub = pd.read_csv(D + 'sample_submission.csv')[['contact_id']]
sub = sub.merge(test[['contact_id', 'typologie']], on='contact_id', how='left')
assert len(sub) == len(test) and sub.typologie.notna().all()
sub.to_csv('submission_t2.csv', index=False)
print(sub.head())
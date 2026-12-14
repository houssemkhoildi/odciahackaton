import duckdb, pandas as pd
S='s3://odc-hackathon-tn-2026-assets/Data/'
L=S+'lot_teams/'
con=duckdb.connect()
for q in ["INSTALL httpfs","LOAD httpfs","INSTALL aws","LOAD aws",
  "CREATE SECRET (TYPE s3, PROVIDER credential_chain, REGION 'eu-north-1')",
  "SET memory_limit='2GB'","SET temp_directory='/tmp/duck'"]: con.execute(q)
def rd(*p):
    return f"read_csv({[L+x for x in p]}, header=true, all_varchar=true, union_by_name=true)"
def q(name, sql):
    print('loading', name, flush=True); return con.execute(sql).df()

cust=q('customers', f"SELECT * FROM read_csv('{S}competition/t3_segmentation/customers.csv')")
site=q('sites', f"""SELECT msisdn, max(site) site FROM {rd('bss/bss_mobile_2026.csv','bss/bss_maxbox_2026.csv')}
  WHERE month='202610' GROUP BY 1""")
voice=q('voice', f"""SELECT msisdn,
  count(wireless_drop_time_ms)/(count(*)+20.0) v_drop,
  count(*) FILTER (WHERE connection_status<>'success')/(count(*)+20.0) v_fail,
  avg(TRY_CAST(alerting_time_ms AS DOUBLE)) v_setup
  FROM {rd('smartcare/smartcare_voix_cdr.csv')} GROUP BY 1""")
radio=q('radio', f"""SELECT regexp_extract(enodeb, '^Z[0-9]+_[0-9]+') site,
  avg(TRY_CAST(dl_user_thr_mbps AS DOUBLE)) thr, avg(TRY_CAST(dl_prb_load_pct AS DOUBLE)) prb,
  avg(TRY_CAST(drop_rate_pct AS DOUBLE)) c_drop, 100-avg(TRY_CAST(rrc_sr_pct AS DOUBLE)) rrc_fail
  FROM {rd('kpi_radio/kpi_radio_4g_daily.csv')} WHERE date>='2026-10-01' AND date<'2026-11-01' GROUP BY 1""")
inc=q('incidents', f"""SELECT site_code site, sum(least(greatest(date_diff('minute',
  TRY_CAST(date_debut AS TIMESTAMP), TRY_CAST(date_fin AS TIMESTAMP)),0),10080)) inc_min
  FROM {rd('incidents/incidents_sites_2026.csv')} WHERE date_debut>='2026-09-01' AND date_debut<'2026-11-01' GROUP BY 1""")
comp=q('complaints', f"""SELECT msisdn, count(*) n_comp
  FROM {rd('reclamations/reclamations_mobile_2026.csv','reclamations/reclamations_maxbox_2026.csv')}
  WHERE type_reclamation='Réclamation technique' AND creation_date<'2026-11-01' GROUP BY 1""")

d=cust.merge(site,on='msisdn',how='left').merge(voice,on='msisdn',how='left')
d=d.merge(radio,on='site',how='left').merge(inc,on='site',how='left').merge(comp,on='msisdn',how='left')
d.loc[d.site.notna(),'inc_min']=d.loc[d.site.notna(),'inc_min'].fillna(0)
d['n_comp']=d.n_comp.fillna(0)

# weight of each parameter (total = 1)
W={'thr':.20,'prb':.15,'inc_min':.15,'v_drop':.15,'v_fail':.10,'c_drop':.10,'rrc_fail':.05,'v_setup':.05,'n_comp':.05}
bad=0
for c,w in W.items():
    s=-d[c] if c=='thr' else d[c]
    b=(s.rank(method='min')-1)/(s.count()-1)
    print(c,'weight',w,'coverage',round(s.notna().mean(),2))
    bad=bad+w*b.fillna(b.mean())
raw=1-bad
d['score']=(100*(raw-raw.min())/(raw.max()-raw.min())).round(3)
assert len(d)==len(cust)
d[['msisdn','score']].to_csv('submission_t3.csv',index=False)
print(d.score.describe())

import duckdb
from config.settings import DATA_RAW

S3 = "s3://odc-hackathon-tn-2026-assets/Data/lot_teams"
con = duckdb.connect()
for q in ["INSTALL httpfs", "LOAD httpfs", "INSTALL aws", "LOAD aws",
          "CREATE SECRET (TYPE s3, PROVIDER credential_chain, REGION 'eu-north-1')",
          "SET memory_limit='2GB'", "SET temp_directory='/tmp/duck'",
          "SET preserve_insertion_order=false"]:
    con.execute(q)

def src(p):
    return f"read_csv('{S3}/{p}.csv', header=true, all_varchar=true)"

def num(c):
    return f"TRY_CAST({c} AS DOUBLE)"

def save(name, sql):
    out = DATA_RAW / f"{name}.parquet"
    print("...", name, flush=True)
    con.execute(f"COPY ({sql}) TO '{out}' (FORMAT parquet)")
    print(name, con.execute(f"SELECT count(*) FROM '{out}'").fetchone()[0], "rows", flush=True)

nulls = lambda *c: ", ".join(f"CAST(NULL AS DOUBLE) AS {x}" for x in c)

save("site_reference", f"""
SELECT site_code AS site_id, site_code AS cell_id, '4G' AS technology, site_code AS site_name,
  gouvernorat AS governorate, ville AS delegation,
  {num('latitude')} AS latitude, {num('longitude')} AS longitude, {nulls('azimuth','height')}
FROM {src('inventaire/inventaire_sites')} WHERE {num('cellules_4g')} > 0""")

# 4G: site x jour, e5er 30 jour
save("kpi_reseau_daily", f"""
WITH k AS (SELECT *, TRY_CAST(date AS TIMESTAMP) AS d FROM {src('kpi_radio/kpi_radio_4g_daily')}),
m AS (SELECT max(d) AS md FROM k)
SELECT enodeb AS site_id, enodeb AS cell_id, d AS date, '4G' AS technology,
  avg({num('cssr_pct')}) AS cssr, avg({num('drop_rate_pct')}) AS drop_rate,
  avg({num('intra_ho_sr_pct')}) AS ho_sr, avg({num('rrc_sr_pct')}) AS rrc_sr,
  avg({num('erab_sr_pct')}) AS erab_sr, avg({num('dl_user_thr_mbps')}) AS dl_throughput,
  avg({num('dl_prb_load_pct')}) AS prb_util_dl,
  {nulls('cell_availability','rsrp','rsrq','latency','sinr')}
FROM k, m WHERE d > md - INTERVAL 30 DAY GROUP BY enodeb, d""")

# BSS mobile: e5er 3 chhour
save("client_bss_monthly", f"""
WITH b AS (SELECT *, strptime(month, '%Y%m') AS d FROM {src('bss/bss_mobile_2026')}),
m AS (SELECT max(d) AS md FROM b)
SELECT msisdn AS customer_id, d AS date, site AS site_id, localisation AS governorate,
  CAST(NULL AS VARCHAR) AS delegation, offer_name, type_offre AS offer_type,
  contract_status AS status, CAST(NULL AS TIMESTAMP) AS activation_date,
  {num('life_time')} AS lifetime_days, {num('usage_voix')} AS voice_minutes,
  {num('total_usage_data')} AS data_volume_gb, {num('outgoing_messages')} AS sms_count,
  {num('total_recharge')} AS topup_amount, {num('revenu_total')} AS arpu,
  coalesce({num('total_sos')},0) > 0 AS sos_credit_used,
  {num('total_sos')} AS sos_credit_amount, {nulls('session_count','topup_count')}
FROM b, m WHERE d > md - INTERVAL 3 MONTH""")

save("reclamations_monthly", f"""
SELECT msisdn AS customer_id, strptime(mois_crm, '%Y%m') AS date,
  TRY_CAST(creation_date AS TIMESTAMP) AS complaint_date, type_reclamation AS reason,
  typologie AS typology, type_reclamation AS family, CAST(NULL AS BOOLEAN) AS resolved
FROM {src('reclamations/reclamations_mobile_2026')}""")

# SmartCare voix: client x jour, e5er 7 jours
cols = ['page_load_time','browsing_success_rate','browsing_throughput','video_start_time',
        'rebuffer_ratio','resolution_quality','video_throughput','maxbox_startup_time',
        'freeze_ratio','bitrate','availability','mos']
save("smartcare_daily", f"""
WITH s AS (SELECT *, date_trunc('day', TRY_CAST(start_time AS TIMESTAMP)) AS d
           FROM {src('smartcare/smartcare_voix_cdr')}),
m AS (SELECT max(d) AS md FROM s)
SELECT msisdn AS customer_id, d AS date, 'voice' AS service, count(*) AS eligible_events,
  avg({num('alerting_time_ms')})/1000 AS call_setup_time,
  100.0*avg(CASE WHEN wireless_drop_time_ms IS NOT NULL THEN 1 ELSE 0 END) AS call_drop_rate,
  {nulls(*cols)}
FROM s, m WHERE d > md - INTERVAL 7 DAY GROUP BY msisdn, d""")

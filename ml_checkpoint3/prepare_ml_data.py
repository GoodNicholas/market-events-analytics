from pathlib import Path
import json,sys,os
import duckdb,numpy as np,pandas as pd
ROOT=Path(os.environ.get('MEA_PROJECT_ROOT', '.')).resolve();OUT=ROOT/'ml_checkpoint3';OUT.mkdir(exist_ok=True)
c=duckdb.connect();c.execute("SET threads=2; SET memory_limit='6GB'")
def files(layer):
 return [str(f) for y in range(2015,2026) for f in (ROOT/'data/lake'/layer/f'year={y}').rglob('*.parquet')]
def read(layer):
 return c.read_parquet(files(layer),union_by_name=True)
read('quotes').create_view('q')
print('Reading daily prices',flush=True)
p=c.execute("""select instrument_id,trade_date,open,high,low,close,volume,value from q
 where source='moex_iss' and instrument_id like 'MOEX:%' and bar='1d'
 and trade_date between '2015-01-01' and '2025-06-30'""").df()
print('PRICE',p.shape,flush=True)
if not len(p):
 print(c.execute("select bar,source,count(*) from q where instrument_id like 'MOEX:%' group by 1,2").fetchall());sys.exit(1)
assert not p.duplicated(['instrument_id','trade_date']).any()
p.to_parquet(OUT/'prices_daily.parquet',index=False)
read('events_v2').create_view('e')
print('Reading relevant events',flush=True)
e=c.execute("""select event_id,cluster_id,canonical_doc_id,entity_id instrument_id,event_type,
 sentiment,published_at,bar_precision,source_class,novelty from e
 where entity_id like 'MOEX:%' and relevance_v2=100
 and published_at >= '2015-01-01' and published_at < '2025-07-01'""").df()
assert not e.event_id.duplicated().any()
ids=e[['canonical_doc_id']].drop_duplicates();c.register('wanted',ids)
read('docs').create_view('d')
print('Reading selected headlines',flush=True)
d=c.execute("""select d.doc_id,d.title,d.source,d.lang,d.published_precision,d.date_suspect,d.lang_suspect
 from d join wanted on d.doc_id=wanted.canonical_doc_id""").df()
assert not d.doc_id.duplicated().any()
e=e.merge(d,left_on='canonical_doc_id',right_on='doc_id',validate='many_to_one')
e=e.loc[~e.date_suspect.fillna(True)&~e.lang_suspect.fillna(True)&e.lang.eq('ru')].copy()
e.to_parquet(OUT/'events.parquet',index=False)
print('EVENTS',e.shape,flush=True)
print('Saved sources',flush=True)

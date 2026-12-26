"""Expose the limits of archive and measurement scopes explicitly."""
import duckdb
d=duckdb.connect('study.duckdb')
d.execute('create schema if not exists aligned')
d.execute("""create or replace view aligned.llm as select version,model,org,date,P,active,scale,F,method,confidence,mean_score,se,mode,op_only,source_file,record,run_id from frontier.evaluation e cross join lateral (select case when regexp_matches(version,'_(none|low|medium|high|xhigh|max)$') then regexp_extract(version,'_([^_]+)$',1) else 'unspecified' end as mode) where date between '2024-01-01' and '2026-12-25' and P>=3e10 and valid_cost and source_file='gpqa_diamond.csv' and mean_score between 0 and 1""")
d.execute("""create or replace view aligned.control as """+" union all ".join([f"""select {v} as experiment,r.job,r.kind,r.h,r.lr,r.i,r.j,r.seed,r.mm,r.P,r.hit,r.logcost,g.step,g.F_matrix,g.bits,g.error from analysis.e{v}_runs r join experiments.e{v}_grid g using(job)""" for v in [29,30,32]]))
d.execute("""create or replace view aligned.history as select track,domain,benchmark,metric_name,metric_better,metric_value,model_name,year,c_train_flops,c_train_method,quality_grade,notes,case when metric_name='milestone_indicator' then 'milestone' when c_train_flops is null or c_train_flops<=0 then 'no_positive_cost' when metric_value is null then 'missing_score' else 'requires_protocol_review' end as status from atg.unified_1950_2026_obs""")
d.execute("""create or replace view aligned.archive_review as select s.job,r.run_id,r.status,r.source_sha,c.path,r.attempt,s.protocol,decode(a.content) as spec, count(*) over(partition by s.protocol,s.job) as copies from archive.run r join archive.slot s using(source_sha,run_id) join registry.sqlite_coverage c on c.sha256=r.source_sha and c.relation='archive.run' left join archive.content a on a.sha256=r.manifest""")
for k in ['llm','control','history','archive_review']:print(k,d.execute('select count(*) from aligned.'+k).fetchall())
d.close()

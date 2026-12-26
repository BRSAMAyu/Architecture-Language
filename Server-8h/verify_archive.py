"""Offline checks on the proposed archive schema. Uses in-memory mock data."""
import sqlite3
from pathlib import Path
db=sqlite3.connect(':memory:')
db.executescript(Path(__file__).with_name('archive.sql').read_text())
x,y='a'*64,'b'*64
def fails(q,args):
    try:db.execute(q,args)
    except sqlite3.IntegrityError:return
    raise AssertionError(q)
b="insert into blob(sha256,path,nbytes,verified_at) values(?,?,0,'t')"
db.execute(b,(x,'object'))
q="insert into run(run_id,manifest,status,created_at) values(?,?,'ready','t')"
fails(q,(x,y));db.execute(q,(x,x));fails(q,(x,x))
def lease():
    return db.execute("update run set status='leased',lease_owner='g0',lease_until='t2' where run_id=? and status in ('ready','paused')",(x,)).rowcount
assert lease()==1 and lease()==0
q="insert into event values(?,?,?,?,?,?,?)"
db.execute(q,(x,1,123,32,32,x,x))
fails(q,(x,2,122,64,53,x,x))
fails("update run set status='paused' where run_id=?",(x,))
db.execute("insert into snapshot values(?,1,?,?,'checkpoint')",(x,x,x))
db.execute("update run set status='paused' where run_id=?",(x,));assert lease()==1
db.execute("update run set status='sealed' where run_id=?",(x,));assert lease()==0
fails("update run set status='ready' where run_id=?",(x,))
q="insert into evaluation values(?,1,?,'test',?,?,?,5)"
db.execute(q,(x,x,'A',x,x));db.execute(q,(x,x,'B',x,x));fails(q,(x,x,'A',x,x))
assert not list(db.execute('pragma foreign_key_check'))
print('OK: identity, single claim, monotone events, pause, resume, seal, separate evaluations')

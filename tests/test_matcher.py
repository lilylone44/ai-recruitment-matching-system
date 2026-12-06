from src.matcher import rank,match_skills
from run_demo import load,evaluate
import pytest

def test_aliases_and_boundaries():
    assert match_skills('ReactJS HTML5 PostgreSQL',['react','html','sql'])==['react','html','sql']
    assert match_skills('adjustment',['git','js'])==[]

def test_score_bounds_and_sort():
    jobs,rows=load();out=rank(jobs[0],rows)
    assert len(out)==len(rows)
    assert all(0<=r['hybrid']<=1 and 0<=r['tfidf']<=1 for r in out)
    assert all(a['hybrid']>=b['hybrid'] for a,b in zip(out,out[1:]))
    assert set(out[0]['matched_required'])|set(out[0]['missing_required'])==set(jobs[0]['required'])

def test_metadata_and_labels_ignored():
    jobs,rows=load();clean=[{'id':r['id'],'summary':r['summary']} for r in rows]
    extra=[dict(r, fictional_group='X', label=99) for r in clean]
    assert rank(jobs[0],clean)==rank(jobs[0],extra)

def test_invalid_weights():
    jobs,rows=load()
    with pytest.raises(ValueError):rank(jobs[0],rows,0.8,0.5)

def test_evaluation_shape():
    jobs,rows=load();data,metrics=evaluate(jobs,rows)
    assert len(data)==3 and len(metrics)==6
    assert all(0<=r['ndcg_at_5']<=1 for r in metrics)

"""Generate reproducible synthetic evaluation and offline interactive dashboard."""
import csv,json,html,time
from pathlib import Path
from statistics import mean
from sklearn.metrics import ndcg_score, average_precision_score, accuracy_score, precision_score, recall_score
from src.matcher import rank
ROOT=Path(__file__).resolve().parent

def load():
    jobs=json.loads((ROOT/'data/jobs.json').read_text())
    with (ROOT/'data/candidates.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    return jobs,rows

def evaluate(jobs,rows):
    data=[]; results=[]
    # Labels are separately stored and never passed to the ranking function.
    candidates=[{k:r[k] for k in ('id','summary')} for r in rows]
    for job in jobs:
        ranked=rank(job,candidates)
        labels={r['id']:int(r[job['id']]) for r in rows}
        y=[labels[r['id']] for r in ranked]; binary=[int(g>=2) for g in y]
        for method in ('tfidf','hybrid'):
            scores=[r[method] for r in ranked]
            order=sorted(range(len(scores)),key=lambda i:(-scores[i],ranked[i]['id']))
            top=order[:5]; pred=[int(s>=0.5) for s in scores]
            results.append({'role':job['id'],'method':method,'ndcg_at_5':float(ndcg_score([y],[scores],k=5)),
              'precision_at_5':mean(binary[i] for i in top),'average_precision':float(average_precision_score(binary,scores)),
              'accuracy_at_0_5':accuracy_score(binary,pred),'precision_at_0_5':precision_score(binary,pred,zero_division=0),
              'recall_at_0_5':recall_score(binary,pred,zero_division=0)})
        data.append({'job':job,'ranked':ranked,'labels':labels})
    return data,results

def main():
    jobs,rows=load(); data,metrics=evaluate(jobs,rows); out=ROOT/'outputs';out.mkdir(exist_ok=True)
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    report={'n_candidates':len(rows),'n_roles':len(jobs),'n_pairs':len(rows)*len(jobs),'metrics':metrics,
      'macro_average':{m:{k:mean(r[k] for r in metrics if r['method']==m) for k in metrics[0] if k not in ('role','method')} for m in ('tfidf','hybrid')}}
    # Metadata invariance checks only, not a fairness audit.
    checks=[]
    for j in jobs:
        clean=[{'id':r['id'],'summary':r['summary']} for r in rows]
        enriched=[dict(r,fictional_group='A' if i%2 else 'B',fictional_name='Example '+str(i)) for i,r in enumerate(clean)]
        checks.append(rank(j,clean)==rank(j,enriched))
    report['metadata_invariance_all_roles']=all(checks)
    (out/'evaluation.json').write_text(json.dumps(report,indent=2))
    with (out/'rankings.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['role','rank','candidate_id','hybrid','tfidf','matched_required','missing_required','synthetic_label'])
        for d in data:
            for i,r in enumerate(d['ranked'],1):w.writerow([d['job']['id'],i,r['id'],r['hybrid'],r['tfidf'],'; '.join(r['matched_required']),'; '.join(r['missing_required']),d['labels'][r['id']]])
    template=(ROOT/'src/dashboard_template.html').read_text()
    (out/'dashboard.html').write_text(template.replace('/*DATA*/null',json.dumps({'roles':data,'report':report}).replace('<','\\u003c')))
    print(json.dumps(report['macro_average'],indent=2));print('Dashboard:',out/'dashboard.html')
if __name__=='__main__': main()

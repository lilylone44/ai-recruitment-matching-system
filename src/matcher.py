"""Synthetic-only text retrieval demonstration; not a hiring decision system."""
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ALIASES = {
    'python': ['python'], 'machine learning': ['machine learning', 'predictive models', 'predictive modelling', 'classification'],
    'model evaluation': ['model evaluation','model performance','cross-validation','f1','precision and recall'],
    'sql': ['sql','postgresql'], 'scikit-learn': ['scikit-learn','sklearn'], 'git': ['git'], 'pandas': ['pandas'],
    'data analysis': ['data analysis','analysed survey','analyzed survey','exploratory data analysis'],
    'statistics': ['statistics','statistical analysis','descriptive statistics'],
    'data visualization': ['data visualization','visualizations','visual reports','charts','dashboards','tableau'],
    'power bi': ['power bi'], 'javascript':['javascript','js'], 'html':['html','html5'], 'css':['css','css3'],
    'react':['react','reactjs'], 'api integration':['api integration','rest apis','integrated an api'],
    'testing':['testing','unit testing','automated frontend tests','tested forms'],
}

def match_skills(text, skills):
    text = text.lower()
    return [skill for skill in skills if any(re.search(r'(?<!\w)' + re.escape(alias) + r'(?!\w)', text) for alias in ALIASES.get(skill,[skill]))]

def rank(job, candidates, required_weight=0.60, preferred_weight=0.15):
    """Fit TF-IDF to this demo corpus. Scores are text similarities, not probabilities."""
    if min(required_weight, preferred_weight) < 0 or required_weight + preferred_weight > 1:
        raise ValueError('Weights must be nonnegative and sum to at most 1')
    text_weight = 1 - required_weight - preferred_weight
    query = ' '.join([job['description'], *job['required'], *job['preferred']])
    docs = [query] + [c['summary'] for c in candidates]
    mat = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, stop_words='english').fit_transform(docs)
    similarity = cosine_similarity(mat[0:1],mat[1:]).ravel()
    rows=[]
    for c, sim in zip(candidates, similarity):
        req=match_skills(c['summary'],job['required']); pref=match_skills(c['summary'],job['preferred'])
        r=len(req)/max(1,len(job['required'])); p=len(pref)/max(1,len(job['preferred']))
        score=required_weight*r + preferred_weight*p + text_weight*float(sim)
        rows.append({'id':c['id'],'summary':c['summary'],'tfidf':float(sim),'required_coverage':r,'preferred_coverage':p,'hybrid':score,
                     'matched_required':req,'missing_required':[s for s in job['required'] if s not in req], 'matched_preferred':pref})
    return sorted(rows,key=lambda row:(-row['hybrid'],row['id']))

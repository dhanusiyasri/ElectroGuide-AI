"""Fixed page-labelled retrieval benchmark. Run from project root."""
import csv, json, sys, time, statistics, random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from retrieval import Retriever
QUESTIONS=[('What distinguishes electrical power from energy, and what does one watt represent?', 'dc', [39]),
 ('What does electrical resistance measure and what is its unit?', 'dc', [47]),
 ('What is the purpose of the third terminal on a potentiometer?', 'dc', [92]),
 ('Why can superposition be used to find currents but not directly to find power?', 'dc', [177]),
 ('How are the Norton equivalent current and resistance determined?', 'dc', [187]),
 ('How does nodal analysis use current balance to determine node voltages?', 'dc', [215]),
 ('How are charge, voltage and capacitance related?', 'dc', [261]),
 ('How does the right-hand rule determine magnetic field direction around a wire?', 'dc', [295]),
 ('How does the second diode approximation differ from the ideal switch approximation?', 'semi', [39]),
 ('Why might a clipper circuit be used to protect another circuit?', 'semi', [80]),
 ('How does a positive clamper shift an AC waveform?', 'semi', [83]),
 ('What circuit elements are used in the simplified Ebers-Moll model?', 'semi', [101]),
 ('Why can deliberately saturating a BJT reduce sensitivity to beta variations?', 'semi', [106]),
 ('What are the gain and impedance characteristics of an emitter follower?', 'semi', [175]),
 ('How do fins on a transistor heat sink improve heat dissipation?', 'semi', [220])]
MODES=['vector','hybrid','advanced']
def run():
    engine=Retriever()
    out=ROOT/'evaluation'/'holdout_experiment'; out.mkdir(parents=True,exist_ok=True)
    available={(c['document_id'],int(c['pdf_page'])) for c in engine.chunks}
    for q,doc,pages in QUESTIONS:
        if not all((doc,p) in available for p in pages): raise ValueError(f'Expected page missing: {q}')
    (out/'questions.json').write_text(json.dumps([{'id':i,'question':q,'document_id':d,'expected_pages':p} for i,(q,d,p) in enumerate(QUESTIONS,1)],ensure_ascii=False,indent=2),encoding='utf-8')
    for mode in MODES: engine.search('What is electrical resistance?',mode=mode,top_k=5)
    details=[]; rng=random.Random(42)
    for i,(q,doc,pages) in enumerate(QUESTIONS,1):
        order=MODES.copy(); rng.shuffle(order)
        for mode in order:
            start=time.perf_counter(); hits=engine.search(q,mode=mode,top_k=5); elapsed=time.perf_counter()-start
            rank=next((j for j,h in enumerate(hits,1) if h['document_id']==doc and int(h['pdf_page']) in pages),0)
            details.append({'id':i,'question':q,'mode':mode,'expected_document':doc,'expected_pages':','.join(map(str,pages)),'retrieved_pages':'; '.join(f"{h['document_id']}:{h['pdf_page']}" for h in hits),'first_correct_rank':rank,'hit_at_5':int(rank>0),'hit_at_1':int(rank==1),'reciprocal_rank':1/rank if rank else 0,'latency_seconds':elapsed})
            print(f'{i:02d}/15 {mode:8s} rank={rank or "miss"} {elapsed:.3f}s',flush=True)
    summary=[]
    for mode in MODES:
        rows=[r for r in details if r['mode']==mode]; n=len(rows); times=sorted(r['latency_seconds'] for r in rows); idx=.95*(n-1); lo=int(idx); p95=times[lo]+(idx-lo)*(times[min(lo+1,n-1)]-times[lo])
        summary.append({'Mode':mode,'Questions':n,'Hits@5':sum(r['hit_at_5'] for r in rows),'Hit Rate@5 (%)':round(100*statistics.mean(r['hit_at_5'] for r in rows),2),'Hit Rate@1 (%)':round(100*statistics.mean(r['hit_at_1'] for r in rows),2),'MRR@5':round(statistics.mean(r['reciprocal_rank'] for r in rows),4),'Mean latency (s)':round(statistics.mean(times),4),'Median latency (s)':round(statistics.median(times),4),'P95 latency (s)':round(p95,4)})
    for name,rows in [('per_question.csv',details),('results.csv',summary)]:
        with (out/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(summary,indent=2)); print('Saved evaluation/holdout_experiment/results.csv and per_question.csv')
if __name__=='__main__': run()

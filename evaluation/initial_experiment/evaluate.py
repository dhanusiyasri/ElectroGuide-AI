"""Fixed page-labelled retrieval benchmark. Run from project root."""
import csv, json, sys, time, statistics, random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from retrieval import Retriever
QUESTIONS=[
('How are voltage, current and resistance related by Ohm’s law?', 'dc',[78,79]),
('What happens to total resistance when resistors are connected in series?', 'dc',[77]),
('What quantity is shared by all branches of a parallel circuit?', 'dc',[111]),
('How does Kirchhoff’s current law balance currents at a node?', 'dc',[115]),
('What does Kirchhoff’s voltage law say about a closed loop?', 'dc',[82]),
('How can a linear two-terminal DC network be replaced by a voltage source and resistance?', 'dc',[181]),
('How is the RC charging time constant defined?', 'dc',[275]),
('What is the formula for capacitor voltage during ideal RC charging?', 'dc',[276]),
('How do inductance and resistance determine the RL time constant?', 'dc',[308]),
('How do donor and acceptor impurities create N-type and P-type semiconductor material?', 'semi',[24]),
('What happens to the depletion region and current under forward and reverse bias?', 'semi',[31,32]),
('Why is a Zener diode operated in reverse breakdown?', 'semi',[47]),
('How does a half-wave rectifier respond to positive and negative input half cycles?', 'semi',[64]),
('How does full-wave rectification make use of the negative half cycle?', 'semi',[72]),
('What do the intercepts of a BJT DC load line represent?', 'semi',[105]),
]
MODES=['vector','hybrid','advanced']
def run():
    engine=Retriever()
    out=ROOT/'evaluation'; out.mkdir(exist_ok=True)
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
    print(json.dumps(summary,indent=2)); print('Saved evaluation/results.csv and per_question.csv')
if __name__=='__main__': run()

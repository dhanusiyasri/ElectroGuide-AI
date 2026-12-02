"""Combine the local calculator with the existing grounded RAG pipeline."""
import argparse
from calculator import from_question
from rag_pipeline import RAGPipeline

class NumericalAssistant:
    def __init__(self, rag=None):
        self.rag=rag
    def answer(self, question):
        try:
            calc=from_question(question)
        except (ValueError, ArithmeticError) as exc:
            return {'status':'clarification','answer':str(exc),'sources':[],'calculation_verified':False}
        if calc is not None:
            sources=[dict(s,source_id=f'C{i}',quotes=[]) for i,s in enumerate(calc['sources'],1)]
            text='Formula: '+calc['formula']+'\n\nGiven (SI): '+', '.join(f'{k} = {v}' for k,v in calc['inputs_si'].items())+'\n\nResult: '+format(calc['result'],'.10g')+' '+calc['unit']+' '+ ' '.join('['+s['source_id']+']' for s in sources)
            text+='\n\nAssumes the simple ideal circuit described by the selected formula.'
            return {'status':'answered','answer':text,'sources':sources,'calculation':calc,'calculation_verified':True}
        if self.rag is None: self.rag=RAGPipeline()
        return self.rag.answer(question)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--query',required=True); args=p.parse_args()
    r=NumericalAssistant().answer(args.query)
    print('STATUS:',r['status']); print(r['answer']); print('Calculation verified:',r.get('calculation_verified',False))
    for s in r.get('sources',[]): print(f"[{s['source_id']}] {s['title']} | PDF page {s['pdf_page']}")

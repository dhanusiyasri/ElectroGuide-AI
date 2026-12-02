"""ElectroGuide AI — local Streamlit interface for the existing backend."""
from pathlib import Path
import sys, json, threading, time
import streamlit as st
import pymupdf
import plotly.graph_objects as go
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from calculator import FORMULAS, calculate, DC, SEMI
from numerical_assistant import NumericalAssistant
from retrieval import Retriever
from rag_pipeline import RAGPipeline

st.set_page_config(page_title='ElectroGuide AI', page_icon='⚡', layout='wide')
BOOKS = {DC: 'Fiore_DC_Electrical_Circuit_Analysis.pdf', SEMI: 'Fiore_Semiconductor_Devices.pdf'}
LABELS = dict(zip(FORMULAS, ['Ohm’s law — current','Ohm’s law — voltage','Ohm’s law — resistance','Electrical power','Resistor power','Series resistance','Parallel resistance','Voltage divider','Loaded voltage divider','RC time constant','RC charging voltage','RC discharging voltage','Capacitor charge','Capacitor energy','RL time constant','Kirchhoff current balance','Kirchhoff voltage balance','LED series resistor','BJT collector current']))
DEFAULTS = {'V':'12 V','R':'4 ohm','I':'3 A','R1':'2 kohm','R2':'4 kohm','RL':'4 kohm','C':'100 uF','L':'10 mH','t':'1 s','Vs':'5 V','Vf':'2 V','beta':'100','Ib':'20 uA','Iin':'9 mA','I1':'2 mA','I2':'3 mA','Vsource':'15 V','V1':'4 V','V2':'6 V'}
@st.cache_resource
def backend():
    return NumericalAssistant(), threading.RLock()

@st.cache_data(max_entries=32, show_spinner=False)
def page_image(title, page):
    with pymupdf.open(ROOT / 'data' / 'textbooks' / BOOKS[title]) as doc:
        if not 1 <= page <= len(doc): raise ValueError('Invalid PDF page')
        return doc[page-1].get_pixmap(matrix=pymupdf.Matrix(1.5,1.5), alpha=False).tobytes('png')

def sources(items, key):
    for i, s in enumerate(items):
        title, page = s['title'], int(s['pdf_page'])
        with st.expander(f"{s.get('source_id','C'+str(i+1))} · {title} · PDF page {page}"):
            for quote in s.get('quotes', []): st.text(quote)
            if not s.get('quotes'): st.caption('Formula reference from the calculator registry.')
            if st.checkbox('Show original textbook page', key=f'{key}-{i}'):
                try: st.image(page_image(title,page))
                except Exception: st.warning('Page preview unavailable. Check the local textbook files.')

def show_answer(result, key):
    status=result.get('status')
    if status=='answered': st.markdown(result['answer'])
    elif status=='error': st.error(result['answer'])
    else: st.warning(result['answer'])
    if result.get('calculation_verified') and result.get('calculation'):
        c=result['calculation']; st.metric('SymPy computed result',f"{c['result']:.8g} {c['unit']}")
        st.caption('Computed using an allowlisted ideal-circuit formula and exact arithmetic; not a physical simulation.')
    if result.get('sources'):
        st.markdown('**Textbook evidence**'); sources(result['sources'],key)
    if 'elapsed' in result: st.caption(f"Response time: {result['elapsed']:.2f} s")

with st.sidebar:
    st.title('⚡ ElectroGuide AI')
    st.caption('Evidence-grounded electronics learning')
    view=st.radio('Workspace',['Book assistant','Circuit laboratory','Textbook library','Research evaluation'])
    st.divider()
    st.markdown('**Retrieval:** BGE + FAISS + BM25 + RRF + reranking')
    st.markdown('**Computation:** SymPy + Pint')
    st.caption('Two Fiore textbooks · local retrieval · Gemini for explanations')
    if st.button('Clear chat'): st.session_state.messages=[]

if view=='Book assistant':
    st.title('Electronics book assistant')
    st.caption('Ask a question, inspect its textbook evidence, or solve a supported numerical problem.')
    if 'messages' not in st.session_state: st.session_state.messages=[]
    examples=['Explain Ohm’s law','Explain forward and reverse bias of a PN junction diode','Calculate current through a 4 ohm resistor connected to a 12 V battery','Calculate the time constant of an RC circuit with a 10 kiloohm resistor and a 100 microfarad capacitor']
    example=st.selectbox('Try an example', ['Choose a question']+examples)
    selected=st.button('Ask example',disabled=example== 'Choose a question')
    for i,(q,r) in enumerate(st.session_state.messages):
        with st.chat_message('user'): st.write(q)
        with st.chat_message('assistant'): show_answer(r,f'chat-{i}')
    q=st.chat_input('Ask an electronics question')
    if selected: q=example
    if q:
        with st.chat_message('user'): st.write(q)
        with st.chat_message('assistant'):
            try:
                with st.spinner('Retrieving evidence or computing the result…'):
                    a,lock=backend(); start=time.perf_counter()
                    with lock: r=a.answer(q)
                    r['elapsed']=time.perf_counter()-start
            except Exception as exc:
                r={'status':'error','answer':f'Processing failed ({type(exc).__name__}). Check inputs, local files and API configuration.','sources':[]}
            show_answer(r,f'chat-{len(st.session_state.messages)}')
        st.session_state.messages.append((q,r))
    st.caption('Questions are processed independently. For complex or ambiguous numerical problems, use explicit formula inputs in the circuit laboratory.')

elif view=='Circuit laboratory':
    st.title('Interactive circuit laboratory')
    st.caption('Choose an ideal circuit formula, enter values with units, and inspect the computed result.')
    name=st.selectbox('Calculation',list(FORMULAS),format_func=lambda x: LABELS[x])
    formula, units, _, _, _=FORMULAS[name]
    st.code(formula,language=None)
    cols=st.columns(2); values={}
    for i,(k,u) in enumerate(units.items()):
        default=DEFAULTS.get(k,'1 '+u)
        if name in ('rc','charge_voltage','discharge_voltage') and k=='R': default='10 kohm'
        values[k]=cols[i%2].text_input(f'{k} ({u})',default,key=f'lab-{name}-{k}')
    try:
        c=calculate(name,values)
        st.metric('Calculated result',f"{c['result']:.8g} {c['unit']}")
        st.write('SI inputs:',c['inputs_si']); st.write('Exact result:',c['exact'])
        st.caption('SymPy computation consistency check passed. Assumes the selected ideal circuit model.')
        if name in ('rc','charge_voltage','discharge_voltage'):
            from calculator import quantity
            tau=float(quantity(values['R'],'ohm')*quantity(values['C'],'farad'))
            v=float(quantity(values.get('V','5 V'),'volt')); t=np.linspace(0,5*tau,201)
            fig=go.Figure(); fig.add_scatter(x=t,y=v*(1-np.exp(-t/tau)),name='Charging'); fig.add_scatter(x=t,y=v*np.exp(-t/tau),name='Discharging'); fig.add_vline(x=tau,line_dash='dash',line_color="#94A3B8",
line_width=2); fig.update_layout(template="plotly_dark",
plot_bgcolor="#0B1120",
paper_bgcolor="#0B1120",
font=dict(color="#F1F5F9"),xaxis_title='Time (s)',yaxis_title='Capacitor voltage (V)',title='Ideal RC transient response')
            st.plotly_chart(fig); st.caption('Graph uses the same ideal RC equations; for time constant mode, illustrative supply voltage is 5 V.')
        sources(c['sources'],'lab-'+name)
    except Exception as exc:
        st.warning(f'Check input values and units ({type(exc).__name__}).')

elif view=='Textbook library':
    st.title('Textbook library')
    title=st.selectbox('Textbook',list(BOOKS))
    try:
        with pymupdf.open(ROOT/'data'/'textbooks'/BOOKS[title]) as doc: count=len(doc)
        page=st.number_input('PDF page (1-based)',min_value=1,max_value=count,value=1,step=1,key=title)
        st.image(page_image(title,int(page)))
        st.caption('James M. Fiore · original textbook page')
    except Exception: st.error('Local textbook unavailable.')
else:
    from research_dashboard import render_research_dashboard

    render_research_dashboard(ROOT)
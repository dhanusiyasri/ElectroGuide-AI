"""Read-only dashboard for the three saved retrieval experiments."""
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px


def render_research_dashboard(root):
    st.title('Research evaluation')
    st.caption('Measured retrieval performance · identical questions within each experiment')
    base = Path(root) / 'evaluation'
    experiments = {'Initial development': 'initial_experiment',
                   'Optimized development': 'optimized_experiment',
                   'Independent holdout': 'holdout_experiment'}
    frames = []
    for label, folder in experiments.items():
        path = base / folder / 'results.csv'
        if path.exists():
            frame = pd.read_csv(path)
            frame['Experiment'] = label
            frames.append(frame)
    if not frames:
        st.info('No saved experimental results found.')
        return
    combined = pd.concat(frames, ignore_index=True)
    available = combined['Experiment'].unique().tolist()
    selected = st.selectbox('Experiment', available, index=len(available)-1)
    data = combined[combined['Experiment'] == selected].copy()
    advanced = data[data['Mode'] == 'advanced']
    if not advanced.empty:
        row = advanced.iloc[0]
        cols = st.columns(3)
        cols[0].metric('Advanced Hit Rate@5', f"{row['Hit Rate@5 (%)']:.2f}%")
        cols[1].metric('Advanced MRR@5', f"{row['MRR@5']:.4f}")
        cols[2].metric('Advanced mean retrieval', f"{row['Mean latency (s)']*1000:.1f} ms")
    palette = ['#38BDF8', '#F59E0B', '#34D399']
    def chart(frame, x, y, color, title, limit=None):
        fig = px.bar(frame, x=x, y=y, color=color, barmode='group', title=title,
                     color_discrete_sequence=palette, text_auto='.2f')
        fig.update_layout(template='plotly_dark', paper_bgcolor='#0B1120', plot_bgcolor='#0B1120', legend_title_text='')
        fig.update_yaxes(gridcolor='#334155', range=limit)
        st.plotly_chart(fig, use_container_width=True)
    chart(combined, 'Experiment', 'Hit Rate@5 (%)', 'Mode', 'Top-5 retrieval across experiments', [0,112])
    left,right = st.columns(2)
    with left: chart(data,'Mode','Hit Rate@1 (%)','Mode','First-result hit rate',[0,112])
    with right: chart(data,'Mode','MRR@5','Mode','Mean reciprocal rank',[0,1.12])
    data['Mean retrieval (ms)'] = data['Mean latency (s)']*1000
    chart(data,'Mode','Mean retrieval (ms)','Mode','Mean retrieval latency (ms)')
    st.dataframe(data.drop(columns=['Experiment']), use_container_width=True, hide_index=True)
    folder = base / experiments[selected]
    detail = folder / 'per_question.csv'
    if detail.exists():
        details = pd.read_csv(detail)
        misses = details[details['hit_at_5'] == 0]
        st.subheader('Failure analysis')
        if misses.empty: st.success('No labelled supporting-page misses in this experiment.')
        else: st.dataframe(misses[['id','mode','expected_pages','retrieved_pages']], hide_index=True, use_container_width=True)
        st.download_button('Download per-question results', detail.read_bytes(), 'per_question.csv', 'text/csv')
    st.download_button('Download summary results', (folder/'results.csv').read_bytes(), 'results.csv', 'text/csv')
    st.caption('Development results were used for tuning; the holdout was not. Hit rate measures retrieval of labelled PDF pages, not chatbot answer accuracy. Latency excludes LLM generation. Small, textbook-derived benchmarks do not establish general performance.')

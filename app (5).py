from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
RED, GRAY, DARK = '#CC0000', '#A6A6A6', '#333333'
DAYS = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
LABELS = {'category':'Content category','duration_sec':'Duration (seconds)','title_length':'Title length (characters)','thumbnail_face':'Face in thumbnail','upload_hour':'Upload hour (0–23)','upload_day':'Upload day','tags_count':'Number of tags','description_length':'Description length (characters)','subscriber_count':'Subscriber count'}
MODELS = {'Content-only (8 features)':'content_only','Full / channel-aware (9 features)':'full'}

st.set_page_config(page_title='ViralIQ | YouTube Content Strategy', page_icon='▶️', layout='wide')

@st.cache_data
def read_csv(name, index=False):
    return pd.read_csv(ROOT / name, index_col=0 if index else None)

@st.cache_resource
def load_models():
    config = json.loads((ROOT/'model_config.json').read_text())
    models = {k:joblib.load(ROOT/f'{k}_model.joblib') for k in ('full','content_only')}
    return config, models

try:
    df = read_csv('viral_videos.csv')
    config, models = load_models()
    final = read_csv('final_test_results.csv', True)
except Exception as exc:
    st.error('Unable to load the dataset or saved models. Check the deployment files and requirements (especially scikit-learn 1.6.1).')
    st.code(str(exc)); st.stop()

st.sidebar.markdown('<h1 style="color:#CC0000;font-size:2.1rem;margin-bottom:0">▶ ViralIQ</h1>', unsafe_allow_html=True)
st.sidebar.caption('YouTube content strategy • decision-support prototype')
page = st.sidebar.radio('Navigate', ['Data Explorer','Virality Predictor','Strategy Simulator','Model Insights'])
st.sidebar.markdown('---')
st.sidebar.caption('Virality = top 20% by views in the supplied dataset, not a universal YouTube standard.')
st.title(page)
st.caption('ViralIQ — YouTube Content Strategy & Virality Predictor')


def chart(fig):
    fig.update_layout(margin=dict(l=15,r=15,t=45,b=15), font=dict(size=13), legend_title_text='', template='plotly_white')
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})


def rate_table(data, field):
    a = data.groupby(field, observed=True)['viral'].agg(['mean','size']).reset_index()
    return a.rename(columns={'mean':'Viral rate','size':'Videos'})


def rate_chart(data, field, title, order=None):
    a = rate_table(data, field)
    if field == 'category':
        a = a.sort_values('Viral rate', ascending=True)
        fig = px.bar(a, x='Viral rate', y=field, orientation='h', hover_data=['Videos'], title=title, color_discrete_sequence=[RED], labels={field:LABELS[field]})
        fig.update_xaxes(tickformat='.0%', range=[0,1])
        fig.update_yaxes(categoryorder='array', categoryarray=a[field].tolist())
        fig.update_layout(height=450)
        chart(fig)
        return
    fig = px.bar(a, x=field, y='Viral rate', hover_data=['Videos'], title=title, color_discrete_sequence=[RED], category_orders={field:order} if order else None, labels={field:LABELS[field]})
    fig.update_yaxes(tickformat='.0%', range=[0,1])
    chart(fig)


def limitations(key):
    if key == 'full':
        st.warning('Conditional estimate: subscriber-count collection timing is unknown. Use only if the count is available before publishing; retrospective leakage may inflate performance.')
    else:
        st.info('Content-only estimates avoid the subscriber timing concern, but have limited predictive discrimination (see Model Insights).')
    st.caption('Dataset provenance is unverified. Scores are not externally validated or formally calibrated; scenario changes are associations, not causal effects.')


def inputs(prefix, key, shared=None, initial=None):
    out = {}; initial = initial or {}
    for f in config[f'{key}_features']:
        if f == 'subscriber_count' and shared is not None:
            out[f] = shared; st.caption(f'Shared subscribers: {shared:,}'); continue
        label = LABELS[f]
        if f in ('category','upload_day'):
            options = sorted(df[f].unique().tolist()) if f == 'category' else [d for d in DAYS if d in set(df[f])]
            default = initial.get(f, df[f].mode().iloc[0]); out[f] = st.selectbox(label, options, index=options.index(default), key=f'{prefix}_{f}')
        elif f == 'duration_sec':
            lo, hi = int(df[f].min()), int(df[f].max())
            default = int(initial.get(f, df[f].median()))
            minutes = st.number_input('Duration (minutes)', min_value=lo/60, max_value=hi/60, value=default/60, step=0.5, format='%.2f', key=f'{prefix}_{f}_minutes')
            out[f] = max(lo, min(hi, round(minutes*60)))
        elif f == 'thumbnail_face':
            out[f] = int(st.checkbox(label, value=bool(initial.get(f,df[f].mode().iloc[0])), key=f'{prefix}_{f}'))
        else:
            lo,hi = int(df[f].min()),int(df[f].max())
            default = int(initial.get(f,df[f].median()))
            out[f] = int(st.number_input(label, min_value=lo, max_value=hi, value=default, step=1, key=f'{prefix}_{f}'))
    return out


def predict(key, values):
    features = config[f'{key}_features']
    row = pd.DataFrame([values], columns=features)
    if row.isna().any().any(): raise ValueError('Missing predictor input')
    p = float(models[key].predict_proba(row)[0,1]); threshold = config[f'{key}_threshold']
    return p, threshold, 'Above threshold' if p >= threshold else 'Below threshold'


def prediction_card(key, values):
    p,t,label = predict(key,values)
    st.metric('Model-estimated viral probability', f'{p:.1%}')
    st.markdown(f'<div role="progressbar" aria-label="Model-estimated viral probability" aria-valuenow="{p*100:.1f}" aria-valuemin="0" aria-valuemax="100" style="background:#e8e8e8;height:12px;border-radius:6px;overflow:hidden;margin:8px 0 16px"><div style="background:{RED};width:{p*100:.4f}%;height:100%"></div></div>', unsafe_allow_html=True)
    st.write(f'**{label}** · classification cutoff {t:.0%}')
    st.caption('A cutoff is a decision rule, not a guarantee of success.')
    return p,t,label

if page == 'Data Explorer':
    st.write('Explore historical patterns before evaluating a planned video. All charts reflect the filters below.')
    a,b = st.columns(2)
    categories = sorted(df.category.unique())
    chosen = a.multiselect('Content categories', categories, default=categories)
    statuses = b.multiselect('Historical viral status', ['Nonviral','Viral'], default=['Nonviral','Viral'])
    data = df[df.category.isin(chosen) & df.viral.isin([int(x=='Viral') for x in statuses])].copy()
    if data.empty: st.warning('No matching videos. Select at least one category and status.'); st.stop()
    c1,c2,c3 = st.columns(3)
    c1.metric('Videos',f'{len(data):,}'); c2.metric('Historical viral rate',f'{data.viral.mean():.1%}'); c3.metric('Categories',data.category.nunique())
    data['Status'] = data.viral.map({0:'Nonviral',1:'Viral'})
    a,b=st.columns(2)
    with a:
        chart(px.pie(data, names='Status', title='Historical viral status', hole=.55, color='Status', color_discrete_map={'Viral':RED,'Nonviral':GRAY}))
    with b: rate_chart(data,'category','Viral rate by content category')
    a,b=st.columns(2)
    with a:
        data['Duration (minutes)']=data.duration_sec/60
        chart(px.box(data,x='Status',y='Duration (minutes)',color='Status',color_discrete_map={'Viral':RED,'Nonviral':GRAY},title='Duration by viral status'))
    with b:
        data['Log10(subscribers + 1)']=np.log10(data.subscriber_count+1)
        chart(px.box(data,x='Status',y='Log10(subscribers + 1)',color='Status',color_discrete_map={'Viral':RED,'Nonviral':GRAY},title='Channel size by viral status'))
    a,b=st.columns(2)
    with a: rate_chart(data,'upload_day','Viral rate by day',DAYS)
    with b: rate_chart(data,'upload_hour','Viral rate by hour',list(range(24)))
    rate_chart(data.assign(thumbnail_face=data.thumbnail_face.map({0:'No face',1:'Face'})), 'thumbnail_face','Viral rate by thumbnail face',['No face','Face'])
    rates=rate_table(data,'category').sort_values('Viral rate',ascending=False)
    top=rates.iloc[0]
    st.info(f"Within the selected records, {top['category']} has the highest observed viral rate ({top['Viral rate']:.1%}, {int(top['Videos']):,} videos). This is descriptive, not causal; small groups may be unstable.")
    if len(statuses)<2: st.warning('Filtering to one outcome makes viral-rate comparisons mechanically 0% or 100%. Include both outcomes for meaningful comparisons.')
    st.caption('Historical dataset only; no live YouTube data. Subscriber timing and dataset origin are unverified.')

elif page == 'Virality Predictor':
    key=MODELS[st.radio('Prediction model',list(MODELS),horizontal=True)]
    limitations(key)
    left,right=st.columns([1,1])
    with left:
        st.subheader('Planned video')
        values=inputs('pred_'+key,key)
    with right:
        st.subheader('Estimated potential')
        p,t,label=prediction_card(key,values)
        group=df[df.category==values['category']]
        st.metric('Historical category viral rate',f'{group.viral.mean():.1%}')
        st.metric('Overall historical viral rate',f'{df.viral.mean():.1%}')
        st.caption(f"Category benchmark uses {len(group):,} historical videos; not adjusted for other inputs.")
        st.write('Use this estimate to compare ideas, not as a publishing decision by itself. A below-threshold result does not rule out success.')

elif page == 'Strategy Simulator':
    st.write('Compare two planned videos using the same model. Change one characteristic at a time to explore model sensitivity.')
    key=MODELS[st.radio('Comparison model',list(MODELS),horizontal=True,key='simmodel')]
    limitations(key)
    shared=None
    if key=='full' and st.checkbox('Hold subscriber count constant',value=True):
        shared=int(st.number_input('Shared subscriber count',min_value=int(df.subscriber_count.min()),max_value=int(df.subscriber_count.max()),value=int(df.subscriber_count.median()),step=1))
    a,b=st.columns(2)
    with a:
        st.subheader('Scenario A'); va=inputs('a_'+key,key,shared); pa,ta,la=prediction_card(key,va)
    with b:
        st.subheader('Scenario B'); vb=inputs('b_'+key,key,shared); pb,tb,lb=prediction_card(key,vb)
    st.metric('Difference (B − A)',f'{(pb-pa)*100:+.2f} percentage points')
    def display_value(k, v):
        if k == 'thumbnail_face': return 'Yes' if v else 'No'
        if k == 'duration_sec': return f'{v/60:.2f}'
        if k == 'subscriber_count': return f'{v:,}'
        return str(v)
    comparison=pd.DataFrame({'Characteristic':['Duration (minutes)' if k=='duration_sec' else LABELS[k] for k in va], 'Scenario A':[display_value(k, va[k]) for k in va], 'Scenario B':[display_value(k, vb[k]) for k in va], 'Changed':['Yes' if va[k]!=vb[k] else 'No' for k in va]})
    st.dataframe(comparison,hide_index=True,use_container_width=True)
    if abs(pb-pa)<.005: st.info('The estimated scores are effectively similar (less than 0.5 percentage points apart).')
    else: st.info(f"Scenario {'B' if pb>pa else 'A'} has the higher model score. This does not establish that the changes cause an improvement.")

else:
    st.write('Model evaluation and evidence behind the decision-support tool.')
    c1,c2=st.columns(2)
    c1.metric('Full model • test ROC-AUC',f"{final.loc['Full Logistic Regression','ROC-AUC']:.4f}")
    c2.metric('Content-only • test ROC-AUC',f"{final.loc['Content-Only Logistic Regression','ROC-AUC']:.4f}")
    st.subheader('Held-out performance (2,400 videos)')
    st.dataframe(final.style.format('{:.4f}'),use_container_width=True)
    with st.expander('How to read these metrics'):
        st.markdown('**Accuracy:** share of all videos correctly classified. **Precision:** share of flagged videos that actually went viral. **Recall:** share of actual viral videos identified. **F1:** balance of precision and recall. **ROC-AUC:** ability to rank viral videos above nonviral videos (0.5 = chance, 1 = perfect).')
    st.subheader('Algorithm selection • five-fold training cross-validation')
    alg=read_csv('algorithm_comparison.csv')
    chart(px.bar(alg,x='Model',y='ROC-AUC',color='Feature Set',barmode='group',error_y='ROC-AUC SD',color_discrete_map={'Full':RED,'Content-Only':GRAY},hover_data=['Accuracy','Precision','Recall','F1']))
    st.dataframe(alg.style.format({c:'{:.4f}' for c in alg.select_dtypes('number').columns}),hide_index=True,use_container_width=True)
    st.write('Logistic Regression had the highest mean ROC-AUC in each tested feature set. CatBoost was close for the full model; the simpler model was retained. No formal significance claim is made.')
    st.subheader('Threshold optimization')
    key=MODELS[st.radio('Threshold curves',list(MODELS),horizontal=True,key='thresholdmode')]
    thresholds=read_csv(f'{key}_threshold_results.csv')
    fig=px.line(thresholds,x='Threshold',y=['Precision','Recall','F1'],color_discrete_sequence=[DARK,GRAY,RED])
    fig.add_vline(x=config[f'{key}_threshold'],line_dash='dash',line_color=RED,annotation_text='Selected cutoff')
    chart(fig)
    st.caption('Cutoffs maximize F1 on out-of-fold training predictions; the test set was not used to choose them.')
    st.dataframe(read_csv('threshold_test_comparison.csv',True).style.format('{:.4f}'),use_container_width=True)
    st.image(str(ROOT/'confusion_matrices.png'),caption='Full model test confusion matrices: default versus optimized cutoff.')
    st.subheader('Subscriber-count sensitivity • training cross-validation')
    st.dataframe(read_csv('subscriber_sensitivity.csv',True).style.format('{:.4f}'),use_container_width=True)
    st.subheader('Permutation importance • held-out test data')
    a,b=st.columns(2)
    for col,k,title in [(a,'full','Full model'),(b,'content_only','Content-only model')]:
        with col:
            imp=read_csv(f'{k}_feature_importance.csv').sort_values('Importance')
            imp['Feature']=imp.Feature.map(LABELS)
            chart(px.bar(imp,x='Importance',y='Feature',orientation='h',error_x='Standard Deviation',title=title,color_discrete_sequence=[RED],labels={'Importance':'Mean decrease in ROC-AUC'}))
    st.write('Subscriber count dominates the full model. Category dominates the content-only model; thumbnail-face presence contributes modestly. Other features show little additional predictive contribution. Importance is not causation.')
    with st.expander('Methodology and responsible interpretation',expanded=True):
        st.write('12,000 observations; stratified 80/20 split (random seed 42); five-fold stratified CV; one-hot encoding, standardization, and log1p subscriber transform inside saved pipelines. Four algorithms tested; Logistic Regression selected. The majority baseline predicts nonviral for all records.')
        st.write('Dataset provenance and subscriber timing are unverified. Full model scores are conditional and may reflect leakage. Content-only scores have weaker discrimination. Virality is dataset-specific; no external validation or formal calibration. Additional algorithm comparisons occurred after initial test evaluation, using training CV only. Associations do not establish causation.')

st.divider()
st.caption('ViralIQ | QM389 analytical decision-support prototype • not affiliated with YouTube')

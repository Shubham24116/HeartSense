from pathlib import Path
from datetime import datetime
import altair as alt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split
import auth
import database
from src.data import FEATURE_NAMES, load_heart_data
from src.health_analytics import (
 bmi_category,
 blood_pressure_category,
 calculate_bmi,
 resting_heart_rate_category,
 total_cholesterol_category,
)
from src.reporting import create_assessment_pdf
ROOT=Path(__file__).resolve().parent
REPORTS=ROOT/'reports'
LABELS={'sex':{0:'0 — Female',1:'1 — Male'},'cp':{1:'1 — Typical angina',2:'2 — Atypical angina',3:'3 — Non-anginal pain',4:'4 — Asymptomatic'},'fbs':{0:'0 — False',1:'1 — True'},'restecg':{0:'0 — Normal',1:'1 — Having ST-T wave abnormality (T wave inversions and/or ST elevation or depression of >0.05 mV)',2:"2 — Showing probable or definite left ventricular hypertrophy by Estes' criteria"},'exang':{0:'0 — No',1:'1 — Yes'},'slope':{1:'1 — Upsloping',2:'2 — Flat',3:'3 — Downsloping'},'ca':{0:'0 — None',1:'1 — One vessel',2:'2 — Two vessels',3:'3 — Three vessels'},'thal':{3:'3 — Normal',6:'6 — Fixed defect',7:'7 — Reversable defect'}}
PATIENT_CHOICES={
 'sex':{'Female':0,'Male':1},
 'cp':{'Typical angina':1,'Atypical angina':2,'Non-anginal pain':3,'No chest pain (asymptomatic)':4},
 'fbs':{'No (120 mg/dL or below)':0,'Yes (over 120 mg/dL)':1},
 'restecg':{'Normal':0,'ST-T wave abnormality':1,'Left ventricular hypertrophy':2},
 'exang':{'No':0,'Yes':1},
 'slope':{'Upsloping':1,'Flat':2,'Downsloping':3},
 'ca':{'No major vessels':0,'1 major vessel':1,'2 major vessels':2,'3 major vessels':3},
 'thal':{'Normal':3,'Fixed defect':6,'Reversible defect':7},
}
FIELD_TITLES={
 'age':'Age','sex':'Sex','cp':'Chest pain type','trestbps':'Resting blood pressure',
 'chol':'Serum cholesterol','fbs':'Fasting blood sugar','restecg':'Resting ECG',
 'thalach':'Maximum heart rate','exang':'Exercise-induced angina','oldpeak':'ST depression',
 'slope':'Peak exercise ST slope','ca':'Major vessels','thal':'Thalassemia result',
}
FIELD_UNITS={'age':'years','trestbps':'mm Hg','chol':'mg/dL','thalach':'bpm'}
NUMERIC_BOUNDS={'age':(1,120),'trestbps':(0,400),'chol':(0,1000),'thalach':(0,400),'oldpeak':(0,20)}
@st.cache_resource
def load_artifact():
 import joblib
 a=joblib.load(ROOT/'models'/'heart_disease_models.joblib')
 if a.get('selected_model_name')!='Logistic Regression' or list(a.get('feature_names',[]))!=FEATURE_NAMES: raise ValueError('Saved pipeline/schema validation failed')
 models=a.get('models')
 if not isinstance(models,dict) or not models: raise ValueError('Saved model artifact is missing its comparison pipelines')
 for name,model in models.items():
  if list(model.feature_names_in_)!=FEATURE_NAMES: raise ValueError(f'Pipeline input order mismatch for {name}')
 if models.get(a['selected_model_name']) is not a['selected_model']: raise ValueError('Selected model does not match the saved comparison pipelines')
 return a
@st.cache_data
def dataset(): return load_heart_data()
@st.cache_data
def cvdata(): return pd.read_csv(REPORTS/'cross_validation_results.csv')
@st.cache_data
def testdata(): return pd.read_csv(REPORTS/'test_metrics.csv').iloc[0]
@st.cache_data
def prediction_data():
 predictions=pd.read_csv(REPORTS/'test_predictions.csv')
 required={'actual','predicted','positive_class_score'}
 if not required.issubset(predictions.columns) or predictions.empty:
  raise ValueError('Saved test predictions are missing the columns required for evaluation.')
 if predictions[list(required)].isna().any().any():
  raise ValueError('Saved test predictions contain missing evaluation values.')
 if not set(predictions['actual'].unique()).issubset({0,1}) or not set(predictions['predicted'].unique()).issubset({0,1}):
  raise ValueError('Saved test predictions contain unexpected binary class labels.')
 return predictions
@st.cache_data
def training_features():
 artifact=load_artifact()
 data=dataset()
 target=data['num'].gt(0).astype('int64')
 X_train,_,_,_=train_test_split(
  data[FEATURE_NAMES],
  target,
  test_size=artifact['test_size'],
  random_state=artifact['random_state'],
  stratify=target,
 )
 return X_train
@st.cache_resource
def load_shap_explainer():
 import shap
 model=load_artifact()['selected_model']
 X_train=training_features()
 preprocessing=model.named_steps['preprocessing']
 background=preprocessing.transform(X_train.iloc[:100])
 return shap.LinearExplainer(model.named_steps['classifier'],background)
@st.cache_data
def global_shap_importance():
 model=load_artifact()['selected_model']
 X_train=training_features()
 preprocessing=model.named_steps['preprocessing']
 transformed=preprocessing.transform(X_train)
 explanation=load_shap_explainer()(transformed)
 return pd.DataFrame({
  'Feature':[contribution_label(name) for name in preprocessing.get_feature_names_out()],
  'Mean absolute SHAP value':np.abs(explanation.values).mean(axis=0),
 }).sort_values('Mean absolute SHAP value',ascending=False)
def rate(x): return f'{float(x):.1%}'
def page_title(a,b): st.title(a);st.caption(b)
def set_page(page): st.session_state.main_navigation=page
def select_navigation(widget_key): set_page(st.session_state[widget_key])
def reset_assessment():
 for key in FEATURE_NAMES:
  st.session_state[key]=None
 st.session_state.assessment_error=None
 st.session_state.assessment_result=None
def patient_values():
 return {key:PATIENT_CHOICES[key].get(st.session_state.get(key)) if key in PATIENT_CHOICES else st.session_state.get(key) for key in FEATURE_NAMES}
def patient_value_label(key,value):
 if key in PATIENT_CHOICES:
  return next(label for label,code in PATIENT_CHOICES[key].items() if code==value)
 unit=FIELD_UNITS.get(key)
 return f'{value:g} {unit}' if unit else str(value)
def contribution_label(encoded_name):
 name=encoded_name.split('__',1)[-1]
 for key in PATIENT_CHOICES:
  prefix=f'{key}_'
  if name.startswith(prefix):
   code=int(float(name[len(prefix):]))
   label=next((label for label,value in PATIENT_CHOICES[key].items() if value==code),str(code))
   return f'{FIELD_TITLES[key]}: {label}'
 return FIELD_TITLES.get(name,name.replace('_',' ').title())
def model_factors(model,frame,predicted_class):
 preprocessor=model.named_steps['preprocessing']
 transformed=np.asarray(preprocessor.transform(frame))[0]
 explanation=load_shap_explainer()(transformed.reshape(1,-1))
 contributions=np.asarray(explanation.values)[0]
 if predicted_class==0:
  contributions=-contributions
 rows=[
  {'Factor':contribution_label(name),'Contribution':float(value),
   'Direction':'Supports selected class' if value>0 else 'Opposes selected class'}
  for name,value in zip(preprocessor.get_feature_names_out(),contributions)
  if abs(value)>1e-8
 ]
 rows.sort(key=lambda row:abs(row['Contribution']),reverse=True)
 return rows[:5]
def process_assessment(model):
 values=patient_values()
 missing=[FIELD_TITLES[key] for key in FEATURE_NAMES if values[key] is None]
 if missing:
  st.session_state.assessment_error='Please complete all fields: '+', '.join(missing)+'.'
  return
 invalid=[
  FIELD_TITLES[key] for key,(minimum,maximum) in NUMERIC_BOUNDS.items()
  if not isinstance(values[key],(int,float)) or not minimum<=values[key]<=maximum
 ]
 invalid.extend(
  FIELD_TITLES[key] for key,choices in PATIENT_CHOICES.items()
  if values[key] not in choices.values()
 )
 if invalid:
  st.session_state.assessment_error='Please check these entries: '+', '.join(invalid)+'.'
  return
 frame=pd.DataFrame([[values[key] for key in FEATURE_NAMES]],columns=FEATURE_NAMES)
 predicted_class=int(model.predict(frame)[0])
 classifier=model.named_steps['classifier']
 class_index=list(classifier.classes_).index(predicted_class)
 model_score=float(model.predict_proba(frame)[0][class_index])
 result={
  'class':predicted_class,
  'model_score':model_score,
  'inputs':values,
  'factors':model_factors(model,frame,predicted_class),
  'time':datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
 }
 st.session_state.assessment_result=result
 st.session_state.assessment_error=None
 row={FIELD_TITLES[key]:patient_value_label(key,values[key]) for key in FEATURE_NAMES}
 if st.session_state.auth_mode=='guest':
  st.session_state.guest_assessments.insert(0,{
   'Time':result['time'],**row,'Model class':predicted_class,
   'Dataset label':f'Class {predicted_class}',
  })
 st.session_state.main_navigation='Prediction results'
def prediction(model):
 page_title('Patient heart assessment','Enter the values shown on a medical report. Do not guess missing information.')
 st.error('If you may be having a heart attack—such as chest discomfort, shortness of breath, pain in the arm, back, neck or jaw, cold sweats, nausea, or sudden light-headedness—seek emergency medical assistance now. Do not wait for this assessment or rely on its prediction.',title='Possible emergency? Get help now',icon=':material/emergency:')
 st.info('All 13 fields are required by this educational model. The fields and category choices match its original training data; this is not a clinical assessment.',icon=':material/info:')
 if st.session_state.assessment_error:
  st.error(st.session_state.assessment_error,title='Check the assessment details')
 with st.form('heart_assessment',border=False):
  with st.container(border=True,key='assessment-patient'):
   st.subheader('1. Patient information',icon=':material/person:')
   age_col,sex_col=st.columns(2)
   with age_col:
    st.number_input('Age (years)',min_value=1,max_value=120,value=None,key='age',help='Enter age in years.')
   with sex_col:
    st.selectbox('Sex',list(PATIENT_CHOICES['sex']),index=None,placeholder='Choose from your report',key='sex',help='The saved model uses the original dataset categories.')
  with st.container(border=True,key='assessment-measurements'):
   st.subheader('2. Medical measurements',icon=':material/monitoring:')
   bp_col,chol_col,fbs_col=st.columns(3)
   with bp_col:
    st.number_input('Resting blood pressure (mm Hg)',min_value=0,max_value=400,value=None,key='trestbps',help='Use the resting measurement from your report.')
   with chol_col:
    st.number_input('Serum cholesterol (mg/dL)',min_value=0,max_value=1000,value=None,key='chol',help='Enter the cholesterol value in mg/dL.')
   with fbs_col:
    st.selectbox('Fasting blood sugar',list(PATIENT_CHOICES['fbs']),index=None,placeholder='Choose a result',key='fbs',help='Whether fasting blood sugar is over 120 mg/dL.')
  with st.container(border=True,key='assessment-examination'):
   st.subheader('3. Heart examination',icon=':material/ecg:')
   pain_col,ecg_col,rate_col=st.columns(3)
   with pain_col:
    st.selectbox('Chest pain type',list(PATIENT_CHOICES['cp']),index=None,placeholder='Choose a result',key='cp',help='Use the category recorded by a healthcare professional.')
   with ecg_col:
    st.selectbox('Resting ECG',list(PATIENT_CHOICES['restecg']),index=None,placeholder='Choose a result',key='restecg',help='ECG means electrocardiogram. Use the report category.')
   with rate_col:
    st.number_input('Maximum heart rate (bpm)',min_value=0,max_value=400,value=None,key='thalach',help='Usually reported from an exercise test.')
  with st.container(border=True,key='assessment-exercise'):
   st.subheader('4. Exercise-related measurements',icon=':material/directions_run:')
   ex_col,oldpeak_col,slope_col=st.columns(3)
   with ex_col:
    st.selectbox('Angina during exercise',list(PATIENT_CHOICES['exang']),index=None,placeholder='Choose a result',key='exang',help='Use the exercise-test result, if recorded.')
   with oldpeak_col:
    st.number_input('ST depression (oldpeak)',min_value=0.0,max_value=20.0,value=None,step=0.1,key='oldpeak',help='A measurement from an exercise ECG report.')
   with slope_col:
    st.selectbox('ST slope at peak exercise',list(PATIENT_CHOICES['slope']),index=None,placeholder='Choose a result',key='slope')
   vessel_col,thal_col=st.columns(2)
   with vessel_col:
    st.selectbox('Major vessels (ca)',list(PATIENT_CHOICES['ca']),index=None,placeholder='Choose a result',key='ca',help='Number of major vessels seen on fluoroscopy.')
   with thal_col:
    st.selectbox('Thalassemia result (thal)',list(PATIENT_CHOICES['thal']),index=None,placeholder='Choose a result',key='thal',help='Use the category recorded in the report.')
  st.caption('Your entries stay in this browser session. This tool cannot diagnose, rule out, or treat a medical condition.')
  button_col,clear_col=st.columns([3,1],vertical_alignment='bottom')
  button_col.form_submit_button('Predict',type='primary',width='stretch',icon=':material/monitor_heart:',on_click=process_assessment,args=(model,))
  clear_col.form_submit_button('Clear form',width='stretch',on_click=reset_assessment)
def results_dashboard():
 page_title('Prediction results','A transparent summary of what the existing model returned.')
 result=st.session_state.assessment_result
 if result is None:
  st.info('Complete the patient assessment to see a model result.',icon=':material/assignment:')
  st.button('Start heart assessment',type='primary',icon=':material/arrow_forward:',on_click=set_page,args=('Patient heart assessment',))
  return
 predicted_class=result['class']
 class_description=(
  'The model matched the class 0 pattern in its training data (original dataset label 0).'
  if predicted_class==0 else
  'The model matched the class 1 pattern in its training data (original dataset labels 1–4 grouped together).'
 )
 with st.container(border=True,key='results-hero'):
  st.subheader('Model output',icon=':material/monitor_heart:')
  summary_col,score_col=st.columns([2,1])
  with summary_col:
   st.markdown(f'### Class {predicted_class}')
   st.write(class_description)
  with score_col:
   st.metric('Model class score',rate(result['model_score']),help='Score from the saved Logistic Regression predict_proba output for its predicted dataset class. It is not calibrated for clinical outcomes or a disease probability.')
 st.warning('This score is not a clinical probability or diagnosis. The model was trained on a small historical dataset and has not been calibrated or validated for healthcare decisions.',title='For education only',icon=':material/health_and_safety:')
 st.subheader('Key measurements')
 values=result['inputs']
 metric_cols=st.columns(4)
 for col,key,label in zip(metric_cols,['age','trestbps','chol','thalach'],['Age','Resting blood pressure','Cholesterol','Maximum heart rate']):
  unit=FIELD_UNITS.get(key,'')
  value=f"{values[key]:g} {unit}".strip()
  col.metric(label,value,border=True)
 with st.container(border=True,key='results-inputs'):
  st.subheader('Patient input summary')
  summary=pd.DataFrame([
   {'Assessment field':FIELD_TITLES[key],'Entered value':patient_value_label(key,values[key])}
   for key in FEATURE_NAMES
  ])
  st.dataframe(summary,hide_index=True,alt='Summary of the thirteen values entered for this assessment')
 with st.container(border=True,key='results-factors'):
  st.subheader('Patient-specific SHAP explanation',icon=':material/insights:')
  st.caption('SHAP values show how transformed model features moved the model output toward or away from the selected dataset class, relative to a training-data baseline. Values are in model log-odds—not medical causes or clinical explanations.')
  factors=pd.DataFrame(result['factors'])
  if factors.empty:
   st.caption('No individual factor stood out in the fitted model for these inputs.')
  else:
   chart=alt.Chart(factors).mark_bar(cornerRadiusEnd=4).encode(
    y=alt.Y('Factor:N',sort='-x',title=None),
    x=alt.X('Contribution:Q',title='SHAP value (log-odds toward selected class)'),
    color=alt.Color('Direction:N',scale=alt.Scale(domain=['Supports selected class','Opposes selected class'],range=['#138b8a','#9bb9d2']),legend=None),
    tooltip=['Factor','Direction',alt.Tooltip('Contribution:Q',format='.3f')],
   ).properties(height=250)
   st.altair_chart(chart,alt='Top SHAP values toward or away from the predicted dataset class')
 with st.container(border=True,key='results-next-steps'):
  st.subheader('What to do next',icon=':material/chat:')
  st.markdown(
   '- Discuss your symptoms and report values with a qualified healthcare professional.\n'
   '- Ask how the measurements apply to your health history and whether any further evaluation is appropriate.\n'
   '- Do not use this model output to make treatment decisions. For urgent concerns, contact local emergency services or a healthcare professional.'
  )
 st.download_button(
  'Download assessment report (PDF)',
  data=create_assessment_pdf(result,FIELD_TITLES,patient_value_label),
  file_name='heartsense_assessment_report.pdf',
  mime='application/pdf',
  icon=':material/download:',
 )
 if st.session_state.history:
  with st.expander(f"Session history · {len(st.session_state.history)} assessments"):
   history=pd.DataFrame(st.session_state.history)
   st.dataframe(history,hide_index=True,alt='Prediction results from this browser session')
   st.download_button('Download session report (CSV)',history.to_csv(index=False).encode(),file_name='heartsense_session_report.csv',mime='text/csv')
def range_chart(title,bands,unit,value=None,axis_range=None):
 colors=['#d9e8f4','#66b7ad','#e6ce78','#e6a16c','#d9858a']
 figure=go.Figure()
 for index,(label,start,end) in enumerate(bands):
  figure.add_trace(go.Bar(
   x=[end-start],y=[label],base=[start],orientation='h',
   marker_color=colors[index%len(colors)],name=label,
   hovertemplate=f'{label}<br>{start:g}–{end:g} {unit}<extra></extra>',
  ))
 if value is not None:
  figure.add_vline(x=value,line_color='#17324d',line_width=3,line_dash='dash')
  figure.add_annotation(x=value,y=1.12,yref='paper',text=f'Your reading: {value:g}',showarrow=False,font_color='#17324d')
 figure.update_layout(
  title=title,barmode='overlay',height=max(190,44*len(bands)),
  xaxis_title=unit,yaxis_title=None,showlegend=False,
  margin=dict(l=12,r=18,t=64,b=36),
  xaxis=dict(range=axis_range,zeroline=False),
  font=dict(color='#17324d'),
 )
 return figure
def health_analytics():
 page_title('Health analytics','Optional educational measurements for learning—not a clinical assessment.')
 st.info(
  'Height, weight, blood pressure, cholesterol, and resting heart rate are used only on this page. '
  'They are not passed to the HeartSense prediction model.',
  icon=':material/lock:',
 )
 with st.container(border=True,key='health-bmi'):
  st.subheader('BMI calculator',icon=':material/scale:')
  st.caption('Enter height and weight to calculate body mass index (BMI = kg ÷ m²). The adult categories apply to adults aged 20 or older; BMI is a screening measure, not a diagnosis.')
  height_col,weight_col=st.columns(2)
  with height_col:
   height=st.number_input('Height (cm)',min_value=100.0,max_value=250.0,value=None,step=0.5,key='health_height',help='Centimeters; supported range 100–250 cm.')
  with weight_col:
   weight=st.number_input('Weight (kg)',min_value=20.0,max_value=500.0,value=None,step=0.5,key='health_weight',help='Kilograms; supported range 20–500 kg.')
  bmi=None
  if height is not None and weight is not None:
   try:
    bmi=calculate_bmi(weight,height)
   except ValueError as error:
    st.error(str(error))
  if bmi is not None:
   result_col,chart_col=st.columns([1,2],vertical_alignment='center')
   with result_col:
    st.metric('Calculated BMI',f'{bmi:.1f} kg/m²')
    st.markdown(f'**Adult category:** {bmi_category(bmi)}')
   with chart_col:
    figure=range_chart(
     'Adult BMI reference ranges',
     [('Underweight',15,18.5),('Healthy weight',18.5,25),('Overweight',25,30),('Obesity',30,40)],
     'BMI (kg/m²)',bmi,
     (min(15,bmi-1),max(40,bmi+1)),
    )
    st.plotly_chart(figure,alt='Adult BMI screening categories and calculated BMI')
   st.caption('For children and teens, BMI is interpreted using age- and sex-specific percentiles. Pregnancy and individual health context also affect interpretation.')
  else:
   st.caption('Enter both measurements to calculate BMI.')
 st.subheader('Understand common heart-health measurements')
 bp_col,chol_col=st.columns(2)
 with bp_col,st.container(border=True,key='health-blood-pressure'):
  st.subheader('Blood pressure',icon=':material/monitor_heart:')
  st.caption('A reading has two values: systolic (top) and diastolic (bottom), in mm Hg. General adult reference categories can be triggered by either number.')
  systolic=st.number_input('Systolic (top number, mm Hg)',min_value=0,max_value=300,value=None,key='health_systolic')
  diastolic=st.number_input('Diastolic (bottom number, mm Hg)',min_value=0,max_value=200,value=None,key='health_diastolic')
  if systolic is not None and diastolic is not None:
   try:
    category=blood_pressure_category(systolic,diastolic)
    st.markdown(f'**Reference category:** {category}')
    if category=='Very high (hypertensive crisis range)':
     st.warning('If a reading is above 180 systolic and/or 120 diastolic, wait at least one minute and measure again. If it is still this high, contact a healthcare professional immediately. If you also have possible heart attack or stroke symptoms, seek emergency medical help now.',icon=':material/emergency:')
   except ValueError as error:
    st.error(str(error))
  elif systolic is not None or diastolic is not None:
   st.caption('Enter both numbers to compare a complete reading.')
  bands=[('Normal: systolic <120',90,120),('Elevated: 120–129',120,130),('Stage 1: 130–139',130,140),('Stage 2: ≥140',140,180),('Very high: >180',180,210)]
  axis_range=(min(80,systolic-5) if systolic is not None else 80,max(210,systolic+5) if systolic is not None else 210)
  st.plotly_chart(range_chart('Systolic reference ranges',bands,'mm Hg',systolic,axis_range),alt='General adult systolic blood pressure reference ranges')
  st.caption('A single reading does not diagnose high blood pressure. The diastolic number may place a reading in a higher category even when systolic is lower.')
 with chol_col,st.container(border=True,key='health-cholesterol'):
  st.subheader('Total cholesterol',icon=':material/water_drop:')
  st.caption('Cholesterol is a group of blood lipids. A lipid panel also includes LDL, HDL, and triglycerides; total cholesterol alone is not enough to assess health.')
  total=st.number_input('Total cholesterol (mg/dL)',min_value=0,max_value=1000,value=None,key='health_total_cholesterol')
  if total is not None:
   try:
    st.markdown(f'**Conventional adult reference:** {total_cholesterol_category(total)}')
   except ValueError as error:
    st.error(str(error))
  else:
   st.caption('Enter an optional total cholesterol result from a lipid panel.')
  st.plotly_chart(
   range_chart(
    'Conventional total cholesterol reference ranges',
    [('Below 200: desirable range',100,200),('200–239: borderline high',200,240),('240 or higher: high',240,300)],
    'mg/dL',total,
    (min(90,total-10) if total is not None else 90,max(310,total+10) if total is not None else 310),
   ),
   alt='Conventional adult total cholesterol reference ranges',
  )
  st.caption('Reference bands are general education only. Your clinician interprets the full lipid panel and personal risk factors.')
 with st.container(border=True,key='health-heart-rate'):
  st.subheader('Resting heart rate',icon=':material/ecg_heart:')
  st.caption('For many adults at rest, 60–100 beats per minute is a usual range. Fitness, medications, illness, stress, and other factors can affect heart rate.')
  rate_col,rate_result_col=st.columns([1,2],vertical_alignment='center')
  with rate_col:
   resting_rate=st.number_input('Resting heart rate (bpm)',min_value=0,max_value=250,value=None,key='health_resting_rate')
   if resting_rate is not None:
    try:
     st.markdown(f'**Reference category:** {resting_heart_rate_category(resting_rate)}')
    except ValueError as error:
     st.error(str(error))
  with rate_result_col:
   rate_bands=[('Below usual adult range',40,60),('Usual adult range',60,100),('Above usual adult range',100,140)]
   rate_axis=(35,max(145,resting_rate+5) if resting_rate is not None else 145)
   st.plotly_chart(range_chart('General adult resting heart-rate ranges',rate_bands,'bpm',resting_rate,rate_axis),alt='Typical adult resting heart-rate reference ranges')
 st.info('These charts provide general context only. They are not diagnostic cutoffs; interpretation depends on symptoms, repeated measurements, age, health history, and professional evaluation.',icon=':material/info:')
 with st.expander('Trusted health information'):
  st.markdown(
   '- [CDC: Adult BMI categories](https://www.cdc.gov/bmi/adult-calculator/bmi-categories.html)\n'
   '- [NHLBI: Blood pressure](https://www.nhlbi.nih.gov/health/high-blood-pressure)\n'
   '- [CDC: Understanding cholesterol](https://www.cdc.gov/cholesterol/about/index.html)\n'
   '- [NHLBI: Heart-healthy living](https://www.nhlbi.nih.gov/health/heart-healthy-living)'
  )
def analytics(d):
 page_title('Dataset analytics','Interactive views of source values in the processed Cleveland dataset.')
 ar=st.sidebar.slider('Age range',int(d.age.min()),int(d.age.max()),(int(d.age.min()),int(d.age.max())))
 sex=st.sidebar.multiselect('Sex',[0,1],default=[0,1],format_func=lambda x:LABELS['sex'][x]);f=d[d.age.between(*ar)&d.sex.isin(sex)].copy();f['Dataset class']=f.num.gt(0).map({False:'Class 0 · absent',True:'Class 1 · present'})
 st.caption(f'Showing {len(f)} of {len(d)} records · target 0 vs 1–4 mapped to binary classes.')
 pairs=[('Age distribution','age','Age (years)'),('Cholesterol distribution','chol','Cholesterol (mg/dL)'),('Blood pressure analysis','trestbps','Resting BP (mm Hg)'),('Maximum heart rate distribution','thalach','Maximum heart rate')]
 for ix in range(0,4,2):
  a,b=st.columns(2)
  for c,(title,key,label) in zip([a,b],pairs[ix:ix+2]):
   with c,st.container(border=True):
    st.subheader(title);ch=alt.Chart(f.dropna(subset=[key])).mark_bar(color='#138b8a').encode(x=alt.X(f'{key}:Q',bin=alt.Bin(maxbins=24),title=label),y=alt.Y('count():Q',title='Records'),tooltip=[alt.Tooltip('count():Q',title='Records')]).properties(height=230);st.altair_chart(ch,alt=title)
 with st.container(border=True):
  st.subheader('Target distribution');td=f['Dataset class'].value_counts().rename_axis('Dataset class').reset_index(name='Records');st.altair_chart(alt.Chart(td).mark_bar(cornerRadiusEnd=5).encode(x='Dataset class:N',y='Records:Q',color=alt.Color('Dataset class:N',scale=alt.Scale(range=['#173b5e','#138b8a']),legend=None),tooltip=['Dataset class','Records']).properties(height=230),alt='Target class counts')
 st.subheader('Correlation heatmap');st.caption('Pearson correlations of numeric fields. Correlations with category codes should be interpreted cautiously.')
 co=f[FEATURE_NAMES].corr().rename_axis('Feature').reset_index().melt('Feature',var_name='Compared feature',value_name='Correlation');h=alt.Chart(co).mark_rect().encode(x=alt.X('Compared feature:N',sort=FEATURE_NAMES,title=None),y=alt.Y('Feature:N',sort=FEATURE_NAMES,title=None),color=alt.Color('Correlation:Q',scale=alt.Scale(scheme='redblue',domain=[-1,1])),tooltip=['Feature','Compared feature',alt.Tooltip('Correlation:Q',format='.2f')]).properties(height=440);st.altair_chart(h,alt='Feature correlation heatmap')
def insights(models,cv,met):
 page_title('Model insights & evaluation','A data science view of the saved models and their recorded evaluation results.')
 st.caption('Cross-validation charts use the project’s saved, stratified five-fold training results. The confusion matrix and ROC curve use saved held-out test predictions for the selected model only.')
 with st.container(border=True,key='science-overview'):
  st.subheader('Evaluation overview',icon=':material/assessment:')
  selected=str(met['selected_model'])
  selected_cv=cv.loc[cv.model==selected]
  if selected_cv.empty:
   st.error(f'No saved cross-validation results found for the selected model: {selected}.')
   return
  cards=st.columns(3)
  cards[0].metric('Selected model',selected)
  cards[1].metric('Mean validation F1',rate(selected_cv.iloc[0]['f1_mean']))
  cards[2].metric('Held-out test accuracy',rate(met['accuracy']))
 st.subheader('Five-fold cross-validation comparison')
 st.caption('Values below are mean ± standard deviation across the saved validation folds; these are not held-out test scores.')
 metrics=['accuracy','precision','recall','f1']
 labels={'accuracy':'Accuracy','precision':'Precision','recall':'Recall','f1':'F1-score'}
 table=cv[['model']].copy().rename(columns={'model':'Model'})
 for metric in metrics+['roc_auc']:
  table[labels.get(metric,'ROC-AUC')]=cv.apply(
   lambda row:f"{row[f'{metric}_mean']:.3f} ± {row[f'{metric}_std']:.3f}",axis=1
  )
 st.dataframe(table,hide_index=True,alt='Actual five-fold validation results for all four saved model types')
 accuracy_col,other_metrics_col=st.columns(2)
 with accuracy_col,st.container(border=True):
  st.subheader('Accuracy by model')
  accuracy_figure=px.bar(
   cv,x='model',y='accuracy_mean',error_y='accuracy_std',text_auto='.1%',
   labels={'model':'Model','accuracy_mean':'Mean validation accuracy'},
   color='model',
  )
  accuracy_figure.update_layout(showlegend=False,yaxis=dict(range=[0,1]),xaxis_tickangle=-20,margin=dict(t=15,b=30))
  st.plotly_chart(accuracy_figure,alt='Saved five-fold mean accuracy and standard deviation by model')
 with other_metrics_col,st.container(border=True):
  st.subheader('Precision, recall & F1')
  metric_rows=pd.concat([
   cv[['model',f'{metric}_mean']].rename(columns={'model':'Model',f'{metric}_mean':'Mean score'}).assign(Metric=labels[metric])
   for metric in ['precision','recall','f1']
  ],ignore_index=True)
  metric_figure=px.bar(
   metric_rows,x='Model',y='Mean score',color='Metric',barmode='group',
   category_orders={'Model':cv.model.tolist(),'Metric':['Precision','Recall','F1-score']},
  )
  metric_figure.update_layout(yaxis=dict(range=[0,1]),xaxis_tickangle=-20,margin=dict(t=15,b=30))
  st.plotly_chart(metric_figure,alt='Saved five-fold mean precision, recall and F1 score by model')
 st.subheader(f'Held-out test results · {selected}')
 test_cols=st.columns(5)
 for col,key in zip(test_cols,['accuracy','precision','recall','f1','roc_auc']):
  col.metric(key.replace('_',' ').title(),rate(met[key]))
 test_predictions=prediction_data()
 confusion=confusion_matrix(test_predictions.actual,test_predictions.predicted,labels=[0,1])
 confusion_col,roc_col=st.columns(2)
 with confusion_col,st.container(border=True):
  st.subheader('Held-out confusion matrix')
  confusion_figure=go.Figure(go.Heatmap(
   z=confusion,
   x=['Predicted class 0','Predicted class 1'],
   y=['Actual class 0','Actual class 1'],
   colorscale=[[0,'#edf4f9'],[1,'#117a78']],
   text=confusion,texttemplate='%{text}',showscale=False,
   hovertemplate='%{y}<br>%{x}<br>Records: %{z}<extra></extra>',
  ))
  confusion_figure.update_layout(height=330,margin=dict(t=15,b=25),xaxis_title=None,yaxis_title=None)
  st.plotly_chart(confusion_figure,alt='Held-out test counts for actual versus predicted binary classes')
  st.caption('Class 0 maps original dataset target 0; class 1 combines original targets 1–4.')
 with roc_col,st.container(border=True):
  st.subheader('Held-out ROC curve')
  false_positive,true_positive,_=roc_curve(test_predictions.actual,test_predictions.positive_class_score)
  measured_auc=auc(false_positive,true_positive)
  roc_figure=go.Figure()
  roc_figure.add_trace(go.Scatter(x=false_positive,y=true_positive,mode='lines',name=f'Model ROC-AUC {measured_auc:.3f}',line=dict(color='#117a78',width=3)))
  roc_figure.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',name='Chance reference',line=dict(color='#9bb9d2',dash='dash')))
  roc_figure.update_layout(height=330,xaxis_title='False positive rate',yaxis_title='True positive rate',xaxis=dict(range=[0,1]),yaxis=dict(range=[0,1]),margin=dict(t=15,b=40),legend=dict(orientation='h',y=-0.25))
  st.plotly_chart(roc_figure,alt='ROC curve computed from the selected model saved held-out predictions')
  st.caption('The curve is computed from saved test predictions; it is not an individual risk chart.')
 st.subheader('Saved-model feature importance')
 model_names=list(models)
 chosen=st.selectbox('Model',model_names,index=model_names.index(selected) if selected in model_names else 0,key='importance_model')
 classifier=models[chosen].named_steps['classifier']
 preprocessing=models[chosen].named_steps['preprocessing']
 feature_names=[contribution_label(name) for name in preprocessing.get_feature_names_out()]
 if hasattr(classifier,'coef_'):
  importance_values=np.asarray(classifier.coef_[0])
  importance_label='Signed fitted coefficient'
  importance_caption='Logistic Regression coefficients are signed associations in the transformed feature space; they are not causal effects.'
 elif hasattr(classifier,'feature_importances_'):
  importance_values=np.asarray(classifier.feature_importances_)
  importance_label='Impurity-based importance'
  importance_caption='Tree importance is based on fitted impurity reductions; it is dataset- and model-dependent, and not a causal or patient-level explanation.'
 else:
  importance_values=None
 if importance_values is None:
  st.info(f'{chosen} does not provide built-in feature importance in the saved estimator.')
 else:
  importance_frame=pd.DataFrame({'Feature':feature_names,importance_label:importance_values})
  if importance_label=='Signed fitted coefficient':
   importance_frame['Magnitude']=importance_frame[importance_label].abs()
   importance_frame=importance_frame.nlargest(12,'Magnitude').sort_values(importance_label)
   importance_chart=px.bar(importance_frame,x=importance_label,y='Feature',orientation='h',color=importance_label,color_continuous_scale=['#52779b','#edf4f9','#117a78'])
   importance_chart.update_layout(coloraxis_showscale=False)
  else:
   importance_frame=importance_frame.nlargest(12,importance_label).sort_values(importance_label)
   importance_chart=px.bar(importance_frame,x=importance_label,y='Feature',orientation='h',color_discrete_sequence=['#117a78'])
  importance_chart.update_layout(height=max(320,25*len(importance_frame)),margin=dict(t=15,b=25),yaxis_title=None)
  st.plotly_chart(importance_chart,alt=f'Top saved {chosen} feature coefficients or importances')
  st.caption(importance_caption)
 with st.container(border=True,key='science-shap'):
  st.subheader('Global SHAP summary',icon=':material/insights:')
  st.caption('Mean absolute SHAP values for the saved Logistic Regression model across its training partition. Larger values mean a larger average contribution to model output in this dataset—not a causal or medical effect.')
  shap_importance=global_shap_importance().head(15).sort_values('Mean absolute SHAP value')
  shap_figure=px.bar(
   shap_importance,x='Mean absolute SHAP value',y='Feature',orientation='h',
   color_discrete_sequence=['#117a78'],
  )
  shap_figure.update_layout(height=max(340,25*len(shap_importance)),margin=dict(t=15,b=25),yaxis_title=None)
  st.plotly_chart(shap_figure,alt='Mean absolute SHAP values by model feature across the training partition')
 st.caption('Patient-specific explanations use SHAP LinearExplainer on the existing Logistic Regression pipeline. Its background uses up to 100 training-partition rows; transformed values, coefficients, and explanations are derived from the saved pipeline.')
 st.warning('Evaluation describes this project’s historical dataset and saved split only. It does not show clinical reliability, diagnose heart disease, or establish that one model is medically superior.',title='Interpret results cautiously')
def about(d):
 page_title('About HeartSense','The project, its research data, and how to explore the saved model responsibly.')
 with st.container(border=True,key='about-project'):
  st.subheader('About the project',icon=':material/ecg_heart:')
  st.write('HeartSense is an educational Machine Learning project designed to explore heart-health data through data analysis, predictive modelling and interactive visualizations. It demonstrates how Machine Learning algorithms can learn patterns from historical datasets and generate classification outputs.')
 with st.container(border=True,key='about-objectives'):
  st.subheader('Project objective',icon=':material/flag:')
  st.markdown(
   '- Understand heart-health datasets and their structure.\n'
   '- Apply data preprocessing techniques to prepare research data.\n'
   '- Explore different Machine Learning algorithms.\n'
   '- Compare model performance using recorded evaluation results.\n'
   '- Understand model predictions and their limitations.'
  )
 st.subheader('Technologies used')
 technologies=[
  ('python','Python',':material/code:','Application and analysis'),
  ('pandas','Pandas',':material/table_chart:','Data loading and preparation'),
  ('numpy','NumPy',':material/functions:','Numerical computing'),
  ('scikit-learn','Scikit-learn',':material/model_training:','Preprocessing and models'),
  ('streamlit','Streamlit',':material/web:','Interactive application'),
  ('plotly','Plotly',':material/monitoring:','Interactive visualizations'),
  ('matplotlib','Matplotlib',':material/bar_chart:','Data visualization'),
 ]
 with st.grid(4,gap='small'):
  for key,name,icon,role in technologies:
   with st.container(border=True,key=f'about-technology-{key}',height='stretch'):
    st.subheader(name,icon=icon)
    st.caption(role)
 with st.container(border=True,key='about-workflow'):
  st.subheader('Machine learning workflow',icon=':material/account_tree:')
  st.mermaid_chart(
   'flowchart LR\n'
   '  A[Dataset] --> B[Data Cleaning]\n'
   '  B --> C[Exploratory Data Analysis]\n'
   '  C --> D[Feature Processing]\n'
   '  D --> E[Model Training]\n'
   '  E --> F[Model Evaluation]\n'
   '  F --> G[Prediction Interface]',
   alt='HeartSense workflow from dataset and data cleaning through feature processing, model training and evaluation to the prediction interface',
  )
  st.caption('The application loads the existing saved pipeline and evaluation reports; it does not retrain the model.')
 with st.container(border=True,key='about-dataset'):
  st.subheader('Dataset information',icon=':material/database:')
  st.markdown(
   f'- **Source:** UCI Cleveland Heart Disease dataset ([UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease)).\n'
   f'- **Scope:** {len(d):,} historical records and {len(FEATURE_NAMES)} original model input features.\n'
   '- **Purpose:** research and educational experimentation; original target values 1–4 are grouped into one class.'
  )
 with st.container(border=True,key='about-limitations'):
  st.subheader('Important limitations',icon=':material/health_and_safety:')
  st.markdown(
   '- The model has not been medically validated, and the dataset is relatively small.\n'
   '- Predictions are educational classification outputs, not medical diagnoses.\n'
   '- Results should not guide treatment decisions or replace professional medical advice.\n'
   '- The model may not generalize to other populations or clinical settings.'
  )
 with st.expander('Model details and original feature descriptions',icon=':material/tune:'):
  st.write('The saved selected model is Logistic Regression in a scikit-learn pipeline. Numerical features are median-imputed and standardized; categorical features are most-frequent-imputed and one-hot encoded. Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbors were compared using stratified five-fold training cross-validation, with the selected pipeline evaluated on a held-out test split.')
  st.caption('Assessment history lasts only for the active app session. Downloadable PDF reports are generated in memory and are not written to project files.')
  descriptions=[
   'Age in years','Recorded sex code','Chest pain category','Resting blood pressure (mm Hg)',
   'Serum cholesterol (mg/dL)','Fasting blood sugar >120 mg/dL','Resting ECG category',
   'Maximum heart rate achieved','Exercise-induced angina','ST depression at exercise',
   'Peak exercise ST slope','Major vessels category; may be missing',
   'Thalassemia category; may be missing',
  ]
  st.dataframe(
   pd.DataFrame({'Feature':FEATURE_NAMES,'Description':descriptions}),
   hide_index=True,
   alt='Descriptions of the original thirteen model input features',
  )
 with st.container(border=True,key='about-model-cta'):
  cta_copy,cta_icon=st.columns([3,1],vertical_alignment='center')
  with cta_copy:
   st.subheader('Curious about the Machine Learning behind HeartSense?')
   st.write('Explore how different Machine Learning algorithms perform, how predictions are evaluated, and how model features contribute to the results.')
   st.button(
    'Explore how our Machine Learning model works →',
    type='primary',
    icon=':material/arrow_forward:',
    on_click=set_page,
    args=('Model insights & evaluation',),
    width='stretch',
   )
  with cta_icon:
   st.markdown(':material/psychology:')
   st.caption('Explore the science behind the saved model.')
def health_recommendations():
 page_title('Heart health recommendations','General, evidence-based information to discuss with a healthcare professional.')
 st.error('Possible heart attack symptoms need urgent attention. Symptoms may include chest discomfort, pain in one or both arms or the back, neck or jaw, shortness of breath, cold sweats, nausea, or sudden light-headedness. Seek emergency medical assistance now—do not wait for a model prediction.',title='If you may be having a heart attack',icon=':material/emergency:')
 items=[
  (':material/restaurant:','Balanced nutrition','Choose a varied eating pattern with vegetables, fruits, whole grains, and other nutrient-dense foods. Limiting excess sodium, added sugars, and saturated fats may support heart health. Individual nutrition needs vary; seek a qualified clinician or dietitian for personal advice.','https://www.nhlbi.nih.gov/health/heart-healthy-living/healthy-foods'),
  (':material/directions_walk:','Physical activity','Move regularly in ways that fit your abilities and health. WHO guidance for adults recommends 150–300 minutes of moderate-intensity aerobic activity, or 75–150 minutes of vigorous activity, across a week; some activity is better than none. Ask a clinician before making major changes if you have symptoms or health concerns.','https://www.who.int/news-room/fact-sheets/detail/physical-activity'),
  (':material/smoke_free:','Smoking cessation','Avoid tobacco smoke. If you smoke, quitting can improve health; ask a healthcare professional about evidence-based cessation support. Avoid secondhand smoke where possible.','https://www.cdc.gov/tobacco/about/index.html'),
  (':material/monitor_heart:','Blood pressure monitoring','Use an appropriately sized cuff and follow its instructions. A single reading is only a snapshot; keep track of readings as advised and discuss repeated high values with a healthcare professional.','https://www.nhlbi.nih.gov/health/high-blood-pressure'),
  (':material/water_drop:','Cholesterol monitoring','A lipid panel includes LDL, HDL, and triglycerides as well as total cholesterol. Ask a healthcare professional how your full results and health history affect your follow-up plan.','https://www.cdc.gov/cholesterol/about/index.html'),
  (':material/calendar_month:','Regular medical checkups','Discuss screening timing, symptoms, family history, and questions at routine appointments. Preventive care recommendations depend on age, health history, and local guidance.','https://www.nhlbi.nih.gov/health/heart-healthy-living'),
 ]
 for index in range(0,len(items),2):
  columns=st.columns(2)
  for column,(icon,title,description,url) in zip(columns,items[index:index+2]):
   with column,st.container(border=True,key=f'health-recommendation-{index}-{title}'):
    st.subheader(title,icon=icon)
    st.write(description)
    st.markdown(f'[Read trusted guidance]({url})')
 st.info('These are general educational topics—not an individualized prevention or treatment plan. Do not start, stop, or change medicines based on this application.',icon=':material/info:')
def apply_design_styles():
 st.html("""
 <style>
 .st-key-auth-welcome-card, .st-key-auth-login-card,
 .st-key-auth-login-form-card, .st-key-auth-register-card,
 .st-key-auth-register-form-card {
  border: 1px solid #d8e5ef !important;
  border-radius: 1.15rem !important;
  box-shadow: 0 10px 28px rgba(23, 50, 77, 0.08);
 }
 .st-key-auth-welcome-card {
  min-height: 520px;
  padding: 2.25rem 2rem;
  background: linear-gradient(125deg, #ffffff 8%, #edf7fb 100%);
  border-color: #cfe4f1 !important;
  overflow: hidden;
 }
 .st-key-auth-welcome-brand h2 {
  margin: 0 0 0.25rem;
  color: #17324d;
  font-weight: 750;
 }
 .st-key-auth-welcome-brand hr {
  border-color: #d8eaf1;
  margin: 0.85rem 0 1.25rem;
 }
 .st-key-auth-welcome-card h1 {
  max-width: 680px;
  margin: 1rem 0 0.65rem;
  color: #17324d;
  font-size: clamp(2rem, 3.2vw, 2.75rem);
  line-height: 1.12;
  letter-spacing: -0.025em;
 }
 .st-key-auth-welcome-card p {
  color: #315774;
  font-size: 1.02rem;
  line-height: 1.65;
 }
 .st-key-auth-welcome-note p {
  color: #52779b;
  font-size: 0.9rem;
  line-height: 1.5;
 }
 .st-key-auth-welcome-actions {
  margin-top: 1.25rem;
 }
 .st-key-auth-welcome-guest,
 .st-key-auth-welcome-patient {
  min-height: 118px;
  padding: 0.2rem;
  background: #ffffff;
  border-radius: 0.85rem !important;
 }
 .st-key-auth-welcome-guest {
  border-color: #bddedb !important;
 }
 .st-key-auth-welcome-patient {
  border-color: #52779b !important;
 }
 .st-key-auth-welcome-guest .stButton > button,
 .st-key-auth-welcome-patient .stButton > button {
  display: flex;
  align-items: center;
  justify-content: center;
  white-space: nowrap;
  min-height: 44px;
  padding-right: 0.25rem;
  padding-left: 0.25rem;
  border-radius: 0.75rem;
  font-weight: 700;
  font-size: 0.8rem;
 }
 .st-key-auth-welcome-guest .stButton > button {
  background: #117a78;
  border-color: #117a78;
  color: #ffffff;
 }
 .st-key-auth-welcome-patient .stButton > button {
  background: #ffffff;
  border-color: #52779b;
  color: #17324d;
 }
 .st-key-auth-welcome-guest button p,
 .st-key-auth-welcome-patient button p {
  margin: 0;
  font-size: 0.8rem;
  line-height: 1.2;
  white-space: nowrap;
 }
 .st-key-auth-welcome-guest button p {
  color: #ffffff;
 }
 .st-key-auth-welcome-patient button p {
  color: #17324d;
 }
 .st-key-auth-welcome-guest-copy p,
 .st-key-auth-welcome-patient-copy p {
  margin: 0.35rem 0 0;
  color: #52779b;
  font-size: 0.82rem;
  line-height: 1.35;
 }
 .st-key-auth-welcome-art {
  min-height: 360px;
  height: 100%;
  padding: 0.75rem;
  background: linear-gradient(145deg, #f7fbfd 0%, #eaf6f9 100%);
  border-color: #d3e6f0 !important;
 }
 .st-key-auth-welcome-art img {
  max-height: 290px;
  object-fit: contain;
 }
 .st-key-auth-welcome-info-strip {
  margin-top: 1.5rem;
  padding: 0.75rem 1rem;
  background: #edf7fb;
  border: 1px solid #d3e6f0;
  border-radius: 0.85rem;
 }
 .st-key-auth-welcome-info-educational,
 .st-key-auth-welcome-info-insight {
  border-right: 1px solid #d3e6f0;
  min-height: 52px;
 }
 .st-key-auth-welcome-info-strip p {
  margin: 0;
  color: #17324d;
  font-size: 0.9rem;
  line-height: 1.4;
 }
 .st-key-auth-welcome-info-strip .stCaption p {
  margin-top: 0.25rem;
  color: #52779b;
  font-size: 0.78rem;
 }
 .st-key-auth-welcome-art h3 {
  color: #17324d;
  font-size: 1.35rem;
  line-height: 1.3;
 }
 .st-key-auth-login-card, .st-key-auth-register-card {
  background: #eaf7f3;
  border-color: #cfe9df !important;
 }
 .st-key-auth-login-form-card, .st-key-auth-register-form-card {
  background: #ffffff;
 }
 .st-key-home-hero, .st-key-home-stat-records, .st-key-home-stat-features,
 .st-key-home-stat-algorithms, .st-key-home-stat-evaluation,
 .st-key-home-step-assessment, .st-key-home-step-model,
 .st-key-home-step-results, .st-key-home-awareness,
 .st-key-home-feature-assessment, .st-key-home-feature-results,
 .st-key-home-feature-health, .st-key-home-feature-recommendations,
 .st-key-home-feature-dataset, .st-key-home-feature-about,
 .st-key-about-project, .st-key-about-objectives,
 .st-key-about-workflow, .st-key-about-dataset, .st-key-about-limitations,
 .st-key-about-model-cta, .st-key-assessment-patient,
 .st-key-assessment-measurements, .st-key-assessment-examination,
 .st-key-assessment-exercise, .st-key-results-hero, .st-key-results-inputs,
 .st-key-results-factors, .st-key-results-next-steps, .st-key-health-bmi,
 .st-key-health-blood-pressure, .st-key-health-cholesterol, .st-key-health-heart-rate,
 .st-key-science-overview, .st-key-home-awareness-blood-pressure,
 .st-key-home-awareness-cholesterol, .st-key-home-awareness-lifestyle,
 .st-key-home-awareness-checkups {
  border: 1px solid #d8e5ef !important;
  border-radius: 1.15rem !important;
  box-shadow: 0 8px 22px rgba(23, 50, 77, 0.07);
  transition: box-shadow 180ms ease, transform 180ms ease;
 }
 .st-key-home-hero {
  background: linear-gradient(125deg, #ffffff 15%, #edf7fb 100%);
  box-shadow: 0 14px 34px rgba(23, 50, 77, 0.1);
 }
 .st-key-home-hero-art {
  min-height: 270px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: radial-gradient(circle, #d5ebf0 0 34%, #e8f4fa 35% 58%, #f6fbfd 59%);
  border-color: #d3e6f0 !important;
 }
 .st-key-about-model-cta {
  background: linear-gradient(125deg, #edf7fb 10%, #e3f2f5 100%);
  box-shadow: 0 12px 30px rgba(23, 50, 77, 0.09);
 }
 .st-key-home-step-assessment, .st-key-home-step-model,
 .st-key-home-step-results, .st-key-home-awareness,
 .st-key-home-feature-assessment, .st-key-home-feature-results,
 .st-key-home-feature-health, .st-key-home-feature-recommendations,
 .st-key-home-feature-dataset, .st-key-home-feature-about,
 .st-key-about-project, .st-key-about-objectives,
 .st-key-about-workflow, .st-key-about-dataset, .st-key-about-limitations {
  background: #ffffff;
 }
 .st-key-home-stat-records { background: #eaf5fb; border-color: #cfe4f1 !important; }
 .st-key-home-stat-features { background: #eaf7f3; border-color: #cfe9df !important; }
 .st-key-home-stat-algorithms { background: #f1edfa; border-color: #ded5f0 !important; }
 .st-key-home-stat-evaluation { background: #fff3ec; border-color: #f2dfd2 !important; }
 .st-key-home-feature-assessment { background: #eaf7f3; border-color: #cfe9df !important; }
 .st-key-home-feature-results { background: #f1edfa; border-color: #ded5f0 !important; }
 .st-key-home-feature-health { background: #edf7ee; border-color: #d6ead7 !important; }
 .st-key-home-feature-recommendations { background: #fff1ee; border-color: #f3d9d2 !important; }
 .st-key-home-feature-dataset { background: #eaf4fb; border-color: #d0e3f0 !important; }
 .st-key-home-feature-about { background: #f0f4f8; border-color: #dbe4ec !important; }
 .st-key-home-awareness-blood-pressure { background: #fff4ef; border-color: #f2dfd7 !important; }
 .st-key-home-awareness-cholesterol { background: #f1edfa; border-color: #ded5f0 !important; }
 .st-key-home-awareness-lifestyle { background: #edf7ee; border-color: #d6ead7 !important; }
 .st-key-home-awareness-checkups { background: #eaf4fb; border-color: #d0e3f0 !important; }
 .st-key-home-step-assessment, .st-key-home-step-model {
  position: relative;
 }
 .st-key-home-step-assessment::after, .st-key-home-step-model::after {
  content: "›";
  position: absolute;
  z-index: 1;
  top: 50%;
  right: -1.15rem;
  color: #117a78;
  font-size: 2rem;
  font-weight: 700;
 }
 .st-key-assessment-patient, .st-key-assessment-measurements,
 .st-key-assessment-examination, .st-key-assessment-exercise,
 .st-key-results-inputs, .st-key-results-factors, .st-key-results-next-steps,
 .st-key-health-bmi, .st-key-health-blood-pressure, .st-key-health-cholesterol,
 .st-key-health-heart-rate, .st-key-science-overview,
 .st-key-home-awareness {
  background: #ffffff;
 }
 @media (hover: hover) {
  .st-key-home-step-assessment:hover, .st-key-home-step-model:hover,
  .st-key-home-step-results:hover, .st-key-home-feature-assessment:hover,
  .st-key-home-feature-results:hover, .st-key-home-feature-health:hover,
  .st-key-home-feature-recommendations:hover, .st-key-home-feature-dataset:hover,
  .st-key-home-feature-about:hover {
   transform: translateY(-2px);
   box-shadow: 0 12px 28px rgba(23, 50, 77, 0.11);
  }
 }
 @media (max-width: 640px) {
  .st-key-auth-welcome-card {
   min-height: 0;
   padding: 1.25rem 1rem;
  }
  .st-key-auth-welcome-art {
   min-height: 260px;
   margin-top: 1rem;
  }
  .st-key-auth-welcome-info-strip {
   padding: 0.85rem 0.75rem;
  }
  .st-key-auth-welcome-info-educational,
  .st-key-auth-welcome-info-insight,
  .st-key-auth-welcome-info-powered {
   border-right: none !important;
   border-bottom: 1px solid #d3e6f0;
   padding: 0.65rem 0;
  }
  .st-key-auth-welcome-info-powered {
   border-bottom: none;
  }
  .st-key-home-step-assessment::after, .st-key-home-step-model::after {
   display: none;
  }
 }
 @media (prefers-reduced-motion: reduce) {
  .st-key-home-step-assessment, .st-key-home-step-model,
  .st-key-home-step-results, .st-key-home-feature-assessment,
  .st-key-home-feature-results, .st-key-home-feature-health,
  .st-key-home-feature-recommendations, .st-key-home-feature-dataset,
  .st-key-home-feature-about {
   transition: none;
  }
 }
 </style>
 """)
def dashboard(d,models):
 with st.container(border=True,key='home-hero'):
  hero,illustration=st.columns([3,2],vertical_alignment='center')
  with hero:
   st.markdown('### :material/ecg_heart: HeartSense')
   st.badge('HEART HEALTH · EDUCATIONAL TOOL',icon=':material/health_and_safety:',color='blue')
   st.title('Welcome to HeartSense!')
   st.subheader('Understand Your Heart. Make Informed Decisions.')
   st.write('Explore heart-health research, review an educational model assessment, and learn about common health measurements.')
   with st.container(horizontal=True):
    st.button(
     'Start heart assessment',
     type='primary',
     icon=':material/arrow_forward:',
     on_click=set_page,
     args=('Patient heart assessment',),
    )
    st.button(
     'Explore HeartSense',
     icon=':material/explore:',
     on_click=set_page,
     args=('About HeartSense',),
    )
   st.caption('Educational project only — not a diagnostic tool or medical advice.')
  with illustration:
    with st.container(border=True,key='home-hero-art'):
     st.markdown('## :material/ecg_heart:',text_alignment='center')
     st.markdown('### Heart health, made easier to explore',text_alignment='center')
     st.caption('Research insights, clear explanations, and health education.',text_alignment='center')
 st.header('HeartSense at a glance',icon=':material/insights:')
 st.caption('Research-project statistics — not patient health statistics.')
 statistics=[
  ('home-stat-records',':material/database:','Historical research records',f'{len(d):,}','Records in the processed Cleveland dataset.'),
  ('home-stat-features',':material/tune:','Original model input features',str(len(FEATURE_NAMES)),'Fields expected by the saved model.'),
  ('home-stat-algorithms',':material/model_training:','Machine learning algorithms',str(len(models)),'Algorithms compared during the project.'),
  ('home-stat-evaluation',':material/verified:','Model evaluation & validation','CV + test','Cross-validation and held-out test results.'),
 ]
 with st.grid(4,gap='small'):
  for key,icon,label,value,help_text in statistics:
   with st.container(border=True,key=key,height='stretch'):
    st.markdown(icon)
    st.metric(label,value,help=help_text,border=False)
 st.header('How HeartSense works',icon=':material/account_tree:')
 st.caption('A simple, transparent path from research measurements to educational results.')
 steps=[
  ('home-step-assessment',':material/assignment_ind:','Step 1 · Enter health information','Provide the medical measurements requested by the research model.'),
  ('home-step-model',':material/model_training:','Step 2 · Machine Learning analysis','The saved Machine Learning pipeline processes the provided information.'),
  ('home-step-results',':material/insights:','Step 3 · Review educational results','Explore the model’s output and understand its limitations.'),
 ]
 with st.grid(3,gap='medium'):
  for key,icon,title,description in steps:
   with st.container(border=True,key=key,height='stretch'):
    st.subheader(title,icon=icon)
    st.caption(description)
 st.header('Explore HeartSense',icon=':material/apps:')
 quick_link_cards=[
  ('home-feature-assessment',':material/monitor_heart:','Patient heart assessment','Enter the 13 original model inputs.','Patient heart assessment','Open assessment'),
  ('home-feature-results',':material/analytics:','Prediction results','Review your latest educational model output.','Prediction results','View results'),
  ('home-feature-health',':material/health_and_safety:','Health analytics','Explore general health measurements and context.','Health analytics','Explore analytics'),
  ('home-feature-recommendations',':material/favorite:','Health recommendations','Read general heart-health awareness guidance.','Health recommendations','Read guidance'),
  ('home-feature-dataset',':material/query_stats:','Dataset analytics','Explore patterns in historical research data.','Dataset analytics','Explore dataset'),
  ('home-feature-about',':material/menu_book:','About HeartSense','Understand the project, technologies, and limitations.','About HeartSense','About the project'),
 ]
 with st.grid(3,gap='small'):
  for key,icon,title,description,page,button_label in quick_link_cards:
   with st.container(border=True,key=key,height='stretch'):
    st.subheader(title,icon=icon)
    st.caption(description)
    st.space('stretch')
    st.button(
     button_label,
     key=f'{key}-button',
     on_click=set_page,
     args=(page,),
     width='stretch',
    )
 st.header('Heart health awareness',icon=':material/health_and_safety:')
 st.caption('Small, general educational reminders — personal health needs vary.')
 awareness_cards=[
  ('home-awareness-blood-pressure',':material/monitor_heart:','Know your blood pressure','Repeated readings and professional guidance provide more context than a single measurement.'),
  ('home-awareness-cholesterol',':material/water_drop:','Understand cholesterol','A full lipid panel and personal health history matter; total cholesterol alone is not the whole picture.'),
  ('home-awareness-lifestyle',':material/directions_walk:','Support healthy habits','Balanced nutrition, regular activity, and avoiding tobacco can support overall heart health.'),
  ('home-awareness-checkups',':material/calendar_month:','Keep up with checkups','Routine conversations with a healthcare professional can help you understand screenings and concerns.'),
 ]
 with st.grid(4,gap='small'):
  for key,icon,title,description in awareness_cards:
   with st.container(border=True,key=key,height='stretch'):
    st.subheader(title,icon=icon)
    st.caption(description)
 st.caption('This information is not a diagnosis or personalized treatment advice. For medical concerns, speak with a qualified healthcare professional.')

def main():
 st.set_page_config(page_title='HeartSense | Heart health insights',page_icon=':material/ecg_heart:',layout='wide')
 apply_design_styles()
 st.session_state.setdefault('history',[])
 st.session_state.setdefault('assessment_error',None)
 st.session_state.setdefault('assessment_result',None)
 st.session_state.setdefault('main_navigation','Home dashboard')
 auth.initialize_auth_state()
 if st.session_state.auth_mode=='welcome':
  auth.welcome_page()
  return
 if st.session_state.auth_mode=='login':
  auth.login_form()
  return
 if st.session_state.auth_mode=='register':
  auth.register_form()
  return
 try:artifact=load_artifact();m=artifact['selected_model'];models=artifact['models'];d=dataset();cv=cvdata();met=testdata()
 except Exception as e:st.error(f'Could not load existing project artifacts: {e}');st.stop()
 main_navigation={
  'Home dashboard':':material/dashboard:',
  'Patient heart assessment':':material/monitor_heart:',
  'Prediction results':':material/analytics:',
  'Health analytics':':material/health_and_safety:',
  'Health recommendations':':material/favorite:',
 }
 behind_model_navigation={
  'Dataset analytics':':material/query_stats:',
  'About HeartSense':':material/menu_book:',
 }
 navigation={**main_navigation,**behind_model_navigation,'Model insights & evaluation':':material/insights:'}
 if st.session_state.main_navigation not in navigation:
  st.session_state.main_navigation='Home dashboard'
 selected_page=st.session_state.main_navigation
 st.session_state['main_experience_navigation']=(
  selected_page if selected_page in main_navigation else None
 )
 st.session_state['behind_model_navigation']=(
  selected_page if selected_page in behind_model_navigation else None
 )
 nav_labels={
  'Home dashboard':'Home Dashboard',
  'Patient heart assessment':'Patient Heart Assessment',
  'Prediction results':'Prediction Results',
  'Health analytics':'Health Analytics',
  'Health recommendations':'Health Recommendations',
  'Dataset analytics':'Dataset Analytics',
  'About HeartSense':'About HeartSense',
 }
 with st.sidebar:
  st.markdown('## :material/ecg_heart: HeartSense')
  st.caption('Understand Your Heart. Make Informed Decisions.')
  if st.session_state.auth_mode=='guest':
   st.badge('Guest mode',icon=':material/person:',color='blue')
   st.button(
    'Create patient account',
    icon=':material/person_add:',
    on_click=auth.set_auth_page,
    args=('register',),
    width='stretch',
   )
  else:
   st.caption(f"Signed in as **{st.session_state.auth_user['full_name']}**")
   st.button(
    'Log out',
    icon=':material/logout:',
    on_click=auth.logout,
    width='stretch',
   )
  st.markdown('**MAIN EXPERIENCE**')
  st.radio(
   'Main experience',
   list(main_navigation),
   index=None,
   format_func=lambda page:f"{main_navigation[page]}  {nav_labels[page]}",
   label_visibility='collapsed',
   key='main_experience_navigation',
   on_change=select_navigation,
   args=('main_experience_navigation',),
  )
  st.markdown('**BEHIND THE MODEL**')
  st.radio(
   'Behind the model',
   list(behind_model_navigation),
   index=None,
   format_func=lambda page:f"{behind_model_navigation[page]}  {nav_labels[page]}",
   label_visibility='collapsed',
   key='behind_model_navigation',
   on_change=select_navigation,
   args=('behind_model_navigation',),
  )
  st.divider()
  st.caption('Historical research model · Educational use only')
 section=st.session_state.main_navigation
 if section not in ('Home dashboard','About HeartSense'):
  st.caption('Educational project only—not a diagnostic system, medical advice, or a medically validated risk estimate.')
 if section=='Home dashboard':dashboard(d,models)
 elif section=='Patient heart assessment':prediction(m)
 elif section=='Prediction results':results_dashboard()
 elif section=='Health analytics':health_analytics()
 elif section=='Health recommendations':health_recommendations()
 elif section=='Dataset analytics':analytics(d)
 elif section=='Model insights & evaluation':insights(models,cv,met)
 elif section=='About HeartSense':about(d)
 st.divider()
 st.caption('Model outputs do not diagnose disease or replace professional medical evaluation.')

if __name__=='__main__':main()

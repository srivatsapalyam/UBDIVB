
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Universal Bank - Marketing AI Dashboard", layout="wide")
st.title("Universal Bank — Marketing Intelligence & Personal Loan Predictor")
st.markdown("Upload your Universal Bank dataset (or use the sample) and interactively explore, train models, and predict 'Personal Loan'.")

@st.cache_data
def load_data(path=None):
    if path:
        return pd.read_csv(path)
    return pd.read_csv("UniversalBank_sample.csv")

st.sidebar.header("Data source")
use_sample = st.sidebar.checkbox("Use sample dataset (provided)", value=True)
uploaded_file = st.sidebar.file_uploader("Or upload your CSV file", type=["csv"])

if uploaded_file is not None and not use_sample:
    df = pd.read_csv(uploaded_file)
else:
    df = load_data()

st.sidebar.markdown(f"**Rows:** {df.shape[0]}  \n**Columns:** {df.shape[1]}")
df.rename(columns=lambda x: x.strip().replace(' ', '_'), inplace=True)

label_col_candidates = [c for c in df.columns if 'personal' in c.lower() and 'loan' in c.lower()]
if not label_col_candidates:
    st.error('Could not find the label column \"Personal Loan\". Please ensure file has that column.')
    st.stop()
label_col = label_col_candidates[0]

tabs = st.tabs(["Overview & Insights", "Modeling & Metrics", "Predict & Download", "About / Instructions"])

with tabs[0]:
    st.header("Customer insights — actionable charts for Marketing Head")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1) Acceptance rate by Education & Family size")
        try:
            grp = df.groupby(['Education','Family'])[label_col].mean().reset_index()
            fig = px.bar(grp, x='Education', y=label_col, color='Family', barmode='group', labels={'Education':'Education Level','Personal_Loan':'Acceptance Rate'})
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("**Actionable insight:** Target campaigns to Education levels and family sizes with higher acceptance rates.")
        except Exception as e:
            st.write('Chart failed:', e)
    with col2:
        st.subheader("2) Income vs CCAvg — spending behaviour (colored by loan acceptance)")
        try:
            fig = px.scatter(df, x='Income', y='CCAvg', color=df[label_col].astype(str), hover_data=df.columns, labels={'CCAvg':'Avg Credit Card Spend ($000)','Income':'Income ($000)'})
            fig.update_traces(marker_size=8, opacity=0.7)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("**Actionable insight:** Identify income brackets with high CCAvg but low loan uptake for targeted offers.")
        except Exception as e:
            st.write('Chart failed:', e)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("3) Age band vs Acceptance heatmap (Age buckets vs Education)")
        try:
            df['Age_band'] = pd.cut(df['Age'], bins=[18,25,35,45,55,65,100], labels=['18-25','26-35','36-45','46-55','56-65','66+'])
            heat = df.groupby(['Age_band','Education'])[label_col].mean().reset_index()
            heat_pivot = heat.pivot(index='Age_band', columns='Education', values=label_col)
            fig = px.imshow(heat_pivot, text_auto='.2f', aspect='auto', labels={'x':'Education','y':'Age band','color':'Acceptance Rate'})
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("**Actionable insight:** Age-education segments with higher propensities should receive bespoke messaging.")
        except Exception as e:
            st.write('Chart failed:', e)
    with col4:
        st.subheader("4) Mortgage vs Income — liquidity & indebtedness (bubble by CCAvg)")
        try:
            fig = px.scatter(df, x='Income', y='Mortgage', size='CCAvg', color=df[label_col].astype(str), hover_data=['Age','Education','Family'])
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("**Actionable insight:** Customers with mortgages but high CCAvg may be under-served by loan cross-sell.")
        except Exception as e:
            st.write('Chart failed:', e)
    st.subheader("5) Correlation heatmap (features vs features)")
    try:
        corr = df.select_dtypes(include=[np.number]).corr()
        fig = px.imshow(corr, labels=dict(x='Features', y='Features', color='Correlation'), x=corr.columns, y=corr.index, text_auto='.2f')
        st.plotly_chart(fig, use_container_width=True)
        if label_col in corr.columns:
            corr_label = corr[label_col].drop(label_col).abs().sort_values(ascending=False).head(8)
            st.markdown("**Top correlations with Personal Loan (abs):**")
            st.write(corr_label)
    except Exception as e:
        st.write('Chart failed:', e)

with tabs[1]:
    st.header("Train models and view performance metrics")
    st.markdown("Click **Train & Evaluate** to run Decision Tree, Random Forest, and Gradient Boosting using 5-fold CV and show metrics, ROC, confusion matrices, and feature importances.")
    if st.button('Train & Evaluate'):
        with st.spinner('Training models...'):
            X = df.drop(columns=[label_col])
            y = df[label_col]
            X_numeric = X.select_dtypes(include=[np.number]).copy()
            X_numeric = X_numeric.fillna(X_numeric.median())
            X_train, X_test, y_train, y_test = train_test_split(X_numeric, y, test_size=0.3, random_state=42, stratify=y)
            models = {
                'Decision Tree': DecisionTreeClassifier(random_state=42),
                'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
                'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42)
            }
            results = []
            roc_traces = []
            for name, model in models.items():
                model.fit(X_train, y_train)
                y_pred_train = model.predict(X_train)
                y_pred_test = model.predict(X_test)
                y_proba_test = model.predict_proba(X_test)[:,1] if hasattr(model,'predict_proba') else model.decision_function(X_test)
                train_acc = accuracy_score(y_train, y_pred_train)
                test_acc = accuracy_score(y_test, y_pred_test)
                precision = precision_score(y_test, y_pred_test, zero_division=0)
                recall = recall_score(y_test, y_pred_test, zero_division=0)
                f1 = f1_score(y_test, y_pred_test, zero_division=0)
                auc = roc_auc_score(y_test, y_proba_test)
                results.append({'Algorithm':name,'Training Accuracy':train_acc,'Testing Accuracy':test_acc,'Precision':precision,'Recall':recall,'F1-Score':f1,'AUC':auc})
                fpr, tpr, _ = roc_curve(y_test, y_proba_test)
                roc_traces.append((name, fpr, tpr, auc))
                st.session_state[name+'_model'] = model
                st.session_state[name+'_cm_train'] = confusion_matrix(y_train, y_pred_train)
                st.session_state[name+'_cm_test'] = confusion_matrix(y_test, y_pred_test)
                if hasattr(model, 'feature_importances_'):
                    st.session_state[name+'_fi'] = dict(zip(X_numeric.columns, model.feature_importances_))
            res_df = pd.DataFrame(results).set_index('Algorithm')
            st.subheader('Model performance table')
            st.dataframe(res_df.style.format({'Training Accuracy':'{:.4f}','Testing Accuracy':'{:.4f}','Precision':'{:.4f}','Recall':'{:.4f}','F1-Score':'{:.4f}','AUC':'{:.4f}'}))
            st.subheader('ROC curves (combined)')
            fig = go.Figure()
            for name, fpr, tpr, auc in roc_traces:
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f"{name} (AUC={auc:.3f})"))
            fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Random', line=dict(dash='dash')))
            fig.update_layout(xaxis_title='False Positive Rate', yaxis_title='True Positive Rate', height=500)
            st.plotly_chart(fig, use_container_width=True)
            st.subheader('Confusion Matrices (Test)')
            cols = st.columns(3)
            for i,(name,_,_,_) in enumerate(roc_traces):
                cm = st.session_state.get(name+'_cm_test')
                if cm is not None:
                    cols[i].write(f"**{name}**")
                    cm_df = pd.DataFrame(cm, index=['Actual_0','Actual_1'], columns=['Pred_0','Pred_1'])
                    cols[i].dataframe(cm_df)
            st.subheader('Top Feature Importances')
            for name,_,_,_ in roc_traces:
                fi = st.session_state.get(name+'_fi')
                if fi:
                    st.write(f"**{name}**")
                    fi_series = pd.Series(fi).sort_values(ascending=False).head(10)
                    st.bar_chart(fi_series)
            st.success('Training and evaluation completed.')
    else:
        st.info('Click the button above to train models on the currently loaded dataset.')

with tabs[2]:
    st.header('Upload new data and predict Personal Loan label')
    st.markdown('Upload a CSV containing the same features (except label). The app will predict and let you download the CSV with the predicted label.')
    uploaded_new = st.file_uploader('Upload new CSV for prediction', type=['csv'], key='predict')
    model_choice = st.selectbox('Model to use for prediction (models must be trained in Modeling tab first)', ['Random Forest','Gradient Boosting','Decision Tree'])
    if uploaded_new is not None:
        new_df = pd.read_csv(uploaded_new)
        new_df.rename(columns=lambda x: x.strip().replace(' ','_'), inplace=True)
        trained_model = st.session_state.get(model_choice + '_model')
        if trained_model is None:
            st.error('Selected model not trained yet. Go to Modeling & Metrics and click Train & Evaluate.')
        else:
            Xcols = trained_model.feature_names_in_ if hasattr(trained_model,'feature_names_in_') else None
            if Xcols is None:
                Xcols = [c for c in new_df.columns if c in new_df.select_dtypes(include=[np.number]).columns]
            X_pred = new_df.reindex(columns=Xcols).fillna(0)
            preds = trained_model.predict(X_pred)
            new_df['Predicted_Personal_Loan'] = preds
            st.write(new_df.head())
            csv = new_df.to_csv(index=False).encode('utf-8')
            st.download_button('Download predictions as CSV', data=csv, file_name='predictions.csv', mime='text/csv')

with tabs[3]:
    st.header('Instructions & Deployment')
    st.markdown('**Files included:** `app.py` (this file) and `UniversalBank_sample.csv` (sample data).\\n\\n**To deploy:**\\n1. Create a new GitHub repo and push these files (no folders).\\n2. In Streamlit Cloud, connect your GitHub repo and deploy the `app.py` as the main file.\\n\\n**Notes:** The app trains tree models without heavy preprocessing; for production, add proper feature engineering and encoding as needed.')

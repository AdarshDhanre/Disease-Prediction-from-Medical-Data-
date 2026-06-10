import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix

def plot_model_comparison(results):
    """
    Plots a grouped bar chart comparing performance metrics across models.
    """
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    fig = go.Figure()
    
    for metric in metrics:
        values = [results[m][metric] for m in models]
        fig.add_trace(go.Bar(
            name=metric.capitalize().replace('_', ' '),
            x=models,
            y=values,
            text=[f"{v:.3f}" for v in values],
            textposition='auto'
        ))
        
    fig.update_layout(
        title="Model Performance Comparison",
        barmode='group',
        yaxis_title="Score",
        yaxis_range=[0, 1.05],
        template="plotly_dark",
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

def plot_confusion_matrix_plotly(y_true, y_pred, labels=['Negative', 'Positive']):
    """
    Plots an interactive confusion matrix heatmap using Plotly.
    """
    cm = confusion_matrix(y_true, y_pred)
    df_cm = pd.DataFrame(cm, index=labels, columns=labels)
    
    fig = px.imshow(
        df_cm,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Viridis",
        labels=dict(x="Predicted Label", y="True Label", color="Count")
    )
    fig.update_layout(
        title="Confusion Matrix Heatmap",
        template="plotly_dark",
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_roc_curves(results):
    """
    Plots ROC curves for all trained models in a single interactive Plotly figure.
    """
    fig = go.Figure()
    
    # Add diagonal random line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        line=dict(dash='dash', color='gray'),
        name='Random Classifier (AUC = 0.5)'
    ))
    
    for model_name, metrics in results.items():
        fig.add_trace(go.Scatter(
            x=metrics['fpr'],
            y=metrics['tpr'],
            mode='lines',
            name=f"{model_name} (AUC = {metrics['roc_auc']:.3f})"
        ))
        
    fig.update_layout(
        title="Receiver Operating Characteristic (ROC) Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        yaxis_range=[0, 1.05],
        xaxis_range=[0, 1.05],
        template="plotly_dark",
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(yanchor="bottom", y=0.01, xanchor="right", x=0.99)
    )
    return fig

def plot_feature_importance(model, model_name, feature_names):
    """
    Extracts and plots feature importances or coefficients for a model.
    """
    importances = None
    title = f"Feature Importance ({model_name})"
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = model.coef_[0]
        title = f"Feature Coefficients / Weights ({model_name})"
        
    if importances is None:
        return None
        
    df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    
    # Sort features by absolute value for ordering, but keep actual signs for coefficients
    if hasattr(model, 'coef_'):
        df['AbsImportance'] = df['Importance'].abs()
        df = df.sort_values(by='AbsImportance', ascending=True)
        df = df.drop(columns=['AbsImportance'])
    else:
        df = df.sort_values(by='Importance', ascending=True)
        
    # Limit to top 15 features if too many (like in breast cancer, which has 30)
    if len(df) > 15:
        df = df.tail(15)
        title += " (Top 15 Features)"
        
    fig = px.bar(
        df,
        y='Feature',
        x='Importance',
        orientation='h',
        title=title,
        text_auto='.3f',
        color='Importance' if not hasattr(model, 'coef_') else None,
        color_continuous_scale='Bluered_r' if not hasattr(model, 'coef_') else None
    )
    
    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=40, r=40, t=60, b=40),
        xaxis_title="Importance/Coefficient Value",
        yaxis_title=""
    )
    return fig

def plot_correlation_heatmap(df, title="Feature Correlation Heatmap"):
    """
    Plots correlation matrix heatmap of the input DataFrame.
    """
    corr = df.corr()
    
    fig = px.imshow(
        corr,
        text_auto=False, # Disable to prevent clutter on high dimensions
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        title=title
    )
    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_target_distribution(y, target_names=['Negative', 'Positive']):
    """
    Plots a pie chart representing the class counts of target variables.
    """
    counts = y.value_counts().reset_index()
    counts.columns = ['Class', 'Count']
    counts['Class Name'] = counts['Class'].map(lambda x: target_names[int(x)] if int(x) < len(target_names) else f"Class {x}")
    
    fig = px.pie(
        counts,
        names='Class Name',
        values='Count',
        title="Target Class Distribution",
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

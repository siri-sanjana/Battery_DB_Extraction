"""
app.py - Streamlit UI for Battery Data Extraction
Connects to backend.py for processing logic
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil
import matplotlib.pyplot as plt
import seaborn as sns
import time
from typing import Dict, List, Any

# Import backend functions
from backend import process_pdfs_batch


# ===========================
# Page Configuration
# ===========================

st.set_page_config(
    page_title="Battery Data Extraction with XAI",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ===========================
# Custom Styling
# ===========================

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeeba;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ===========================
# Visualization Functions
# ===========================

def create_xai_dashboard(df: pd.DataFrame, xai_results: Dict) -> plt.Figure:
    """Create comprehensive XAI dashboard"""
    if df.empty:
        return None
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Explainable AI Dashboard - Battery Data Extraction', 
                 fontsize=16, fontweight='bold')
    
    # 1. Property distribution
    ax1 = axes[0, 0]
    property_counts = df['property_type'].value_counts()
    ax1.bar(range(len(property_counts)), property_counts.values, color='steelblue')
    ax1.set_xticks(range(len(property_counts)))
    ax1.set_xticklabels(property_counts.index, rotation=45, ha='right')
    ax1.set_ylabel('Count')
    ax1.set_title('Extracted Property Types')
    ax1.grid(axis='y', alpha=0.3)
    
    # 2. Value distributions
    ax2 = axes[0, 1]
    properties = df['property_type'].unique()
    for prop in properties:
        prop_values = df[df['property_type'] == prop]['value']
        if len(prop_values) > 0:
            ax2.hist(prop_values, alpha=0.6, label=prop, bins=15)
    ax2.set_xlabel('Value')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Value Distributions')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. Compound frequency
    ax3 = axes[0, 2]
    top_compounds = df['chemical_compound'].value_counts().head(10)
    ax3.barh(range(len(top_compounds)), top_compounds.values, color='coral')
    ax3.set_yticks(range(len(top_compounds)))
    ax3.set_yticklabels(top_compounds.index, fontsize=8)
    ax3.set_xlabel('Frequency')
    ax3.set_title('Top 10 Compounds')
    ax3.grid(axis='x', alpha=0.3)
    
    # 4. SHAP feature importance
    ax4 = axes[1, 0]
    if xai_results.get('shap') and 'feature_importance' in xai_results['shap']:
        top_feats = dict(xai_results['shap']['feature_importance'][:8])
        ax4.barh(range(len(top_feats)), list(top_feats.values()), color='green', alpha=0.7)
        ax4.set_yticks(range(len(top_feats)))
        ax4.set_yticklabels(list(top_feats.keys()), fontsize=8)
        ax4.set_xlabel('SHAP Importance')
        ax4.set_title('Feature Importance (SHAP)')
        ax4.grid(axis='x', alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'SHAP not available', ha='center', va='center')
        ax4.set_title('Feature Importance')
    
    # 5. Source file distribution
    ax5 = axes[1, 1]
    source_counts = df['source_file'].value_counts()
    ax5.bar(range(len(source_counts)), source_counts.values, color='purple', alpha=0.7)
    ax5.set_xticks(range(len(source_counts)))
    ax5.set_xticklabels([s[:15] + '...' if len(s) > 15 else s for s in source_counts.index], 
                        rotation=45, ha='right', fontsize=8)
    ax5.set_ylabel('Records')
    ax5.set_title('Records per Source File')
    ax5.grid(axis='y', alpha=0.3)
    
    # 6. Model confidence
    ax6 = axes[1, 2]
    if xai_results.get('shap') and 'model_score' in xai_results['shap']:
        model_score = xai_results['shap']['model_score']
        scores = ['Model\nAccuracy', 'Feature\nReliability']
        values = [model_score, min(model_score + 0.1, 1.0)]
        colors_bar = ['green' if v > 0.7 else 'orange' if v > 0.5 else 'red' for v in values]
        
        ax6.barh(range(len(scores)), values, color=colors_bar, alpha=0.7)
        ax6.set_xlim(0, 1)
        ax6.set_yticks(range(len(scores)))
        ax6.set_yticklabels(scores, fontsize=9)
        ax6.set_xlabel('Score')
        ax6.set_title('Model Confidence')
        ax6.grid(axis='x', alpha=0.3)
        
        for i, v in enumerate(values):
            ax6.text(v + 0.02, i, f'{v:.1%}', va='center', fontsize=9)
    else:
        ax6.text(0.5, 0.5, 'Model metrics\nnot available', ha='center', va='center')
        ax6.set_title('Model Confidence')
    
    plt.tight_layout()
    return fig


def generate_recommendations(xai_results: Dict) -> List[str]:
    """Generate actionable recommendations from XAI results"""
    recommendations = []
    
    if not xai_results.get('shap') or 'feature_importance' not in xai_results['shap']:
        return ["Process more papers to generate recommendations"]
    
    top_features = dict(xai_results['shap']['feature_importance'][:5])
    model_score = xai_results['shap'].get('model_score', 0)
    
    if top_features.get('chemical_mentions', 0) > 0.15:
        recommendations.append("✓ Prioritize chunks with multiple chemical formulas")
    
    if any('measurement' in k for k in top_features.keys()):
        recommendations.append("✓ Focus on sections with measurement patterns (numbers + units)")
    
    if top_features.get('has_table_markers', 0) > 0.1:
        recommendations.append("✓ Extract more content from tables and figures")
    
    if top_features.get('keyword_density', 0) > 0.1:
        recommendations.append("✓ Focus on results/discussion sections (high keyword density)")
    
    if model_score < 0.5:
        recommendations.append("⚠️ Low predictive power - consider more diverse training data")
    elif model_score > 0.8:
        recommendations.append("✓ High confidence in feature importance rankings")
    
    return recommendations if recommendations else ["No specific recommendations available"]


# ===========================
# Main Processing Wrapper
# ===========================

def process_pdfs_ui(pdf_files, api_key: str, max_chunks: int = 12, enable_xai: bool = True):
    """Wrapper to process PDFs with UI feedback"""
    temp_dir = Path(tempfile.mkdtemp())
    
    try:
        # Save uploaded files to temp directory
        pdf_paths = []
        for pdf_file in pdf_files:
            pdf_path = temp_dir / pdf_file.name
            with open(pdf_path, 'wb') as f:
                f.write(pdf_file.getbuffer())
            pdf_paths.append(pdf_path)
        
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        def progress_callback(current, total, message):
            progress_bar.progress(current / total)
            status_text.text(message)
            # Reduced sleep time, rate limiting now handled in backend
            time.sleep(0.5)
        
        # Process PDFs using backend
        results = process_pdfs_batch(
            pdf_paths=pdf_paths,
            api_key=api_key,
            max_chunks=max_chunks,
            enable_xai=enable_xai,
            progress_callback=progress_callback
        )
        
        progress_bar.empty()
        status_text.empty()
        
        return results
    
    finally:
        # Cleanup temp directory
        shutil.rmtree(temp_dir, ignore_errors=True)


# ===========================
# Streamlit UI Components
# ===========================

def render_sidebar() -> tuple:
    """Render sidebar configuration"""
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        st.markdown("### 🔑 API Key")
        st.markdown("[Get your free Groq API key](https://console.groq.com/keys)")
        api_key = st.text_input("Groq API Key", type="password", 
                                help="Free tier: 30 requests/min")
        
        st.markdown("### 📊 Settings")
        max_chunks = st.slider("Max chunks per paper", 5, 20, 12, 
                              help="More chunks = better coverage but slower")
        enable_xai = st.checkbox("Enable SHAP Analysis", value=True, 
                                help="Explainable AI insights")
        
        st.markdown("---")
        st.markdown("### 📖 About")
        st.markdown("""
        **Extracts:**
        - Specific capacity (mAh/g)
        - Volumetric capacity (mAh/cm³)
        - Lithiation potential (V)
        - Delithiation potential (V)
        - Theoretical potential (V)
        - Voltage (V)
        - Voltage hysteresis (V)
        - Electronic conductivity (S/m)
        - Ionic conductivity (S/cm)
        - Volume expansion (fraction)
        
        **Features:**
        - Tabula table extraction
        - Space-separated format support
        - Excludes abstract & references
        - Groq LLM (Free)
        - SHAP for XAI
        
        **Tech Stack:**
        - Backend: `backend.py`
        - UI: `app.py` (Streamlit)
        """)
    
    return api_key, max_chunks, enable_xai


def render_upload_tab(api_key: str, max_chunks: int, enable_xai: bool):
    """Render upload and extraction tab"""
    st.header("Upload PDF Files")
    
    st.markdown("""
    <div class="info-box">
    📝 <strong>Note:</strong> The system automatically excludes abstracts and references 
    sections from text processing. Tables are extracted using Tabula for better accuracy.
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=['pdf'],
        accept_multiple_files=True,
        help="Upload research papers with battery data"
    )
    
    if uploaded_files and api_key:
        st.info(f"📄 {len(uploaded_files)} file(s) uploaded")
        
        if st.button("🚀 Start Extraction", type="primary"):
            with st.spinner("Processing PDFs..."):
                results = process_pdfs_ui(uploaded_files, api_key, max_chunks, enable_xai)
                st.session_state['results'] = results
                st.success("✅ Extraction complete!")
                st.rerun()
    
    elif uploaded_files and not api_key:
        st.warning("⚠️ Please enter your Groq API key in the sidebar")
    else:
        st.info("👆 Upload PDF files to begin")


def render_results_tab():
    """Render results and data visualization tab"""
    if 'results' not in st.session_state:
        st.info("👈 Upload and process PDFs to see results here")
        return
    
    results = st.session_state['results']
    df = pd.DataFrame(results['valid'])
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📄 Files Processed", results['report']['input_files'])
    with col2:
        st.metric("📝 Raw Records", results['report']['records_raw'])
    with col3:
        st.metric("✅ Valid Records", results['report']['records_valid'])
    with col4:
        st.metric("⚠️ Errors", len(results['report']['errors']))
    
    if not df.empty:
        st.markdown("---")
        st.subheader("📋 Extracted Data")
        
        # Add filters
        col1, col2 = st.columns(2)
        with col1:
            property_filter = st.multiselect(
                "Filter by Property Type",
                options=df['property_type'].unique(),
                default=df['property_type'].unique()
            )
        with col2:
            compound_filter = st.multiselect(
                "Filter by Compound",
                options=df['chemical_compound'].unique(),
                default=df['chemical_compound'].unique()
            )
        
        # Apply filters
        filtered_df = df[
            (df['property_type'].isin(property_filter)) &
            (df['chemical_compound'].isin(compound_filter))
        ]
        
        st.dataframe(filtered_df, use_container_width=True, height=400)
        
        # Download buttons
        col1, col2 = st.columns(2)
        with col1:
            csv = filtered_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Filtered CSV",
                data=csv,
                file_name="battery_data_filtered.csv",
                mime="text/csv",
                type="primary"
            )
        with col2:
            csv_all = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download All CSV",
                data=csv_all,
                file_name="battery_data_all.csv",
                mime="text/csv"
            )
        
        # Summary statistics
        st.markdown("---")
        st.subheader("📊 Summary Statistics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Property Type Distribution**")
            prop_counts = filtered_df['property_type'].value_counts()
            st.bar_chart(prop_counts)
        
        with col2:
            st.markdown("**Top 10 Compounds**")
            compound_counts = filtered_df['chemical_compound'].value_counts().head(10)
            st.bar_chart(compound_counts)
        
        # Detailed statistics
        st.markdown("---")
        st.subheader("📈 Value Statistics by Property")
        
        for prop_type in filtered_df['property_type'].unique():
            prop_data = filtered_df[filtered_df['property_type'] == prop_type]
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric(f"{prop_type} - Count", len(prop_data))
            with col2:
                st.metric(f"{prop_type} - Mean", f"{prop_data['value'].mean():.2f}")
            with col3:
                st.metric(f"{prop_type} - Min", f"{prop_data['value'].min():.2f}")
            with col4:
                st.metric(f"{prop_type} - Max", f"{prop_data['value'].max():.2f}")
    
    else:
        st.warning("⚠️ No valid records extracted. Try increasing max_chunks or check PDF content.")
    
    # Errors section
    if results['report']['errors']:
        with st.expander("⚠️ View Errors"):
            for error in results['report']['errors']:
                st.text(f"• {error}")


def render_xai_tab(enable_xai: bool):
    """Render XAI insights tab"""
    if 'results' not in st.session_state:
        st.info("👈 Upload and process PDFs to see explainability insights")
        return
    
    if not enable_xai:
        st.warning("⚠️ XAI is disabled. Enable it in the sidebar settings.")
        return
    
    results = st.session_state['results']
    df = pd.DataFrame(results['valid'])
    
    if not results['xai'].get('shap') or 'error' in results['xai']['shap']:
        error_msg = results['xai'].get('shap', {}).get('error', 
                    'SHAP analysis requires at least 3 chunks with results.')
        st.info(f"ℹ️ {error_msg}\n\nProcess more PDFs or increase max_chunks.")
        return
    
    shap_results = results['xai']['shap']
    
    st.header("🔍 SHAP Analysis")
    
    # Model performance
    model_score = shap_results.get('model_score', 0)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Model R² Score", f"{model_score:.3f}")
    with col2:
        confidence = "High" if model_score > 0.8 else "Medium" if model_score > 0.5 else "Low"
        st.metric("Confidence Level", confidence)
    with col3:
        st.metric("Features Analyzed", len(shap_results['feature_importance']))
    
    # Feature importance table
    st.markdown("---")
    st.subheader("📊 Feature Importance")
    importance_df = pd.DataFrame(
        shap_results['feature_importance'][:10],
        columns=['Feature', 'SHAP Value']
    )
    importance_df['SHAP Value'] = importance_df['SHAP Value'].round(4)
    st.dataframe(importance_df, use_container_width=True)
    
    # SHAP plots
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("SHAP Summary Plot")
        if 'fig_summary' in shap_results:
            st.pyplot(shap_results['fig_summary'])
    
    with col2:
        st.subheader("Feature Importance Bar Plot")
        if 'fig_importance' in shap_results:
            st.pyplot(shap_results['fig_importance'])
    
    # Comprehensive dashboard
    if not df.empty:
        st.markdown("---")
        st.subheader("📊 Comprehensive XAI Dashboard")
        dashboard_fig = create_xai_dashboard(df, results['xai'])
        if dashboard_fig:
            st.pyplot(dashboard_fig)
    
    # Recommendations
    st.markdown("---")
    st.subheader("💡 Actionable Recommendations")
    recommendations = generate_recommendations(results['xai'])
    
    for rec in recommendations:
        if rec.startswith("✓"):
            st.success(rec)
        elif rec.startswith("⚠️"):
            st.warning(rec)
        else:
            st.info(rec)


# ===========================
# Main Application
# ===========================

def main():
    st.markdown('<h1 class="main-header">🔋 Battery Data Extraction with Explainable AI</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    Extract battery performance data from research papers using **LLM** + **SHAP** for explainability.
    Tables extracted with **Tabula**, abstracts and references automatically excluded.
    """)
    
    # Sidebar configuration
    api_key, max_chunks, enable_xai = render_sidebar()
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["📤 Upload & Extract", "📊 Results", "🔍 XAI Insights"])
    
    with tab1:
        render_upload_tab(api_key, max_chunks, enable_xai)
    
    with tab2:
        render_results_tab()
    
    with tab3:
        render_xai_tab(enable_xai)


if __name__ == "__main__":
    main()
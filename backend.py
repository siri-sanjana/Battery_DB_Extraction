"""
backend.py - Battery Data Extraction Backend
Handles PDF processing, LLM extraction, and XAI analysis
"""

import pandas as pd
import json
import re
import requests
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
import matplotlib.pyplot as plt
import pdfplumber
import tabula
import shap
from sklearn.ensemble import RandomForestRegressor


# ===========================
# Text Processing
# ===========================

def clean_text(text: str) -> str:
    """Clean and normalize extracted text"""
    if not text:
        return ''
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)  # Remove hyphenation
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)    # Single newlines to spaces
    text = re.sub(r'\s+', ' ', text)                 # Normalize whitespace
    return text.strip()


def extract_doi(text: str) -> str:
    """Extract DOI from text"""
    if not text:
        return ''
    m = re.search(r'10\.\d{4,9}/[-._;()/:A-Z0-9]+', text, flags=re.I)
    return m.group(0) if m else ''


def remove_abstract_and_references(text: str) -> str:
    """Remove abstract and references sections from paper text"""
    # Remove abstract section
    abstract_pattern = r'(?i)(abstract|summary)\s*[:\n].*?(?=\n\s*\n|\n[A-Z]|\n\d+\.?\s+[A-Z])'
    text = re.sub(abstract_pattern, '', text, flags=re.DOTALL)
    
    # Remove references section (everything after "References" or "Bibliography")
    ref_pattern = r'(?i)\n\s*(references|bibliography|works\s+cited)\s*\n.*$'
    text = re.sub(ref_pattern, '', text, flags=re.DOTALL)
    
    return text


# ===========================
# PDF Ingestion
# ===========================

def extract_tables_with_tabula(pdf_path: Path) -> List[str]:
    """Extract tables from PDF using Tabula"""
    tables = []
    
    try:
        # Extract all tables from PDF using the better approach
        dfs = tabula.read_pdf(
            str(pdf_path),
            pages='all',
            multiple_tables=True,
            silent=True
        )
        
        for i, df in enumerate(dfs):
            if df is not None and not df.empty:
                # Clean the dataframe
                # Remove columns that are all NaN
                df = df.dropna(axis=1, how='all')
                # Remove rows that are all NaN
                df = df.dropna(axis=0, how='all')
                
                # Skip if empty after cleaning
                if df.empty:
                    continue
                
                # Convert DataFrame to string - use simple format without |
                # This handles tables with various formats
                table_lines = []
                
                # Add header
                header = ' '.join([str(col) for col in df.columns])
                table_lines.append(header)
                table_lines.append('-' * len(header))
                
                # Add rows (up to 30 rows)
                for idx, row in df.head(30).iterrows():
                    row_str = ' '.join([str(val) for val in row.values if pd.notna(val)])
                    if row_str.strip():
                        table_lines.append(row_str)
                
                table_str = '\n'.join(table_lines)
                
                # Only add if table has actual content (numbers)
                if any(char.isdigit() for char in table_str):
                    tables.append(f"[Table {i+1}]\n{table_str}")
    
    except Exception as e:
        print(f"Tabula extraction error: {e}")
        # Fallback to pdfplumber for table extraction
        try:
            with pdfplumber.open(str(pdf_path)) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_tables = page.extract_tables() or []
                    for t_idx, t in enumerate(page_tables):
                        if t and len(t) > 1:
                            # Simple space-separated format
                            table_lines = []
                            for row in t[:30]:
                                if row:
                                    row_str = ' '.join([str(c) if c else '' for c in row])
                                    if row_str.strip():
                                        table_lines.append(row_str)
                            
                            table_str = '\n'.join(table_lines)
                            if any(char.isdigit() for char in table_str):
                                tables.append(f"[Table p{page_num+1}-{t_idx+1}]\n{table_str}")
        except Exception as fallback_error:
            print(f"Fallback table extraction error: {fallback_error}")
    
    return tables


def ingest_paper(pdf_path: Path) -> Dict[str, Any]:
    """
    Ingest PDF paper and extract text and tables
    Excludes abstract and references from text processing
    """
    parts: List[str] = []
    
    # Extract text using pdfplumber
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ''
            parts.append(page_text)
    
    # Combine and clean text
    full_text = clean_text('\n\n'.join(parts))
    
    # Remove abstract and references
    processed_text = remove_abstract_and_references(full_text)
    
    # Extract tables using Tabula
    tables = extract_tables_with_tabula(pdf_path)
    
    return {
        'source_file': pdf_path.name,
        'full_text': processed_text,
        'tables': tables,
        'doi': extract_doi(full_text)
    }


# ===========================
# Pattern Matching
# ===========================

VALUE_UNIT_PATTERNS = [
    # Capacity patterns
    (re.compile(r'(\d+(?:\.\d+)?)\s*(mAh/g|mAh\s*g[-−]1)', re.I), 'capacity'),
    (re.compile(r'(\d+(?:\.\d+)?)\s*(Ah/kg|Ah\s*kg[-−]1)', re.I), 'capacity'),
    (re.compile(r'(\d+(?:\.\d+)?)\s*(mAh/cm3|mAh\s*cm[-−]3)', re.I), 'volumetric_capacity'),
    
    # Voltage/Potential patterns
    (re.compile(r'(\d+(?:\.\d+)?)\s*(V|volt)\b', re.I), 'voltage'),
    (re.compile(r'(\d+(?:\.\d+)?)\s*mV\b', re.I), 'voltage'),
    
    # Conductivity patterns
    (re.compile(r'(\d+(?:\.\d+)?(?:e[-−]?\d+)?)\s*(S/cm|S\s*cm[-−]1|mS/cm)', re.I), 'conductivity'),
    (re.compile(r'(\d+(?:\.\d+)?(?:e[-−]?\d+)?)\s*(S/m|S\s*m[-−]1)', re.I), 'electronic_conductivity'),
    
    # Volume expansion patterns
    (re.compile(r'(\d+(?:\.\d+)?)\s*%', re.I), 'volume_expansion'),
]

CHEM_PATTERNS = [
    re.compile(r'\b(Li[A-Z][a-z0-9]*(?:[A-Z][a-z0-9]*)*)\b'),
    re.compile(r'\b(Na[A-Z][a-z0-9]*(?:[A-Z][a-z0-9]*)*)\b'),
    re.compile(r'\b([A-Z][a-z]?\d+[A-Z][a-z]?\d*)\b'),
]


def find_context(text: str, start: int, end: int, chars: int = 600) -> str:
    """Extract context around a match"""
    left = max(0, start - chars)
    right = min(len(text), end + chars)
    return text[left:right].strip()


def select_chunks(text: str, tables: List[str], max_chunks: int = 12) -> List[str]:
    """Select relevant text chunks for extraction"""
    chunks = []
    
    # Priority 1: Chunks with measurement patterns
    for pattern, prop in VALUE_UNIT_PATTERNS:
        for m in pattern.finditer(text):
            chunk = find_context(text, m.start(), m.end(), 500)
            if len(chunk) > 80:
                chunks.append((chunk, 15))
    
    # Priority 2: Tables (already processed, no abstract/references)
    for table in tables:
        if re.search(r'\d+(?:\.\d+)?', table):
            chunks.append((table, 12))
    
    # Priority 3: Chemical-rich paragraphs
    for para in text.split('\n\n'):
        if len(para) < 100:
            continue
        
        chem_count = sum(1 for p in CHEM_PATTERNS for _ in p.finditer(para))
        num_count = len(re.findall(r'\d+(?:\.\d+)?', para))
        
        if chem_count >= 1 and num_count >= 3:
            score = chem_count * 2 + num_count * 0.5
            chunks.append((para, score))
    
    # Sort by score and deduplicate
    chunks.sort(key=lambda x: x[1], reverse=True)
    
    unique = []
    seen = set()
    for chunk_text, score in chunks:
        norm = re.sub(r'\s+', ' ', chunk_text)[:200]
        if norm not in seen:
            seen.add(norm)
            unique.append(chunk_text)
            if len(unique) >= max_chunks:
                break
    
    return unique


# ===========================
# LLM Integration
# ===========================

def build_extraction_prompt(chunk_text: str, doi: str = '') -> str:
    """Build prompt for LLM extraction"""
    return f"""Extract battery data as JSON array. Find chemical compounds with their measured properties.

Output format (JSON only):
[{{"compound":"name","property":"PropertyType","value":number,"unit":"unit","doi":"{doi or 'unknown'}"}}]

Property Types and Units:
- Specific capacity: mAh/g or Ah/kg
- Volumetric capacity: mAh/cm³
- Lithiation potential: V
- Delithiation potential: V
- Theoretical potential: V
- Voltage: V or mV
- Voltage hysteresis: V
- Electronic conductivity: S/m or S m⁻¹
- Ionic conductivity: S/cm or S cm⁻¹
- Volume expansion: % (as fraction like 0.3 for 30%)

Rules:
- Extract ALL numerical data points with their compounds
- Use exact property names from the list above
- For percentages, convert to fraction (30% → 0.3)
- No explanations, just JSON array

Text:
{chunk_text[:2500]}

JSON array:"""


def llm_generate(prompt: str, api_key: str, model: str = "llama-3.3-70b-versatile") -> str:
    """Call Groq LLM API with retry logic"""
    import time
    
    max_retries = 3
    base_delay = 5  # seconds
    
    for attempt in range(max_retries):
        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "max_tokens": 2000
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content']
            
            elif response.status_code == 429:
                # Rate limit hit
                if attempt < max_retries - 1:
                    wait_time = base_delay * (2 ** attempt)  # Exponential backoff
                    print(f"[RATE LIMIT] Waiting {wait_time}s before retry {attempt+1}/{max_retries}...")
                    time.sleep(wait_time)
                    continue
                else:
                    return f"API_ERROR: Rate limit exceeded after {max_retries} attempts"
            
            else:
                return f"API_ERROR: {response.status_code} - {response.text[:200]}"
                
        except requests.exceptions.Timeout:
            if attempt < max_retries - 1:
                print(f"[TIMEOUT] Retrying {attempt+1}/{max_retries}...")
                time.sleep(base_delay)
                continue
            else:
                return "ERROR: Request timeout"
        
        except Exception as e:
            return f"ERROR: {str(e)}"
    
    return "ERROR: Max retries exceeded"


def parse_llm_json(raw_output: str, source_file: str = None, fallback_doi: str = None) -> List[Dict[str, Any]]:
    """Parse LLM JSON output into structured records"""
    if not raw_output or raw_output.startswith("ERROR") or raw_output.startswith("API_ERROR"):
        return []
    
    text = raw_output.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text)
    text = re.sub(r'```\s*$', '', text)
    
    m = re.search(r'\[.*?\]', text, flags=re.S)
    if not m:
        return []
    
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    
    if not isinstance(data, list):
        return []
    
    results = []
    for item in data:
        if not isinstance(item, dict):
            continue
        
        compound = item.get('compound') or item.get('chemical_compound')
        prop_type = item.get('property') or item.get('property_type')
        
        if not compound or not item.get('value'):
            continue
        
        results.append({
            'chemical_compound': str(compound).strip(),
            'property_type': str(prop_type).strip(),
            'value': item.get('value'),
            'unit': str(item.get('unit', '')).strip(),
            'source_doi': item.get('doi') or item.get('source_doi') or fallback_doi or 'unknown',
            'source_file': source_file,
        })
    
    return results


# ===========================
# Data Normalization
# ===========================

def normalize_unit(value: float, unit: str, property_type: str) -> Tuple[float, str]:
    """Normalize units to standard format"""
    if value is None or unit is None:
        return value, unit
    
    u = str(unit).strip().lower().replace(' ', '').replace('−', '-').replace('⁻', '-')
    pt = str(property_type).strip().lower()
    
    try:
        v = float(value)
    except:
        return value, unit
    
    # Capacity normalization
    if 'capacity' in pt and 'volumetric' not in pt:
        if 'ah/kg' in u or 'ahkg' in u:
            return v * 1000.0, 'mAh/g'
        return v, 'mAh/g'
    
    # Volumetric capacity
    if 'volumetric' in pt:
        return v, 'mAh/cm³'
    
    # Voltage/Potential normalization (all potential types)
    if any(term in pt for term in ['voltage', 'potential', 'hysteresis']):
        if 'mv' in u:
            return v / 1000.0, 'V'
        return v, 'V'
    
    # Electronic conductivity (S/m)
    if 'electronic' in pt or 's/m' in u or 'sm-1' in u:
        if 'ms/m' in u:
            return v / 1000.0, 'S/m'
        return v, 'S/m'
    
    # Ionic conductivity (S/cm)
    if 'ionic' in pt or 'conductivity' in pt:
        if 'ms/cm' in u:
            return v / 1000.0, 'S/cm'
        if 's/m' in u:
            return v / 100.0, 'S/cm'
        return v, 'S/cm'
    
    # Volume expansion (fraction)
    if 'volume' in pt or 'expansion' in pt:
        if '%' in u:
            return v / 100.0, 'fraction'
        return v, 'fraction'
    
    return v, unit


def normalize_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize all records"""
    out = []
    for r in records:
        try:
            v = float(r.get('value'))
        except:
            continue
        
        nv, nu = normalize_unit(v, r.get('unit'), r.get('property_type'))
        r['value'] = nv
        r['unit'] = nu
        out.append(r)
    return out


def dedupe_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove duplicate records"""
    seen = set()
    res = []
    for r in records:
        key = (
            str(r.get('chemical_compound', '')).lower(),
            str(r.get('property_type', '')).lower(),
            round(float(r.get('value', 0)), 2),
            str(r.get('unit', '')).lower(),
        )
        if key not in seen:
            seen.add(key)
            res.append(r)
    return res


# ===========================
# Explainable AI (SHAP)
# ===========================

def extract_text_features(text: str) -> Dict[str, float]:
    """Extract features from text for ML analysis"""
    features = {}
    
    # Chemical mentions
    chem_matches = sum(len(p.findall(text)) for p in CHEM_PATTERNS)
    features['chemical_mentions'] = chem_matches
    
    # Measurement patterns
    for pattern, prop_name in VALUE_UNIT_PATTERNS:
        matches = len(pattern.findall(text))
        features[f'{prop_name}_measurements'] = matches
    
    # Numerical content
    numbers = re.findall(r'\d+(?:\.\d+)?', text)
    features['number_count'] = len(numbers)
    features['avg_number_value'] = np.mean([float(n) for n in numbers]) if numbers else 0
    
    # Text statistics
    words = text.split()
    features['word_count'] = len(words)
    features['avg_word_length'] = np.mean([len(w) for w in words]) if words else 0
    
    # Domain keywords (expanded)
    keywords = [
        'battery', 'capacity', 'voltage', 'conductivity', 'discharge', 'charge', 
        'electrolyte', 'electrode', 'anode', 'cathode', 'lithium', 'sodium',
        'potential', 'lithiation', 'delithiation', 'hysteresis', 'expansion',
        'volumetric', 'specific', 'theoretical'
    ]
    features['keyword_density'] = sum(text.lower().count(kw) for kw in keywords) / max(len(words), 1)
    features['has_table_markers'] = 1.0 if re.search(r'table|fig\.?\s*\d+', text, re.I) else 0.0
    
    # Property-specific keywords
    features['has_potential_terms'] = 1.0 if any(term in text.lower() for term in ['lithiation', 'delithiation', 'potential']) else 0.0
    features['has_expansion_terms'] = 1.0 if any(term in text.lower() for term in ['expansion', 'volume', 'swelling']) else 0.0
    
    return features


def explain_with_shap(chunks_with_results: List[Tuple[str, List[Dict]]]) -> Dict[str, Any]:
    """Generate SHAP explanations for extraction success"""
    if len(chunks_with_results) < 3:
        return {'method': 'SHAP', 'error': 'Insufficient data (need at least 3 chunks)'}
    
    X = []
    y = []
    
    for chunk_text, records in chunks_with_results:
        features = extract_text_features(chunk_text)
        X.append(list(features.values()))
        y.append(len(records))
    
    X = np.array(X)
    y = np.array(y)
    feature_names = list(extract_text_features(chunks_with_results[0][0]).keys())
    
    # Train model
    model = RandomForestRegressor(n_estimators=50, random_state=42, max_depth=5)
    model.fit(X, y)
    
    # SHAP analysis
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    # Summary plot
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
    plt.title("SHAP: Feature Importance for Data Extraction")
    plt.tight_layout()
    
    # Feature importance
    feature_importance = np.abs(shap_values).mean(axis=0)
    importance_dict = dict(zip(feature_names, feature_importance))
    sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    
    # Bar plot
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    features_plot = [f[0] for f in sorted_importance[:10]]
    values_plot = [f[1] for f in sorted_importance[:10]]
    ax2.barh(features_plot, values_plot)
    ax2.set_xlabel('Mean |SHAP Value|')
    ax2.set_title('Top 10 Features for Data Extraction Success')
    plt.tight_layout()
    
    return {
        'method': 'SHAP',
        'feature_importance': sorted_importance,
        'model_score': model.score(X, y),
        'fig_summary': fig1,
        'fig_importance': fig2
    }


# ===========================
# Main Processing Pipeline
# ===========================

def process_single_paper(pdf_path: Path, api_key: str, max_chunks: int = 12) -> Tuple[List[Dict], List[Tuple[str, List[Dict]]]]:
    """Process a single paper and return extracted records"""
    import time
    
    # Ingest paper (excludes abstract and references)
    paper = ingest_paper(pdf_path)
    text = paper.get('full_text', '')
    
    print(f"\n[DEBUG] Processing: {pdf_path.name}")
    print(f"[DEBUG] Text length: {len(text)} chars")
    print(f"[DEBUG] Tables found: {len(paper.get('tables', []))}")
    
    if len(text) < 300:
        raise ValueError(f"Text too short after processing: {len(text)} chars")
    
    # Select relevant chunks
    chunks = select_chunks(text, paper.get('tables', []), max_chunks)
    print(f"[DEBUG] Chunks selected: {len(chunks)}")
    
    if not chunks:
        raise ValueError("No relevant chunks selected - PDF may not contain battery data")
    
    extracted = []
    chunks_with_results = []
    
    # Process each chunk with LLM
    for idx, chunk in enumerate(chunks):
        print(f"[DEBUG] Processing chunk {idx+1}/{len(chunks)}...")
        
        prompt = build_extraction_prompt(chunk, paper.get('doi', ''))
        response = llm_generate(prompt, api_key)
        
        if response and not response.startswith("ERROR") and not response.startswith("API_ERROR"):
            records = parse_llm_json(response, paper['source_file'], paper.get('doi'))
            print(f"[DEBUG] Chunk {idx+1}: Extracted {len(records)} records")
            
            if not records:
                print(f"[DEBUG] LLM Response: {response[:200]}...")
            
            extracted.extend(records)
            chunks_with_results.append((chunk, records))
        else:
            print(f"[DEBUG] Chunk {idx+1}: LLM error - {response[:100]}")
            chunks_with_results.append((chunk, []))
        
        # Rate limiting: Wait between chunks
        if idx < len(chunks) - 1:
            time.sleep(3)  # 3 seconds between requests
    
    print(f"[DEBUG] Total records extracted: {len(extracted)}")
    return extracted, chunks_with_results


def process_pdfs_batch(pdf_paths: List[Path], api_key: str, max_chunks: int = 12, 
                       enable_xai: bool = True, progress_callback=None) -> Dict[str, Any]:
    """
    Process multiple PDFs and return results
    
    Args:
        pdf_paths: List of PDF file paths
        api_key: Groq API key
        max_chunks: Maximum chunks per paper
        enable_xai: Enable SHAP analysis
        progress_callback: Optional callback(current, total, status_message)
    
    Returns:
        Dict with 'valid', 'report', and 'xai' keys
    """
    extracted_all = []
    errors = []
    xai_data = {'chunks_with_results': []}
    
    for idx, pdf_path in enumerate(pdf_paths):
        if progress_callback:
            progress_callback(idx, len(pdf_paths), f"Processing {pdf_path.name}...")
        
        try:
            records, chunks_results = process_single_paper(pdf_path, api_key, max_chunks)
            extracted_all.extend(records)
            xai_data['chunks_with_results'].extend(chunks_results)
            
        except Exception as e:
            errors.append(f"{pdf_path.name}: {str(e)}")
    
    if progress_callback:
        progress_callback(len(pdf_paths), len(pdf_paths), "Post-processing...")
    
    # Normalize and deduplicate
    normalized = normalize_records(extracted_all)
    normalized = dedupe_records(normalized)
    
    # XAI Analysis
    shap_result = {}
    if enable_xai and len(xai_data['chunks_with_results']) >= 3:
        shap_result = explain_with_shap(xai_data['chunks_with_results'])
    
    return {
        'valid': normalized,
        'report': {
            'input_files': len(pdf_paths),
            'records_raw': len(extracted_all),
            'records_valid': len(normalized),
            'errors': errors
        },
        'xai': {'shap': shap_result}
    }
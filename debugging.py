"""
debug_extraction.py - Debug tool to identify extraction issues
Run this to diagnose why no data is being extracted
"""

import sys
from pathlib import Path
from backend import (
    ingest_paper, 
    select_chunks, 
    build_extraction_prompt,
    llm_generate,
    parse_llm_json
)

def debug_pdf(pdf_path: str, api_key: str):
    """Debug a single PDF to see what's happening at each step"""
    
    print("="*80)
    print(f"DEBUGGING: {pdf_path}")
    print("="*80)
    
    pdf_path = Path(pdf_path)
    
    # Step 1: Ingest paper
    print("\n[STEP 1] Ingesting paper...")
    try:
        paper = ingest_paper(pdf_path)
        print(f"✓ Source file: {paper['source_file']}")
        print(f"✓ Full text length: {len(paper['full_text'])} characters")
        print(f"✓ Number of tables: {len(paper['tables'])}")
        print(f"✓ DOI: {paper['doi'] or 'Not found'}")
        
        # Show sample text
        print(f"\n[TEXT SAMPLE - First 500 chars]")
        print("-"*80)
        print(paper['full_text'][:500])
        print("-"*80)
        
        # Show tables
        if paper['tables']:
            print(f"\n[TABLE SAMPLE - First table]")
            print("-"*80)
            print(paper['tables'][0][:500])
            print("-"*80)
        else:
            print("\n⚠️  WARNING: No tables extracted!")
        
    except Exception as e:
        print(f"✗ ERROR in ingestion: {e}")
        return
    
    # Step 2: Select chunks
    print("\n[STEP 2] Selecting chunks...")
    try:
        chunks = select_chunks(paper['full_text'], paper['tables'], max_chunks=5)
        print(f"✓ Selected {len(chunks)} chunks")
        
        if not chunks:
            print("✗ ERROR: No chunks selected! Text might not contain relevant patterns.")
            print("\nTrying to find why...")
            
            # Check for numbers
            import re
            numbers = re.findall(r'\d+(?:\.\d+)?', paper['full_text'])
            print(f"  - Numbers found in text: {len(numbers)}")
            
            # Check for units
            units_found = []
            if 'mAh' in paper['full_text'] or 'mah' in paper['full_text'].lower():
                units_found.append('mAh')
            if ' V ' in paper['full_text'] or 'volt' in paper['full_text'].lower():
                units_found.append('V')
            if 'S/cm' in paper['full_text'] or 's/cm' in paper['full_text'].lower():
                units_found.append('S/cm')
            print(f"  - Units found: {units_found if units_found else 'None'}")
            
            return
        
        # Show first chunk
        print(f"\n[CHUNK SAMPLE - First chunk]")
        print("-"*80)
        print(chunks[0][:500])
        print("-"*80)
        
    except Exception as e:
        print(f"✗ ERROR in chunk selection: {e}")
        return
    
    # Step 3: Test LLM extraction on first chunk
    print("\n[STEP 3] Testing LLM extraction...")
    try:
        chunk = chunks[0]
        prompt = build_extraction_prompt(chunk, paper['doi'])
        
        print(f"✓ Prompt length: {len(prompt)} characters")
        print(f"\n[PROMPT SAMPLE]")
        print("-"*80)
        print(prompt[:300])
        print("-"*80)
        
        print("\n⏳ Calling LLM API...")
        response = llm_generate(prompt, api_key)
        
        if response.startswith("ERROR") or response.startswith("API_ERROR"):
            print(f"✗ LLM API ERROR: {response}")
            print("\nPossible causes:")
            print("  1. Invalid API key")
            print("  2. Rate limit exceeded")
            print("  3. Network issues")
            print("  4. Groq service down")
            return
        
        print(f"✓ LLM response received: {len(response)} characters")
        print(f"\n[LLM RESPONSE]")
        print("-"*80)
        print(response)
        print("-"*80)
        
    except Exception as e:
        print(f"✗ ERROR in LLM call: {e}")
        return
    
    # Step 4: Parse response
    print("\n[STEP 4] Parsing LLM response...")
    try:
        records = parse_llm_json(response, paper['source_file'], paper['doi'])
        
        if not records:
            print("✗ No records extracted from LLM response!")
            print("\nPossible causes:")
            print("  1. LLM didn't return valid JSON")
            print("  2. JSON doesn't match expected format")
            print("  3. No data points found in the chunk")
            print("\nLLM might need a better prompt or the chunk doesn't contain extractable data.")
        else:
            print(f"✓ Extracted {len(records)} records!")
            print("\n[EXTRACTED RECORDS]")
            print("-"*80)
            for i, rec in enumerate(records, 1):
                print(f"{i}. {rec}")
            print("-"*80)
        
    except Exception as e:
        print(f"✗ ERROR in parsing: {e}")
        return
    
    print("\n" + "="*80)
    print("DEBUG COMPLETE")
    print("="*80)


def main():
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    Battery Data Extraction - DEBUG TOOL                      ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)
    
    if len(sys.argv) < 3:
        print("Usage: python debug_extraction.py <pdf_path> <api_key>")
        print("\nExample:")
        print("  python debug_extraction.py paper.pdf gsk_xxxxxxxxxxxxx")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    api_key = sys.argv[2]
    
    if not Path(pdf_path).exists():
        print(f"ERROR: File not found: {pdf_path}")
        sys.exit(1)
    
    debug_pdf(pdf_path, api_key)


if __name__ == "__main__":
    main()
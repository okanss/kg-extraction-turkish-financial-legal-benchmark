"""
Knowledge Graph Generator and Visualizer main module.
"""
import argparse
import json
import os
import sys
import hashlib

# Add the parent directory to the Python path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.knowledge_graph.config import load_config
from src.knowledge_graph.llm import call_llm, extract_json_from_text
from src.knowledge_graph.visualization import visualize_knowledge_graph, sample_data_visualization
from src.knowledge_graph.text_utils import chunk_text
from src.knowledge_graph.entity_standardization import standardize_entities, infer_relationships, limit_predicate_length
from src.knowledge_graph.semantic_validation import validate_and_enhance_triples, analyze_knowledge_graph_structure
from src.knowledge_graph.prompts import MAIN_SYSTEM_PROMPT, MAIN_USER_PROMPT
from src.knowledge_graph.entity_linking import link_entities_to_dbpedia, annotate_triples_with_links
from src.knowledge_graph.pdf_utils import extract_text_from_pdf, process_pdf_with_web_content
from src.knowledge_graph.neo4j_export import export_knowledge_graph_to_neo4j

def process_with_llm(config, input_text, debug=False):
    """
    Process input text with LLM to extract triples.
    
    Args:
        config: Configuration dictionary
        input_text: Text to analyze
        debug: If True, print detailed debug information
        
    Returns:
        List of extracted triples or None if processing failed
    """
    # Use prompts from the prompts module
    system_prompt = MAIN_SYSTEM_PROMPT
    user_prompt = MAIN_USER_PROMPT
    user_prompt += f"```\n{input_text}```\n" 

    # LLM configuration
    model = config["llm"]["model"]
    api_key = config["llm"]["api_key"]
    max_tokens = config["llm"]["max_tokens"]
    temperature = config["llm"]["temperature"]
    base_url = config["llm"]["base_url"]
    
    # Process with LLM
    metadata = {}
    response = call_llm(model, user_prompt, api_key, system_prompt, max_tokens, temperature, base_url)
    
    # Print raw response only if debug mode is on
    if debug:
        print("Raw LLM response:")
        print(response)
        print("\n---\n")
    
    # Extract JSON from the response
    result = extract_json_from_text(response)
    
    if result:
        # Validate and filter triples to ensure they have all required fields
        valid_triples = []
        invalid_count = 0
        
        for item in result:
            if isinstance(item, dict) and "subject" in item and "predicate" in item and "object" in item:
                # Ensure enhanced metadata fields exist with defaults
                enhanced_item = dict(item, **metadata)
                enhanced_item.setdefault("subject_type", "Concept")
                enhanced_item.setdefault("object_type", "Concept") 
                enhanced_item.setdefault("relationship_category", "Associative")
                enhanced_item.setdefault("confidence", 0.8)
                valid_triples.append(enhanced_item)
            else:
                invalid_count += 1
        
        if invalid_count > 0:
            print(f"Warning: Filtered out {invalid_count} invalid triples missing required fields")
        
        if not valid_triples:
            print("Error: No valid triples found in LLM response")
            return None
        
        # Apply predicate length limit to all valid triples
        for triple in valid_triples:
            triple["predicate"] = limit_predicate_length(triple["predicate"])
        
        # Apply semantic validation and enhancement
        valid_triples = validate_and_enhance_triples(valid_triples)
        
        # Print extracted JSON only if debug mode is on
        if debug:
            print("Extracted and Enhanced JSON:")
            print(json.dumps(valid_triples, indent=2))  # Pretty print the JSON
        
        return valid_triples
    else:
        # Always print error messages even if debug is off
        print("\n\nERROR ### Could not extract valid JSON from response: ", response, "\n\n")
        return None

def process_text_in_chunks(config, full_text, debug=False):
    """
    Process a large text by breaking it into chunks with overlap,
    and then processing each chunk separately.
    
    Args:
        config: Configuration dictionary
        full_text: The complete text to process
        debug: If True, print detailed debug information
    
    Returns:
        List of all extracted triples from all chunks
    """
    # Get chunking parameters from config
    chunk_size = config.get("chunking", {}).get("chunk_size", 500)
    overlap = config.get("chunking", {}).get("overlap", 50)
    
    # Split text into chunks
    text_chunks = chunk_text(full_text, chunk_size, overlap)
    
    print("=" * 50)
    print("PHASE 1: SENTENCE-LEVEL RELATIONSHIP EXTRACTION")
    print("=" * 50)
    print(f"Processing text in {len(text_chunks)} chunks (size: {chunk_size} words, overlap: {overlap} words)")
    print("Strategy: Extract ALL relationships from EVERY sentence unconditionally")
    
    # Prepare cache directory keyed by input hash, chunking params, AND model config
    cache_root = (config.get("cache", {}) or {}).get("dir", ".kg_cache")
    try:
        os.makedirs(cache_root, exist_ok=True)
    except Exception:
        pass
    input_hash = hashlib.sha1(full_text.encode("utf-8")).hexdigest()[:16]
    
    # Include model name and key parameters in cache key to avoid cross-model cache hits
    model_name = config.get("llm", {}).get("model", "unknown")
    temperature = config.get("llm", {}).get("temperature", 0.2)
    max_tokens = config.get("llm", {}).get("max_tokens", 1000)
    # Sanitize model name for filesystem (replace special chars)
    safe_model = model_name.replace(":", "_").replace("-", "_").replace(".", "_")
    cache_dir = os.path.join(cache_root, f"{input_hash}_cs{chunk_size}_ov{overlap}_m{safe_model}_t{temperature}_mt{max_tokens}")
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except Exception:
        pass

    # Process each chunk with caching
    all_results = []
    for i, chunk in enumerate(text_chunks):
        cache_file = os.path.join(cache_dir, f"chunk_{i+1}.json")
        cached = None
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as cf:
                    cached = json.load(cf)
                if isinstance(cached, list) and cached:
                    print(f"Skipping chunk {i+1}/{len(text_chunks)} (cached)")
            except Exception:
                cached = None
        if cached is None:
            print(f"Processing chunk {i+1}/{len(text_chunks)} ({len(chunk.split())} words)")
            chunk_results = process_with_llm(config, chunk, debug)
            if chunk_results:
                # Add chunk information to each triple
                for item in chunk_results:
                    item["chunk"] = i + 1
                # Persist to cache
                try:
                    with open(cache_file, "w", encoding="utf-8") as cf:
                        json.dump(chunk_results, cf, ensure_ascii=False, indent=2)
                except Exception as e:
                    print(f"Warning: Could not cache chunk {i+1}: {e}")
                cached = chunk_results
            else:
                print(f"Warning: Failed to extract triples from chunk {i+1}")
                cached = []
        # Merge cached/current results
        if cached:
            all_results.extend(cached)
    
    print(f"\nExtracted a total of {len(all_results)} triples from all chunks")
    
    # Apply entity standardization if enabled
    if config.get("standardization", {}).get("enabled", False):
        print("\n" + "="*50)
        print("PHASE 2: ENTITY STANDARDIZATION")
        print("="*50)
        print(f"Starting with {len(all_results)} triples and {len(get_unique_entities(all_results))} unique entities")
        
        all_results = standardize_entities(all_results, config)
        
        print(f"After standardization: {len(all_results)} triples and {len(get_unique_entities(all_results))} unique entities")
    
    # Apply relationship inference if enabled
    if config.get("inference", {}).get("enabled", False):
        print("\n" + "="*50)
        print("PHASE 3: RELATIONSHIP INFERENCE")
        print("="*50)
        print(f"Starting with {len(all_results)} triples")
        
        # Count existing relationships
        relationship_counts = {}
        for triple in all_results:
            relationship_counts[triple["predicate"]] = relationship_counts.get(triple["predicate"], 0) + 1
        
        print("Top 5 relationship types before inference:")
        for pred, count in sorted(relationship_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"  - {pred}: {count} occurrences")
        
        all_results = infer_relationships(all_results, config)
        
        # Count relationships after inference
        relationship_counts_after = {}
        for triple in all_results:
            relationship_counts_after[triple["predicate"]] = relationship_counts_after.get(triple["predicate"], 0) + 1
        
        print("\nTop 5 relationship types after inference:")
        for pred, count in sorted(relationship_counts_after.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"  - {pred}: {count} occurrences")
        
        # Count inferred relationships
        inferred_count = sum(1 for triple in all_results if triple.get("inferred", False))
        print(f"\nAdded {inferred_count} inferred relationships")
        print(f"Final knowledge graph: {len(all_results)} triples")
    
    # Link entities to DBpedia (conditional phase)
    dbpedia_enabled = config.get("dbpedia", {}).get("enabled", True)
    if dbpedia_enabled:
        entity_set = get_unique_entities(all_results)
        linking_cfg = config.get("entity_linking", {}) if isinstance(config, dict) else {}
        threshold = linking_cfg.get("threshold", 0.5)
        max_candidates = linking_cfg.get("max_candidates", 20)
        print("\n" + "="*50)
        print("PHASE 4: DBPEDIA ENTITY LINKING (CONDITIONAL)")
        print("="*50)
        print(f"Linking {len(entity_set)} unique entities (threshold={threshold}, max_candidates={max_candidates})")
        links = link_entities_to_dbpedia(entity_set, threshold=threshold, max_candidates=max_candidates)
        print(f"Linked {len(links)} entities to DBpedia")
        if links:
            # Annotate triples with subject/object URIs where available
            all_results = annotate_triples_with_links(all_results, links)
    else:
        print("\n" + "="*50)
        print("PHASE 4: DBPEDIA ENTITY LINKING (SKIPPED)")
        print("="*50)
        print("DBpedia linking disabled in configuration")
    
    # Final knowledge graph analysis
    print("\n" + "="*50)
    print("PHASE 5: KNOWLEDGE GRAPH ANALYSIS")
    print("="*50)
    
    analysis = analyze_knowledge_graph_structure(all_results)
    print(f"📊 Knowledge Graph Quality Metrics:")
    print(f"  • Total triples: {analysis.get('total_triples', 0):,}")
    print(f"  • Unique entities: {analysis.get('unique_entities', 0):,}")
    print(f"  • Unique predicates: {analysis.get('unique_predicates', 0):,}")
    print(f"  • Average confidence: {analysis.get('average_confidence', 0):.3f}")
    print(f"  • Highly connected entities: {analysis.get('highly_connected_entities', 0):,}")
    print(f"  • Connectivity ratio: {analysis.get('connectivity_ratio', 0):.3f}")
    
    print(f"\n🔗 Top relationship types:")
    for pred, count in list(analysis.get('top_predicates', {}).items())[:5]:
        print(f"  • {pred}: {count} occurrences")
    
    print(f"\n🏷️ Entity type distribution:")
    for entity_type, count in analysis.get('entity_type_distribution', {}).items():
        print(f"  • {entity_type}: {count}")
    
    print(f"\n📈 Relationship categories:")
    for category, count in analysis.get('relationship_category_distribution', {}).items():
        print(f"  • {category}: {count}")
    
    return all_results

def get_unique_entities(triples):
    """
    Get the set of unique entities from the triples.
    
    Args:
        triples: List of triple dictionaries
        
    Returns:
        Set of unique entity names
    """
    entities = set()
    for triple in triples:
        if not isinstance(triple, dict):
            continue
        if "subject" in triple:
            entities.add(triple["subject"])
        if "object" in triple:
            entities.add(triple["object"])
    return entities

def main():
    """Main entry point for the knowledge graph generator."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Knowledge Graph Generator and Visualizer')
    parser.add_argument('--test', action='store_true', help='Generate a test visualization with sample data')
    parser.add_argument('--config', type=str, default='config.toml', help='Path to configuration file')
    parser.add_argument('--output', type=str, default='knowledge_graph.html', help='Output HTML file path')
    parser.add_argument('--input', type=str, required=False, help='Path to input text or PDF file (required unless --test is used)')
    parser.add_argument('--debug', action='store_true', help='Enable debug output (raw LLM responses and extracted JSON)')
    parser.add_argument('--no-standardize', action='store_true', help='Disable entity standardization')
    parser.add_argument('--no-inference', action='store_true', help='Disable relationship inference')
    parser.add_argument('--fetch-urls', action='store_true', help='Fetch content from URLs found in PDF files (default: disabled)')
    parser.add_argument('--url-delay', type=float, default=1.0, help='Delay between URL requests in seconds (default: 1.0)')
    parser.add_argument('--neo4j-export', action='store_true', help='Export knowledge graph to Neo4j database')
    parser.add_argument('--neo4j-uri', type=str, default='bolt://localhost:7687', help='Neo4j connection URI (default: bolt://localhost:7687)')
    parser.add_argument('--neo4j-user', type=str, default='neo4j', help='Neo4j username (default: neo4j)')
    parser.add_argument('--neo4j-password', type=str, default='password', help='Neo4j password (default: password)')
    parser.add_argument('--neo4j-clear', action='store_true', help='Clear Neo4j database before import (default: enabled when exporting)')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    if not config:
        print(f"Failed to load configuration from {args.config}. Exiting.")
        return
    
    # If test flag is provided, generate a sample visualization
    if args.test:
        print("Generating sample data visualization...")
        sample_data_visualization(args.output, config=config)
        print(f"\nSample visualization saved to {args.output}")
        print(f"To view the visualization, open the following file in your browser:")
        print(f"file://{os.path.abspath(args.output)}")
        return
    
    # For normal processing, input file is required
    if not args.input:
        print("Error: --input is required unless --test is used")
        parser.print_help()
        return
    
    # Override configuration settings with command line arguments
    if args.no_standardize:
        config.setdefault("standardization", {})["enabled"] = False
    if args.no_inference:
        config.setdefault("inference", {})["enabled"] = False
    
    # Load input text from file (support both text and PDF files)
    print(f"\n{'='*60}")
    print(f"📚 PHASE 1: INPUT TEXT PROCESSING")
    print(f"{'='*60}")
    
    try:
        if args.input.lower().endswith('.pdf'):
            if args.fetch_urls:
                print(f"🔗 URL fetching enabled - this may take several minutes...")
                print(f"⏱️  URL delay: {args.url_delay}s between requests")
                input_text, url_contents = process_pdf_with_web_content(
                    args.input, 
                    fetch_urls=True, 
                    url_delay=args.url_delay
                )
            else:
                print(f"📄 Processing PDF without URL fetching...")
                input_text = extract_text_from_pdf(args.input)
        else:
            print(f"📄 Loading text file: {args.input}")
            with open(args.input, 'r', encoding='utf-8') as f:
                input_text = f.read()
            print(f"✅ Loaded {len(input_text):,} characters from text file")
    except Exception as e:
        print(f"❌ Error reading input file {args.input}: {e}")
        return
    
    # Process text in chunks
    print(f"\n{'='*60}")
    print(f"🧠 PHASE 2: KNOWLEDGE GRAPH GENERATION")
    print(f"{'='*60}")
    
    result = process_text_in_chunks(config, input_text, args.debug)
    
    if result:
        print(f"\n{'='*60}")
        print(f"💾 PHASE 3: DATA EXPORT AND VISUALIZATION")
        print(f"{'='*60}")
        
        # DBpedia linking already performed inside process_text_in_chunks()
        # 'result' should already contain merged DBpedia annotations:
        # - subject_uri/object_uri (compat)
        # - subject_dbpedia/object_dbpedia (rich info)

        # Save the raw data as JSON for potential reuse
        json_output = args.output.replace('.html', '.json')
        print(f"💾 Saving raw knowledge graph data...")
        try:
            with open(json_output, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2)
            print(f"✅ Raw data saved to: {json_output}")
        except Exception as e:
            print(f"⚠️  Warning: Could not save raw data to {json_output}: {e}")
        
        # Visualize the knowledge graph
        print(f"\n🎨 Generating interactive visualization...")
        stats = visualize_knowledge_graph(result, args.output, config=config)
        
        # Export to Neo4j if requested
        if args.neo4j_export:
            print(f"\n{'='*60}")
            print(f"🗄️  PHASE 4: NEO4J EXPORT")
            print(f"{'='*60}")
            
            neo4j_success = export_knowledge_graph_to_neo4j(
                result,
                neo4j_uri=args.neo4j_uri,
                neo4j_user=args.neo4j_user,
                neo4j_password=args.neo4j_password,
                clear_first=args.neo4j_clear or True  # Default to clearing
            )
            
            if not neo4j_success:
                print(f"⚠️  Neo4j export failed, but HTML visualization was still generated")
        
        print(f"\n{'='*60}")
        print(f"📊 FINAL RESULTS")
        print(f"{'='*60}")
        print(f"✅ Knowledge Graph Statistics:")
        print(f"  📊 Nodes: {stats['nodes']:,}")
        print(f"  🔗 Edges: {stats['edges']:,}")
        print(f"  🏘️  Communities: {stats['communities']:,}")
        
        # Provide command to open the visualization in a browser
        print(f"\n🌐 Visualization ready!")
        print(f"📁 HTML file: {args.output}")
        print(f"📁 JSON data: {json_output}")
        
        if args.neo4j_export:
            print(f"🗄️  Neo4j database: {args.neo4j_uri}")
            print(f"🌐 Neo4j Browser: http://localhost:7474")
        
        print(f"\n🚀 To view the HTML visualization, open this file in your browser:")
        print(f"   file://{os.path.abspath(args.output)}")
        
        # Provide a simple HTTP server command
        print(f"\n💡 Or serve it locally:")
        print(f"   python3 -m http.server 8002")
        print(f"   Then open: http://localhost:8002/{os.path.basename(args.output)}")
        
    else:
        print(f"\n❌ Knowledge graph generation failed due to errors in LLM processing.")
        print(f"💡 Try enabling debug mode with --debug to see detailed error information.")

if __name__ == "__main__":
    main() 
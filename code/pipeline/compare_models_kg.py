#!/usr/bin/env python3
"""
Compare different LLM models for Knowledge Graph construction.
Tests Qwen 2.5:7b vs Llama 3.2:3b on the same document.
"""
import sys
import os
import json
import time
import tomli
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
from collections import Counter

# Add the current directory to the path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from src.knowledge_graph.main import process_text_in_chunks
from src.knowledge_graph.config import load_config
from src.knowledge_graph.semantic_validation import normalize_predicate


def is_openai_model(model_name: str) -> bool:
    return model_name.startswith('gpt-')


def is_gemini_model(model_name: str) -> bool:
    """Check if model is a Gemini API model."""
    # Valid Gemini models: gemini-2.0-flash, gemini-1.5-pro, gemini-1.5-flash
    return model_name.startswith('gemini')


def detect_model_provider(model_name: str) -> str:
    if is_openai_model(model_name):
        return 'openai'
    if is_gemini_model(model_name):
        return 'gemini'
    return 'ollama'


def load_toml_config(config_path: str) -> Dict:
    """Load TOML configuration file."""
    with open(config_path, 'rb') as f:
        return tomli.load(f)


def create_temp_config(base_config: Dict, model_name: str, output_dir: str) -> str:
    """Create a temporary config file for a specific model."""
    import os
    temp_config = base_config.copy()
    temp_config['llm']['model'] = model_name
    provider = detect_model_provider(model_name)
    
    if provider == 'openai':
        temp_config['llm']['base_url'] = os.getenv('OPENAI_BASE_URL', "https://api.openai.com/v1/chat/completions")
        api_key = os.getenv('OPENAI_API_KEY', temp_config['llm'].get('api_key', 'your-openai-key-here'))
        temp_config['llm']['api_key'] = api_key
    elif provider == 'gemini':
        default_gemini_url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        temp_config['llm']['base_url'] = os.getenv('GEMINI_BASE_URL', temp_config['llm'].get('base_url', default_gemini_url))
        gemini_key = os.getenv('GEMINI_API_KEY', temp_config['llm'].get('gemini_key') or temp_config['llm'].get('api_key', ''))
        temp_config['llm']['api_key'] = gemini_key
        
        # Model-specific optimizations
        if 'gemini-3-pro' in model_name:
            # Gemini 3 Pro: Most intelligent, use moderate temperature for balanced reasoning
            # Note: Gemini 3 Pro uses internal "thinking tokens" which count toward limit
            temp_config['llm']['temperature'] = 0.5
            temp_config['llm']['max_tokens'] = 8000  # Very high due to thinking tokens
        elif 'gemini-1.5-pro' in model_name:
            # Gemini 1.5 Pro: More capable, use moderate temperature for balanced reasoning
            temp_config['llm']['temperature'] = 0.6
            temp_config['llm']['max_tokens'] = 2500
        elif 'gemini-2.0-flash' in model_name:
            # Gemini 2.0 Flash: Fast model, increase temperature for diverse extraction
            temp_config['llm']['temperature'] = 0.7
            temp_config['llm']['max_tokens'] = 2000
        else:
            # Other Gemini models: Default settings
            temp_config['llm']['temperature'] = 0.6
            temp_config['llm']['max_tokens'] = 2000
    
    # Create temp config file
    temp_config_path = os.path.join(output_dir, f"config_{model_name.replace(':', '_').replace('-', '_')}.toml")
    
    def bool_to_toml(val):
        """Convert Python boolean to TOML format."""
        if isinstance(val, bool):
            return str(val).lower()
        return str(val)
    
    with open(temp_config_path, 'w') as f:
        f.write(f"[llm]\n")
        f.write(f"model = \"{temp_config['llm']['model']}\"\n")
        f.write(f"api_key = \"{temp_config['llm']['api_key']}\"\n")
        f.write(f"base_url = \"{temp_config['llm']['base_url']}\"\n")
        f.write(f"max_tokens = {temp_config['llm']['max_tokens']}\n")
        f.write(f"temperature = {temp_config['llm']['temperature']}\n\n")
        
        f.write(f"[dbpedia]\n")
        dbpedia_enabled = temp_config.get('dbpedia', {}).get('enabled', False)
        f.write(f"enabled = {bool_to_toml(dbpedia_enabled)}\n\n")
        
        f.write(f"[chunking]\n")
        f.write(f"chunk_size = {temp_config['chunking']['chunk_size']}\n")
        f.write(f"overlap = {temp_config['chunking']['overlap']}\n\n")
        
        f.write(f"[standardization]\n")
        f.write(f"enabled = {bool_to_toml(temp_config['standardization']['enabled'])}\n")
        f.write(f"use_llm_for_entities = {bool_to_toml(temp_config['standardization']['use_llm_for_entities'])}\n\n")
        
        f.write(f"[inference]\n")
        f.write(f"enabled = {bool_to_toml(temp_config['inference']['enabled'])}\n")
        f.write(f"use_llm_for_inference = {bool_to_toml(temp_config['inference']['use_llm_for_inference'])}\n")
        f.write(f"apply_transitive = {bool_to_toml(temp_config['inference']['apply_transitive'])}\n\n")
        
        if 'visualization' in temp_config:
            f.write(f"[visualization]\n")
            edge_smooth = temp_config['visualization'].get('edge_smooth', False)
            if isinstance(edge_smooth, bool):
                f.write(f"edge_smooth = {bool_to_toml(edge_smooth)}\n")
            else:
                f.write(f"edge_smooth = \"{edge_smooth}\"\n")
    
    return temp_config_path


def analyze_kg_quality(triples: List[Dict], model_name: str) -> Dict[str, Any]:
    """Analyze the quality and characteristics of the generated knowledge graph."""
    if not triples:
        return {
            "model": model_name,
            "total_triples": 0,
            "unique_entities": 0,
            "unique_relationships": 0,
            "error": "No triples generated"
        }
    
    subjects = set()
    objects = set()
    predicate_counter = Counter()
    category_counter = Counter()
    regulatory_predicates = {"regulates", "applies to", "controls", "governs", "manages"}
    associative_predicates = {"related to", "associated with", "connected to", "linked to"}
    confidence_values = []
    
    for triple in triples:
        subj = triple.get('subject')
        obj = triple.get('object')
        pred = normalize_predicate(triple.get('predicate', 'unknown'))
        category = triple.get('relationship_category')
        confidence = triple.get('confidence')
        
        if subj:
            subjects.add(subj)
        if obj:
            objects.add(obj)
        predicate_counter[pred] += 1
        if category:
            category_counter[category] += 1
        if confidence is not None:
            try:
                confidence_values.append(float(confidence))
            except (TypeError, ValueError):
                pass
    
    all_entities = subjects.union(objects)
    total_predicates = sum(predicate_counter.values()) or 1
    avg_entities_per_triple = len(all_entities) / len(triples) if triples else 0
    predicate_diversity = len(predicate_counter) / total_predicates
    avg_confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
    total_categories = sum(category_counter.values()) or 1
    regulatory_ratio = sum(predicate_counter[p] for p in regulatory_predicates) / total_predicates
    associative_ratio = sum(predicate_counter[p] for p in associative_predicates) / total_predicates
    hierarchical_ratio = category_counter.get('Hierarchical', 0) / total_categories
    
    top_predicates = predicate_counter.most_common(5)
    
    return {
        "model": model_name,
        "total_triples": len(triples),
        "unique_entities": len(all_entities),
        "unique_subjects": len(subjects),
        "unique_objects": len(objects),
        "unique_relationships": len(predicate_counter),
        "avg_entities_per_triple": round(avg_entities_per_triple, 2),
        "predicate_diversity": round(predicate_diversity, 3),
        "avg_confidence": round(avg_confidence, 3),
        "regulatory_ratio": round(regulatory_ratio, 3),
        "associative_ratio": round(associative_ratio, 3),
        "hierarchical_ratio": round(hierarchical_ratio, 3),
        "top_predicates": top_predicates,
        "all_predicate_counts": dict(predicate_counter),
        "relationship_categories": dict(category_counter)
    }


def score_model(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a composite score measuring extraction quality."""
    if analysis.get('total_triples', 0) == 0:
        return {"total_score": 0.0, "components": {}}
    
    weights = {
        "predicate_diversity": 0.3,
        "regulatory_ratio": 0.2,
        "associative_ratio": 0.15,
        "hierarchical_ratio": 0.1,
        "avg_confidence": 0.15,
        "volume": 0.1
    }
    
    diversity = analysis.get('predicate_diversity', 0)
    regulatory = analysis.get('regulatory_ratio', 0)
    associative = analysis.get('associative_ratio', 0)
    hierarchical = analysis.get('hierarchical_ratio', 0)
    confidence = min(max(analysis.get('avg_confidence', 0), 0), 1)
    volume = min(analysis.get('total_triples', 0) / 100, 1)
    
    components = {
        "predicate_diversity": diversity * weights['predicate_diversity'],
        "regulatory_ratio": regulatory * weights['regulatory_ratio'],
        "associative_ratio": associative * weights['associative_ratio'],
        "hierarchical_ratio": hierarchical * weights['hierarchical_ratio'],
        "avg_confidence": confidence * weights['avg_confidence'],
        "volume": volume * weights['volume']
    }
    total_score = round(sum(components.values()) * 100, 2)
    return {"total_score": total_score, "components": components}


def run_model_test(model_name: str, input_file: str, config_path: str, output_dir: str) -> Dict[str, Any]:
    """Run knowledge graph generation for a specific model and collect metrics."""
    print(f"\n{'='*70}")
    print(f"🧪 Testing Model: {model_name}")
    print(f"{'='*70}\n")
    
    start_time = time.time()
    
    try:
        # Load configuration
        config = load_config(config_path)
        
        if config is None:
            raise Exception("Failed to load configuration file")
        
        # Read input text
        with open(input_file, 'r', encoding='utf-8') as f:
            text = f.read()
        
        print(f"📄 Processing {len(text)} characters from {input_file}")
        
        # Process text and generate KG (note: config is first parameter)
        triples = process_text_in_chunks(config, text, debug=False)
        
        processing_time = time.time() - start_time
        
        # Analyze results
        analysis = analyze_kg_quality(triples, model_name)
        analysis['processing_time_seconds'] = round(processing_time, 2)
        score_payload = score_model(analysis)
        analysis['quality_score'] = score_payload.get('total_score', 0)
        analysis['score_breakdown'] = score_payload.get('components', {})
        
        # Count chunks from config
        chunk_size = config.get("chunking", {}).get("chunk_size", 500)
        overlap = config.get("chunking", {}).get("overlap", 50)
        words = text.split()
        chunks_count = max(1, (len(words) - overlap) // (chunk_size - overlap) + 1)
        analysis['chunks_processed'] = chunks_count
        
        # Save results
        output_file = os.path.join(output_dir, f"kg_{model_name.replace(':', '_')}.json")
        result_data = {
            'triples': triples,
            'metadata': {
                'model': model_name,
                'processing_time': processing_time,
                'chunks_processed': chunks_count
            }
        }
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Completed in {processing_time:.2f} seconds")
        print(f"📊 Generated {analysis['total_triples']} triples with {analysis['unique_entities']} unique entities")
        print(f"🎯 Quality Score: {analysis['quality_score']}/100")
        
        return analysis
        
    except Exception as e:
        processing_time = time.time() - start_time
        print(f"\n❌ Error: {str(e)}")
        return {
            "model": model_name,
            "error": str(e),
            "processing_time_seconds": round(processing_time, 2)
        }


def generate_comparison_report(results: List[Dict[str, Any]], output_dir: str):
    """Generate a comprehensive comparison report."""
    report_path = os.path.join(output_dir, "model_comparison_report.md")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Knowledge Graph Model Comparison Report\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        
        # Summary Table
        f.write("## 📊 Summary Comparison\n\n")
        f.write("| Metric | " + " | ".join([r['model'] for r in results]) + " |\n")
        f.write("|--------|" + "|".join(["--------" for _ in results]) + "|\n")
        
        metrics = [
            ("Total Triples", "total_triples"),
            ("Unique Entities", "unique_entities"),
            ("Unique Relationships", "unique_relationships"),
            ("Processing Time (s)", "processing_time_seconds"),
            ("Avg Entities/Triple", "avg_entities_per_triple"),
            ("Predicate Diversity", "predicate_diversity"),
            ("Avg Confidence", "avg_confidence"),
            ("Regulatory Ratio", "regulatory_ratio"),
            ("Associative Ratio", "associative_ratio"),
            ("KG Quality Score", "quality_score")
        ]
        
        for metric_name, metric_key in metrics:
            row = f"| **{metric_name}** |"
            for result in results:
                value = result.get(metric_key, "N/A")
                if isinstance(value, (int, float)):
                    row += f" {value} |"
                else:
                    row += f" {value} |"
            f.write(row + "\n")
        
        # Detailed Analysis
        f.write("\n---\n\n")
        f.write("## 🔍 Detailed Analysis\n\n")
        
        for result in results:
            f.write(f"### {result['model']}\n\n")
            
            if 'error' in result:
                f.write(f"**Status:** ❌ Failed\n")
                f.write(f"**Error:** {result['error']}\n\n")
                continue
            
            f.write(f"**Status:** ✅ Success\n\n")
            f.write(f"- **Total Triples:** {result['total_triples']}\n")
            f.write(f"- **Unique Entities:** {result['unique_entities']}\n")
            f.write(f"  - Subjects: {result.get('unique_subjects', 'N/A')}\n")
            f.write(f"  - Objects: {result.get('unique_objects', 'N/A')}\n")
            f.write(f"- **Unique Relationships:** {result['unique_relationships']}\n")
            f.write(f"- **Processing Time:** {result['processing_time_seconds']} seconds\n")
            f.write(f"- **Chunks Processed:** {result.get('chunks_processed', 'N/A')}\n")
            f.write(f"- **Predicate Diversity:** {result.get('predicate_diversity', 'N/A')}\n\n")
            f.write(f"- **Avg Confidence:** {result.get('avg_confidence', 'N/A')}\n")
            f.write(f"- **Regulatory Ratio:** {result.get('regulatory_ratio', 'N/A')}\n")
            f.write(f"- **Associative Ratio:** {result.get('associative_ratio', 'N/A')}\n")
            f.write(f"- **Quality Score:** {result.get('quality_score', 'N/A')} / 100\n\n")

            if 'top_predicates' in result and result['top_predicates']:
                f.write("**Top 5 Relationship Types:**\n\n")
                for pred, count in result['top_predicates']:
                    f.write(f"- `{pred}`: {count} occurrences\n")
                f.write("\n")
        
        # Winner Analysis
        f.write("\n---\n\n")
        f.write("## 🏆 Winner Analysis\n\n")
        
        # Find best in each category
        valid_results = [r for r in results if 'error' not in r]
        
        if valid_results:
            best_triples = max(valid_results, key=lambda x: x.get('total_triples', 0))
            best_entities = max(valid_results, key=lambda x: x.get('unique_entities', 0))
            best_diversity = max(valid_results, key=lambda x: x.get('predicate_diversity', 0))
            fastest = min(valid_results, key=lambda x: x.get('processing_time_seconds', float('inf')))
            best_score = max(valid_results, key=lambda x: x.get('quality_score', 0))
            
            f.write(f"- **Most Triples Generated:** {best_triples['model']} ({best_triples['total_triples']} triples)\n")
            f.write(f"- **Most Unique Entities:** {best_entities['model']} ({best_entities['unique_entities']} entities)\n")
            f.write(f"- **Best Predicate Diversity:** {best_diversity['model']} ({best_diversity['predicate_diversity']})\n")
            f.write(f"- **Fastest Processing:** {fastest['model']} ({fastest['processing_time_seconds']}s)\n")
            f.write(f"- **Best Quality Score:** {best_score['model']} ({best_score['quality_score']})\n\n")
            
            # Overall recommendation
            f.write("### 💡 Recommendation\n\n")
            
            # Calculate scores
            scores = {}
            for r in valid_results:
                scores[r['model']] = round(r.get('quality_score', 0), 2)

            best_overall = max(scores.items(), key=lambda x: x[1])
            
            f.write(f"**Overall Best Model:** `{best_overall[0]}` (Score: {best_overall[1]}/100)\n\n")
            f.write("**Scoring Breakdown (weights):**\n")
            f.write("- Predicate Diversity: 30%\n")
            f.write("- Regulatory Coverage: 20%\n")
            f.write("- Associative Coverage: 15%\n")
            f.write("- Hierarchical Coverage: 10%\n")
            f.write("- Avg Confidence: 15%\n")
            f.write("- Triple Volume: 10%\n\n")
            
            for model, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
                f.write(f"- {model}: {score}/100\n")
    
    print(f"\n📄 Comparison report saved to: {report_path}")
    return report_path


def main():
    """Main comparison function."""
    print("\n" + "="*70)
    print("🔬 Knowledge Graph Model Comparison Tool")
    print("="*70 + "\n")
    
    # Configuration
    input_file = "FİNANSAL ASİSTAN MEVZUAT[72].txt"
    base_config_path = "config.toml"
    output_dir = "model_comparison_results"
    
    # Models to test - Add more models here
    models = [
        "qwen2.5:7b",
        "qwen2.5:14b",      # Larger Qwen variant
        "llama3.2:3b",
        "llama3.1:8b",      # Llama 3.1 series
        "gpt-4o",           # OpenAI GPT-4o (requires API key)
        "gemini-2.0-flash",  # Google Gemini 2.0 Flash via OpenAI-compatible API (fast, efficient)
        "gemini-1.5-pro",    # Google Gemini 1.5 Pro via OpenAI-compatible API (more capable)
        "gemini-3-pro-preview",  # Google Gemini 3 Pro via native Gemini API (most intelligent, state-of-the-art) - REQUIRES PAID PLAN
        # Additional models you can add:
        # "llama3.2:1b",    # Smaller Llama variant
        # "gemma2:2b",      # Google Gemma
        # "qwen2.5:32b",    # Even larger Qwen
        # "gpt-4o-mini",    # Smaller GPT-4o variant
    ]
    
    # Check which models are actually available
    print("🔍 Checking available models...")
    import subprocess
    
    # Separate provider-specific models
    openai_models = [m for m in models if is_openai_model(m)]
    gemini_models = [m for m in models if is_gemini_model(m)]
    ollama_models = [m for m in models if not (is_openai_model(m) or is_gemini_model(m))]
    
    try:
        result = subprocess.run(['ollama', 'list'], capture_output=True, text=True)
        available_models = result.stdout
        print(f"Ollama models:\n{available_models}")
        
        # Filter Ollama models to only test those that are available
        available_model_names = [line.split()[0] for line in available_models.split('\n')[1:] if line.strip()]
        ollama_models_to_test = [m for m in ollama_models if m in available_model_names]
        
        if len(ollama_models_to_test) < len(ollama_models):
            missing = [m for m in ollama_models if m not in ollama_models_to_test]
            print(f"\n⚠️  Warning: Some Ollama models not available: {missing}")
        
        models_to_test = ollama_models_to_test.copy()

        # Add Gemini API models
        if gemini_models:
            print(f"\n🔑 Gemini models to test: {gemini_models}")
            print("   Note: Requires GEMINI_API_KEY environment variable or gemini_key in config")
            if os.getenv('GEMINI_API_KEY'):
                print("   ✅ GEMINI_API_KEY found")
            else:
                print("   ⚠️  GEMINI_API_KEY not set - ensure config.toml has [llm].gemini_key")
            models_to_test.extend(gemini_models)

        # Add OpenAI models if API key is available
        if openai_models:
            print(f"\n🔑 OpenAI models to test: {openai_models}")
            print("   Note: Requires valid OPENAI_API_KEY environment variable")
            if os.getenv('OPENAI_API_KEY'):
                print("   ✅ OPENAI_API_KEY found")
                models_to_test.extend(openai_models)
            else:
                print("   ⚠️  OPENAI_API_KEY not found - skipping OpenAI models")
                print("   Set it with: export OPENAI_API_KEY='your-key-here'")
        
        print(f"\n📋 Will test {len(models_to_test)} models: {models_to_test}\n")
        models = models_to_test
        
    except Exception as e:
        print(f"⚠️  Could not check available models: {e}")
        print(f"📋 Will attempt to test: {models}\n")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load base configuration
    base_config = load_toml_config(base_config_path)
    
    # Run tests for each model
    results = []
    for model in models:
        # Create temporary config for this model
        temp_config_path = create_temp_config(base_config, model, output_dir)
        
        # Run test
        result = run_model_test(model, input_file, temp_config_path, output_dir)
        results.append(result)
        
        # Clean up temp config
        os.remove(temp_config_path)
    
    # Generate comparison report
    print("\n" + "="*70)
    print("📊 Generating Comparison Report")
    print("="*70)
    
    report_path = generate_comparison_report(results, output_dir)
    
    # Save raw results as JSON
    results_json_path = os.path.join(output_dir, "comparison_results.json")
    with open(results_json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Comparison complete!")
    print(f"📁 Results saved to: {output_dir}/")
    print(f"📄 View report: {report_path}")
    print(f"📊 Raw data: {results_json_path}\n")


if __name__ == "__main__":
    main()

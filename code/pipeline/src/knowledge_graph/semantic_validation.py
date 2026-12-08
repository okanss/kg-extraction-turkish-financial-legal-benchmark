"""
Semantic validation and enhancement for knowledge graph triples.
Provides quality control and relationship validation for extracted knowledge.
"""

import re
from typing import List, Dict, Set, Tuple
from collections import defaultdict, Counter

# Predefined relationship categories and their valid predicates
RELATIONSHIP_CATEGORIES = {
    "Hierarchical": {
        "is type of", "part of", "contains", "includes", "subclass of", 
        "instance of", "member of", "belongs to", "category of"
    },
    "Functional": {
        "performs", "creates", "manages", "operates", "executes", "runs",
        "produces", "generates", "builds", "develops", "maintains"
    },
    "Associative": {
        "relates to", "connected to", "associated with", "linked to",
        "corresponds to", "similar to", "compared to", "related"
    },
    "Temporal": {
        "occurs before", "happens during", "follows", "precedes", 
        "concurrent with", "simultaneous", "after", "before", "during"
    },
    "Causal": {
        "causes", "results in", "leads to", "enables", "triggers",
        "influences", "affects", "impacts", "determines", "produces"
    },
    "Descriptive": {
        "has property", "characterized by", "defined as", "described as",
        "features", "exhibits", "displays", "shows", "demonstrates"
    }
}

# Valid entity types
ENTITY_TYPES = {
    "Person", "Organization", "Location", "Concept", "Process", 
    "Document", "Event", "Technology", "Method", "System"
}

def validate_predicate_length(predicate: str) -> bool:
    """Validate that predicate is 1-3 words maximum."""
    words = predicate.strip().split()
    return 1 <= len(words) <= 3

def normalize_predicate(predicate: str) -> str:
    """Normalize predicate to standard form."""
    if not isinstance(predicate, str):
        return predicate

    # Normalize casing while preserving word boundaries for camelCase
    trimmed = predicate.strip()
    camel_spaced = re.sub(r'(?<=[a-z0-9])([A-Z])', r' \1', trimmed)
    normalized = camel_spaced.replace('_', ' ').lower()

    # Remove extra whitespace
    normalized = re.sub(r'\s+', ' ', normalized).strip()
    
    # Map common variations to standard forms
    predicate_mappings = {
        "is a": "is type of",
        "is an": "is type of", 
        "type of": "is type of",
        "kind of": "is type of",
        "works for": "works at",
        "employed by": "works at",
        "works with": "works with",
        "located in": "located at",
        "situated in": "located at",
        "based in": "located at",
        "happens in": "occurs in",
        "takes place": "occurs in",
        "occurs at": "occurs in",
        "made of": "composed of",
        "consists of": "composed of",
        "owned by": "belongs to",
        "property of": "belongs to",
        "applies to": "applies to",
        "applies on": "applies to",
        "applies for": "applies to",
        "regulates via": "regulates",
        "regulates through": "regulates",
        "regulates by": "regulates",
        "controlled by": "controlled by",
        "controls": "controls",
        "related": "related to",
        "related with": "related to",
        "related to": "related to",
        "relates to": "related to",
        "associated with": "associated with",
        "connected with": "connected to",
        "connected with to": "connected to"
    }
    
    return predicate_mappings.get(normalized, normalized)

def validate_relationship_category(predicate: str, category: str) -> bool:
    """Validate that predicate belongs to the specified category."""
    if category not in RELATIONSHIP_CATEGORIES:
        return False
    
    normalized_predicate = normalize_predicate(predicate)
    return normalized_predicate in RELATIONSHIP_CATEGORIES[category]

def infer_relationship_category(predicate: str) -> str:
    """Infer the most appropriate relationship category for a predicate."""
    normalized_predicate = normalize_predicate(predicate)
    
    for category, predicates in RELATIONSHIP_CATEGORIES.items():
        if normalized_predicate in predicates:
            return category
    
    # Default fallback based on common patterns
    if any(word in normalized_predicate for word in ["is", "type", "kind", "class"]):
        return "Hierarchical"
    elif any(word in normalized_predicate for word in ["create", "make", "build", "develop"]):
        return "Functional"
    elif any(word in normalized_predicate for word in ["cause", "result", "lead", "trigger"]):
        return "Causal"
    elif any(word in normalized_predicate for word in ["before", "after", "during", "when"]):
        return "Temporal"
    elif any(word in normalized_predicate for word in ["has", "contain", "feature", "show"]):
        return "Descriptive"
    else:
        return "Associative"

def validate_entity_type(entity_type: str) -> bool:
    """Validate that entity type is from the predefined set."""
    return entity_type in ENTITY_TYPES

def infer_entity_type(entity: str) -> str:
    """Infer entity type based on entity name patterns."""
    entity_lower = entity.lower()
    
    # Person indicators
    if any(indicator in entity_lower for indicator in [
        "dr.", "prof.", "mr.", "mrs.", "ms.", "president", "ceo", "director",
        "researcher", "scientist", "engineer", "developer", "analyst"
    ]):
        return "Person"
    
    # Organization indicators  
    if any(indicator in entity_lower for indicator in [
        "company", "corporation", "inc", "ltd", "university", "institute",
        "organization", "agency", "department", "ministry", "government"
    ]):
        return "Organization"
    
    # Location indicators
    if any(indicator in entity_lower for indicator in [
        "city", "country", "state", "region", "area", "district", "zone",
        "building", "office", "headquarters", "campus", "facility"
    ]):
        return "Location"
    
    # Technology indicators
    if any(indicator in entity_lower for indicator in [
        "software", "system", "platform", "tool", "application", "framework",
        "algorithm", "model", "ai", "ml", "database", "network"
    ]):
        return "Technology"
    
    # Process indicators
    if any(indicator in entity_lower for indicator in [
        "process", "method", "procedure", "approach", "technique", "strategy",
        "workflow", "pipeline", "analysis", "evaluation", "assessment"
    ]):
        return "Process"
    
    # Event indicators
    if any(indicator in entity_lower for indicator in [
        "meeting", "conference", "workshop", "seminar", "event", "session",
        "project", "initiative", "program", "campaign", "study"
    ]):
        return "Event"
    
    # Document indicators
    if any(indicator in entity_lower for indicator in [
        "document", "report", "paper", "article", "book", "manual",
        "guide", "specification", "standard", "policy", "regulation"
    ]):
        return "Document"
    
    # Default to Concept
    return "Concept"

def calculate_confidence_score(triple: Dict) -> float:
    """Calculate confidence score for a triple based on various factors."""
    base_confidence = triple.get("confidence", 0.8)
    
    # Adjust based on predicate specificity
    predicate = triple.get("predicate", "")
    normalized_pred = normalize_predicate(predicate)
    
    # Bonus for clear, specific relationships
    if normalized_pred in ["is type of", "part of", "located at", "regulates", "controls"]:
        base_confidence += 0.1
    
    # Penalty for vague/generic predicates
    generic_predicates = {"related to", "associated with", "connected to", "relates to"}
    if normalized_pred in generic_predicates:
        base_confidence -= 0.15
    
    # Penalty for single-word entities (likely incomplete)
    subject = triple.get("subject", "")
    obj = triple.get("object", "")
    if len(subject.split()) == 1:
        base_confidence -= 0.05
    if len(obj.split()) == 1:
        base_confidence -= 0.05
    
    # Adjust based on entity type consistency
    subject_type = triple.get("subject_type", "")
    object_type = triple.get("object_type", "")
    if validate_entity_type(subject_type) and validate_entity_type(object_type):
        base_confidence += 0.05
    
    # Adjust based on relationship category consistency
    category = triple.get("relationship_category", "")
    if validate_relationship_category(predicate, category):
        base_confidence += 0.05
    
    return min(1.0, max(0.1, base_confidence))

def validate_and_enhance_triples(triples: List[Dict]) -> List[Dict]:
    """
    Validate and enhance triples with improved metadata and quality scores.
    
    Args:
        triples: List of triple dictionaries
        
    Returns:
        List of validated and enhanced triples
    """
    enhanced_triples = []
    
    for triple in triples:
        if not isinstance(triple, dict):
            continue
            
        # Validate required fields
        if not all(field in triple for field in ["subject", "predicate", "object"]):
            continue
        
        # Normalize and validate predicate
        predicate = normalize_predicate(triple["predicate"])
        if not validate_predicate_length(predicate):
            continue
        
        # Create enhanced triple
        enhanced_triple = {
            "subject": triple["subject"].lower().strip(),
            "predicate": predicate,
            "object": triple["object"].lower().strip(),
            "subject_type": triple.get("subject_type", infer_entity_type(triple["subject"])),
            "object_type": triple.get("object_type", infer_entity_type(triple["object"])),
            "relationship_category": triple.get("relationship_category", infer_relationship_category(predicate)),
            "confidence": calculate_confidence_score(triple)
        }
        
        # Validate entity types
        if not validate_entity_type(enhanced_triple["subject_type"]):
            enhanced_triple["subject_type"] = infer_entity_type(enhanced_triple["subject"])
        if not validate_entity_type(enhanced_triple["object_type"]):
            enhanced_triple["object_type"] = infer_entity_type(enhanced_triple["object"])
        
        # Validate relationship category
        if not validate_relationship_category(predicate, enhanced_triple["relationship_category"]):
            enhanced_triple["relationship_category"] = infer_relationship_category(predicate)
        
        # Preserve original metadata
        for key, value in triple.items():
            if key not in enhanced_triple:
                enhanced_triple[key] = value
        
        enhanced_triples.append(enhanced_triple)
    
    return enhanced_triples

def analyze_knowledge_graph_structure(triples: List[Dict]) -> Dict:
    """
    Analyze the structure and quality of the knowledge graph.
    
    Args:
        triples: List of triple dictionaries
        
    Returns:
        Dictionary with analysis results
    """
    if not triples:
        return {"error": "No triples provided"}
    
    # Basic statistics
    total_triples = len(triples)
    entities = set()
    predicates = Counter()
    entity_types = Counter()
    relationship_categories = Counter()
    confidence_scores = []
    
    for triple in triples:
        entities.add(triple.get("subject", ""))
        entities.add(triple.get("object", ""))
        predicates[triple.get("predicate", "")] += 1
        entity_types[triple.get("subject_type", "")] += 1
        entity_types[triple.get("object_type", "")] += 1
        relationship_categories[triple.get("relationship_category", "")] += 1
        confidence_scores.append(triple.get("confidence", 0.0))
    
    # Calculate metrics
    unique_entities = len(entities)
    unique_predicates = len(predicates)
    avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
    
    # Connectivity analysis
    entity_connections = defaultdict(int)
    for triple in triples:
        entity_connections[triple.get("subject", "")] += 1
        entity_connections[triple.get("object", "")] += 1
    
    highly_connected = sum(1 for count in entity_connections.values() if count >= 3)
    
    return {
        "total_triples": total_triples,
        "unique_entities": unique_entities,
        "unique_predicates": unique_predicates,
        "average_confidence": round(avg_confidence, 3),
        "highly_connected_entities": highly_connected,
        "top_predicates": dict(predicates.most_common(5)),
        "entity_type_distribution": dict(entity_types),
        "relationship_category_distribution": dict(relationship_categories),
        "connectivity_ratio": round(highly_connected / unique_entities if unique_entities > 0 else 0, 3)
    }

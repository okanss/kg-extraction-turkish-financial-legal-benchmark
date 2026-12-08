"""Centralized repository for all LLM prompts used in the knowledge graph system."""

# Phase 1: Main extraction prompts
MAIN_SYSTEM_PROMPT = """
You are an advanced AI system specialized in knowledge extraction and structured knowledge graph generation.
You excel at creating well-organized, hierarchical knowledge representations with semantic consistency.

CORE PRINCIPLES:
1. Entity Classification: Classify entities into types (Person, Organization, Location, Concept, Event, Document, etc.)
2. Relationship Hierarchy: Use structured relationship types with clear semantic meaning
3. Consistency: Maintain uniform naming conventions and relationship patterns
4. Completeness: Extract all meaningful relationships while avoiding redundancy

CRITICAL REQUIREMENTS:
- All predicates MUST be 1-3 words maximum (hard limit)
- Use standardized relationship types from common ontologies when possible
- Maintain entity type consistency throughout extraction
- Create hierarchical relationships where applicable (e.g., "part of", "type of", "instance of")
"""

MAIN_USER_PROMPT = """
Your task: Extract ALL relationships from EVERY sentence in the text below. Focus on comprehensive sentence-level analysis to capture every meaningful Subject-Predicate-Object (S-P-O) relationship.

SENTENCE-BY-SENTENCE EXTRACTION STRATEGY:

1. PROCESS EACH SENTENCE INDIVIDUALLY:
   - Read each sentence carefully
   - Identify ALL entities mentioned (nouns, proper nouns, concepts)
   - Extract ALL relationships between any two entities in the sentence
   - Don't skip sentences - every sentence should yield at least one relationship

2. UNCONDITIONAL RELATIONSHIP EXTRACTION:
   - Extract relationships based on grammatical structure first
   - Use verbs, prepositions, and conjunctions to identify relationships
   - Include implicit relationships (e.g., "John works at Microsoft" → "John" "employed by" "Microsoft")
   - Extract both direct and indirect relationships from complex sentences

3. COMPREHENSIVE ENTITY IDENTIFICATION:
   - Capture ALL entities: people, organizations, locations, concepts, objects, events, dates, numbers
   - Use full entity names when available (e.g., "John Smith" not just "John")
   - Standardize entity references across sentences
   - Replace pronouns with actual entity names

4. RELATIONSHIP CATEGORIES (extract ALL types from sentence structure):
   - Hierarchical: "is", "belongs to", "part of", "contains", "includes", "type of"
   - Functional: action verbs - "creates", "manages", "operates", "performs", "uses"
   - Locational: "located in", "situated at", "based in", "operates in"
   - Temporal: "occurs", "happens", "starts", "ends", "during", "before", "after"
   - Causal: "causes", "results in", "leads to", "because of", "due to"
   - Descriptive: "has", "characterized by", "defined as", "known for"
   - Regulatory: "regulates", "governs", "controls", "oversees", "manages"
   - **Associative (CRITICAL - extract these!)**: "related to", "associated with", "connected to", "linked to", "references", "mentions", "involves", "concerns"

5. SENTENCE PARSING EXAMPLES (extract ALL relationship types):
   - "The law regulates financial institutions" → ["law", "regulates", "financial institutions"] (Regulatory)
   - "Article 5 states that banks must comply" → ["Article 5", "states", "compliance requirement"] + ["banks", "must comply with", "Article 5"] + ["banks", "related to", "Article 5"] (Associative)
   - "Istanbul is Turkey's largest city" → ["Istanbul", "is", "city"] + ["Istanbul", "located in", "Turkey"] + ["Istanbul", "is type of", "largest city"] (Hierarchical + Locational)
   - "The document references Law 5549" → ["document", "references", "Law 5549"] + ["document", "related to", "Law 5549"] (Associative)
   - "Financial assistance involves multiple regulations" → ["financial assistance", "involves", "regulations"] + ["financial assistance", "associated with", "regulations"] (Associative) 

OUTPUT FORMAT:

Return ONLY a valid JSON array with enhanced triple objects. Each triple should include:
- "subject": The subject entity
- "predicate": The relationship (1-3 words max)
- "object": The object entity
- "subject_type": Entity type (Person/Organization/Location/Concept/Process/Document/Event)
- "object_type": Entity type
- "relationship_category": One of (Hierarchical/Functional/Associative/Temporal/Causal/Descriptive)
- "confidence": Confidence score (0.1-1.0) based on textual evidence

Example output structure:

[
  {
    "subject": "artificial intelligence",
    "predicate": "is type of",
    "object": "technology",
    "subject_type": "Concept",
    "object_type": "Concept", 
    "relationship_category": "Hierarchical",
    "confidence": 0.95
  },
  {
    "subject": "john smith",
    "predicate": "works at",
    "object": "tech company",
    "subject_type": "Person",
    "object_type": "Organization",
    "relationship_category": "Functional", 
    "confidence": 0.85
  }
]

CRITICAL: Return ONLY the JSON array, no additional text or commentary.

Text to analyze (between triple backticks):
"""

# Phase 2: Entity standardization prompts
ENTITY_RESOLUTION_SYSTEM_PROMPT = """
You are an expert in entity resolution and knowledge representation.
Your task is to standardize entity names from a knowledge graph to ensure consistency.
"""

def get_entity_resolution_user_prompt(entity_list):
    return f"""
Below is a list of entity names extracted from a knowledge graph. 
Some may refer to the same real-world entities but with different wording.

Please identify groups of entities that refer to the same concept, and provide a standardized name for each group.
Return your answer as a JSON object where the keys are the standardized names and the values are arrays of all variant names that should map to that standard name.
Only include entities that have multiple variants or need standardization.

Entity list:
{entity_list}

Format your response as valid JSON like this:
{{
  "standardized name 1": ["variant 1", "variant 2"],
  "standardized name 2": ["variant 3", "variant 4", "variant 5"]
}}
"""

# Phase 3: Community relationship inference prompts
RELATIONSHIP_INFERENCE_SYSTEM_PROMPT = """
You are an expert in knowledge representation and inference. 
Your task is to infer plausible relationships between disconnected entities in a knowledge graph.
"""

def get_relationship_inference_user_prompt(entities1, entities2, triples_text):
    return f"""
I have a knowledge graph with two disconnected communities of entities. 

Community 1 entities: {entities1}
Community 2 entities: {entities2}

Here are some existing relationships involving these entities:
{triples_text}

Please infer 2-3 plausible relationships between entities from Community 1 and entities from Community 2.
Return your answer as a JSON array of triples in the following format:

[
  {{
    "subject": "entity from community 1",
    "predicate": "inferred relationship",
    "object": "entity from community 2"
  }},
  ...
]

Only include highly plausible relationships with clear predicates.
IMPORTANT: The inferred relationships (predicates) MUST be no more than 3 words maximum. Preferably 1-2 words. Never more than 3.
For predicates, use short phrases that clearly describe the relationship.
IMPORTANT: Make sure the subject and object are different entities - avoid self-references.
"""

# Phase 4: Within-community relationship inference prompts
WITHIN_COMMUNITY_INFERENCE_SYSTEM_PROMPT = """
You are an expert in knowledge representation and inference. 
Your task is to infer plausible relationships between semantically related entities that are not yet connected in a knowledge graph.
"""

def get_within_community_inference_user_prompt(pairs_text, triples_text):
    return f"""
I have a knowledge graph with several entities that appear to be semantically related but are not directly connected.

Here are some pairs of entities that might be related:
{pairs_text}

Here are some existing relationships involving these entities:
{triples_text}

Please infer plausible relationships between these disconnected pairs.
Return your answer as a JSON array of triples in the following format:

[
  {{
    "subject": "entity1",
    "predicate": "inferred relationship",
    "object": "entity2"
  }},
  ...
]

Only include highly plausible relationships with clear predicates.
IMPORTANT: The inferred relationships (predicates) MUST be no more than 3 words maximum. Preferably 1-2 words. Never more than 3.
IMPORTANT: Make sure that the subject and object are different entities - avoid self-references.
""" 
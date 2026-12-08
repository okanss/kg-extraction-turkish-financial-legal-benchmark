#!/usr/bin/env python3
"""
Neo4j export functionality for the knowledge graph generator.
"""
from neo4j import GraphDatabase
from typing import List, Dict, Optional, Any
import logging
import json

logger = logging.getLogger(__name__)


class Neo4jExporter:
    """Handle exporting knowledge graph data to Neo4j."""
    
    def __init__(self, uri: str = "bolt://localhost:7687", user: str = "neo4j", password: str = "password"):
        """
        Initialize Neo4j connection.
        
        Args:
            uri: Neo4j connection URI
            user: Username for Neo4j
            password: Password for Neo4j
        """
        self.uri = uri
        self.user = user
        self.password = password
        self.driver = None
        
    def connect(self) -> bool:
        """
        Establish connection to Neo4j.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            print(f"🔗 Connecting to Neo4j at {self.uri}...")
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            
            # Test connection
            with self.driver.session() as session:
                result = session.run("RETURN 1 as test")
                test_value = result.single()["test"]
                if test_value == 1:
                    print(f"✅ Successfully connected to Neo4j")
                    return True
                    
        except Exception as e:
            print(f"❌ Failed to connect to Neo4j: {e}")
            logger.error(f"Neo4j connection failed: {e}")
            return False
            
        return False
    
    def close(self):
        """Close Neo4j connection."""
        if self.driver:
            self.driver.close()
            print("🔌 Neo4j connection closed")
    
    def clear_database(self) -> bool:
        """
        Clear all nodes and relationships from the database.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            print("🧹 Clearing existing Neo4j database...")
            with self.driver.session() as session:
                # Delete all relationships first
                session.run("MATCH ()-[r]-() DELETE r")
                # Then delete all nodes
                session.run("MATCH (n) DELETE n")
                print("✅ Database cleared successfully")
                return True
        except Exception as e:
            print(f"❌ Failed to clear database: {e}")
            logger.error(f"Failed to clear Neo4j database: {e}")
            return False
    
    def create_constraints(self):
        """Create constraints and indexes for better performance."""
        try:
            print("📋 Creating Neo4j constraints and indexes...")
            with self.driver.session() as session:
                # Create constraint for Entity nodes
                try:
                    session.run("CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")
                    print("  ✅ Entity name constraint created")
                except Exception as e:
                    print(f"  ℹ️  Entity constraint already exists or failed: {e}")
                
                # Create indexes for better performance
                try:
                    session.run("CREATE INDEX entity_type_index IF NOT EXISTS FOR (e:Entity) ON (e.type)")
                    print("  ✅ Entity type index created")
                except Exception as e:
                    print(f"  ℹ️  Entity type index already exists or failed: {e}")
                    
        except Exception as e:
            print(f"⚠️  Warning: Could not create constraints/indexes: {e}")
    
    def export_knowledge_graph(self, triples: List[Dict[str, Any]], clear_first: bool = True) -> bool:
        """
        Export knowledge graph triples to Neo4j.
        
        Args:
            triples: List of triple dictionaries with subject, predicate, object
            clear_first: Whether to clear the database before importing
            
        Returns:
            True if export successful, False otherwise
        """
        if not self.driver:
            print("❌ No Neo4j connection available")
            return False
        
        try:
            if clear_first:
                if not self.clear_database():
                    return False
            
            self.create_constraints()
            
            print(f"\n📤 Exporting {len(triples)} triples to Neo4j...")
            
            # Process triples in batches for better performance
            batch_size = 100
            successful_count = 0
            
            with self.driver.session() as session:
                for i in range(0, len(triples), batch_size):
                    batch = triples[i:i + batch_size]
                    batch_num = (i // batch_size) + 1
                    total_batches = (len(triples) + batch_size - 1) // batch_size
                    
                    print(f"  📦 Processing batch {batch_num}/{total_batches} ({len(batch)} triples)...")
                    
                    for triple in batch:
                        try:
                            subject = triple.get("subject", "").strip()
                            predicate = triple.get("predicate", "").strip()
                            obj = triple.get("object", "").strip()
                            
                            if not all([subject, predicate, obj]):
                                continue
                            
                            # Normalize predicate for Neo4j relationship type
                            # Neo4j relationship types must be uppercase and contain only letters, numbers, and underscores
                            normalized_predicate = self._normalize_relationship_type(predicate)
                            
                            # Create/merge nodes and relationship with actual predicate as relationship type
                            query = f"""
                            MERGE (s:Entity {{name: $subject}})
                            MERGE (o:Entity {{name: $object}})
                            MERGE (s)-[r:{normalized_predicate}]->(o)
                            SET s.entity_type = $subject_type,
                                s.dbpedia_uri = $subject_uri,
                                s.dbpedia_label = $subject_label,
                                o.entity_type = $object_type,
                                o.dbpedia_uri = $object_uri,
                                o.dbpedia_label = $object_label,
                                r.original_predicate = $predicate,
                                r.category = $relationship_category,
                                r.confidence = $confidence,
                                r.inferred = $inferred,
                                r.chunk = $chunk
                            RETURN s, r, o
                            """
                            
                            # Extract DBpedia information if available
                            subject_uri = triple.get("subject_uri", "")
                            subject_label = triple.get("subject_dbpedia", {}).get("label", "") if triple.get("subject_dbpedia") else ""
                            object_uri = triple.get("object_uri", "")
                            object_label = triple.get("object_dbpedia", {}).get("label", "") if triple.get("object_dbpedia") else ""
                            
                            session.run(query, {
                                "subject": subject,
                                "object": obj,
                                "predicate": predicate,
                                "subject_type": triple.get("subject_type", "Concept"),
                                "object_type": triple.get("object_type", "Concept"),
                                "relationship_category": triple.get("relationship_category", "Associative"),
                                "confidence": triple.get("confidence", 0.8),
                                "inferred": triple.get("inferred", False),
                                "chunk": triple.get("chunk", 0),
                                "subject_uri": subject_uri,
                                "subject_label": subject_label,
                                "object_uri": object_uri,
                                "object_label": object_label
                            })
                            
                            successful_count += 1
                            
                        except Exception as e:
                            logger.warning(f"Failed to export triple {triple}: {e}")
                            continue
            
            print(f"\n✅ Successfully exported {successful_count}/{len(triples)} triples to Neo4j")
            
            # Get database statistics
            self._print_database_stats()
            
            return True
            
        except Exception as e:
            print(f"❌ Failed to export to Neo4j: {e}")
            logger.error(f"Neo4j export failed: {e}")
            return False
    
    def _normalize_relationship_type(self, predicate: str) -> str:
        """
        Normalize predicate to valid Neo4j relationship type.
        Neo4j relationship types must be uppercase and contain only letters, numbers, and underscores.
        """
        # Convert to uppercase and replace spaces/hyphens with underscores
        normalized = predicate.upper().replace(" ", "_").replace("-", "_")
        
        # Remove any characters that aren't letters, numbers, or underscores
        import re
        normalized = re.sub(r'[^A-Z0-9_]', '', normalized)
        
        # Ensure it doesn't start with a number
        if normalized and normalized[0].isdigit():
            normalized = "REL_" + normalized
        
        # Fallback if empty
        if not normalized:
            normalized = "RELATES_TO"
        
        return normalized
    
    def _print_database_stats(self):
        """Print database statistics after export."""
        try:
            with self.driver.session() as session:
                # Count nodes
                node_result = session.run("MATCH (n) RETURN count(n) as node_count")
                node_count = node_result.single()["node_count"]
                
                # Count relationships
                rel_result = session.run("MATCH ()-[r]-() RETURN count(r) as rel_count")
                rel_count = rel_result.single()["rel_count"]
                
                # Count relationship types (using actual relationship type names)
                type_result = session.run("MATCH ()-[r]-() RETURN type(r) as type, count(r) as count ORDER BY count DESC LIMIT 5")
                top_types = [(record["type"], record["count"]) for record in type_result]
                
                print(f"\n📊 Neo4j Database Statistics:")
                print(f"  🔵 Nodes: {node_count:,}")
                print(f"  🔗 Relationships: {rel_count:,}")
                
                if top_types:
                    print(f"  📈 Top relationship types:")
                    for rel_type, count in top_types:
                        print(f"    • {rel_type}: {count}")
                
        except Exception as e:
            print(f"⚠️  Could not retrieve database statistics: {e}")
    
    def export_to_neo4j_browser_guide(self) -> str:
        """
        Generate Cypher queries for Neo4j Browser exploration.
        
        Returns:
            String with useful Cypher queries
        """
        queries = """
# 🔍 Neo4j Browser Exploration Guide

## Basic Queries

### 1. View all nodes and relationships (limit 25)
MATCH (n)-[r]->(m) RETURN n, r, m LIMIT 25

### 2. Count all nodes and relationships
MATCH (n) RETURN count(n) as nodes
MATCH ()-[r]-() RETURN count(r) as relationships

### 3. View all relationship types
MATCH ()-[r]-() RETURN DISTINCT r.type as relationship_type, count(r) as count ORDER BY count DESC

### 4. Find most connected nodes
MATCH (n)-[r]-() RETURN n.name as entity, count(r) as connections ORDER BY connections DESC LIMIT 10

### 5. Find nodes with DBpedia links
MATCH (n:Entity) WHERE n.dbpedia_uri IS NOT NULL AND n.dbpedia_uri <> '' RETURN n.name, n.dbpedia_uri LIMIT 10

## Advanced Queries

### 6. Find shortest path between two entities (replace 'Entity1' and 'Entity2')
MATCH path = shortestPath((a:Entity {name: 'Entity1'})-[*]-(b:Entity {name: 'Entity2'}))
RETURN path

### 7. Find clusters/communities (nodes with many connections)
MATCH (n:Entity)-[r]-(m:Entity)
WITH n, count(r) as degree
WHERE degree > 2
RETURN n.name, degree ORDER BY degree DESC

### 8. Explore specific relationship types
MATCH (n)-[r:RELATES]->(m) WHERE r.type CONTAINS 'regulation' RETURN n, r, m LIMIT 20

### 9. Find regulatory hierarchies
MATCH (n)-[r:RELATES]->(m) WHERE r.type IN ['governs', 'regulates', 'enforces'] RETURN n, r, m

### 10. Network analysis - find central nodes
MATCH (n:Entity)
OPTIONAL MATCH (n)-[r]-()
WITH n, count(r) as degree
WHERE degree > 0
RETURN n.name, degree ORDER BY degree DESC LIMIT 20
        """
        
        print(queries)
        return queries


def export_knowledge_graph_to_neo4j(triples: List[Dict[str, Any]], 
                                   neo4j_uri: str = "bolt://localhost:7687",
                                   neo4j_user: str = "neo4j", 
                                   neo4j_password: str = "password",
                                   clear_first: bool = True) -> bool:
    """
    Convenience function to export knowledge graph to Neo4j.
    
    Args:
        triples: List of knowledge graph triples
        neo4j_uri: Neo4j connection URI
        neo4j_user: Neo4j username
        neo4j_password: Neo4j password
        clear_first: Whether to clear database before import
        
    Returns:
        True if export successful, False otherwise
    """
    exporter = Neo4jExporter(neo4j_uri, neo4j_user, neo4j_password)
    
    try:
        if not exporter.connect():
            return False
        
        success = exporter.export_knowledge_graph(triples, clear_first)
        
        if success:
            print(f"\n🎉 Knowledge graph successfully exported to Neo4j!")
            print(f"🌐 Access Neo4j Browser at: http://localhost:7474")
            print(f"📊 Use the following credentials:")
            print(f"   Username: {neo4j_user}")
            print(f"   Password: {neo4j_password}")
            
            # Generate exploration guide
            exporter.export_to_neo4j_browser_guide()
        
        return success
        
    finally:
        exporter.close()

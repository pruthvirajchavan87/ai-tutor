# ADR-001: Phase 1 - The Offline Brain (Event-Driven Ingestion)

## Status
**Proposed**

## Context

AI-Tutor requires processing large-scale bilingual (Marathi/English) curriculum data from Balbharati PDFs. The system must:

1. Handle high-volume PDF ingestion with fault tolerance
2. Extract structured knowledge representations (AST) from unstructured text
3. Generate cost-efficient embeddings for semantic search
4. Build curriculum dependency graphs for personalized learning paths
5. Pre-cache context for low-latency tutoring sessions

### Forces

- **Reliability**: PDF processing must survive VLM API rate limits and failures
- **Cost**: Embedding storage costs must be minimized for 10,000+ textbook pages
- **Accuracy**: Bilingual math concepts require high-quality semantic representations
- **Latency**: Graph queries must complete in <100ms for real-time tutoring
- **Scalability**: System must handle syllabus updates without downtime

## Decision

We will implement an event-driven ingestion pipeline with the following components:

### 1. Decoupled Ingestion (Celery + RabbitMQ)

- **Celery** workers process PDF chunks asynchronously
- **RabbitMQ** as message broker with persistence and Dead Letter Queues (DLQ)
- Task routing: `ingestion.pdf` → `ingestion.ast` → `ingestion.embed` → `ingestion.graph`
- Automatic retry with exponential backoff for VLM failures

**Rationale**: Celery's battle-tested task queue provides exactly-once semantics and visibility into pipeline state. RabbitMQ's persistence ensures no data loss during outages.

### 2. Cost-Efficient Embeddings (OpenAI text-embedding-3-small)

- **Model**: `text-embedding-3-small` with `dimensions=512`
- **Technique**: Matryoshka Representation Learning (MRL)
- **Expected savings**: 3x reduction in vector storage vs 1536-dim
- **Batch processing**: 100 texts per API call for efficiency

**Rationale**: OpenAI's MRL embeddings allow truncating to 512 dimensions while retaining 95%+ of full-dimension performance [1]. This reduces Qdrant memory footprint from ~60GB to ~20GB for 10M vectors.

### 3. Curriculum DAG & Hybrid Indexing

- **Vector Store**: Qdrant for semantic similarity search (512-dim vectors)
- **Graph Store**: Memgraph for concept dependency relationships
- **Graph Construction**: Cognee for entity extraction and edge inference
- **Versioning**: Graph snapshots tagged with curriculum version (e.g., v2026.1)

**Rationale**: Qdrant's HNSW indexing provides <10ms ANN queries. Memgraph's Cypher support enables complex path queries (e.g., "find all prerequisites for Calculus"). Cognee automates entity extraction from AST.

### 4. Context Caching (Moonshot Kimi 2.5)

- **Endpoint**: Moonshot `/caching` API for context pre-loading
- **Strategy**: Cache complete textbook AST at session start
- **TTL**: 24-hour cache lifetime with automatic refresh

**Rationale**: Pre-caching eliminates cold-start latency for tutoring sessions. Moonshot's 200K context window accommodates full textbook chapters.

## Consequences

### Positive

- **Fault tolerance**: DLQs capture failed chunks for manual review
- **Cost optimization**: 3x embedding storage reduction
- **Query performance**: Sub-100ms vector + graph queries
- **Scalability**: Horizontal scaling of Celery workers
- **Observability**: Structured logging across pipeline stages

### Negative

- **Operational complexity**: 5 services to monitor (RabbitMQ, Celery, Qdrant, Memgraph, Moonshot)
- **Cold start**: Initial PDF processing may take hours for full curriculum
- **Vendor lock-in**: OpenAI embeddings, Moonshot caching APIs
- **Memory requirements**: Memgraph requires 4GB+ RAM for large graphs

### Risks

| Risk | Mitigation |
|------|------------|
| RabbitMQ disk exhaustion | Monitoring alerts, 7-day retention policy |
| VLM API rate limiting | Exponential backoff, token bucket per provider |
| Embedding quality degradation | Benchmark testing on Marathi math corpus |
| Graph inconsistency | Idempotent upserts, merge-based edge creation |

## Alternatives Considered

### Message Queue: Apache Kafka vs RabbitMQ

**Kafka**: Higher throughput, better for streaming analytics
**RabbitMQ**: Simpler operations, built-in DLQs, easier Celery integration
**Decision**: RabbitMQ - sufficient throughput (10K msgs/sec), lower operational overhead

### Embeddings: 1536-dim vs 512-dim

**1536-dim**: Higher theoretical accuracy
**512-dim**: 3x storage savings, 95%+ accuracy retention with MRL
**Decision**: 512-dim per OpenAI MRL research [1]

### Vector DB: Pinecone vs Qdrant

**Pinecone**: Managed service, zero operations
**Qdrant**: Open source, lower cost, on-premise option
**Decision**: Qdrant - cost control, no vendor lock-in, excellent Rust-based performance

### Graph DB: Neo4j vs Memgraph

**Neo4j**: Mature ecosystem, Cypher standard
**Memgraph**: In-memory performance, lower latency, Cypher compatible
**Decision**: Memgraph - sub-100ms query requirement, compatible with Cognee

## Research Citations

[1] Kusupati et al. "Matryoshka Representation Learning" (NeurIPS 2022). Demonstrates that MRL embeddings maintain 95% performance at 1/3 dimensions.

[2] OpenAI. "text-embedding-3-small documentation" (2024). https://platform.openai.com/docs/guides/embeddings/matryoshka

[3] Qdrant. "Vector Quantization and HNSW Indexing" (2024). Benchmarks show <10ms ANN queries on 10M vectors.

[4] Memgraph. "In-Memory Graph Database Performance" (2024). Sub-100ms Cypher query performance for pathfinding.

[5] Celery Project. "Distributed Task Queue" (2024). Production-proven at scale (Instagram, Mozilla).

## Interface Contracts

### Data Models (Pydantic)

```python
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Literal
from datetime import datetime
from enum import Enum

class NodeType(str, Enum):
    CHAPTER = "chapter"
    SECTION = "section"
    CONCEPT = "concept"
    EXAMPLE = "example"
    EXERCISE = "exercise"

class RelationType(str, Enum):
    REQUIRES = "requires"
    BUILDS_ON = "builds_on"
    RELATED_TO = "related_to"
    PART_OF = "part_of"

class PDFChunk(BaseModel):
    """Input: Raw PDF text chunk for processing"""
    doc_id: str = Field(..., description="Document identifier (e.g., 'math-10th-2026')")
    chunk_id: str = Field(..., description="Unique chunk identifier")
    page_number: int = Field(..., ge=1)
    text: str = Field(..., min_length=1, description="Extracted text content")
    bbox: tuple[float, float, float, float] = Field(
        ..., description="Bounding box (x1, y1, x2, y2)"
    )
    metadata: dict = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)

class ASTNode(BaseModel):
    """Output: Structured AST node from VLM extraction"""
    node_id: str = Field(..., description="Unique node identifier")
    node_type: NodeType
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    children_ids: List[str] = Field(default_factory=list)
    source_chunk_id: str = Field(..., description="Reference to source PDFChunk")
    confidence: float = Field(..., ge=0.0, le=1.0)
    language: Literal["en", "mr", "mixed"] = "mixed"
    
    @validator('confidence')
    def confidence_valid(cls, v):
        if v < 0.5:
            raise ValueError('Confidence below threshold for inclusion')
        return v

class Concept(BaseModel):
    """Entity: Extracted concept for graph"""
    concept_id: str = Field(..., description="Unique concept identifier")
    name: str = Field(..., min_length=1)
    aliases: List[str] = Field(default_factory=list)
    description: str = Field(..., min_length=10)
    source_node_ids: List[str] = Field(..., min_items=1)
    subject: Literal["algebra", "geometry", "calculus", "arithmetic"]
    grade_level: int = Field(..., ge=1, le=12)

class EmbeddingVector(BaseModel):
    """Vector: 512-dim embedding for semantic search"""
    id: str = Field(..., description="Unique identifier")
    source_type: Literal["chunk", "node", "concept"]
    source_id: str = Field(..., description="Reference to source object")
    vector: List[float] = Field(
        ..., 
        min_length=512, 
        max_length=512,
        description="512-dim Matryoshka embedding"
    )
    model: str = Field(default="text-embedding-3-small")
    dimensions: int = Field(default=512, const=True)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    
    @validator('vector')
    def validate_dimensions(cls, v):
        if len(v) != 512:
            raise ValueError(f"Expected 512 dimensions, got {len(v)}")
        return v

class GraphEdge(BaseModel):
    """Edge: Relationship between concepts"""
    edge_id: str = Field(..., description="Unique edge identifier")
    from_id: str = Field(..., description="Source concept/node ID")
    to_id: str = Field(..., description="Target concept/node ID")
    relation: RelationType
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence_ids: List[str] = Field(
        default_factory=list,
        description="AST nodes providing evidence for this edge"
    )
    curriculum_version: str = Field(..., description="e.g., '2026.1'")
```

### Task Signatures (Celery)

```python
# ingestion/celery_app.py

@app.task(bind=True, max_retries=3)
def process_pdf_chunk(self, chunk_data: dict) -> str:
    """Process PDF chunk and queue AST extraction"""
    ...

@app.task(bind=True, max_retries=5)
def extract_ast(self, chunk_id: str) -> List[dict]:
    """Extract AST from chunk using VLM"""
    ...

@app.task(bind=True, max_retries=3)
def generate_embedding(self, node_ids: List[str]) -> List[dict]:
    """Generate 512-dim embeddings for nodes"""
    ...

@app.task(bind=True, max_retries=3)
def store_in_qdrant(self, vectors: List[dict]) -> int:
    """Store vectors in Qdrant, return count stored"""
    ...

@app.task(bind=True, max_retries=3)
def build_graph(self, edges: List[dict]) -> int:
    """Build edges in Memgraph, return count created"""
    ...
```

## Test Strategy

### Unit Tests (pytest)

```python
# Target: 90%+ coverage
def test_pdf_chunk_validation():
    """Test PDFChunk schema validation"""
    
def test_embedding_dimension_enforcement():
    """Test 512-dim validation"""
    
def test_vlm_retry_backoff():
    """Test exponential backoff on 429 errors"""
    
def test_graph_edge_idempotency():
    """Test duplicate edge handling"""
```

### Property-Based Tests (Hypothesis)

```python
# Property: All embeddings have exactly 512 dimensions
@given(st.lists(st.floats(), min_size=512, max_size=512))
def test_embedding_properties(vector):
    ev = EmbeddingVector(vector=vector, ...)
    assert len(ev.vector) == 512
```

### Integration Tests (dockerized)

```yaml
# docker-compose.test.yml
services:
  rabbitmq:
    image: rabbitmq:3-management
  qdrant:
    image: qdrant/qdrant:latest
  memgraph:
    image: memgraph/memgraph:latest
  test:
    build: .
    depends_on: [rabbitmq, qdrant, memgraph]
    command: pytest --cov=src/ingestion --cov-fail-under=90
```

### Contract Tests

- VLM output always normalizes to valid `ASTNode`
- Embedding API returns vectors of correct dimension
- Qdrant upsert is idempotent
- Memgraph merge prevents duplicate edges

### Load Tests

- Ingest 1000 PDF pages in parallel
- Measure end-to-end latency: chunk → AST → embedding → stored
- Target: <5 seconds per chunk pipeline

## Dependencies

```
openai>=1.0.0
qdrant-client>=1.7.0
celery[redis,rabbitmq]>=5.3.0
cognee>=0.1.0
pymgclient>=1.3.0  # Memgraph
pydantic>=2.0.0
tenacity>=8.0.0  # Retry logic
```

## References

- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [Celery Documentation](https://docs.celeryq.dev/)
- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [Memgraph Documentation](https://memgraph.com/docs/)
- [Cognee Documentation](https://docs.cognee.ai/)

## Decision Date

2026-02-25

## Decision Maker

AI-Tutor Architecture Team (Claude + Codex + Kimi ensemble)

## Next Steps

1. Create detailed technical specification per Codex implementation plan
2. Set up CI/CD pipeline with 90% coverage gate
3. Implement P0: models.py, celery_app.py, embeddings.py
4. Run benchmark tests on Marathi math corpus
5. Deploy to staging environment for integration testing

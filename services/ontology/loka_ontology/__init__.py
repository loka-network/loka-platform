"""loka_ontology — the ontology engine Ω.

Public API: load an ontology definition, query subtypes, check type bindings.
Downstream services (grounding, compiler) access the ontology only through this API.
"""

from .builder import (
    EntityDraft,
    KeywordBuilder,
    LLMBuilder,
    OntologyBuilder,
    OntologyBuildError,
    OntologyDraft,
    build,
)
from .compare import OntologyComparison, compare_ontologies, grounding_checklist
from .concept_discovery import (
    ClusterFirstBuilder,
    Concept,
    ConceptDiscovery,
    DiscoveryUnavailable,
    discover_concepts,
    extract_terms,
)
from .conduct import check_action
from .engine import BindingCheck, OntologyEngine
from .infer import (
    guess_primary_key,
    infer_base_type,
    infer_entity_type,
    infer_from_adapter,
    infer_ontology_from_rows,
    to_yaml,
)
from .infer_tables import (
    InferenceReport,
    LinkEvidence,
    SubtypeEvidence,
    infer_ontology_from_tables,
)
from .loader import OntologyLoadError, load_ontology, load_ontology_str
from .model import (
    AGENT_READER,
    ORG_OWNER,
    ActionType,
    BaseType,
    Cardinality,
    Department,
    EntityType,
    Norm,
    NormStatus,
    Ontology,
    Property,
    Relation,
    TypingConstraint,
    Verb,
    VerbClass,
)
from .ownership import Change, changes, check_edit, role_contract, sections
from .souffle_checker import SouffleTypeChecker, SouffleUnavailable, souffle_available
from .staged_builder import (
    PARADIGMS,
    Grounding,
    HeadTailBuilder,
    RelationFirstBuilder,
    StagedLLMBuilder,
)

__all__ = [
    "AGENT_READER",
    "ORG_OWNER",
    "Department",
    "Change",
    "changes",
    "check_action",
    "check_edit",
    "role_contract",
    "sections",
    "OntologyEngine",
    "BindingCheck",
    "build",
    "KeywordBuilder",
    "LLMBuilder",
    "OntologyBuilder",
    "OntologyDraft",
    "OntologyBuildError",
    "StagedLLMBuilder",
    "RelationFirstBuilder",
    "HeadTailBuilder",
    "PARADIGMS",
    "ClusterFirstBuilder",
    "ConceptDiscovery",
    "Concept",
    "DiscoveryUnavailable",
    "discover_concepts",
    "extract_terms",
    "Grounding",
    "EntityDraft",
    "SouffleTypeChecker",
    "SouffleUnavailable",
    "souffle_available",
    "load_ontology",
    "load_ontology_str",
    "OntologyLoadError",
    "infer_ontology_from_rows",
    "infer_from_adapter",
    "infer_ontology_from_tables",
    "InferenceReport",
    "LinkEvidence",
    "SubtypeEvidence",
    "compare_ontologies",
    "OntologyComparison",
    "grounding_checklist",
    "infer_entity_type",
    "infer_base_type",
    "guess_primary_key",
    "to_yaml",
    "Ontology",
    "ActionType",
    "EntityType",
    "Norm",
    "NormStatus",
    "Property",
    "BaseType",
    "Verb",
    "VerbClass",
    "Relation",
    "Cardinality",
    "TypingConstraint",
]

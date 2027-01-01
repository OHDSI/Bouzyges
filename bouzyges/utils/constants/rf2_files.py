"""\
The files of an RF2 Snapshot directory that Bouzyges reads, as patterns
relative to it. The loader reads them, and a managed release holds no others.
"""

CONCEPTS = "Terminology/sct2_Concept_Snapshot_*.txt"
DESCRIPTIONS = "Terminology/sct2_Description_Snapshot-en*.txt"
RELATIONSHIPS = "Terminology/sct2_Relationship_Snapshot_*.txt"
LANGUAGE = "Refset/Language/der2_cRefset_LanguageSnapshot-en*.txt"
MRCM_DOMAINS = "Refset/Metadata/der2_sssssssRefset_MRCMDomainSnapshot_*.txt"
MRCM_ATTRIBUTE_DOMAINS = (
    "Refset/Metadata/der2_cissccRefset_MRCMAttributeDomainSnapshot_*.txt"
)
MRCM_ATTRIBUTE_RANGES = (
    "Refset/Metadata/der2_ssccRefset_MRCMAttributeRangeSnapshot_*.txt"
)
SIMPLE_REFSETS = "Refset/Content/der2_Refset_SimpleSnapshot_*.txt"

ALL = (
    CONCEPTS,
    DESCRIPTIONS,
    RELATIONSHIPS,
    LANGUAGE,
    MRCM_DOMAINS,
    MRCM_ATTRIBUTE_DOMAINS,
    MRCM_ATTRIBUTE_RANGES,
    SIMPLE_REFSETS,
)

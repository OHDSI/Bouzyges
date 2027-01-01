from ..types import SCTID, ECLExpression

## Logic constants
### MRCM
MRCM_DOMAIN_REFERENCE_SET_ECL = ECLExpression("<<723589008")
WHITELISTED_SUPERTYPES: set[SCTID] = {
    # Only limit to well-modeled supertypes for now
    SCTID(404684003),  # Clinical finding
    SCTID(71388002),  # Procedure
}


### Hierarchies with numeric attribute ranges, which can not be handled
DRUG_DOMAINS: dict[SCTID, str] = {
    SCTID(373873005): "Pharmaceutical / biologic product",
    SCTID(781405001): "Medicinal product package",
}


### "Is a" relationships
IS_A = SCTID(116680003)


### Module of the International Edition, its version dates the release
CORE_MODULE = SCTID(900000000000207008)


### SNOMED CT root concept
ROOT_CONCEPT = SCTID(138875005)

### Description type and definition status identifiers
FSN_TYPE_ID = 900000000000003001
FULLY_DEFINED_ID = 900000000000073002
PRIMITIVE_ID = 900000000000074008
SYNONYM_TYPE_ID = 900000000000013009

# MRCM content type reference sets, named as Snowstorm names them
CONTENT_TYPES = {
    723596005: "ALL",
    723594008: "PRECOORDINATED",
    723593002: "NEW_PRECOORDINATED",
    723595009: "POSTCOORDINATED",
}

# MRCM reference set hierarchies, to find the refsets of a given edition
MRCM_ATTRIBUTE_DOMAIN_REFSET = 723604009
MRCM_ATTRIBUTE_RANGE_REFSET = 723592007

# Content types an attribute suggestion may come from
SUGGESTED_CONTENT_TYPES = {723596005, 723594008}  # ALL, PRECOORDINATED

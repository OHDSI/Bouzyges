"""\
Writes a tiny, entirely invented RF2 Snapshot release for tests.

Identifiers the program itself knows (metadata and the two supertypes) are
real; every other identifier and every term is made up.
"""

from pathlib import Path

ACTIVE, INACTIVE = "1", "0"
DEFINED, PRIMITIVE = "900000000000073002", "900000000000074008"
FSN, SYNONYM = "900000000000003001", "900000000000013009"
US, GB = "900000000000509007", "900000000000508004"
PREFERRED, ACCEPTABLE = "900000000000548007", "900000000000549004"
IS_A = 116680003
ALL, PRECOORDINATED, NEW, POST = 723596005, 723594008, 723593002, 723595009

FINDING, PROCEDURE = 404684003, 71388002
ROOT = 100001
DISORDER, LUNG_DISORDER, RARE_LUNG_DISORDER = 100101, 100102, 100103
SCAN = 100201
BODY, LUNG, LEFT_LUNG = 100301, 100302, 100303
SIDED = 100401  # reference set of lateralizable body structures
SITE, MORPHOLOGY, SIDE, RETIRED_ATTRIBUTE = 100501, 100502, 100503, 100504
SWELLING, LEFT = 100601, 100602
RETIRED = 100901

#: sctid: (preferred term, definition status, parents)
CONCEPTS: dict[int, tuple[str, str, tuple[int, ...]]] = {
    ROOT: ("Thing", PRIMITIVE, ()),
    FINDING: ("Sign", PRIMITIVE, (ROOT,)),
    PROCEDURE: ("Action", PRIMITIVE, (ROOT,)),
    DISORDER: ("Illness", PRIMITIVE, (FINDING,)),
    LUNG_DISORDER: ("Illness of bellows", DEFINED, (DISORDER,)),
    RARE_LUNG_DISORDER: ("Odd bellows illness", DEFINED, (LUNG_DISORDER,)),
    SCAN: ("Looking inside", PRIMITIVE, (PROCEDURE,)),
    BODY: ("Part", PRIMITIVE, (ROOT,)),
    LUNG: ("Bellows", PRIMITIVE, (BODY,)),
    LEFT_LUNG: ("Left bellows", PRIMITIVE, (LUNG,)),
    SIDED: ("Sided parts list", PRIMITIVE, (ROOT,)),
    IS_A: ("Is a", PRIMITIVE, (ROOT,)),
    SITE: ("Place", PRIMITIVE, (ROOT,)),
    MORPHOLOGY: ("Shape", PRIMITIVE, (ROOT,)),
    SIDE: ("Which side", PRIMITIVE, (ROOT,)),
    RETIRED_ATTRIBUTE: ("Old attribute", PRIMITIVE, ()),
    SWELLING: ("Swelling", PRIMITIVE, (ROOT,)),
    LEFT: ("Left", PRIMITIVE, (ROOT,)),
    RETIRED: ("Old thing", PRIMITIVE, ()),
}
INACTIVE_CONCEPTS = {RETIRED, RETIRED_ATTRIBUTE}

#: (active, source, type, destination, group)
ATTRIBUTES = [
    (ACTIVE, LUNG_DISORDER, SITE, LUNG, 1),
    (ACTIVE, RARE_LUNG_DISORDER, SITE, LEFT_LUNG, 1),
    (ACTIVE, RARE_LUNG_DISORDER, MORPHOLOGY, SWELLING, 1),
    (ACTIVE, RARE_LUNG_DISORDER, SIDE, LEFT, 0),
    (INACTIVE, DISORDER, SITE, BODY, 0),
]


def rc(*concepts: int) -> str:
    return " OR ".join(f"<< {c} |{CONCEPTS[c][0]} (thing)|" for c in concepts)


#: (active, concept, proximal primitive constraint)
DOMAINS = [
    (ACTIVE, FINDING, rc(FINDING)),
    (ACTIVE, PROCEDURE, rc(PROCEDURE)),
    (ACTIVE, BODY, rc(BODY)),
    (ACTIVE, SIDED, f"^ {SIDED} |Sided parts list (metadata)|"),
    (INACTIVE, DISORDER, rc(FINDING)),
]

#: (active, effectiveTime, attribute, domain, grouped, content type)
ATTRIBUTE_DOMAINS = [
    (ACTIVE, "20200101", SITE, FINDING, "1", ALL),
    (ACTIVE, "20100101", SITE, FINDING, "0", ALL),  # superseded
    (ACTIVE, "20200101", SITE, PROCEDURE, "0", PRECOORDINATED),
    (ACTIVE, "20200101", MORPHOLOGY, FINDING, "1", ALL),
    (ACTIVE, "20200101", SIDE, SIDED, "0", ALL),
    (ACTIVE, "20200101", SIDE, PROCEDURE, "0", POST),  # never suggested
    (INACTIVE, "20200101", MORPHOLOGY, PROCEDURE, "1", ALL),
    (ACTIVE, "20200101", IS_A, FINDING, "0", ALL),
    (ACTIVE, "20200101", RETIRED_ATTRIBUTE, FINDING, "0", ALL),
]

#: (active, effectiveTime, attribute, range constraint, content type)
ATTRIBUTE_RANGES = [
    (ACTIVE, "20200101", SITE, rc(BODY), ALL),
    (ACTIVE, "20100101", SITE, rc(ROOT), ALL),  # superseded
    (ACTIVE, "20200101", SITE, rc(LUNG), PRECOORDINATED),
    (ACTIVE, "20200101", SITE, rc(ROOT), POST),
    (ACTIVE, "20200101", MORPHOLOGY, rc(SWELLING), ALL),
    (INACTIVE, "20200101", SIDE, rc(ROOT), ALL),
    (ACTIVE, "20200101", SIDE, rc(LEFT), ALL),
]


def _write(root: Path, name: str, header: str, rows: list) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [header.split(), *rows]
    path.write_bytes(
        "".join("\t".join(map(str, line)) + "\r\n" for line in lines).encode(
            "utf-8"
        )
    )


def _common(n: int, active: str = ACTIVE, time: str = "20200101") -> list:
    return [n, time, active, 1]


def write_release(directory: Path) -> Path:
    """Write the release under `directory` and return its Snapshot folder."""
    root = directory / "Snapshot"
    member = "id effectiveTime active moduleId refsetId referencedComponentId"

    _write(
        root,
        "Terminology/sct2_Concept_Snapshot_INT_20200101.txt",
        "id effectiveTime active moduleId definitionStatusId",
        [
            [
                sctid,
                "20200101",
                INACTIVE if sctid in INACTIVE_CONCEPTS else ACTIVE,
                1,
                status,
            ]
            for sctid, (_, status, _) in CONCEPTS.items()
        ],
    )

    descriptions, language = [], []

    def describe(concept, type_, term, acceptability, refset=US, active=ACTIVE):
        id_ = 500000 + len(descriptions)
        descriptions.append(
            [id_, "20200101", active, 1, concept, "en", type_, term, 1]
        )
        language.append([*_common(len(language)), refset, id_, acceptability])

    for sctid, (term, _, _) in CONCEPTS.items():
        describe(sctid, FSN, f"{term} (thing)", PREFERRED)
        describe(sctid, SYNONYM, f"{term}, also", ACCEPTABLE)
        describe(sctid, SYNONYM, f"{term}, British", PREFERRED, refset=GB)
        describe(sctid, SYNONYM, f"{term}, retired", PREFERRED, active=INACTIVE)
        describe(sctid, SYNONYM, term, PREFERRED)

    _write(
        root,
        "Terminology/sct2_Description_Snapshot-en_INT_20200101.txt",
        "id effectiveTime active moduleId conceptId languageCode typeId term"
        " caseSignificanceId",
        descriptions,
    )
    _write(
        root,
        "Refset/Language/der2_cRefset_LanguageSnapshot-en_INT_20200101.txt",
        f"{member} acceptabilityId",
        language,
    )

    relationships = [
        (ACTIVE, child, IS_A, parent, 0)
        for child, (_, _, parents) in CONCEPTS.items()
        for parent in parents
    ]
    relationships.append((INACTIVE, LUNG_DISORDER, IS_A, PROCEDURE, 0))
    relationships += ATTRIBUTES
    _write(
        root,
        "Terminology/sct2_Relationship_Snapshot_INT_20200101.txt",
        "id effectiveTime active moduleId sourceId destinationId"
        " relationshipGroup typeId characteristicTypeId modifierId",
        [
            [n, "20200101", active, 1, source, destination, group, type_, 1, 1]
            for n, (active, source, type_, destination, group) in enumerate(
                relationships
            )
        ],
    )

    _write(
        root,
        "Refset/Content/der2_Refset_SimpleSnapshot_INT_20200101.txt",
        member,
        [
            [*_common(1), SIDED, LUNG],
            [*_common(2), SIDED, LEFT_LUNG],
            [*_common(3, INACTIVE), SIDED, BODY],
            [*_common(4), 999999, ROOT],
        ],
    )

    _write(
        root,
        "Refset/Metadata/der2_sssssssRefset_MRCMDomainSnapshot_INT_20200101.txt",
        f"{member} domainConstraint parentDomain proximalPrimitiveConstraint"
        " proximalPrimitiveRefinement domainTemplateForPrecoordination"
        " domainTemplateForPostcoordination guideURL",
        [
            [*_common(n, active), 1, concept, ecl, "", ecl, "", "t", "t", ""]
            for n, (active, concept, ecl) in enumerate(DOMAINS)
        ],
    )
    _write(
        root,
        "Refset/Metadata/"
        "der2_cissccRefset_MRCMAttributeDomainSnapshot_INT_20200101.txt",
        f"{member} domainId grouped attributeCardinality"
        " attributeInGroupCardinality ruleStrengthId contentTypeId",
        [
            [*_common(n, active, time), 1, attribute, domain, grouped]
            + ["0..*", "0..1", 1, content]
            for n, (
                active,
                time,
                attribute,
                domain,
                grouped,
                content,
            ) in enumerate(ATTRIBUTE_DOMAINS)
        ],
    )
    _write(
        root,
        "Refset/Metadata/"
        "der2_ssccRefset_MRCMAttributeRangeSnapshot_INT_20200101.txt",
        f"{member} rangeConstraint attributeRule ruleStrengthId contentTypeId",
        [
            [*_common(n, active, time), 1, attribute, ecl, "rule", 1, content]
            for n, (active, time, attribute, ecl, content) in enumerate(
                ATTRIBUTE_RANGES
            )
        ],
    )
    return root

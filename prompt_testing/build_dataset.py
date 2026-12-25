"""One-off builder of questions.json from the reviewed pairs listed below.

Needs Hermes on localhost:8090. Every asked concept must be active and
primitive, and its preferred term is read from Hermes. For pairs derived from
Hermes, the term is the preferred term of `term_id` and the asked concept must
be among its inferred ancestors.
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

HERMES = "http://localhost:8090/v1/snomed"
SNOMED_RELEASE = "20261201"
PRIMITIVE = 900000000000074008
OUTPUT = Path(__file__).with_name("questions.json")

NURSING = "Minor laceration of thoracic trachea"
CHROMOSOME = "Deletions of the short arm of chromosome 11"
DELIVERY_CARE = "Care or examination immediately after delivery"
GLUCOSE = "Elevated blood glucose level, unspecified"
BONE = "Bone diseases with increased bone density, unspecified"
FETAL_STRESS = (
    "Labour or delivery complicated by biochemical evidence of fetal stress"
)
GOUT = "Secondary gout, unspecified"
LICHEN = "Lichen sclerosus of other specified sites"
PANCREAS = "Contusion of pancreas"
NERVE = "Nerve root and plexus compressions"
CRYPTOCOCCOSIS = "Other specified cryptococcosis"
BONE_TUMOUR = "Benign osteogenic tumour of other specified site"

# (id, term or SCTID of the term concept, asked SCTID, expected, source,
#  split, rationale)
PAIRS = [
    # AYE
    (
        "aye-trachea-injury",
        NURSING,
        417163006,
        "AYE",
        "log",
        "dev",
        "Every laceration is a traumatic injury.",
    ),
    (
        "aye-pancreas-injury",
        PANCREAS,
        417163006,
        "AYE",
        "test.csv",
        "dev",
        "A contusion is a traumatic injury.",
    ),
    (
        "aye-gout-purine",
        GOUT,
        32612005,
        "AYE",
        "test.csv",
        "dev",
        (
            "Gout of any cause is urate deposition, urate being the end product of "
            "purine metabolism."
        ),
    ),
    (
        "aye-gout-metabolic",
        GOUT,
        75934005,
        "AYE",
        "test.csv",
        "holdout",
        (
            "Gout is a disorder of urate metabolism, even when caused by another "
            "condition."
        ),
    ),
    (
        "aye-delivery-reproductive",
        DELIVERY_CARE,
        406224006,
        "AYE",
        "test.csv",
        "dev",
        (
            "Care and examination right after delivery are part of reproductive "
            "health care."
        ),
    ),
    (
        "aye-fetal-stress-pregnancy",
        FETAL_STRESS,
        248982007,
        "AYE",
        "test.csv",
        "holdout",
        (
            "A complication of labour or delivery is a pregnancy, childbirth or "
            "puerperium finding."
        ),
    ),
    (
        "aye-nerve-neuro",
        NERVE,
        102957003,
        "AYE",
        "test.csv",
        "dev",
        (
            "Compression of nerve roots or plexuses is a finding of the nervous "
            "system."
        ),
    ),
    (
        "aye-bone-tumour-neoplasm",
        BONE_TUMOUR,
        115237006,
        "AYE",
        "test.csv",
        "dev",
        (
            "An osteogenic tumour is a bone-forming neoplasm. The asked concept is a "
            "morphology, not a disorder."
        ),
    ),
    (
        "aye-chromosome-monosomy",
        CHROMOSOME,
        205627002,
        "AYE",
        "test.csv",
        "holdout",
        (
            "A deletion on chromosome 11 is by definition a deletion from an "
            "autosome."
        ),
    ),
    (
        "aye-frostbite-injury",
        1366259009,
        417163006,
        "AYE",
        "hermes",
        "dev",
        "Frostbite is a physical injury caused by cold.",
    ),
    (
        "aye-paresthesia-neuro",
        91019004,
        102957003,
        "AYE",
        "hermes",
        "dev",
        "Paresthesia is an abnormal sensation, a neurological finding.",
    ),
    (
        "aye-orotic-pyrimidine",
        47641009,
        85444005,
        "AYE",
        "hermes",
        "holdout",
        "Orotic acid is an intermediate of pyrimidine synthesis.",
    ),
    (
        "aye-pku-amino-acid",
        190687004,
        44779003,
        "AYE",
        "hermes",
        "dev",
        "Phenylketonuria is a disorder of phenylalanine metabolism.",
    ),
    # NAY, from the run log
    (
        "nay-trachea-nursing",
        NURSING,
        105728003,
        "NAY",
        "log",
        "dev",
        (
            "A tracheal laceration is a medical injury diagnosis, not a nursing "
            "observation or nursing diagnosis."
        ),
    ),
    (
        "nay-trachea-development",
        NURSING,
        271616002,
        "NAY",
        "log",
        "dev",
        "An injury says nothing about general physiological development.",
    ),
    (
        "nay-trachea-csf",
        NURSING,
        445184006,
        "NAY",
        "log",
        "dev",
        "The trachea and its injuries are unrelated to cerebrospinal fluid.",
    ),
    (
        "nay-trachea-who",
        NURSING,
        373802001,
        "NAY",
        "log",
        "holdout",
        "WHO performance status grades overall activity, not a specific injury.",
    ),
    (
        "nay-trachea-diaper",
        NURSING,
        716458004,
        "NAY",
        "log",
        "dev",
        "Tolerating a diaper change is unrelated to a tracheal injury.",
    ),
    (
        "nay-trachea-social",
        NURSING,
        108329005,
        "NAY",
        "log",
        "holdout",
        "An anatomical injury is not a social circumstance.",
    ),
    # NAY, near the true ancestors
    (
        "nay-glucose-hypoglycemia",
        GLUCOSE,
        302866003,
        "NAY",
        "test.csv",
        "dev",
        "Elevated glucose is the opposite of hypoglycemia.",
    ),
    (
        "nay-gout-pyrimidine",
        GOUT,
        85444005,
        "NAY",
        "test.csv",
        "dev",
        "Urate comes from purines, not from pyrimidines.",
    ),
    (
        "nay-cryptococcosis-mixed",
        CRYPTOCOCCOSIS,
        4559000,
        "NAY",
        "test.csv",
        "holdout",
        (
            "Cryptococcosis is caused by one genus of yeast. Nothing in the term "
            "implies a mixed infection."
        ),
    ),
    (
        "nay-chromosome-hereditary",
        CHROMOSOME,
        32895009,
        "NAY",
        "test.csv",
        "dev",
        "Chromosomal deletions often arise de novo and need not be inherited.",
    ),
    (
        "nay-bone-density-hereditary",
        BONE,
        32895009,
        "NAY",
        "test.csv",
        "holdout",
        (
            "Increased bone density can be acquired, for example fluorosis or "
            "hepatitis C osteosclerosis."
        ),
    ),
    (
        "nay-fetal-stress-third-stage",
        FETAL_STRESS,
        289232004,
        "NAY",
        "test.csv",
        "holdout",
        "The third stage is delivery of the placenta, after the fetus is born.",
    ),
    (
        "nay-delivery-antenatal",
        DELIVERY_CARE,
        134435003,
        "NAY",
        "test.csv",
        "dev",
        "Care after delivery is not antenatal care.",
    ),
    (
        "nay-lichen-pigmented",
        LICHEN,
        201340008,
        "NAY",
        "test.csv",
        "dev",
        "Lichen sclerosus typically forms white, depigmented plaques.",
    ),
    (
        "nay-nerve-sensory",
        NERVE,
        106147001,
        "NAY",
        "test.csv",
        "dev",
        (
            "Root or plexus compression can be purely motor or be seen only on "
            "imaging, so it is not necessarily a sensory finding."
        ),
    ),
]


def get(path: str):
    with urllib.request.urlopen(HERMES + path, timeout=60) as response:
        return json.load(response)


def primitive_term(sctid: int) -> str:
    extended = get(f"/concepts/{sctid}/extended")
    concept = extended["concept"]
    if not concept["active"] or concept["definitionStatusId"] != PRIMITIVE:
        raise ValueError(f"{sctid} is not an active primitive concept")
    return extended["preferredDescription"]["term"]


def ancestors(sctid: int) -> set[int]:
    query = urllib.parse.urlencode({"ecl": f"> {sctid}"})
    return {d["conceptId"] for d in get(f"/expand?{query}")}


def build(pair: tuple) -> dict:
    qid, term, concept_id, expected, source, split, rationale = pair
    if isinstance(term, int):
        if concept_id not in ancestors(term):
            raise ValueError(f"{qid}: {concept_id} is not an ancestor")
        term = get(f"/concepts/{term}/extended")["preferredDescription"]["term"]
    if "(TM2)" in term:
        raise ValueError(f"{qid}: TM2 terms are excluded")
    return {
        "id": qid,
        "type": "subsumption",
        "term": term,
        "concept_id": concept_id,
        "concept": primitive_term(concept_id),
        "expected": expected,
        "source": source,
        "rationale": rationale,
        "split": split,
    }


def main() -> None:
    questions = [build(pair) for pair in PAIRS]
    if len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Duplicate question id")
    fixture = {"snomed_release": SNOMED_RELEASE, "questions": questions}
    OUTPUT.write_text(
        json.dumps(fixture, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

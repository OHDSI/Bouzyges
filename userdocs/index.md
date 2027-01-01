# Bouzyges

Bouzyges (pronounced boo-zee-jes) is a Python program that uses a language model to generate semantic graphs of medical terms out of [SNOMED CT](https://www.snomed.org/) attribute-value pairs, in automated fashion. End result of the script is a set of SNOMED CT concepts, that serve as the closest possible strict supertypes that together fully capture the meaning of the input term.

## Intended use

In current form, Bouzyges serves as a proof-of-concept of a novel approach to automating ontology mapping and standardization. In the future, possible applications include:

- Mapping of medical terms to SNOMED CT concepts
- SNOMED CT authoring support
- Automated SNOMED CT quality assurance
- Automated creation of custom local Standard concepts in [OMOP CDM](https://ohdsi.github.io/CommonDataModel/).

## Citing Bouzyges

Authors of Bouzyges kindly ask you to cite the following [OHDSI](https://www.ohdsi.org/) conference publication if you use Bouzyges in your research or publish a derived work:
[https://www.ohdsi.org/2024showcase-32/](https://www.ohdsi.org/2024showcase-32/)

We include a BibTeX and a modern [Hayagriva](https://github.com/typst/hayagriva/blob/main/docs/file-format.md) citation snippets for your convenience:

### BibTeX
```bibtex
@inproceedings{Bouzyges,
    title = "Automating data standardization through ad hoc SNOMED modeling with LLM: proof of concept",
    author = "Eduard Korchmar and Vojtech Huser and Christian Reich and Alexander Davydov",
    howpublished = "\url{https://www.ohdsi.org/2024showcase-32/}",
    organization = "OHDSI",
    type = "Collaboration Showcase",
    booktitle = "OHDSI 2024 Global Symposium",
    conference = "OHDSI 2024 Global Symposium",
    year = "2024",
    month = "October",
    day = "20",
    address = "New Brunswick, NJ, USA"
}
```

### Hayagriva
```yaml
bouzyges:
    type: article
    title: "Automating data standardization through ad hoc SNOMED modeling with LLM: proof of concept"
    author:
        - Eduard Korchmar
        - Vojtech Huser
        - Christian Reich
        - Alexander Davydov
    date: 2024-10-20
    url: https://www.ohdsi.org/2024showcase-32/
    parent:
        type: conference
        title: OHDSI 2024 Global Symposium
        organization: OHDSI
        address: New Brunswick, NJ, USA
```

## License

By necessity of license requirements of [Qt](https://www.qt.io/) graphical library, Bouzyges is licensed under [GNU GPL v3.0](https://www.gnu.org/licenses/gpl-3.0.html). Please refer to the `LICENSE` file for more information. GNU GPL v3.0 is a strong copyleft license, any derivative works must also be licensed under GNU GPL v3.0, which may not be suitable for commercial use-cases.

We intend to release an embeddable version of Bouzyges under a more permissive and derivation-friendly license in the near future.

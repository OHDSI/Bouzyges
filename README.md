# Bouzyges

Bouzyges (pronounced boo-zee-jes) is a Python program to interactively generate semantic graphs of medical terms utilizing the SNOMED CT attribute-value pairs. The script can be interfaced with a LLM model to generate graphs in automated fashion. End result of the script is a set of SNOMED CT concepts, that serve as the closest possible strict supertypes that together fully capture the meaning of the input term.

**[Documentation](https://ohdsi.github.io/Bouzyges/)**

## Quick start

Python 3.14 or later, [uv](https://docs.astral.sh/uv/), a SNOMED CT source and an LLM API key are required.

```bash
git clone https://github.com/OHDSI/Bouzyges.git
cd Bouzyges
uv sync
uv run bouzyges
```

See [Getting started](https://ohdsi.github.io/Bouzyges/getting-started/) for the SNOMED CT source, the model and headless runs.

> [!WARNING]
> A run makes many API calls and can consume many tokens.

## Citing Bouzyges

Authors of Bouzyges kindly ask you to cite the following conference publication if you use Bouzyges in your research or publish a derived work:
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

By necessity of license requirements of QT graphical library, Bouzyges is licensed under GNU GPL v3.0. Please refer to the `LICENSE` file for more information. GNU GPL v3.0 is a strong copyleft license, any derivative works must also be licensed under GNU GPL v3.0, which may not be suitable for commercial use-cases.

We intend to release an embeddable version of Bouzyges under a more permissive and derivation-friendly license in the near future.

## Building the documentation

The pages are in `userdocs/`.

With [just](https://just.systems/):

```bash
just docs-serve   # preview with live reload
just docs-build   # strict build into site/
```

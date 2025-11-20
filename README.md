# Eliciting Spatial Relationship Knowledge from LLMs
by Erik Buthmann

This repository contains the code that was created in context of the master's thesis "Eliciting Spatial Relationship Knowledge from LLMs" (unpublished).
The code provides various modules and classes that can be used to elicit so-called 'models of geospatial knowledge' from different LLM.
These 'models of geospatial knowledge' are networks of geospatial entities that are connected via topological relationships of the [Dimensionally Extended 9-Intersection Model (DE-9IM)](https://en.wikipedia.org/wiki/DE-9IM).
The main purpose of this repository is to make the master's thesis reproducible.
However, one can use and extend the code for future research.
If you do so, please reference this repository.

## Structure of this repository

The code was developed in an object-oriented manner.
While being extensible, there are some parts of the code that are tightly coupled to the needs of this master's thesis.

There are six directories in this repository [src](src) folder:

- **evaluation** entails classes that provide evaluation metrics that can be used to evalutate LLM' models of geospatial knowledge
- **llm_connector** is a wrapper for several LLM-provider's SDKs and allows to make calls to LLM-APIs
- **prompts** contains classes for the three different prompt types that werde developed in the thesis.
- **serialization** provides classes to serialize and to load (interim) results.
- **triple_structure** entails the backbone data structure for triples and models of geospatial knowledge.
- **utils** contains functions that were needed to conduct the research and to create tables and figures.

Moreover, the [main.py](src/main.py) module provides the most important functions to interact with the code.
It contains the following important functions:

- **elicitate_spatial_relationship_knowledge** elicits models of geospatial knowledge from LLMs based on the given ground truth
- **evaluate_binary_classification** evaluates LLMs' models of geospatial knowledge using binary classification metrics
- **evaluate_graph_comparison_LLMvLLM** evaluates LLMs' models of geospatial knowledge using graph comparison metrics
- **evaluate_consistency** evaluates models of geospatial knowledge using a consistency metric

If you just want to use this thesis methods to elicit and evaluate models of geospatial knowledge from LLMs (e.g. for a replication), these functions should be all you need.
Furthermore, the following section provides information how to setup your environment. 

## Setup

DESCRIBE WHAT ONE HAS TO DO IF THEY WANT TO USE THE REPO (E.G. API-KEYS AND REQUIREMENTS)

## Quickstart

For a quick overview of the workflow and features of this tool you can consult the [`showcase.ipynb`](notebooks/showcase.ipynb) notebook in the `notebooks` directory.

## References

For a full list of references, please see the bibliography of the thesis.
The most important references are the following papers since they have similar research interersts or they were a source of inspiration for this thesis:

Gu, Yuling; Dalvi Mishra, Bhavana; Clark, Peter (2023): Do language models have coherent mental models of everyday things? In: Anna Rogers, Jordan Boyd-Graber und Naoaki Okazaki (Hg.): Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 61st Annual Meeting of the Association for Computational Linguistics. Toronto, Canada, 09.07-14.07.2023. Stroudsburg, PA, USA: Association for Computational Linguistics (ACL), S. 1892–1913. URL: [https://aclanthology.org/2023.acl-long.106.pdf](https://aclanthology.org/2023.acl-long.106.pdf) (visited on 11/20/2025).

Ji, Yuhan; Gao, Song; Nie, Ying; Maji´c, Ivan; Janowicz, Krzysztof (2025): Foundation models for geospatial reasoning: assessing the capabilities of large language models in understanding geometries and topological spatial relations. In: International Journal of Geographical Information Science 39 (9), S. 1866–1903. DOI: [10.1080/13658816.2025.2511227](10.1080/13658816.2025.2511227).

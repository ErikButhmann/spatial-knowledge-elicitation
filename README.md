# Eliciting Spatial Relationship Knowledge from LLMs
by Erik Buthmann

This repository contains the code that was created in context of the master's thesis "Eliciting Spatial Relationship Knowledge from LLMs" (unpublished).
The code provides various modules and classes that can be used to elicit so-called 'models of geospatial knowledge' from different LLM.
These 'models of geospatial knowledge' are networks of geospatial entities that are connected via topological relationships of the [Dimensionally Extended 9-Intersection Model (DE-9IM)](https://en.wikipedia.org/wiki/DE-9IM).
The main purpose of this repository is to make the master's thesis reproducible.
However, one can use and extend the code for future research.
If you do so, please reference this repository.

## Thesis Abstract
Large Language Models (LLMs) are frequently used to provide knowledge on diverse topics including Earth’s geography.
In consequence, recent research examines LLMs’ geospatial knowledge and reasoning capabilites.
However, LLMs’ geospatial knowledge of topological relationships between named real-world geospatial entities has received little attention.
Therefore, this thesis examines LLMs’ geospatial knowledge on networks that consist of named geospatial entities as nodes and topological relationships of the Dimensionally Extended 9-Intersection Model (DE-9IM) as edges.
    
The conducted workflow uses four case studies and develops three prompt types (called Bool Prompt, Cloze Prompt, and Triple Creation Prompt) to elicit these networks from six LLMs.
The LLMs’ outputs are evaluated from three different angles: comparison with a ground truth via binary classification metrics, consistency with constraints via the conditional violation metric, and similarity of different LLMs’ outputs via graph comparison measures.

The results indicate that LLMs return accurate and precise but incomplete geospatial knowledge.
Moreover, they violate consistency constraints frequently.
In addition, the values of the graph comparison metrics show that different LLMs provide dissimilar networks.
These findings depend on the used prompt type.
The Cloze Prompt elicits the most performant results.

The LLMs’ performance and the dissimilarity of their provided networks exemplify limitations in LLMs’ geospatial knowledge and emphasise the necessity to question geospatial information that stems from LLMs.

## Structure of this repository

The code was developed in an object-oriented manner.
While being extensible, there are some parts of the code that are tightly coupled to the needs of this master's thesis.

There are six directories in this repository's [src](src) folder:

- **evaluation** entails classes that provide evaluation metrics, which can be used to evalutate LLMs' models of geospatial knowledge
- **llm_connector** is a wrapper for several LLM-providers' SDKs and allows to make calls to LLM-APIs
- **prompts** contains classes for the three different prompt types that were developed in this thesis.
- **serialization** provides classes to serialize and to load (interim) results.
- **triple_structure** entails the backbone data structure for triples and models of geospatial knowledge.
- **utils** contains helper functions for the research and for the creation of tables and figures.

Moreover, the [main.py](src/main.py) module provides the most important functions to interact with the code.
These functions are:

- **elicit_spatial_relationship_knowledge** elicits models of geospatial knowledge from LLMs based on the given ground truth
- **evaluate_binary_classification** evaluates LLMs' models of geospatial knowledge using binary classification metrics
- **evaluate_graph_comparison_LLMvLLM** evaluates LLMs' models of geospatial knowledge using graph comparison metrics
- **evaluate_consistency** evaluates models of geospatial knowledge using a consistency metric

If you want to use this thesis' code to elicit and evaluate models of geospatial knowledge from LLMs (e.g. for a replication), these functions should be all you need.
If you want to reproduce this thesis with the same data, you can use the scripts [east_small_south_east_case_studies.py](east_small_south_east_case_studies.py) and [river_case_study.py](river_case_study.py).
These scripts contain the workflow that was used to produce the results of the thesis.
They make use of the functions from the [main.py-file](src/main.py).
Furthermore, the following section provides information on how to setup your environment. 

## Setup

For a replication of this thesis one should follow these steps (code was developed and tested on Windows 11):

- Install Python 3.12.10. The code was developed using this Python version. It can work with other versions but this has not been tested.
- Clone the repository to your local machine.
- (recommended) Setup a virtual environment and activate it. This thesis used [venv](https://docs.python.org/3.12/library/venv.html#module-venv).
- Install dependencies. All dependencies are listet in [requirements.txt](requirements.txt). With pip one can simply use the following command: ``` pip install -r requirements.txt ```. If you use a virtual environment, make sure that the dependencies are installed in this environment.
- Prepare your LLM-API-keys. This thesis used API-Keys of [OpenAI](https://platform.openai.com/docs/overview), [Google (Gemini)](https://ai.google.dev/) , [Anthropic](https://www.anthropic.com/), and [SAIA](https://docs.hpc.gwdg.de/services/saia/index.html). The keys have to be stored in a **.env-file** in the root folder. The file's content should look like this:

    ```
    OPENAI_API_KEY= <your-openai-key>
    SAIA_API_KEY= <your-saia-key>
    GEMINI_API_KEY= <your-gemini-key>
    ANTHROPIC_API_KEY= <your-anthropic-key>
    ```
- (optional) If you want to reproduce this thesis with the exact same data you have to put the data that was used for this thesis in the [data](data) directory. You can find the input data as well as the results under [this link](https://datashare.tu-dresden.de/s/NRySbpAWpScm9rF).

## LLM Selection

New LLMs are developed rapidly.
Therefore, the selection of LLMs used in this thesis will be outdated soon.
If you want to use additional LLMs please refer to the modules [src/utils/llm_lookup.py](src/utils/llm_lookup.py) and [src/llm_connector/llm_api.py](src/llm_connector/llm_api.py).
In the first you can add LLMs and address them in the code using abbreviations instead of their full name.
The second module might need some adjustments so that the code recognises the right API and SDK to use for the new model.

## References

For a full list of references, please see the bibliography of the thesis.
The most important references are the following papers since they have similar research interests or they were a source of inspiration for this thesis:

Gu, Yuling; Dalvi Mishra, Bhavana; Clark, Peter (2023): Do language models have coherent mental models of everyday things? In: Anna Rogers, Jordan Boyd-Graber und Naoaki Okazaki (Hg.): Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 61st Annual Meeting of the Association for Computational Linguistics. Toronto, Canada, 09.07-14.07.2023. Stroudsburg, PA, USA: Association for Computational Linguistics (ACL), p. 1892–1913. URL: [https://aclanthology.org/2023.acl-long.106.pdf](https://aclanthology.org/2023.acl-long.106.pdf) (visited on 11/20/2025).

Ji, Yuhan; Gao, Song; Nie, Ying; Maji´c, Ivan; Janowicz, Krzysztof (2025): Foundation models for geospatial reasoning: assessing the capabilities of large language models in understanding geometries and topological spatial relations. In: International Journal of Geographical Information Science 39 (9), S. 1866–1903. DOI: [10.1080/13658816.2025.2511227](10.1080/13658816.2025.2511227).

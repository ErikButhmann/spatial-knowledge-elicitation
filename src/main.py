from collections.abc import Callable
from typing import Type
import pathlib as pl

import geopandas as geopd

from src.llm_connector.llm_api import LlmApi
from src.prompts.interfaces import Prompt
from src.triple_structure.triple import BoolTriple, Triple
from src.triple_structure.triple_container_generator import TripleListDfGenerator, TripleListDummyGenerator
from src.serialization.result_serialization import ModelSource, TripleListSerialization
from src.utils.folder_system import create_folder_system

def elicitate_spatial_relationship_knowledge(
        entities: geopd.GeoDataFrame = None,
        name_col: str = '',
        geom_col: str = 'geometry',
        relationships: list[Callable] = [],
        llms: list[str] = [],
        prompts: list[Type[Prompt]] = [],
        runs: int = 1,
        save_folder: str = ''
) -> None:
    '''Top-level function which allows prompting different llms with various prompt-types a specified number of times.

    Args:
        entities (geopandas.GeoDataFrame):  a GeoDataFrame containing the entities which are used for ground truth creation.
                                            These entities will be used with the relationships-callables to create ground
                                            truth triples.
        name_col (str):                     the name of the column in the ground_truth GeoDataFrame that provides the
                                            names of the entities.
        geom_col (str):                     the name of the column in the ground_truth GeoDataFrame that provides the
                                            geometries of the entities.
        relationships (list[Callable]):     a list of callables (most often functions) that provide a way to establish
                                            relationships between the entities in ground_truth. Each entry of this list
                                            should correspond to one type of relationship. For example one can use the
                                            geopandas-function which can be applied to GeoSeries-objects to get spatial
                                            relationships like disjoint or within.
        llms (list[str]):                   a list of llms to request. These models must be present in the openai-api or
                                            the SAIA api. If not an error will occur.
        prompts (list[Type[Prompt]]):       a list of types which represent a kind of prompt. These prompt-classes should
                                            implement the Prompt-Interface. Each of these prompts will be used to create a
                                            prompt for the llms.
        runs (int):                         number of requests to perform for each llm and each prompt. I.e. the total number
                                            of api-requests equals |llms| * |prompts| * runs.
        save_folder (str):                  the absolute path to a folder to store the results. Inside this folder a system
                                            of subfolders will be created that allows storing the llm-responses as well as
                                            evaluation results which may occur later. If this folder does not already exist
                                            it will be created.
    '''

    # creating ground truth triples
    if entities is not None:
        generator = TripleListDfGenerator(name_col=name_col, geom_col=geom_col)
    else:
        generator = TripleListDummyGenerator()
    ground_truth_triples = generator.create_triple_container(entities,relationships=relationships)

    # creating prompts
    concrete_prompts = [prompt(ground_truth_triples) for prompt in prompts] # type: ignore

    # creating api-connection
    api = LlmApi()

    # creating folder system
    create_folder_system(root=save_folder, prompts=[concrete_prompt.__class__.__name__ for concrete_prompt in concrete_prompts], llms=llms)
    p = pl.Path(save_folder)

    # saving ground truth
    ground_truth_model_source = ModelSource(source_name='ground_truth', prompt_type='')
    ground_truth_serializer = TripleListSerialization[Triple](model_source=ground_truth_model_source, model_triples=ground_truth_triples)
    ground_truth_serializer.save(str(p / 'ground_truth' / 'ground_truth.json'))

    # calculating total amount of llm-requests for status display
    total_calls = len(llms) * len(prompts) * runs
    call_number = 0

    # making llm requests and savin answers
    for concrete_prompt in concrete_prompts:
        for llm in llms:
            current_model_source = ModelSource(source_name=llm, prompt_type=concrete_prompt.__class__.__name__)
            current_folder = p / 'elicitation' / concrete_prompt.__class__.__name__ / llm
            for i in range(runs):

                # status report
                call_number +=1
                print('Making api-call ' + str(call_number) + ' of ' + str(total_calls))

                # api call
                llm_response= api.prompt_llm(llm, concrete_prompt)

                # we have to take care that the output format changes if we use the BoolPrompt
                # type checkers will complain due to invariant types but BoolTriple is a subtype
                # of AbstractTriple
                if concrete_prompt.__class__.__name__ == 'BoolPrompt':
                    serializer = TripleListSerialization[BoolTriple](model_source=current_model_source,
                                                     model_triples=llm_response) # type: ignore
                else:
                    serializer = TripleListSerialization[Triple](model_source=current_model_source,
                                                     model_triples=llm_response) # type: ignore
                # save response
                serializer.save(str(current_folder / str('run' + str(i+1) + '.json')))

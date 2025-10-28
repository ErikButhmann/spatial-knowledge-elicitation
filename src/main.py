from collections.abc import Callable, Iterable
import time
from typing import Type
import pathlib as pl

import geopandas as geopd

from src.evaluation.constraint_consistency import ConstraintConsistency
from src.triple_structure.interfaces import AbstractTriple
from src.triple_structure.triple import Triple
from src.triple_structure.triple_container_generator import TripleListDfGenerator
from src.prompts.interfaces import Prompt
from src.llm_connector.llm_api import LlmApi
from src.evaluation.interfaces import ModelComparison
from src.serialization.result_serialization import ModelSource, TripleListSerialization
from src.triple_structure.triple_list import TripleList
from src.utils.folder_system import create_folder_system, load_serialization_list, get_llm_and_prompt_names
from src.utils.eval_utils import calc_and_save_statistics, cross_compare
from src.utils.llm_lookup import LLM_LOOKUP


def elicitate_spatial_relationship_knowledge(
        ground_truth: TripleList[Triple] | None = None,
        entities: geopd.GeoDataFrame | None = None,
        name_col: str = 'GEN_EN',
        geom_col: str = 'geometry',
        relationships: list[Callable] = [],
        llms: list[str] = sorted(LLM_LOOKUP.keys()),
        prompts: list[Type[Prompt]] = [],
        runs: int = 1,
        save_folder: str = ''
) -> None:
    '''Top-level function which allows prompting different llms with various prompt-types a specified number of times.

    Args:
        ground_truth (TripleList[Triple]):  a TripleList containing the triples that are seen as ground truth. If ground_truth
                                            is provided, the params entities, name_col, geom_col, and relationships should not
                                            be provided since ground truth definition has already been done outside of this
                                            function. If these parameters are provided they are ignored and the provided ground
                                            truth will be used.
        entities (geopandas.GeoDataFrame):  a GeoDataFrame containing the entities which are used for ground truth creation.
                                            These entities will be used with the relationships-callables to create ground
                                            truth triples. Only needed if no ground truth TripleList is provided.
        name_col (str):                     the name of the column in the ground_truth GeoDataFrame that provides the
                                            names of the entities. Only needed if no ground truth TripleList is provided.
        geom_col (str):                     the name of the column in the ground_truth GeoDataFrame that provides the
                                            geometries of the entities. Only needed if no ground truth TripleList is provided.
        relationships (list[Callable]):     a list of callables (most often functions) that provide a way to establish
                                            relationships between the entities in ground_truth. Each entry of this list
                                            should correspond to one type of relationship. For example one can use the
                                            geopandas-function which can be applied to GeoSeries-objects to get spatial
                                            relationships like disjoint or within. Only needed if no ground truth TripleList
                                            is provided.
        llms (list[str]):                   a list of llms to request. The provided strings must match the keys in utils/llm_lookup.
                                            Default is to use all the llms provided in utils/llm_lookup.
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
    if ground_truth is not None:
        ground_truth_triples = ground_truth
    else:
        if entities is None:
            raise ValueError('No entities provided. Cannot compute ground truth.')
        if len(relationships) == 0:
            raise ValueError('No relationships provided. Cannot compute ground truth.')
        generator = TripleListDfGenerator(name_col=name_col, geom_col=geom_col)
        ground_truth_triples = generator.create_triple_container(entities, relationships)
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
                print('This is a ' + concrete_prompt.__class__.__name__ + ' to ' + llm)

                # api call
                start_time = time.time()
                llm_response, token_usage = api.prompt_llm(LLM_LOOKUP[llm]['api_name'], concrete_prompt)
                print('Api-call took ' + str(round(time.time() - start_time)) + ' seconds\n')

                # type checkers will complain since the concrete types are not the same as their
                # Abstract type but since now I did not find a way for better type checking
                serializer = TripleListSerialization[Triple](model_source=current_model_source,
                                                             token_usage=token_usage,
                                                             model_triples=llm_response) # type: ignore
                # save response
                serializer.save(str(current_folder / str('run' + str(i+1) + '.json')))


def evaluate_binary_classification(result_folder: str,
                                    eval_techniques: list[Type[ModelComparison]]) -> None:
    '''Evaluate the results of a spatial relationship elicitation by comparing the llms' responses against a ground truth using
    binary classification metrics.

    Args:
        result_folder (str):                            the absolute path to a folder which contains a subfolder structure created
                                                        by create_folder_system() in a previous step. This folder-system is used
                                                        to store the evaluation results too.
        eval_techniques (list[Type[ModelComparison]]):  a list of types representing different comparison-techniques. These should
                                                        implement the ModelComparison interface.
    '''
    p = pl.Path(result_folder)
    r = p / 'elicitation'

    ground_truth = TripleListSerialization[Triple].load(str(p / 'ground_truth' / 'ground_truth.json'))

    for prompt_folder in r.iterdir():
        if prompt_folder.is_dir():
            for llm_folder in prompt_folder.iterdir():
                if llm_folder.is_dir():
                    response_serial_list: list[TripleListSerialization[AbstractTriple]] = load_serialization_list(load_folder=llm_folder)

                    for eval_technique in eval_techniques:
                        technique = eval_technique()
                        # this list holds all evaluation results for all llm responses for the current evaluation technique, prompt type and llm-model
                        eval_results = [technique.compare_models(ground_truth.model_triples, response_serial.model_triples) for response_serial in response_serial_list]
                        # getting names of llm and prompt, calculating mean and standard deviation and saving it
                        prompt_name = str(prompt_folder.parts[-1])
                        llm_name = str(llm_folder.parts[-1])
                        calc_and_save_statistics(eval_reports = eval_results,
                                       source_name1 = ground_truth.model_source.source_name,
                                       prompt_type1 = ground_truth.model_source.prompt_type,
                                       source_name2 = response_serial_list[0].model_source.source_name,
                                       prompt_type2 = response_serial_list[0].model_source.prompt_type,
                                       save_dir = p / 'evaluation' / 'bin_class' / prompt_name / llm_name,
                                       save_file_name = technique.__class__.__name__ + '_' + prompt_name + '_' + llm_name + '.json')


def evaluate_graph_comparison_promptvprompt(result_folder: str,
                                            eval_techniques: list[Type[ModelComparison]]) -> None:
    '''Evaluate the results of a spatial relationship elicitation by comparing the llms' responses
    to different elicitation techniques (prompt types) against each other.

    Args:
        result_folder (str):                            the absolute path to a folder which contains a subfolder structure created
                                                        by create_folder_system() in a previous step. This folder-system is used
                                                        to store the evaluation results too.
        eval_techniques (list[Type[ModelComparison]]):  a list of types representing different comparison-techniques. These should
                                                        implement the ModelComparison interface.
    '''
    p = pl.Path(result_folder)
    r = p / 'elicitation'
    prompt_names, llm_names = get_llm_and_prompt_names(root_folder=r)

    if len(prompt_names) == 0:
        raise ValueError('There are no prompt folders in the elicitation subfolder of the given root folder')
    if len(llm_names) == 0:
        raise ValueError('There are no llm folders in the elicitation subfolder of the given root folder')
    if len(prompt_names) < 2:
        raise ValueError('There are not enough prompt-folders in the given root folder to make a comparison. Expected at least 2, got ' + str(len(prompt_names)))

    for llm_name in llm_names:
        # loading elicitation results for each prompt type for the current llm
        elic_results = {prompt_name: load_serialization_list(r / prompt_name / llm_name) for prompt_name in prompt_names}
        
        # making comparisons between each two prompt-types
        for eval_technique in eval_techniques:
            technique = eval_technique()
            comp_dict = cross_compare(elicitation_results = elic_results, comp_technique = technique)

            # calculating mean and standard deviation for each comparison and saving it
            for comp_name, comp_list in comp_dict.items():
                print('\nCalculating statistics of ' + eval_technique.__name__ + ' for ' + llm_name + ', ' + comp_name)
                calc_and_save_statistics(eval_reports = comp_list,
                                source_name1 = llm_name,
                                prompt_type1 = comp_name.split(sep='_', maxsplit=1)[0],
                                source_name2 = llm_name,
                                prompt_type2 = comp_name.split(sep='_', maxsplit=1)[1],
                                save_dir = p / 'evaluation' / 'graph_comp_promptVprompt' / llm_name,
                                save_file_name = technique.__class__.__name__ + '_' + comp_name + '_' + llm_name + '.json')


def evaluate_graph_comparison_LLMvLLM(result_folder: str,
                                    eval_techniques: list[Type[ModelComparison]]) -> None:
    '''Evaluate the results of a spatial relationship elicitation by comparing the responses of different
    llms to the same prompt.

    Args:
        result_folder (str):                            the absolute path to a folder which contains a subfolder structure created
                                                        by create_folder_system() in a previous step. This folder-system is used
                                                        to store the evaluation results too.
        eval_techniques (list[Type[ModelComparison]]):  a list of types representing different comparison-techniques. These should
                                                        implement the ModelComparison interface.
    '''
    p = pl.Path(result_folder)
    r = p / 'elicitation'
    prompt_names, llm_names = get_llm_and_prompt_names(root_folder=r)

    if len(prompt_names) == 0:
        raise ValueError('There are no prompt folders in the elicitation subfolder of the given root folder')
    if len(llm_names) == 0:
        raise ValueError('There are no llm folders in the elicitation subfolder of the given root folder')
    if len(llm_names) < 2:
        raise ValueError('There are not enough llm-folders in the given root folder to make a comparison. Expected at least 2, got ' + str(len(llm_names)))

    for prompt_name in prompt_names:
        # loading elicitation results for each llm for the current prompt type
        elic_results = {llm_name: load_serialization_list(load_folder=r / prompt_name / llm_name) for llm_name in llm_names}

        # making comparisons between each two llms
        for eval_technique in eval_techniques:
            technique = eval_technique()
            comp_dict = cross_compare(elicitation_results = elic_results, comp_technique = technique)

            # calculating mean and standard deviation for each comparison and saving
            for comp_name, comp_list in comp_dict.items():
                print('\nCalculating statistics of ' + eval_technique.__name__ + ' for ' + prompt_name + ', ' + comp_name)
                calc_and_save_statistics(eval_reports = comp_list,
                                source_name1 = comp_name.split(sep='_', maxsplit=1)[0],
                                prompt_type1 = prompt_name,
                                source_name2 = comp_name.split(sep='_', maxsplit=1)[1],
                                prompt_type2 = prompt_name,
                                save_dir = p / 'evaluation' / 'graph_comp_llmVllm' / prompt_name,
                                save_file_name = technique.__class__.__name__ + '_' + prompt_name + '_' + comp_name + '.json')


def evaluate_consistency(result_folder: str,
                        eval_techniques: list[Type[ConstraintConsistency]],
                        symmetric_relations: Iterable[str] = ['disjoint', 'touches', 'crosses'],
                        transitive_relations: Iterable[str] = ['within', 'contains'],
                        inverse_relations: Iterable[tuple[str, str]] = [('within', 'contains'), ('contains', 'within')],
                        exclusive_relations: Iterable[str] = ['disjoint', 'touches', 'crosses']) -> None:
    '''Evaluate the results of a spatial relationship elicitation by assessing the consistency of each LLM's response.

    Args:
        result_folder (str):                            the absolute path to a folder which contains a subfolder structure created
                                                        by create_folder_system() in a previous step. This folder-system is used
                                                        to store the evaluation results too.
        eval_techniques (list[Type[ModelConsistency]]):  a list of types representing different consistency-techniques. These should
                                                        implement the ModelConsistency interface.
        symmetric_relations (Iterable[str]):            relations that are symmetric ArB <-> BrA (e.g. disjoint). Defaults are disjoint and touches.
        transitive_relations (Iterable[str]):           relations that are transitive ArB and BrC -> ArC (e.g. within). Defaults are within and contains.
        inverse_relations (Iterable[tuple[str, str]]):  pairs of relations which are invers A r1 B <-> B r2 A (e.g. within and contains). Defaults are within and contains
        exclusive_relations (Iterable[str]):            relations that are exclusive, i.e. that do not allow other relations between a pair of entities.
                                                        Defaults are disjoint, touches, and crosses.
    '''
    p = pl.Path(result_folder)
    r = p / 'elicitation'

    for prompt_folder in r.iterdir():
        if prompt_folder.is_dir():
            for llm_folder in prompt_folder.iterdir():
                if llm_folder.is_dir():
                    response_serial_list: list[TripleListSerialization[AbstractTriple]] = load_serialization_list(load_folder=llm_folder)

                    for eval_technique in eval_techniques:
                        technique = eval_technique(symmetric_relations=symmetric_relations,
                                                   transitive_relations=transitive_relations,
                                                   inverse_relations=inverse_relations,
                                                   exclusive_relations=exclusive_relations)
                        # this list holds all evaluation results for all llm responses for the current evaluation technique, prompt type and llm-model
                        eval_results = [technique.calc_consistency(response_serial.model_triples) for response_serial in response_serial_list]
                        # getting names of llm and prompt, calculating mean and standard deviation and saving it
                        prompt_name = str(prompt_folder.parts[-1])
                        llm_name = str(llm_folder.parts[-1])
                        calc_and_save_statistics(eval_reports = eval_results,
                                       source_name1 = response_serial_list[0].model_source.source_name,
                                       prompt_type1 = response_serial_list[0].model_source.prompt_type,
                                       source_name2 = '',
                                       prompt_type2 = '',
                                       save_dir = p / 'evaluation' / 'consistency' / prompt_name / llm_name,
                                       save_file_name = technique.__class__.__name__ + '_' + prompt_name + '_' + llm_name + '.json')

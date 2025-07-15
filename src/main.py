from collections.abc import Callable
from typing import Sequence, Type
import pathlib as pl

import geopandas as geopd

from src.evaluation.eval_report import EvalReport
from src.triple_structure.interfaces import AbstractTriple
from src.triple_structure.triple import BoolTriple, Triple
from src.triple_structure.triple_container_generator import TripleListDfGenerator, TripleListDummyGenerator
from src.prompts.interfaces import Prompt
from src.llm_connector.llm_api import LlmApi
from src.evaluation.interfaces import ModelEvaluation
from src.serialization.result_serialization import ModelSource, TripleListSerialization, EvalSerialization
from src.utils.folder_system import create_folder_system
from src.utils.eval_utils import calc_mean_and_stdev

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
                # type checkers will complain since the concrete types are not the same as their
                # Abstract type but since now I did not find a way for better type checking
                # however, types are defined at runtime depending on the prompts used. This makes it
                # hard to establish correct static type checking
                if concrete_prompt.__class__.__name__ == 'BoolPrompt':
                    serializer = TripleListSerialization[BoolTriple](model_source=current_model_source,
                                                     model_triples=llm_response) # type: ignore
                else:
                    serializer = TripleListSerialization[Triple](model_source=current_model_source,
                                                     model_triples=llm_response) # type: ignore
                # save response
                serializer.save(str(current_folder / str('run' + str(i+1) + '.json')))


def evaluate_spatial_relationship_knowledge_rq1(result_folder: str,
                                                eval_techniques: list[Type[ModelEvaluation]]) -> None:
    '''Evaluate the results of a spatial relationship elicitation by comparing the llms' responses against a ground truth.

    Args:
        result_folder (str):                            the absolute path to a folder which contains a subfolder structure created
                                                        by create_folder_system() in a previous step. This folder-system is used
                                                        to store the evaluation results too.
        eval_techniques (list[Type[ModelEvaluation]]):  a list of types representing different evaluation-techniques. These should
                                                        implement the ModelEvaluation interface.
    '''
    p = pl.Path(result_folder)
    r = p / 'elicitation'

    ground_truth = TripleListSerialization[Triple].load(str(p / 'ground_truth' / 'ground_truth.json'))

    for prompt_folder in r.iterdir():
        for llm_folder in prompt_folder.iterdir():
            response_serial_list: list[TripleListSerialization[AbstractTriple]] = []
            for response in llm_folder.glob('**/*.json'):
                if str(prompt_folder.parts[-1]) == 'BoolPrompt':
                    # we need to use explicite types here so that pydantic knows which model to use
                    # however static type checkers cannot infer the correct type since it depends on
                    # the name of a folder which is only known at runtime
                    response_serial_list.append(TripleListSerialization[BoolTriple].load(str(response)))  # type: ignore
                else:
                    # we need to use explicite types here so that pydantic knows which model to use
                    # however static type checkers cannot infer the correct type since it depends on
                    # the name of a folder which is only known at runtime
                    response_serial_list.append(TripleListSerialization[Triple].load(str(response))) # type: ignore
            for eval_technique in eval_techniques:

                # calculating mean and standard deviation for each evaluation technique
                technique = eval_technique()
                # this list holds all evaluation results for all llm responses for the current evaluation technique, prompt type and llm-model
                eval_results = [technique.compare_models(ground_truth.model_triples, response_serial.model_triples) for response_serial in response_serial_list]
                mean, deviation = calc_mean_and_stdev(eval_results)
                result_serial = EvalSerialization(model_source1=ground_truth.model_source,
                                                  model_source2=response_serial_list[0].model_source,
                                                  std_dev=deviation,
                                                  mean=mean,
                                                  pop=len(response_serial_list))
                
                # saving evaluation results
                prompt_name = str(prompt_folder.parts[-1])
                llm_name = str(llm_folder.parts[-1])
                result_serial.save(str(p / 'evaluation' / 'rq1' / prompt_name / llm_name / (technique.__class__.__name__ + '_' + prompt_name + '_' + llm_name + '.json')))


def evaluate_spatial_relationship_knowledge_rq2(result_folder: str,
                                                eval_techniques: list[Type[ModelEvaluation]]) -> None:
    '''Evaluate the results of a spatial relationship elicitation by comparing the llms' responses
    to different elicitation techniques (prompt types) against each other.

    Args:
        result_folder (str):                            the absolute path to a folder which contains a subfolder structure created
                                                        by create_folder_system() in a previous step. This folder-system is used
                                                        to store the evaluation results too.
        eval_techniques (list[Type[ModelEvaluation]]):  a list of types representing different evaluation-techniques. These should
                                                        implement the ModelEvaluation interface.
    '''

    p = pl.Path(result_folder)
    r = p / 'elicitation'

    # getting names of used llms and prompts
    # llm-folders are two levels below the elicitation folder
    prompt_names = [prompt_folder.parts[-1] for prompt_folder in r.iterdir() if prompt_folder.is_dir()]
    llm_names = [llm_folder.parts[-1] for llm_folder in list(r.iterdir())[0].iterdir() if llm_folder.is_dir()]

    for llm_name in llm_names:
        elic_results: dict[str, Sequence[TripleListSerialization[AbstractTriple]]] = {prompt_name:[] for prompt_name in prompt_names}

        # loading elicitation results for each prompt type for the current llm
        for prompt_name in prompt_names:
            # getting folder for the current combination of prompt and llm and
            current_folder = r / prompt_name / llm_name
            # we need to use explicite types here so that pydantic knows which model to use
            # however static type checkers cannot infer the correct type since it depends on
            # the name of a folder which is only known at runtime
            response_serial_list: list[TripleListSerialization[AbstractTriple]] = []
            if prompt_name == 'BoolPrompt':
                for response in current_folder.glob('**/*.json'):
                    response_serial_list.append(TripleListSerialization[BoolTriple].load(str(response))) # type: ignore
            else:
                for response in current_folder.glob('**/*.json'):
                    response_serial_list.append(TripleListSerialization[Triple].load(str(response)))  # type: ignore
            elic_results[prompt_name] = response_serial_list
        
        # making comparisons between each two prompt-types
        for eval_technique in eval_techniques:
            technique = eval_technique()
            comp_dict: dict[str, list[EvalReport]] = dict()
            for prompt_name1, triple_serial_list1 in elic_results.items():
                for prompt_name2, triple_serial_list2 in elic_results.items():
                    if (prompt_name1 == prompt_name2) or (prompt_name2 + '_' + prompt_name1 in comp_dict.keys()):
                        # graph comparisons are symmetrical, i.e. comparing the same prompts again in
                        # different order does not make sense. Therefore, skipping to next iteration if
                        # prompts have been compared already
                        continue
                    # compare every run result from the first prompt with every run result from the second prompt
                    comp_dict[prompt_name1+ '_' +prompt_name2] = [technique.compare_models(triples1.model_triples, triples2.model_triples) for triples1 in triple_serial_list1 for triples2 in triple_serial_list2]

            # calculating mean and standard deviation for each comparison and saving
            for comp_name, comp_list in comp_dict.items():
                mean, deviation = calc_mean_and_stdev(comp_list)
                result_serial = EvalSerialization(model_source1=ModelSource(source_name=llm_name, prompt_type=comp_name.split(sep='_', maxsplit=1)[0]),
                                                  model_source2=ModelSource(source_name=llm_name, prompt_type=comp_name.split(sep='_', maxsplit=1)[1]),
                                                  std_dev=deviation,
                                                  mean=mean,
                                                  pop=len(comp_list))
                save_file = p / 'evaluation' / 'rq2' / llm_name / (comp_name + '_' + technique.__class__.__name__ +'.json')
                result_serial.save(str(save_file))


def evaluate_spatial_relationship_knowledge_rq3(result_folder: str,
                                                eval_techniques: list[Type[ModelEvaluation]]) -> None:
    '''Evaluate the results of a spatial relationship elicitation by comparing the responses of different
    llms to the same prompt.

    Args:
        result_folder (str):                            the absolute path to a folder which contains a subfolder structure created
                                                        by create_folder_system() in a previous step. This folder-system is used
                                                        to store the evaluation results too.
        eval_techniques (list[Type[ModelEvaluation]]):  a list of types representing different evaluation-techniques. These should
                                                        implement the ModelEvaluation interface.
    '''

    p = pl.Path(result_folder)
    r = p / 'elicitation'

    # getting names of used llms and prompts
    # llm-folders are two levels below the elicitation folder
    prompt_names = [prompt_folder.parts[-1] for prompt_folder in r.iterdir() if prompt_folder.is_dir()]
    llm_names = [llm_folder.parts[-1] for llm_folder in list(r.iterdir())[0].iterdir() if llm_folder.is_dir()]

    for prompt_name in prompt_names:
        elic_results: dict[str, Sequence[TripleListSerialization[AbstractTriple]]] = {llm_name:[] for llm_name in llm_names}

        # loading elicitation results for each llm for the current prompt type
        for llm_name in llm_names:
            # getting folder for the current combination of prompt and llm and
            current_folder = r / prompt_name / llm_name
            # we need to use explicite types here so that pydantic knows which model to use
            # however static type checkers cannot infer the correct type since it depends on
            # the name of a folder which is only known at runtime
            response_serial_list: list[TripleListSerialization[AbstractTriple]] = []
            if prompt_name == 'BoolPrompt':
                for response in current_folder.glob('**/*.json'):
                    response_serial_list.append(TripleListSerialization[BoolTriple].load(str(response))) # type: ignore
            else:
                for response in current_folder.glob('**/*.json'):
                    response_serial_list.append(TripleListSerialization[Triple].load(str(response)))  # type: ignore
            elic_results[llm_name] = response_serial_list
        
        # making comparisons between each two prompt-types
        for eval_technique in eval_techniques:
            technique = eval_technique()
            comp_dict: dict[str, list[EvalReport]] = dict()
            for llm_name1, triple_serial_list1 in elic_results.items():
                for llm_name2, triple_serial_list2 in elic_results.items():
                    if (llm_name1 == llm_name2) or (llm_name2 + '_' + llm_name1 in comp_dict.keys()):
                        # graph comparisons are symmetrical, i.e. comparing the same prompts again in
                        # different order does not make sense. Therefore, skipping to next iteration if
                        # prompts have been compared already. In addition, comparing one result with itself
                        # will yield fully equalness and no information gain
                        continue
                    # compare every run result from the first prompt with every run result from the second prompt
                    comp_dict[llm_name1+ '_' +llm_name2] = [technique.compare_models(triples1.model_triples, triples2.model_triples) for triples1 in triple_serial_list1 for triples2 in triple_serial_list2]

            # calculating mean and standard deviation for each comparison and saving
            for comp_name, comp_list in comp_dict.items():
                mean, deviation = calc_mean_and_stdev(comp_list)
                result_serial = EvalSerialization(model_source1=ModelSource(source_name=comp_name.split(sep='_', maxsplit=1)[0], prompt_type=prompt_name),
                                                  model_source2=ModelSource(source_name=comp_name.split(sep='_', maxsplit=1)[1], prompt_type=prompt_name),
                                                  std_dev=deviation,
                                                  mean=mean,
                                                  pop=len(comp_list))
                save_file = p / 'evaluation' / 'rq3' / prompt_name / (comp_name + '_' + technique.__class__.__name__ +'.json')
                result_serial.save(str(save_file))

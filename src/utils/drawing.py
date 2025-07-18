from pathlib import Path
from typing import Type, TypedDict
from math import ceil

from networkx import draw_networkx, spring_layout, circular_layout
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

from src.evaluation.interfaces import ModelEvaluation
from src.serialization.result_serialization import EvalSerialization
from src.triple_structure.interfaces import AbstractTriple, TripleContainer
from src.utils.folder_system import get_llm_and_prompt_names


def draw_spatial_relationship_model(model: TripleContainer[AbstractTriple], relationships: str|list[str] = []) -> None:
    '''
    Draw the given model of spatial relationships.

    Args:
        model (TripleContainer[AbstractTriple]): The model of spatial relationships to draw
        relationships (list[str]|None): A string (or a list of strings) indicating the relationship(s) to draw.
                                        The relationships (or predicates) are drawn in the given order of the list.
                                        Default: empty list, which 
    '''
    # checking inputs
    if relationships != []:
        if type(relationships) == str:
            relationships = [relationships]
        for relationship in relationships:
            if relationship not in model.get_all_predicates():
                raise ValueError('Provided relationship ' + relationship + ' is not part of the model.')
    else:
        relationships = list(model.get_all_predicates())
        relationships.sort()

    # adjusting row and col count of subplots
    rows = 4
    cols = 0
    while rows > 3:
        cols +=1
        rows = int(ceil(len(relationships)/cols))

    fig, axs = plt.subplots(rows, cols)

    # calculate node positions based on the first relationship's graph
    # using the same positioning improves comparability
    # pos = spring_layout(model.get_graph()[relationships[0]], k=1, seed=1)
    pos = circular_layout(model.get_graph()[relationships[0]])

    # if there is only one subplot, axs will be an Axes object otherwise a ndarray
    if type(axs) == np.ndarray:
        ax = axs.flatten()
    else:
        ax = np.array([axs])
    # fill subplots with networkx plots
    for i, relationship in enumerate(relationships):
        draw_networkx(model.get_graph()[relationship],pos=pos, ax=ax[i], node_size=100, font_size=10)
        ax[i].set_title(relationship)
        ax[i].margins(0.1)

    if len(ax) > len(relationships):
        # removing axis labels for empty subplots which occur for uneven amount of relationships
        ax[-1].xaxis.set_major_locator(NullLocator())
        ax[-1].yaxis.set_major_locator(NullLocator())
        ax[-1].xaxis.set_minor_locator(NullLocator())
        ax[-1].yaxis.set_minor_locator(NullLocator())

    # removing spaces between subplots
    fig.subplots_adjust(wspace=0.02)
    plt.show()


def draw_rq1_scatter(result_folder: str, x_axis: Type[ModelEvaluation], y_axis: Type[ModelEvaluation],
                     color_map: dict[str, str] = {'gemma-3-27b-it': 'red', 'mistral-large-instruct': 'blue'},
                     marker_map: dict[str, str] = {'BoolPrompt': 'x', 'TripleCreationPrompt': 'o', 'ClozePrompt': '*'}) -> None:
    '''
    '''

    # TypedDict for stricter typing. This class is only used to provide a stricter return value for the following methods.
    class DrawDict(TypedDict):
        x: list[float | None]
        y: list[float | None]
        llm: list[str]
        prompt: list[str]

    prompt_names, llm_names = get_llm_and_prompt_names(Path(result_folder) / 'elicitation')
    data_dict: DrawDict = {'x': [], 'y': [], 'llm': [], 'prompt': []}

    # retrieving data and storing it in data dict
    for prompt_name in prompt_names:
        for llm_name in llm_names:

            # getting data from stored eval results
            file_path_x = Path(result_folder) / 'evaluation' / 'rq1' / prompt_name / llm_name / (x_axis.__name__ + '_' + prompt_name + '_' + llm_name + '.json')
            file_path_y = Path(result_folder) / 'evaluation' / 'rq1' / prompt_name / llm_name / (y_axis.__name__ + '_' + prompt_name + '_' + llm_name + '.json')
            eval_result_x = EvalSerialization.load(str(file_path_x))
            eval_result_y = EvalSerialization.load(str(file_path_y))

            # storing retrieved data in data dict which will be used for plotting
            data_dict['x'].append(eval_result_x.mean.overall)
            data_dict['y'].append(eval_result_y.mean.overall)
            data_dict['llm'].append(llm_name)
            data_dict['prompt'].append(prompt_name)

    fig, ax = plt.subplots()
    for i in range(len(data_dict['x'])):
        ax.scatter(data_dict['x'][i], data_dict['y'][i], c=color_map[data_dict['llm'][i]] , marker=marker_map[data_dict['prompt'][i]])
    ax.set_xlabel(x_axis.__name__)
    ax.set_ylabel(y_axis.__name__)
    ax.set_xlim(-0.1, 1)
    ax.set_ylim(-0.1, 1)
    plt.show()

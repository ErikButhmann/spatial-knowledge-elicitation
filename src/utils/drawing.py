from pathlib import Path
from typing import Type, TypedDict
from math import ceil

from networkx import draw_networkx, spring_layout, circular_layout

import matplotlib.pyplot as plt
from matplotlib.artist import Artist
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.ticker import NullLocator

import numpy as np

from src.evaluation.interfaces import ModelEvaluation
from src.serialization.result_serialization import EvalSerialization, TripleListSerialization
from src.triple_structure.interfaces import AbstractTriple, TripleContainer
from src.triple_structure.triple import Triple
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


def get_color_map(vals: list[str]) -> dict[str, str]:
    '''Helper function to create a simple dictionary mapping input values to colors.

    Args:
        vals (list[str]):   values to map colors against

    Returns:
        dict[str, str]: a dictionary with with the values of the input vals als keys and
                        color-strings usable by matplotlib as values
    '''
    colors = ['tab:red', 'tab:orange', 'tab:green', 'tab:olive', 'tab:blue', 'tab:purple', 'tab:gray', 'tab:brown', 'tab:pink']
    if len(vals) > len(colors):
        raise ValueError('Not enough colors defined to create color map')
    return {val: colors[i] for i, val in enumerate(vals)}

def get_marker_map(vals: list[str]) -> dict[str, str]:
    '''Helper function to create a simple dictionary mapping input values to markers.

    Args:
        vals (list[str]):   values to map markers against

    Returns:
        dict[str, str]: a dictionary with with the values of the input vals als keys and
                        marker-strings usable by matplotlib as values
    '''
    markers = ['o', '^', 's', 'X', '*']
    if len(vals) > len(markers):
        raise ValueError('Not enough markers defined to create marker map')
    return {val: markers[i] for i, val in enumerate(vals)}


def get_formatted_title(title: str) -> str:
    '''Formats the given String to work as the title of a subplot. If the title is a relationship
    the resulting title-string will indicate this.

    Args:
        title (str): the title to format

    Return
        (str): the formatted title, ready to use for a matplotlib set_title method
    '''
    if title == 'overall':
        return title.capitalize()
    else:
        return 'Relationship "' + title.capitalize() + '"'


def draw_rq1_scatter(root_folder: Path, x_axis: Type[ModelEvaluation], y_axis: Type[ModelEvaluation],
                     color_map: dict[str, str] = {},
                     marker_map: dict[str, str] = {},
                     plot_relationships: bool = False) -> None:
    '''Creates a scatter-plot to visualize results of first research question.

    Args:
        root_folder (Path):             path to the root folder where elicitation results
                                        and evaluation results are stored
        x_axis (Type[ModelEvaluation]): the evaluation method which results should be plotted
                                        on the x-axis
        y_axis (Type[ModelEvaluation]): the evaluation method which results should be plotted
                                        on the y-axis
        color_map (dict[str, str]):     a dictionary that maps llm-names to color-strings that
                                        can be interpreted by matplotlib. If this is an empty
                                        dict (which is the default) a color mapping will be created
                                        automatically
        marker_map (dict[str, str]):    a dictionary that maps prompt-names to marker-strings that
                                        can be interpreted by matplotlib. If this is an empty
                                        dict (which is the default) a marker mapping will be created
                                        automatically
        plot_relationships (bool):      whether to plot relationships in addition to the overall value.
                                        If True the resulting plot will consist of several scatter plots.
    '''
    prompt_names, llm_names = get_llm_and_prompt_names(root_folder / 'elicitation')

    # TypedDict for stricter typing. This class is only used to provide a stricter return value for the following code
    class DrawDict(TypedDict):
        x: list[dict[str, float | None]]
        y: list[dict[str, float | None]]
        llm: list[str]
        prompt: list[str]

    data_dict: DrawDict = {'x': [], 'y': [], 'llm': [], 'prompt': []}

    # getting color and marker mappings
    if len(color_map) != len(llm_names):
        color_map = get_color_map(llm_names)
    if len(marker_map) != len(prompt_names):
        marker_map = get_marker_map(prompt_names)

    # retrieving data and storing it in data dict
    for prompt_name in prompt_names:
        for llm_name in llm_names:

            # getting data from stored eval results
            file_path_x = root_folder / 'evaluation' / 'rq1' / prompt_name / llm_name / (x_axis.__name__ + '_' + prompt_name + '_' + llm_name + '.json')
            file_path_y = root_folder / 'evaluation' / 'rq1' / prompt_name / llm_name / (y_axis.__name__ + '_' + prompt_name + '_' + llm_name + '.json')
            eval_result_x = EvalSerialization.load(str(file_path_x))
            eval_result_y = EvalSerialization.load(str(file_path_y))

            # storing retrieved data in data dict which will be used for plotting
            # using relationships mapping and adding overall-value to it for easier use
            x_dict = dict(eval_result_x.mean.relationships)
            x_dict['overall'] = eval_result_x.mean.overall
            y_dict = dict(eval_result_y.mean.relationships)
            y_dict['overall'] = eval_result_y.mean.overall
            data_dict['x'].append(x_dict)
            data_dict['y'].append(y_dict)
            data_dict['llm'].append(llm_name)
            data_dict['prompt'].append(prompt_name)


    ## creating actual plot

    # adjusting row and col count
    subplot_titles = ['overall']
    if plot_relationships:
        # getting relationship names from the gathered data
        rela_names_x = {rel for rel in x_dict.keys() for x_dict in data_dict['x']}
        rela_names_y = {rel for rel in y_dict.keys() for y_dict in data_dict['y']}
        rela_names = rela_names_x.union(rela_names_y)
        rela_names.remove('overall')
        subplot_titles.extend(rela_names)
    rows = 4
    cols = 0
    while rows > 3:
        cols +=1
        rows = int(ceil(len(subplot_titles)/cols))

    # creating figure with subplots
    fig, axs = plt.subplots(rows, cols, layout='constrained', sharex=True, sharey=True)

    # if there is only one subplot, axs will be an Axes object otherwise an ndarray
    if type(axs) == np.ndarray:
        ax = axs.flatten()
    else:
        ax = np.array([axs])

    # outer loop iterates over axes i.e. subplots i.e. relationships
    for j, title in enumerate(subplot_titles):
        # at each position i we have a combination of llm and prompt and the corresponding dicts of
        # relationship and overall values for x and y
        for i in range(len(data_dict['x'])):

            # we do not enclose these dict accesses in the try catch block to not catch
            # errors with the 'x', 'y', or i keys, because we want to know if there is a
            # problem with these keys
            x_dict = data_dict['x'][i]
            y_dict = data_dict['y'][i]
            try:
                # try to access the current relationship (title), if key error is thrown
                # this relationship does not exist for this llm and prompt combi
                # in such a case we skip tp the next result
                x_val = x_dict[title]
                y_val = y_dict[title]
            except(KeyError):
                continue

            if x_val is None or y_val is None:
                continue
            else:
                # adding the x and y values for the current relationship (title) and the current combination
                # of llm and prompt type (i)
                ax[j].scatter(x_val, y_val, c=color_map[data_dict['llm'][i]], marker=marker_map[data_dict['prompt'][i]], s=70, clip_on=False, alpha=0.75) # type: ignore
        
        # general axes styling
        # ax[j].set_xlabel(x_axis.__name__)
        # ax[j].set_ylabel(y_axis.__name__)

        # axis
        ax[j].set_xlim(0, 1)
        ax[j].set_ylim(0, 1)
        ax[j].set_xticks([i/10 for i in range(0, 11, 2)])
        ax[j].set_xticks([i/10 for i in range(1, 11, 2)], minor=True)
        ax[j].set_yticks([i/10 for i in range(0, 11, 2)])
        ax[j].set_yticks([i/10 for i in range(1, 11, 2)], minor=True)
        ax[j].set_axisbelow(True)

        # diagonal line if we draw TPR against FPR or TNR against FNR
        if (x_axis.__name__ == 'FalsePositiveRate' and y_axis.__name__ == 'Recall') or x_axis.__name__ == 'FalseNegativeRate' and y_axis.__name__ == 'TrueNegativeRate':
            ax[j].axline((0,0), (1,1), linestyle=':', linewidth=0.5, color='black')
        # grid
        ax[j].grid(visible=True,which='major', linestyle='-')
        ax[j].grid(visible=True,which='minor', linestyle=':')
        ax[j].spines[['top', 'right']].set_visible(False)

        # if the current axes is for a relationship we print 'Relationship "rela_name"'
        ax[j].set_title(get_formatted_title(title))

    # legend creation
    legend_colors: list[Artist] = []
    for key, val in color_map.items():
        legend_colors.append(mpatches.Patch(color=val, label=key, alpha=0.75))
    legend_markers: list[Artist] = []
    for key, val in marker_map.items():
        legend_markers.append(mlines.Line2D([], [], marker=val, linewidth=0, color='black', markersize=10 , label=key))
    fig.legend(handles=legend_markers, loc='outside upper left', title='Prompt Types', fancybox=False, frameon=False)
    fig.legend(handles=legend_colors, loc='outside upper right', title='LLMs', fancybox=False, frameon=False, ncols=2)

    # fig.get_layout_engine().set(w_pad=4/72, h_pad=4/72, hspace=0.2, wspace=0.2) #type: ignore
    fig.suptitle('RQ1: Mean ' + y_axis.__name__ + ' and ' + x_axis.__name__ + ' for different LLMs and Prompt Types', fontsize='x-large')
    fig.supxlabel(x_axis.__name__, fontsize='medium')
    fig.supylabel(y_axis.__name__, fontsize='medium')

    plt.show()



# def draw_rq2_bar(root_folder: Path, eval_technique: Type[ModelEvaluation],
#                      color_map: dict[str, str] = {},
#                      marker_map: dict[str, str] = {},
#                      plot_relationships: bool = False) -> None:
#     '''Creates a bar-plot to visualize results of second research question.

#     Args:
#         root_folder (Path):                     path to the root folder where elicitation results
#                                                 and evaluation results are stored
#         eval_technique (Type[ModelEvaluation]): the evaluation method which results should be plotted
#         color_map (dict[str, str]):             a dictionary that maps llm-names to color-strings that
#                                                 can be interpreted by matplotlib. If this is an empty
#                                                 dict (which is the default) a color mapping will be created
#                                                 automatically
#         marker_map (dict[str, str]):            a dictionary that maps prompt-names to marker-strings that
#                                                 can be interpreted by matplotlib. If this is an empty
#                                                 dict (which is the default) a marker mapping will be created
#                                                 automatically
#         plot_relationships (bool):      whether to plot relationships in addition to the overall value.
#                                         If True the resulting plot will consist of several scatter plots.
#     '''
#     # load relationship names, prompt names and llm names
#     if plot_relationships:
#         ground_truth_seria = TripleListSerialization[Triple].load(str(root_folder / 'ground_truth' / 'ground_truth.json'))
#         rela_names = sorted(ground_truth_seria.model_triples.get_model_predicates())
#     prompt_names, llm_names = get_llm_and_prompt_names(root_folder / 'elicitation')

#     # TypedDict for stricter typing. This class is only used to provide a stricter return value for the following code
#     # class DrawDict(TypedDict):
#     #     x: list[dict[str, float | None]]
#     #     y: list[dict[str, float | None]]
#     #     llm: list[str]
#     #     prompt: list[str]

#     # keys are prompt-combinations
#     data_dict = {}

#     # getting color and marker mappings
#     if len(color_map) != len(llm_names):
#         color_map = get_color_map(llm_names)
#     if len(marker_map) != len(prompt_names):
#         marker_map = get_marker_map(prompt_names)

#     # retrieving data and storing it in data dict
#     for llm_name in llm_names:
#         current_folder = root_folder / 'evaluation' / 'rq2' / llm_name
#         for response in current_folder.glob(eval_technique.__name__ + '*.json'):
#             # getting data from stored eval results
#             eval_result = EvalSerialization.load(str(response))
#             current_key = eval_result.model_source1.prompt_type + ', ' +eval_result.model_source2.prompt_type
#             data_dict[current_key] = eval_result.mean



#     ## creating actual plot

#     # adjusting row and col count
#     subplot_titles = ['overall']
#     if plot_relationships:
#         subplot_titles.extend(rela_names)
#     rows = 4
#     cols = 0
#     while rows > 3:
#         cols +=1
#         rows = int(ceil(len(subplot_titles)/cols))

#     # creating figure with subplots
#     fig, axs = plt.subplots(rows, cols, layout='constrained', sharey=True)

#     # if there is only one subplot, axs will be an Axes object otherwise an ndarray
#     if type(axs) == np.ndarray:
#         ax = axs.flatten()
#     else:
#         ax = np.array([axs])

#     # outer loop iterates over axes i.e. subplots i.e. relationships
#     for j, title in enumerate(subplot_titles):
#         # ADJUSTMENT NEEDED HERE!!!
#         for i in range(len(data_dict['x'])):
#             if data_dict['x'][i][title] is None or data_dict['y'][i][title] is None:
#                 # ax[j].text(0.5,0,'No data for ' + data_dict['llm'][i] + ' using ' + data_dict['prompt'][i])
#                 continue
#             else:
#                 # adding the x and y values for the current relationship (title) and the current combination
#                 # of llm and prompt type (i)
#                 ax[j].scatter(data_dict['x'][i][title], data_dict['y'][i][title], c=color_map[data_dict['llm'][i]], marker=marker_map[data_dict['prompt'][i]], s=70, clip_on=False) # type: ignore
        
#         # general axes styling
#         # ax[j].set_xlabel(x_axis.__name__)
#         # ax[j].set_ylabel(y_axis.__name__)
#         ax[j].set_xlim(0, 1)
#         ax[j].set_ylim(0, 1)
#         ax[j].set_xticks([i/10 for i in range(0, 11, 2)])
#         ax[j].set_xticks([i/10 for i in range(1, 11, 2)], minor=True)
#         ax[j].set_yticks([i/10 for i in range(0, 11, 2)])
#         ax[j].set_yticks([i/10 for i in range(1, 11, 2)], minor=True)
#         ax[j].grid(visible=True,which='major', linestyle='-')
#         ax[j].grid(visible=True,which='minor', linestyle=':')
#         ax[j].spines[['top', 'right']].set_visible(False)
#         ax[j].set_axisbelow(True)
#         # if the current axes is for a relationship we print 'Relationship "rela_name"'
#         ax[j].set_title(get_formatted_title(title))

#     # legend creation
#     legend_colors: list[Artist] = []
#     for key, val in color_map.items():
#         legend_colors.append(mpatches.Patch(color=val, label=key))
#     legend_markers: list[Artist] = []
#     for key, val in marker_map.items():
#         legend_markers.append(mlines.Line2D([], [], marker=val, linewidth=0, color='black', markersize=10 , label=key))
#     fig.legend(handles=legend_markers, loc='outside upper left', title='Prompt Types', fancybox=False, frameon=False)
#     fig.legend(handles=legend_colors, loc='upper left', bbox_to_anchor=(0.15, 1), title='LLMs', fancybox=False, frameon=False)

#     # fig.get_layout_engine().set(w_pad=4/72, h_pad=4/72, hspace=0.2, wspace=0.2) #type: ignore
#     fig.suptitle('RQ1: Mean ' + y_axis.__name__ + ' and ' + x_axis.__name__ + ' for different LLMs and Prompt Types', fontsize='x-large')
#     fig.supxlabel(x_axis.__name__, fontsize='medium')
#     fig.supylabel(y_axis.__name__, fontsize='medium')

#     plt.show()


def draw_rq2_heatmap(root_folder: Path, eval_technique: Type[ModelEvaluation], relationship: str = 'overall') -> None:
    '''

    Args:
        relationship (str):                             denotes the relation to build the table for. If not specified
                                                        'overall' is used as a default resulting in a heatmap with the
                                                        overall values.
    '''
    prompt_names, llm_names = get_llm_and_prompt_names(root_folder / 'elicitation')
    prompt_count = len(prompt_names)

    # gathering data
    # each llm name holds an array. Each row and each column holds values for the comparison values of the prompt types
    # prompt types are sorted alphabetically, therefore we have to take care that we insert data at the correct indeces in the array
    data_dict: dict[str, np.ndarray] = {llm_name: np.ones(shape=(prompt_count, prompt_count)) for llm_name in llm_names}
    for llm_name in llm_names:
        current_path = root_folder / 'evaluation' / 'rq2' / llm_name
        for file_path in current_path.iterdir():

            if not (file_path.parts[-1].startswith(eval_technique.__name__) and file_path.is_file()):
                # skipping iteration if it is not the correct eval technique
                continue

            eval = EvalSerialization.load(str(file_path))
            if eval.model_source1.source_name != eval.model_source2.source_name:
                # safety check to ensure data comes from the same LLM
                raise ValueError('Encountered evalserialization for RQ2 with different LLM-sources: ' + eval.model_source1.source_name + ', ' + eval.model_source2.source_name)
            # getting positions for value insertion in array
            # the resulting array is symmetrical therefore we need to use both indexes as row and as column
            index_prompt1 = prompt_names.index(eval.model_source1.prompt_type)
            index_prompt2 = prompt_names.index(eval.model_source2.prompt_type)
            # inserting value into array. We have to distinguish overall case or special relationship case
            if relationship == 'overall':
                data_dict[llm_name][index_prompt1, index_prompt2] = eval.mean.overall
                data_dict[llm_name][index_prompt2, index_prompt1] = eval.mean.overall
            else:
                data_dict[llm_name][index_prompt1, index_prompt2] = eval.mean.relationships[relationship]
                data_dict[llm_name][index_prompt2, index_prompt1] = eval.mean.relationships[relationship]

    ## actual plotting
    # adjusting row and col count for subplots
    rows = 4
    cols = 0
    while rows > 3:
        cols +=1
        rows = int(ceil(len(llm_names)/cols))

    # creating figure with subplots
    fig, axs = plt.subplots(rows, cols, layout='constrained')

    # if there is only one subplot, axs will be an Axes object otherwise an ndarray
    if type(axs) == np.ndarray:
        ax = axs.flatten()
    else:
        ax = np.array([axs])

    # creating label names by removing the trailing 'Prompt' from prompt type names
    # this saves space in the resulting figure
    prompt_labels = [prompt_name[:-6] for prompt_name in prompt_names]

    # loop iterates over axes i.e. subplots i.e. llms
    for subplot_number, llm_name in enumerate(llm_names):
        current_axes = ax[subplot_number]
        current_axes.imshow(data_dict[llm_name])
        
        # adding prompt types as labels
        current_axes.set_xticks(range(prompt_count), labels=prompt_labels, rotation=45, ha="right", rotation_mode="anchor")
        current_axes.set_yticks(range(prompt_count), labels=prompt_labels)

        # setting numbers as text in cells
        for i in range(prompt_count):
            for j in range(prompt_count):
                current_axes.text(j, i, round(data_dict[llm_name][i, j], 3), ha="center", va="center", color="w")
        
        # adding llm name as subtitle
        current_axes.set_title(llm_name)

    # title for whole figure
    fig.suptitle('RQ2: Mean ' + eval_technique.__name__ + ' values between Prompt types for each LLM', fontsize='x-large')

    plt.show()
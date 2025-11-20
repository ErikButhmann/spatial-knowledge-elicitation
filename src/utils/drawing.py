from pathlib import Path
import re
from typing import Type, TypedDict
from math import ceil

from networkx import draw_networkx, spring_layout, circular_layout

import matplotlib.pyplot as plt
from matplotlib.artist import Artist
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.ticker import NullLocator
from matplotlib.colors import Normalize
from matplotlib.patheffects import withStroke
from matplotlib.font_manager import FontProperties

import numpy as np

from src.evaluation.interfaces import ModelComparison
from src.serialization.result_serialization import EvalSerialization, TripleListSerialization
from src.triple_structure.interfaces import AbstractTriple, TripleContainer
from src.triple_structure.triple import Triple
from src.utils.folder_system import get_llm_and_prompt_names
from src.utils.llm_lookup import LLM_LOOKUP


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
    # matplotlib defaul color circle: https://matplotlib.org/stable/users/explain/colors/colors.html#sphx-glr-users-explain-colors-colors-py
    colors = ['tab:red', 'tab:orange', 'tab:green', 'tab:olive', 'tab:blue', 'tab:purple', 'tab:gray', 'tab:brown', 'tab:pink']

    # color-brewer: print friendly, LCD-friendly (maybe) not color-blind friendly (but this is the best one can get with 6 classes)
    # colors = ['#1b9e77','#d95f02','#7570b3','#e7298a','#66a61e','#e6ab02']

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


def draw_binary_classification_scatter(root_folder: Path, x_axis: Type[ModelComparison], y_axis: Type[ModelComparison],
                                       statisticial_measure: str = 'mean',
                                       color_map: dict[str, str] = {},
                                       marker_map: dict[str, str] = {},
                                       plot_relationships: bool = False,
                                       draw_mode: str = 'show',
                                       output_file: Path = Path('.binary_class_scatter.png'),
                                       figsize: tuple[float, float] = (5.316, 6)) -> None:
    '''Creates a scatter-plot to visualize results of first research question.

    Args:
        root_folder (Path):             path to the root folder where elicitation results
                                        and evaluation results are stored
        x_axis (Type[ModelComparison]): the evaluation method which results should be plotted
                                        on the x-axis
        y_axis (Type[ModelComparison]): the evaluation method which results should be plotted
                                        on the y-axis
        statisticial_measure (str):     the statistical measure to display. Must be one of 'mean'
                                        or 'median'.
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
        draw_mode (str):                Whether to show ('show') the figure in a window or to save it to
                                        file ('save').
        output_file (Path):             File to save the in figure. Default is a file in the current
                                        directory. Ignored if draw_mode is 'plot'.
        figsize (tuple[float, float]):  width and height in inches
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
            file_path_x = root_folder / 'evaluation' / 'bin_class' / prompt_name / llm_name / (x_axis.__name__ + '_' + prompt_name + '_' + llm_name + '.json')
            file_path_y = root_folder / 'evaluation' / 'bin_class' / prompt_name / llm_name / (y_axis.__name__ + '_' + prompt_name + '_' + llm_name + '.json')
            eval_result_x = EvalSerialization.load(str(file_path_x))
            eval_result_y = EvalSerialization.load(str(file_path_y))

            # storing retrieved data in data dict which will be used for plotting
            # using relationships mapping and adding overall-value to it for easier use
            # usage of getattr allows access at mean or median depending on statisticial_measure parameter
            x_dict = dict(getattr(eval_result_x, statisticial_measure).relationships)
            x_dict['overall'] = getattr(eval_result_x, statisticial_measure).overall
            y_dict = dict(getattr(eval_result_y, statisticial_measure).relationships)
            y_dict['overall'] = getattr(eval_result_y, statisticial_measure).overall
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
        subplot_titles.extend(sorted(rela_names))
    rows = 4
    cols = 0
    while rows > 3:
        cols +=1
        rows = int(ceil(len(subplot_titles)/cols))

    # creating figure with subplots
    fig, axs = plt.subplots(rows, cols, layout='constrained', sharey=False, figsize=figsize, dpi=600)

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
                ax[j].scatter(x_val, y_val, c=color_map[data_dict['llm'][i]], marker=marker_map[data_dict['prompt'][i]], s=20, clip_on=False, alpha=0.75) # type: ignore
        
        # general axes styling
        # ax[j].set_xlabel(x_axis.__name__)
        # ax[j].set_ylabel(y_axis.__name__)

        # axis
        ax[j].set_xlim(0, 1)
        ax[j].set_ylim(0, 1)
        ax[j].set_xticks([i/10 for i in range(0, 11, 2)], [str(i/10) for i in range(0, 11, 2)], fontname='LMRoman8', fontsize=8)
        ax[j].set_xticks([i/10 for i in range(1, 11, 2)], minor=True)
        ax[j].set_yticks([i/10 for i in range(0, 11, 2)], [str(i/10) for i in range(0, 11, 2)], fontname='LMRoman8', fontsize=8)
        ax[j].set_yticks([i/10 for i in range(1, 11, 2)], minor=True)
        ax[j].set_axisbelow(True)
        ax[j].set_xlabel(x_axis.__name__, fontname='LMRoman8', fontsize=8)
        ax[j].set_ylabel(y_axis.__name__, fontname='LMRoman8', fontsize=8)

        # diagonal line if we draw TPR against FPR or TNR against FNR
        if (x_axis.__name__ == 'FalsePositiveRate' and y_axis.__name__ == 'Recall') or x_axis.__name__ == 'FalseNegativeRate' and y_axis.__name__ == 'TrueNegativeRate':
            ax[j].axline((0,0), (1,1), linestyle=':', linewidth=0.5, color='black')
        # grid
        ax[j].grid(visible=True,which='major', linestyle='-')
        ax[j].grid(visible=True,which='minor', linestyle=':')
        ax[j].spines[['top', 'right']].set_visible(False)

        # if the current axes is for a relationship we print 'Relationship "rela_name"'
        ax[j].set_title(get_formatted_title(title), fontname='LMRoman10', fontsize=10)

    # disabling axis of empty subplots
    empty_subplots = len(ax) - len(subplot_titles)
    for i in range(empty_subplots):
        ax[-(i+1)].axis('off')

    # legend creation
    legend_colors: list[Artist] = []
    for key, val in color_map.items():
        legend_colors.append(mpatches.Patch(color=val, label=LLM_LOOKUP[key]['label_name'], alpha=0.75))
    legend_markers: list[Artist] = []
    for key, val in marker_map.items():
        legend_markers.append(mlines.Line2D([], [], marker=val, linewidth=0, color='black', markersize=10 , label=' '.join(re.findall('[A-Z][^A-Z]*', key))))
    fig.legend(handles=legend_markers, loc='outside lower left', title='Prompt Types', fancybox=False, frameon=False, prop=FontProperties(family='LMRoman8', size=8), title_fontproperties=FontProperties(family='LMRoman10', size=10))
    fig.legend(handles=legend_colors, loc='outside lower right', title='LLMs', fancybox=False, frameon=False, ncols=2, prop=FontProperties(family='LMRoman8', size=8), title_fontproperties=FontProperties(family='LMRoman10', size=10))

    # fig.get_layout_engine().set(w_pad=4/72, h_pad=4/72, hspace=0.2, wspace=0.2) #type: ignore
    #fig.suptitle(statisticial_measure.capitalize() + ' ' + y_axis.__name__ + ' and ' + x_axis.__name__ + ' for different LLMs and Prompt Types', fontsize='x-large')
    # fig.supxlabel(x_axis.__name__, fontname='LMRoman8', fontsize=8)
    # fig.supylabel(y_axis.__name__, fontname='LMRoman8', fontsize=8)

    if draw_mode == 'show':
        plt.show()
    elif draw_mode == 'save':
        plt.savefig(fname=output_file, bbox_inches='tight')
    else:
        raise ValueError('Unknown value for parameter mode. Expected show or save but saw: ' + draw_mode)


def draw_graph_comparison_heatmap(root_folder: Path,
                                    mode: str,
                                    eval_technique_upper: Type[ModelComparison],
                                    eval_technique_lower: Type[ModelComparison],
                                    diagonal: str = 'upper',
                                    statisticial_measure: str = 'mean',
                                    relationship: str = 'overall',
                                    prompts: list[str] = [],
                                    draw_mode: str = 'show',
                                    output_file: Path = Path('.graph_comparison_heatmap.png'),
                                    figsize: tuple[float, float] = (5.316, 6)) -> None:
    '''Creates a heatmap plot to visualize results of second and third research questions.

    Args:
        root_folder (Path):                             path to the root folder where elicitation results and evaluation results are stored
        mode (str):                                     mode to create the plot for. Must be 'graph_comp_promptVprompt' or 'graph_comp_llmVllm'.
                                                        Depending on the choice other datasets will be plotted. 'graph_comp_llmVllm' compare LLMs'
                                                        responses for the same prompt type with ech other, 'graph_comp_promptVprompt' compares results
                                                        for different prompt types.
        eval_technique_upper (Type[ModelComparison]):   the evaluation method which results should be plotted in the upper triangle of the matrix
        eval_technique_lower (Type[ModelComparison]):   the evaluation method which results should be plotted in the lower triangle of the matrix
        diagonal (str):                                 controls wether the diagonal entries are values from the upper or lower eval technique.
                                                        Two values are allowed: 'upper' and 'lower', if 'upper' is used diagonal values will be
                                                        filled with the results from the eval techniques used for the upper half of the raster.
                                                        Vice-versa for 'lower'.
        statisticial_measure (str):                     the statistical measure to display. Must be one of 'mean' or 'median'.
        relationship (str):                             denotes the relation to build the table for. If not specified 'overall' is used as
                                                        a default resulting in a heatmap with the overall values.
        prompts (list[str]):                            list of prompts to use in the visualization. Default is an empty list. This means that
                                                        all prompts that exist in the given root-folder will be used. The prompt names must match
                                                        the prompt names used during elicitation.
        draw_mode (str):                                Whether to show ('show') the figure in a window or to save it to file ('save').
        output_file (Path):                             File to save the in figure. Default is a file in the current directory. Ignored if
                                                        draw_mode is 'plot'.
        figsize (tuple[float, float])                   width and height in inches.
    '''
    prompt_names, llm_names = get_llm_and_prompt_names(root_folder / 'elicitation')
    if len(prompts) != 0:
        prompt_names = prompts
        prompt_names.sort()

    # settings depending on research question
    if mode == 'graph_comp_promptVprompt':
        subplot_names = llm_names
        index_count = len(prompt_names)
        share_y = False
    elif mode == 'graph_comp_llmVllm':
        subplot_names = prompt_names
        index_count = len(llm_names)
        share_y = True
    else:
        raise ValueError('Parameter mode must be one of graph_comp_promptVprompt or graph_comp_llmVllm, saw: ' + mode)

    # checking correct input
    if diagonal not in ['upper', 'lower']:
        raise ValueError("Parameter diagonal must be one of 'upper' or 'lower', saw: " + diagonal)

    # gathering data
    # each llm name holds an array. Each row and each column holds values for the comparison values of the prompt types
    # prompt types are sorted alphabetically, therefore we have to take care that we insert data at the correct indeces in the array
    mean_dict: dict[str, np.ndarray] = {name: np.ones(shape=(index_count, index_count)) for name in subplot_names}
    std_dev_dict: dict[str, np.ndarray] = {name: np.zeros(shape=(index_count, index_count)) for name in subplot_names}
    for name in subplot_names:
        current_path = root_folder / 'evaluation' / mode / name
        for file_path in current_path.iterdir():

            if not (file_path.is_file() and (file_path.parts[-1].startswith(eval_technique_upper.__name__) or file_path.parts[-1].startswith(eval_technique_lower.__name__))):
                # skipping iteration if it is not the correct eval technique
                continue

            eval = EvalSerialization.load(str(file_path))
            if mode == 'graph_comp_promptVprompt' and eval.model_source1.source_name != eval.model_source2.source_name:
                # safety check to ensure data comes from the same LLM
                raise ValueError('Encountered evalserialization for graph_comp_promptVprompt with different LLM-sources: ' + eval.model_source1.source_name + ', ' + eval.model_source2.source_name)

            # getting positions for value insertion in array
            if mode == 'graph_comp_promptVprompt':
                index1 = prompt_names.index(eval.model_source1.prompt_type)
                index2 = prompt_names.index(eval.model_source2.prompt_type)
            elif mode == 'graph_comp_llmVllm':
                index1 = llm_names.index(eval.model_source1.source_name)
                index2 = llm_names.index(eval.model_source2.source_name)
            else:
                raise ValueError('Parameter mode must be one of graph_comp_promptVprompt or graph_comp_llmVllm, saw: ' + mode)


            # inserting value into array. We have to distinguish overall case or special relationship case
            # getattr allows flexible usage of mean or median
            if relationship == 'overall':
                mean_median_val = getattr(eval, statisticial_measure).overall
                std_dev_val = eval.std_dev.overall
            else:
                mean_median_val = getattr(eval, statisticial_measure).relationships[relationship]
                std_dev_val = eval.std_dev.relationships[relationship]

            # we have to check which eval technique the values come from to place the value in
            # the correct part of the matrix (upper or lower triangle)
            # before this, we have to make sure that index1 is the higher value compared with index2
            # since the placement relys on this (for the upper triangle the col-index is always greater 
            # than the row-index for the lower triangle the row-index is always greater than the col-index)
            # Note that for the .imshow-method the first index of the given array 
            # corresponds to the rows (y) and the second to the cols (x) (see: https://matplotlib.org/stable/users/explain/artists/imshow_extent.html#default-extent)
            if index1 < index2:
                index1, index2 = index2, index1
            if eval.eval_name == eval_technique_upper.__name__:
                if index1 == index2:
                    if diagonal == 'upper':
                        # filling diagonal
                        mean_dict[name][index2, index1] = mean_median_val
                        std_dev_dict[name][index2, index1] = std_dev_val
                else:
                    # filling upper triangle
                    mean_dict[name][index2, index1] = mean_median_val
                    std_dev_dict[name][index2, index1] = std_dev_val
            if eval.eval_name == eval_technique_lower.__name__:
                if index1 == index2:
                    if diagonal == 'lower':
                        # filling diagonal
                        mean_dict[name][index1, index2] = mean_median_val
                        std_dev_dict[name][index1, index2] = std_dev_val
                else:
                    # filling lower triangle
                    mean_dict[name][index1, index2] = mean_median_val
                    std_dev_dict[name][index1, index2] = std_dev_val


    ## actual plotting
    # adjusting row and col count for subplots
    rows = 0
    cols = 2
    while cols > 1:
        rows +=1
        cols = int(ceil(len(subplot_names)/rows))

    # creating figure with subplots
    fig, axs = plt.subplots(rows, cols, layout='constrained', sharex=True, sharey=share_y, figsize=figsize, dpi=600)

    # if there is only one subplot, axs will be an Axes object otherwise an ndarray
    if type(axs) == np.ndarray:
        ax = axs.flatten()
    else:
        ax = np.array([axs])

    # creating label names
    if mode=='graph_comp_promptVprompt':
        # removing the trailing 'Prompt' from prompt type names. this saves space in the resulting figure
        labels = [prompt_name[:-6] for prompt_name in prompt_names]
    elif mode=='graph_comp_llmVllm':
        labels = [LLM_LOOKUP[llm_name]['label_name'] for llm_name in llm_names]

    # creating shared normalization for all images and colorbar
    shared_norm = Normalize(vmin=0, vmax=1)

    # loop iterates over axes i.e. subplots i.e. llms
    for subplot_number, name in enumerate(subplot_names):
        current_axes = ax[subplot_number]
        # creating masked array to prevent ones being colored
        # masked_array = np.ma.masked_where(data_dict[name] == 1.0, data_dict[name])
        # we need to save the returned image in im to be able to construct a colorbar later
        im = current_axes.imshow(mean_dict[name], cmap='Blues', norm=shared_norm)

        # setting ticks and adding labels
        # if the subplot is not at the edges of the super-plot we do not draw ticks since there will
        # not be any labels because of the sharex and sharey
        if subplot_number//rows >= rows-1 or (cols==1 and subplot_number == rows-1):
            current_axes.set_xticks(range(index_count), labels=labels, rotation=30, ha="right", rotation_mode="anchor", fontname='LMRoman8', fontsize=8)
        else:
            # deactivating ticks if subplot is not in the bottom row
            current_axes.tick_params(axis='x', which='both', bottom=False)
        if (not share_y) or subplot_number%cols == 0:
            current_axes.set_yticks(range(index_count), labels=labels, fontname='LMRoman8', fontsize=8)
        else:
            # deactivating ticks if subplot is not in the left column
            current_axes.tick_params(axis='y', which='both', left=False)

        current_axes.set_aspect('auto')

        # setting numbers as text in cells
        for i in range(index_count):
            for j in range(index_count):
                current_mean_val = round(mean_dict[name][i, j], 2)
                current_std_dev_val = round(std_dev_dict[name][i, j], 2)
                # add plus minus symbol if u want
                # std_dev_text = r'$\pm$ ' + str(current_std_dev_val)

                # adding mean or median text labels in bold at top in cells
                # adding std-dev in leight at bottom of cells
                # , weight='bold', path_effects=[withStroke(linewidth=1, foreground="black")]
                # , weight='ultralight', path_effects=[withStroke(linewidth=1, foreground="black")]
                current_axes.text(j, i, current_mean_val, ha="center", va="bottom", color='white', fontname='LMRoman6', fontsize=6, weight='bold', path_effects=[withStroke(linewidth=0.8, foreground="black")])
                current_axes.text(j, i, current_std_dev_val, ha="center", va="top", color='white', fontname='LMRoman6', fontsize=6, weight='ultralight', path_effects=[withStroke(linewidth=0.8, foreground="black")])

        # adding llm or prompt name as subtitle
        if mode=='graph_comp_promptVprompt':
            # for graph_comp_promptVprompt results we use the label names of the LLMs
            current_axes.set_title(LLM_LOOKUP[name]['label_name'], fontname='LMRoman8', fontsize=8)
        else:
            current_axes.set_title(' '.join(re.findall('[A-Z][^A-Z]*', name)), fontname='LMRoman8', fontsize=8)

    # disabling axis of empty subplots
    empty_subplots = len(ax) - len(subplot_names)
    for i in range(empty_subplots):
        ax[-(i+1)].axis('off')

    # title for whole figure
    #fig.suptitle(statisticial_measure.capitalize() + ' ' + relationship + ' ' + eval_technique_upper.__name__ + ' (upper triangle) and ' + eval_technique_lower.__name__ + ' (lower triangle) values', fontsize='x-large')

    # colorbar for whole image
    cbar = fig.colorbar(im, ax=axs, orientation='vertical', location='right', shrink=0.4, ticks=[i/10 for i in range(0,11)], label=[str(i/10) for i in range(0,11)])
    # set name euclidean to euclidean distance for colorbar label (class' name is Euclidean, but Euclidean distance is better for the plot)
    y_label_upper = eval_technique_upper.__name__
    if y_label_upper == 'Euclidean':
        y_label_upper = 'Euclidean Distance'
    cbar.ax.set_ylabel(ylabel='Similarity (' + statisticial_measure.capitalize() + ' ' + y_label_upper + ' or ' + eval_technique_lower.__name__ + ')', rotation=-90, va='bottom', fontname='LMRoman8', fontsize=8)
    cbar.ax.tick_params(labelsize=6, labelfontfamily='LMRoman6')
    fig.get_layout_engine().set(hspace=0.1) #type: ignore

    if draw_mode == 'show':
        plt.show()
    elif draw_mode == 'save':
        plt.savefig(fname=output_file, bbox_inches='tight')
    else:
        raise ValueError('Unknown value for parameter mode. Expected show or save but saw: ' + draw_mode)


def draw_token_usage_boxplot(case_studies: list[Path],
                            token_type: str = 'all_tokens',
                            draw_mode: str = 'show',
                            output_file: Path = Path('.token_usage_boxplot.png'),
                            figsize: tuple[float, float] = (5.316, 6)) -> None:
    '''Creates a boxplot that visualizes the token usage per prompt type and case study.

    Args:
        case_studies (list[Path]):      list of paths that contain a folder structure with elicitation results.
        token_type (str):               token type to evaluate. Must be one of 'input_tokens', 'output_tokens', or
                                        'all_tokens'.
        draw_mode (str):                Whether to show ('show') the figure in a window or to save it to file ('save').
        output_file (Path):             File to save the in figure. Default is a file in the current directory. Ignored if
                                        draw_mode is 'plot'.
        figsize (tuple[float, float]):  width and height in inches.
    '''

    # ensuring all case studies use the same prompt names
    prompt_names, llm_names = get_llm_and_prompt_names(case_studies[0] / 'elicitation')
    for i in range(1, len(case_studies)):
        current_prompt_names, current_llm_names = get_llm_and_prompt_names(case_studies[i] / 'elicitation')
        if prompt_names != current_prompt_names:
            raise ValueError('Case studies do not use the same prompt names!')

    # data structure for the data
    # for each case study there is a dict that contains the prompt names as keys
    # and lists of integers (the token usage) as values
    data_dict: dict[str, dict[str,list[int|None]]] = {}

    # retrieving data
    for case_study in case_studies:
        prompt_names, llm_names = get_llm_and_prompt_names(case_study / 'elicitation')
        # adding case study as key to data dict if it does not exist
        if case_study not in data_dict.keys():
            data_dict[case_study.parts[-1]] = {}
        for prompt in prompt_names:
            # adding prompt name as key to data dict if it does not exist
            if prompt not in data_dict[case_study.parts[-1]].keys():
                data_dict[case_study.parts[-1]][prompt] = []
            for llm in llm_names:
                for run_result_path in (case_study / 'elicitation' / prompt / llm).iterdir():
                    # iterating over actual run results
                    run_result_seria = TripleListSerialization[Triple].load(str(run_result_path))
                    data_dict[case_study.parts[-1]][prompt].append(getattr(run_result_seria.token_usage, token_type))

    # creating figure with subplots
    fig, axs = plt.subplots(len(data_dict.keys()), 1, layout='constrained', sharex=True, figsize=figsize, dpi=600)

    # if there is only one subplot, axs will be an Axes object otherwise an ndarray
    if type(axs) == np.ndarray:
        ax = axs.flatten()
    else:
        ax = np.array([axs])

    # transforming data structure into list of lists that is 
    for case_study_index, case_study in enumerate(data_dict.keys()):
        box_plot_list: list[list[int|None]] =[]
        for prompt in sorted(data_dict[case_study].keys()):
            box_plot_list.append(data_dict[case_study][prompt])

        # actual boxplot
        ax[case_study_index].boxplot(box_plot_list, medianprops = dict(linestyle='--', color='black'))
        ax[case_study_index].set_title(case_study.capitalize(), fontname='LMRoman10', fontsize=10)
        ax[case_study_index].set_ylabel('Number of Tokens', fontname='LMRoman8', fontsize=8)
        ax[case_study_index].set_xticks([1,2,3])
        ax[case_study_index].set_xticklabels(sorted(data_dict[case_study].keys()), fontname='LMRoman8', fontsize=8)
        ax[case_study_index].tick_params(axis='both', which='major', labelsize=8, labelfontfamily='LMRoman8')

        # disable x-ticks if subplot is not at bottom
        if not case_study_index == len(case_studies) -1:
            ax[case_study_index].tick_params(axis='x', which='both', bottom=False)

    if draw_mode == 'show':
        plt.show()
    elif draw_mode == 'save':
        plt.savefig(fname=output_file, bbox_inches='tight')
    else:
        raise ValueError('Unknown value for parameter mode. Expected show or save but saw: ' + draw_mode)

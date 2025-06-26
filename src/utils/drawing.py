from networkx import draw_networkx, spring_layout, circular_layout
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

from math import ceil

from src.triple_structure.interfaces import AbstractTriple, TripleContainer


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

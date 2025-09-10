from abc import ABC, abstractmethod
from copy import deepcopy
from math import inf
from typing import override

import numpy as np
import networkx as nx

from src.evaluation.eval_data_types import EvalReport
from src.evaluation.interfaces import ModelComparison
from src.triple_structure.interfaces import AbstractTriple, TripleContainer

class GraphSimilarity(ModelComparison, ABC):
    '''Implementation of the ModelComparison interface. Provides a skeleton algorithm to calculate different graph similarities
    like DeltaCon or Differences in Volume for each predicate of a TripleContainer and overall for the whole Container. For
    this purpose, subclasses have to implement how the calculation of the similarity between two Graphs work. In addition,
    this class provides a default implementation of how the aggregation of graph similarities for different relationships /
    predicates works. However, subclasses can (and sometimes should) override this default behaviour.
    '''

    @abstractmethod
    def similarity(self, g1: nx.DiGraph, g2: nx.DiGraph) -> float:
        '''Calculates the similarity between the graphs g1 and g2. Concrete similarity algorithms are provided by subclasses.

        This method is part of a Template Method. It is used in the compare_models skeleton-algorithm and should be implemented
        by subclasses.

        Args:
            g1 (networkx.DiGraph): A directed graph. Often the graph-representation of some TripleContainer for one specific predicate.
            g2 (networkx.DiGraph): A directed graph. Often the graph-representation of some TripleContainer for one specific predicate.

        Returns:
            float: the similarity between the directed graphs g1 and g2
        '''
        ...

    def enforce_same_node_set(self, g1: nx.DiGraph, g2: nx.DiGraph) -> tuple[nx.DiGraph, nx.DiGraph]:
        '''Helper-method which checks if the input graphs share the same nodes. If not, the missing nodes are
        added without altering the original graphs (using deepcopy). No edges are added.
        This method can be helpful if adjacency- or other matrices of the same shape are needed for calculations.

        Args:
            g1 (networkx.DiGraph): A directed graph. Often the graph-representation of some TripleContainer for one specific predicate.
            g2 (networkx.DiGraph): A directed graph. Often the graph-representation of some TripleContainer for one specific predicate.

        Returns:
            (networkx.DiGraph, networkx.DiGraph):   References to the input graphs if they already share the same node-set.
                                                    If the input does not share the same node set, deepcopies with the additional
                                                    nodes added.
        '''
        # check if the graphs share the same nodes
        node_set1 = set(g1.nodes)
        node_set2 = set(g2.nodes)
        node_diff_1 = node_set1 - node_set2
        node_diff_2 = node_set2 - node_set1

        # add nodes which do not exist in the graphs
        # making copy of the input graph since we do not want to change the
        # graph representation in the corresponding TripleContainer
        if len(node_diff_1) > 0:
            g2 = deepcopy(g2)
            g2.add_nodes_from(node_diff_1)
        if len(node_diff_2) > 0:
            g1 = deepcopy(g1)
            g1.add_nodes_from(node_diff_2)
        return (g1, g2)

    def aggregate[T1: AbstractTriple, T2: AbstractTriple](self, tc1: TripleContainer[T1], tc2: TripleContainer[T2], similarities: dict[str, float]) -> float:
        '''Aggregates the similarities for different predicates / relationships into one number. This default implementation weights the similarities
        based on the amount of Triples in both TripleContainers for the respective relationship / predicate.

        This method is part of a Template Method. It is used in the compare_models skeleton-algorithm and could be overridden
        by subclasses if the default implementation is unwanted.

        Args:
            tc1 (TripleContainer[AbstractTriple]):  First TripleContainer used for the calculation of the similarity-values in similarities.
            tc2 (TripleContainer[AbstractTriple]):  Second TripleContainer used for the calculation of the similarity-values in similarities.
            similarities (dict[str, float]):        similarities dictionary. Each key is a predicate / relationship from tc1 or tc2 (or both),
                                                    each value is the similarity value for the respective graphs of tc1 and tc2.

        Returns:
            (float): the aggregation of the similarities, providing an overall measure for the comparison of both TripleContainers.
        '''
        # sum up all triples from both TripleContainers
        count_all_triples = len(tc1.get_model_triples()) + len(tc2.get_model_triples())
        if count_all_triples == 0:
            # this is the csae if we compare two triple lists which are both empty (i.e. they have no triples)
            # these triple lists represent the same model and are therefore completely equal
            # this is why we return an aggregated comparison value of 1
            return 1

        agg_sim = 0.0
        for rel, sim in similarities.items():
            # using get-method to provide empty set if the relationship does not exist in one of the TripleContainers
            # a not existing relationship means we have 0 triples for this relationship
            agg_sim += sim * (len(tc1.get_model_triples_by_predicate().get(rel, set())) + len(tc2.get_model_triples_by_predicate().get(rel, set()))) / count_all_triples
        return agg_sim

    @override
    def compare_models[T1: AbstractTriple, T2: AbstractTriple](self, tc1: TripleContainer[T1], tc2: TripleContainer[T2]) -> EvalReport:
        '''Compares two models of relationships between entities. Uses a graph similarity metric for this. The concrete metric has to
        be implemented by the subclasses. The computation of the overall similarity value can be changed by overriding the aggregate() function.
        If the input TripleContainers do not have the same set of predicates/relationships this methods automatically creates a graph with
        all entities as nodes but no edges for each missing predicate/relationship.

        This method is part of a Strategy-pattern and a Template Method. Subclasses implement details of the formular to use for calculation.

        Args:
            tc1 (TripleContainer[AbstractTriple]):  model of relationships between entities
            tc2 (TripleContainer[AbstractTriple]):  model of relationships between entities

        Returns:
            EvalReport: Pydantic Model with the resulting values of the comparison. The model has three attributes: 'overall' provides a value 
                        for the comparison of both models in total. 'relationships' provides a dict that has a comparison-value for each relationship
                        (the keys in this dict). Often the overall-value will be the result of an aggregation of the single relationship-values.
                        Depending on the implementation the dict will contain all relationships / predicates from both input TripleContainers or
                        only the relationships / predicates from tc1 (the true model). 'eval_name' provides the name of the evaluation technique used for the
                        associated results.
        '''
        # helper-function for creating a default empty graph
        def create_edgeless_digraph(entities: set[str]):
            '''
            Create a DiGraph instance with the given entities as nodes but no relationships
            '''
            graph: nx.DiGraph = nx.DiGraph()
            graph.add_nodes_from(entities)
            return graph

        all_predicates = tc1.get_model_predicates().union(tc2.get_model_predicates())
        rel_dict: dict[str, float] = {}
        for rel in all_predicates:
            # iterating over relationships and comparing associated graphs using similarity() -> needs to be implemented in subclasses
            # if a relationship is not present in one of the two triple containers, use an empty graph for this relationship
            # if the relationship is not present we can interprete this as an graph with the entities as nodes but no edges
            rel_dict[rel] = self.similarity(tc1.get_graph().get(rel, create_edgeless_digraph(tc1.get_model_entities())), tc2.get_graph().get(rel, create_edgeless_digraph(tc2.get_model_entities())))
        overall_value = self.aggregate(tc1, tc2, rel_dict)
        return EvalReport(eval_name=self.__class__.__name__, overall=overall_value, relationships=rel_dict)


class DeltaCon(GraphSimilarity):
    '''Implementation of the ModelComparison interface. Allows calculating the graph similarity metric DeltaCon via the compare_models() method.
    Uses the default calculation of an overall value (weighted sum based on amount of triples).
    Higher values of the compare_models() method indicate a greater similarity.
    This implementation of DeltaCon is strongly inspired by the implementation of DeltaCon in the netrd-package
    (https://github.com/netsiphd/netrd/blob/master/netrd/distance/deltacon.py) by Stefan McCabe.
    
    Reference:

        Koutra, Danai, Joshua T. Vogelstein, and Christos Faloutsos. 2013. “Deltacon: A
        Principled Massive-Graph Similarity Function.” In Proceedings of the 2013 SIAM
        International Conference on Data Mining, 162–70. Society for Industrial and
        Applied Mathematics. https://doi.org/10.1137/1.9781611972832.18.
    '''

    @override
    def similarity(self, g1: nx.DiGraph, g2: nx.DiGraph) -> float:
        '''Calculates the similarity between the graphs g1 and g2 using DeltaCon. This implementation is strongly inspired by the implementation
        of DeltaCon in the netrd-package (https://github.com/netsiphd/netrd/blob/master/netrd/distance/deltacon.py) by Stefan McCabe.

        Reference:

            Koutra, Danai, Joshua T. Vogelstein, and Christos Faloutsos. 2013. “Deltacon: A
            Principled Massive-Graph Similarity Function.” In Proceedings of the 2013 SIAM
            International Conference on Data Mining, 162–70. Society for Industrial and
            Applied Mathematics. https://doi.org/10.1137/1.9781611972832.18.

        This method is part of a Template Method. It is used in the compare_models skeleton-algorithm.

        Args:
            g1 (networkx.DiGraph): A directed graph. Often the graph-representation of some TripleContainer for one specific predicate.
            g2 (networkx.DiGraph): A directed graph. Often the graph-representation of some TripleContainer for one specific predicate.

        Returns:
            float: the DeltaCon-similarity between the directed graphs g1 and g2
        '''
        # enforce same nodes in both graphs for matrices of the same size
        g1, g2 = self.enforce_same_node_set(g1, g2)

        # sorted list of nodes is needed for coherent creation of adjacency matrices
        sorted_nodes = sorted(g1.nodes)

        # much of the following code is copied from netrd package (https://github.com/netsiphd/netrd/blob/master/netrd/distance/deltacon.py)
        # this follows the explanations in Koutra et al. 2013
        # calculating degree marix for graph 1
        A1 = nx.to_numpy_array(g1, nodelist=sorted_nodes)
        L1 = nx.laplacian_matrix(g1, nodelist=sorted_nodes).toarray()
        D1 = L1 + A1

        # calculating degree matrix for graph 2
        A2 = nx.to_numpy_array(g2, nodelist=sorted_nodes)
        L2 = nx.laplacian_matrix(g2, nodelist=sorted_nodes).toarray()
        D2 = L2 + A2

        # calculating epsilon like stated in Koutra et al. 2013 (table 1)
        # epsilon is a measure for the influence of neighboring nodes
        eps_1 = 1 / (1 + np.max(D1))
        eps_2 = 1 / (1 + np.max(D2))

        # fast belief propagation
        # using matrix inversion can be costly (there even exists a more efficient version of this algorithm)
        node_number = g1.number_of_nodes()
        S1 = np.linalg.inv(np.eye(node_number) + (eps_1**2) * D1 - eps_1 * A1)
        S2 = np.linalg.inv(np.eye(node_number) + (eps_2**2) * D2 - eps_2 * A2)

        # using root euclidean aka Matusita distance for actual distance calculation
        dist = np.sqrt(np.sum(np.square(np.sqrt(S1) - np.sqrt(S2))))

        # normalizing the distance to the [0,1] interval
        # this transformes the distance into a similarity measure
        # result will be a np.float64 dtype which is equivalent to python's standard float type
        return 1/(1+dist)


class EdgeCountDifference(GraphSimilarity):
    '''Implementation of the ModelComparison interface. Allows calculating the difference between the amount of edges
    via the compare_models() method. Overrides the default calculation of an overall value with summing up the count
    of edges from all graphs.
    Higher values of the compare_models() method indicate a lower similarity.
    '''

    @override
    def aggregate[T1: AbstractTriple, T2: AbstractTriple](self, tc1: TripleContainer[T1], tc2: TripleContainer[T2], similarities: dict[str, float]) -> float:
        '''Aggregates the similarities for different predicates / relationships into one number. This implementation overrides the default
        implementation in the superclass and simply adds all similarity values.

        This method is part of a Template Method.

        Args:
            tc1 (TripleContainer[AbstractTriple]):  First TripleContainer used for the calculation of the similarity-values in similarities.
            tc2 (TripleContainer[AbstractTriple]):  Second TripleContainer used for the calculation of the similarity-values in similarities.
            similarities (dict[str, float]):        similarities dictionary. Each key is a predicate / relationship from tc1 or tc2 (or both),
                                                    each value is the similarity value for the respective graphs of tc1 and tc2.

        Returns:
            (float): the aggregation of the similarities, providing an overall measure for the comparison of both TripleContainers.
        '''
        if len(similarities) == 0:
            # if the similarities dict is empty there are no relationships in either of the two input triplecontainers
            # i.e. the triple containers are equal because they do not have any triples and therefore represent the same model
            # equal models get the value 0 for this comparison method
            return 0
        return sum(similarities.values())

    @override
    def similarity(self, g1: nx.DiGraph, g2: nx.DiGraph) -> float:
        '''Calculates the similarity between the graphs g1 and g2 using the difference of the number of edges.

        This method is part of a Template Method. It is used in the compare_models skeleton-algorithm.

        Args:
            g1 (networkx.DiGraph): A directed graph. Often the graph-representation of some TripleContainer for one specific predicate.
            g2 (networkx.DiGraph): A directed graph. Often the graph-representation of some TripleContainer for one specific predicate.

        Returns:
            float: the absolute difference in edge-count between both the directed graphs g1 and g2.
        '''
        return abs(g1.number_of_edges() - g2.number_of_edges())


class Jaccard(GraphSimilarity):
    '''Implementation of the ModelComparison interface. Allows calculating the Jaccard-Similarity via the compare_models() method.
    Uses the default calculation of an overall value (weighted sum based on amount of triples).
    Higher values of the compare_models() method indicate a greater similarity.
    '''

    @override
    def similarity(self, g1: nx.DiGraph, g2: nx.DiGraph) -> float:
        '''Calculates the similarity between the graphs g1 and g2 using Jaccard Similarity which is the ratio between the cardinality
        of intersection and the cardinality of union of the graphs' edge-sets.

        This method is part of a Template Method. It is used in the compare_models skeleton-algorithm.

        Args:
            g1 (networkx.DiGraph): A directed graph. Often the graph-representation of some TripleContainer for one specific predicate.
            g2 (networkx.DiGraph): A directed graph. Often the graph-representation of some TripleContainer for one specific predicate.

        Returns:
            float: the Jaccard-similarity between the directed graphs g1 and g2
        '''
        g1_edges = set(g1.edges)
        g2_edges = set(g2.edges)
        return len(g1_edges.intersection(g2_edges))/len(g1_edges.union(g2_edges))


class Euclidean(GraphSimilarity):
    '''Implementation of the ModelComparison interface. Allows calculating graph similarity values based on the euclidean distance of
    the adjacency matrices via the compare_models() method.
    Uses the default calculation of an overall value (weighted sum based on amount of triples).
    Higher values of the compare_models() method indicate a greater similarity.
    '''

    @override
    def similarity(self, g1: nx.DiGraph, g2: nx.DiGraph) -> float:
        '''Calculates the similarity between the graphs g1 and g2 using the Euclidean distance between the adjacency matrices.

        This method is part of a Template Method. It is used in the compare_models skeleton-algorithm.

        Args:
            g1 (networkx.DiGraph): A directed graph. Often the graph-representation of some TripleContainer for one specific predicate.
            g2 (networkx.DiGraph): A directed graph. Often the graph-representation of some TripleContainer for one specific predicate.

        Returns:
            float: the euclidean distance similarity between the directed graphs g1 and g2
        '''
        # enforce same nodes in both graphs for matrices of the same size
        g1, g2 = self.enforce_same_node_set(g1, g2)

        # sorted list of nodes is needed for coherent creation of adjacency matrices
        sorted_nodes = sorted(g1.nodes)
        A1 = nx.to_numpy_array(g1, nodelist=sorted_nodes)
        A2 = nx.to_numpy_array(g2, nodelist=sorted_nodes)

        return 1/(1 + np.sqrt(np.sum(np.square(A1-A2))))

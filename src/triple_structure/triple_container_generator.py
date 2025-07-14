from collections.abc import Callable
from typing import Any, override

from src.triple_structure.interfaces import TripleContainerGenerator, AbstractTriple
from src.triple_structure.triple import Triple
from src.triple_structure.triple_list import TripleList

import pandas as pd
import geopandas as geopd

class TripleListDfGenerator(TripleContainerGenerator[geopd.GeoDataFrame, Triple]):
    '''
    Implementation of the TripleContainerGenerator interface. Allows creating a TripleList
    with basic Triples from a geopandas Geodataframe. Therefore, one has to provide the
    column names of the geometry column and the names column when initialising.
    '''

    def __init__(self, name_col: str, geom_col: str = 'geometry'):
        '''
        Implementation of the TripleContainerGenerator interface. Allows creating a TripleList
        with basic Triples from a geopandas Geodataframe. Therefore, one has to provide the
        column names of the geometry column and the names column when initialising.

        Args:
            geom_col (str): name of the column in the geodataframe that provides the geometries. Default: 'geometry'
            name_col (str): name of the column in the geodataframe that provides the names of the entities
        '''
        self._geom_col = geom_col
        self._name_col = name_col

    @override
    def create_triple_container(self, entities: geopd.GeoDataFrame, relationships: list[Callable]) -> TripleList[Triple]:
        '''
        Creates a TripleList with basic Triples using geodata in a geopandas GeoDataFrame.

        Args:
            entities(GeoDataFrame): A GeoDataFrame holding the spatial entities to use. This GeoDataFrame should also
                                    have a column with the names of the entities and a column with the geometries. The
                                    names of these columns should correspond to the values of the _geom_col and _name_col
                                    attributes of this object.
            relationships(list[Callable]):  A list of functions. Each function represents one relationship and should
                                            indicate (e.g. with boolean output) if the relationship is valid for two
                                            entities. These functions must be Methods of the geopandas.GeoSeries
                                            class which implement a spatial relationship (e.g. geopandas.GeoSeries.disjoint)
        
        Returns:
            TripleList[Triple]: A TripleList with the resulting triples.
        '''
        def relationship_at_row(row: pd.Series, relationship: Callable) -> pd.Series:
            # helper function used with apply (for each row)
            # this function provides all the relationship booleans for one row with all other rows
            return relationship(entities.loc[:, self._geom_col], row[self._geom_col])

        def triple_list_at_column(col: pd.Series, relationship: Callable) -> list[Triple]:
            # helper function used with apply (for each column)
            # creates a TripleList containing all Triples based on which entries of the column are
            # true or false
        
            # getting names of object-entities based on booleans of spatial relationship
            entity_names = entities[self._name_col][col].to_numpy()
            # creating list of triples for this entity
            triple_list =  []
            for entity in entity_names:
                triple_list.append(Triple(subject= entities.at[col.name, self._name_col], predicate=relationship.__name__, object=entity))
            return triple_list

        # list will hold all triples and passed to the TripleList constructor
        out_triple_list: list[Triple] = []
        for relationship in relationships:
            # pairwise calculate relationship between entities
            # results in a df which compares each entitiy with each other entitiy
            # the df has the following structure for the resulting triple: rows are objects and columns are subjects
            # this is due how the geopandas functions and the apply function work together here
            relationship_df = entities.apply(relationship_at_row, axis=1, args=(relationship,))

            # creating a TripleList from the boolean df
            triple_series = relationship_df.apply(triple_list_at_column, axis=0, args=(relationship,)) # type: ignore
            # out_triple_list.extend(triple_series.iloc[0])
            for triple_list in triple_series.array:
                out_triple_list.extend(triple_list)

        return TripleList[Triple](triples=out_triple_list)


class TripleListDummyGenerator(TripleContainerGenerator[Any, Triple]):
    '''
    Implementation of the TripleContainerGenerator interface. Provides a dummy triple list, which
    dan be used for testing purposes or other
    '''

    @override
    def create_triple_container(self, entities: Any, relationships: list[Callable]) -> TripleList[Triple]:
        '''
        Creates a dummy TripleList with basic Triples. Parameters are not used in this implementation. The returned
        TripleList is always the same TripleList (but not the same object).

        Returns:
            TripleList[Triple]: A dummy TripleList with some predefined relationships.
        '''
        triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
        triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
        triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
        triple4 = Triple(subject='Elbe', predicate='crosses', object='Dresden')
        triple5 = Triple(subject='Elbe', predicate='crosses', object='Germany')
        triple6 = Triple(subject='Germany', predicate='contains', object='Berlin')
        triple7 = Triple(subject='Germany', predicate='contains', object='Dresden')
        triple8 = Triple(subject='Berlin', predicate='touches', object='Brandenburg')
        triple9 = Triple(subject='Brandenburg', predicate='touches', object='Berlin')
        return TripleList[Triple](triples=[triple1, triple2, triple3, triple4, triple5, triple6, triple7, triple8, triple9])


class TripleListStringGenerator(TripleContainerGenerator[list[str], Triple]):
    '''
    Implementation of the TripleContainerGenerator interface. Can be used to create a TripleList
    from a list of entity names as strings.
    '''

    @override
    def create_triple_container(self, entities: list[str], relationships: list[Callable]) -> TripleList[Triple]:
        '''
        Creates a TripleList from the given list of entity names. The provided relationship-functions must return True
        or False for each possible pair of Entities.

        Args:
            entities (list[str]):   Names of entities. These names must be handled by the given functions.
            relationships(list[Callable]):  A list of functions. Each function represents one relationship and
                                            should indicate if the relationship is valid for two entities via a boolean.

        Returns:
            TripleList[Triple]: A TripleList with the resulting triples.
        '''
        triples: list[Triple] = []
        for relationship in relationships:
            for subject in entities:
                for object in entities:
                    if relationship(subject, object):
                        triples.append(Triple(subject=subject, predicate=relationship.__name__, object=object))
        return TripleList[Triple](triples=triples)


class TripleListSetGenerator(TripleContainerGenerator[set[AbstractTriple], Triple]):
    '''
    Implementation of the TripleContainerGenerator interface. Can be used to create a TripleList
    from a set of Triple objects. This class is a simple wrapper of the TripleList constructor.
    '''

    @override
    def create_triple_container(self, entities: set[AbstractTriple], relationships: list[Callable]) -> TripleList[Triple]:
        '''
        Creates a TripleList from the given set of Triple objects. No relationship functions are needed here since all
        triples from the given set are taken for the new TripleList. This method can be used in combination with the
        get_triples-methods of the TripleContainer interface.

        Args:
            entities (set[AbstractTriple]): Triples to use for the new TripleList. The resulting TripleList will only
                                            receive the basic triples from the given Triples. Additional attributes like
                                            Booleans are ommited.
            relationships(list[Callable]):  A list of functions. This parameter is not used in this implementation.
                                            Provided functions will be ignored

        Returns:
            TripleList[Triple]: A TripleList with the basic triples of the triples in the given set.
        '''
        actual_triples = [Triple(subject=triple.get_subject(), predicate=triple.get_predicate(), object=triple.get_object()) for triple in entities]
        return TripleList[Triple](triples=actual_triples)

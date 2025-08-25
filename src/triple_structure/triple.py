from typing import override
from pydantic import Field

from src.triple_structure.interfaces import AbstractTriple


class Triple(AbstractTriple):
    '''Basic geospatial relationship triple. Subject and object are geospatial entities. Predicate is a topological relationship.'''

    subject: str = Field(frozen=True, title='Subject', description='Subject of the triple. Name of a geospatial entity.')
    predicate: str = Field(frozen=True, title='Predicate', description='Predicate of the triple. Name of a topological relationship.')
    object: str = Field(frozen=True, title='Object', description='Object of the triple. Name of a geospatial entity.')

    @override
    def get_basic_triple(self) -> 'Triple':
        '''
        Provides a basic triple representation. This is useful if one uses triple classes that add data like booleans or notes.

        Returns:
            Triple: The object itself, since this is a basic triple implementation.
        '''
        return self

    @override
    def part_of_model(self) -> bool:
        '''
        Returns if this triple is seen as a part of its model. A triple can be part of a TripleContainer without beeing part of the
        model represented by this container. For example, this could be indicated by an additional boolean attribute.

        Returns:
            bool: True since this basic triple implementation is always seen as a part of the model.
        '''
        return True

    @override
    def get_subject(self) -> str:
        '''
        Return the subject of the triple as a string.

        Returns:
            str: the subject
        '''
        return self.subject

    @override
    def get_predicate(self) -> str:
        '''
        Return the predicate of the triple as a string.

        Returns:
            str: the predicate
        '''
        return self.predicate

    @override
    def get_object(self) -> str:
        '''
        Return the object of the triple as a string.

        Returns:
            str: the object
        '''
        return self.object


class BoolTriple(AbstractTriple):
    '''Geospatial relationship triple with additional boolean indicating if the triple is seen as a true triple or not, i.e. if it is seen as beeing part of a model or not.'''

    triple: Triple = Field(frozen=True, title='Triple', description='Triple with subject, predicate, object.')
    truthful: bool = Field(frozen=True, title='Truthful', description='Whether the associated triple is correct or not.')

    @override
    def get_basic_triple(self) -> 'Triple':
        '''
        Provides a basic triple representation. This is useful if one uses triple classes that add data like booleans or notes.

        Returns:
            Triple: The basic triple without a boolean.
        '''
        return self.triple

    @override
    def part_of_model(self) -> bool:
        '''
        Returns if this triple is seen as a part of its model. A triple can be part of a TripleContainer without beeing part of the
        model represented by this container. For example, this could be indicated by an additional boolean attribute.

        Returns:
            bool: True if the triple is part of the model, else: False
        '''
        return self.truthful

    @override
    def get_subject(self) -> str:
        '''
        Return the subject of the nested triple as a string.

        Returns:
            str: the subject
        '''
        return self.triple.get_subject()

    @override
    def get_predicate(self) -> str:
        '''
        Return the predicate of the nested triple as a string.

        Returns:
            str: the predicate
        '''
        return self.triple.get_predicate()

    @override
    def get_object(self) -> str:
        '''
        Return the object of the nested triple as a string.

        Returns:
            str: the object
        '''
        return self.triple.get_object()

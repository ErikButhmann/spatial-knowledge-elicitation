from abc import ABC, abstractmethod
from typing import Self

class serializable(ABC):
    '''Allows an Object to write itself to file and to load a new instance of the class from such a file.
    '''

    @abstractmethod
    def save(self, filepath: str) -> None:
        '''Save the Object as a json file.

        Args:
            filepath (str): path to the file to save the Object.
        '''
        ...

    @classmethod
    @abstractmethod
    def load(cls, filepath: str) -> Self:
        '''Load an Object from a (json) file.

        Args:
            filepath (str): path to the file to load the Object from.

        Returns:
            serializable: a new instance of a class that implements the serializable interface.
        '''
        ...

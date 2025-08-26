from abc import ABC, abstractmethod

from src.serialization.result_serialization import TokenUsage
from src.triple_structure.interfaces import TripleContainer, AbstractTriple
from src.prompts.interfaces import Prompt

class LlmConnector(ABC):
    '''
    Interface for the connection with an LLM. Implementations of this interface should allow to
    prompt a specific model using a specific prompt. This can be achieved by using APIs for example.
    '''

    @abstractmethod
    def prompt_llm(self, model: str, prompt: Prompt) -> tuple[TripleContainer[AbstractTriple], TokenUsage]:
        # maybe we have to use a generic return type instead of the TripleContainer interface -> check if implementation works
        '''
        Prompt an LLM specified by 'model' using the prompt specified by 'prompt'. If the model is able to provide
        structured output this will result in an object of a TripleContainer implementation.

        Args:
            model(str):     name of the LLM to use
            prompt(Prompt): prompt which will be used in the request

        Returns:
            tuple[TripleContainer[AbstractTriple], TokenUsage]: tuple with the parsed response of the LLM (first entry
                                                                of the tuple) and information about the LLM's token usage
                                                                (second entry of the tuple).
        '''
        ...

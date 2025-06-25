from abc import ABC, abstractmethod
from openai.types.chat import ChatCompletionMessageParam

class Prompt(ABC):
    '''
    Interface for prompt creation.
    '''

    @abstractmethod
    def get_prompt_message(self) -> list[ChatCompletionMessageParam]:
        '''
        Should return a ChatCompletionMessageParam-object that can be used to prompt an llm using openai's chat completion api.

        Returns:
            list[ChatCompletionMessageParam]: object with prompt-instructions for an llm
        '''
        ...

from abc import ABC, abstractmethod
from typing import override

from openai.types.chat import ChatCompletionMessageParam

from src.prompts.interfaces import Prompt
from src.triple_structure.interfaces import TripleContainer, AbstractTriple

class BasePrompt(Prompt, ABC):
    '''
    Abstract prompt class providing shared logic for prompt creation (template method).
    Needs to be initialised with a ground truth model which will be used to create prompts.
    '''

    def __init__(self, ground_truth: TripleContainer[AbstractTriple]) -> None:
        self.ground_truth = ground_truth
        self._prompt_message: list[ChatCompletionMessageParam] = []

    @override
    def get_prompt_message(self) -> list[ChatCompletionMessageParam]:
        '''
        Returns a ChatCompletionMessageParam-object that can be used to prompt an llm using openai's chat completion api.

        Returns:
            list[ChatCompletionMessageParam]: object with prompt-instructions for an llm
        '''
        if len(self._prompt_message) == 0:
            self._prompt_message = [
                                    {
                                        "role": "system",
                                        "content": self.get_sys_content()
                                    },
                                    {
                                        "role": "user",
                                        "content": self.get_user_content()
                                    }
                                ]
            return self._prompt_message
        else:
            return self._prompt_message

    @abstractmethod
    def get_sys_content(self) -> str:
        '''
        Returns the system-part of the prompt which gives general instructions.

        Returns:
            str: system prompt
        '''
        ...

    @abstractmethod
    def get_user_content(self) -> str:
        '''
        Returns the user-part of the prompt which prompts for specific things.

        Returns:
            str: user prompt
        '''
        ...

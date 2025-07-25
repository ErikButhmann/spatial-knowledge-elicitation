import os
from typing import override

from openai import OpenAI
from dotenv import load_dotenv

from src.llm_connector.interfaces import LlmConnector
from src.prompts.interfaces import Prompt
from src.prompts.bool_prompt import BoolPrompt
from src.triple_structure.interfaces import AbstractTriple, TripleContainer
from src.triple_structure.triple_list import TripleList
from src.triple_structure.triple import Triple, BoolTriple
from src.triple_structure.triple_container_generator import TripleListSetGenerator

class LlmApi(LlmConnector):
    '''
    Implementation of the LLMConnector-interface. Allows to request LLM-responses from APIs using the openai api standard.
    This class uses the openai-package to reach the openai api and the saia api. A .env-file in the root directory
    is required that provides the api-keys for openai and saia as variables (OPENAI_API_KEY and SAIA_API_KEY).
    '''

    def __init__(self) -> None:
        # create clients for different endpoints if they do not already exist
        # load environment variables (api keys)
        load_dotenv()
        self._client_openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self._client_saia = OpenAI(api_key=os.getenv("SAIA_API_KEY"), base_url = "https://chat-ai.academiccloud.de/v1")

    @override
    def prompt_llm(self, model: str, prompt: Prompt) -> TripleList[AbstractTriple]:
        '''
        Prompt an LLM specified by 'model' using the prompt specified by 'prompt'. If the model is able to provide
        structured output this will result in an object of a TripleContainer implementation.

        Args:
            model(str):     name of the LLM to use. Must be a valid model name for the openai or saia api. If the name
                            starts with 'gpt' the method will use the openai api otherwise it will try to use the saia api.
            prompt(Prompt): prompt which will be used in the request

        Returns:
            TripleContainer[AbstractTriple]:    the response of the LLM. Depending on the prompt type the specific implementation
                                                of TripleContainer can vary. For example for the BoolPrompt this method will return
                                                an object of type TripleList[BoolTriple]
        '''
        # helper function to avoid clustered if-conditions with many api-calls
        def output_format(prompt: Prompt) -> type[TripleList[BoolTriple]] | type[TripleList[Triple]]:
            '''
            Checks whether prompt is a BoolPrompt or not and returns the correct output structure.
            '''
            if type(prompt) == BoolPrompt:
                return TripleList[BoolTriple]
            else:
                return TripleList[Triple]

        if model.startswith('gpt'):
            response = self._client_openai.beta.chat.completions.parse(
                            model=model,
                            messages=prompt.get_prompt_message(),
                            response_format=output_format(prompt),
                            temperature=0
                        )
        else:
            response = self._client_saia.beta.chat.completions.parse(
                            model=model,
                            messages=prompt.get_prompt_message(),
                            response_format=output_format(prompt),
                            temperature=0
                        )
        if len(response.choices) == 1:
            return response.choices[0].message.parsed # type: ignore
        else:
            print('Returned Chat Completions array does not contain exactly one item!')
            triple_set = set()
            for i in range(len(response.choices)):
                triple_set.update(response.choices[i].message.parsed.get_model_triples()) # type: ignore
            generator = TripleListSetGenerator()
            out_triple_list: TripleList[Triple] = generator.create_triple_container(triple_set, relationships=[])
            return out_triple_list # type: ignore

import os
from typing import override

from openai import OpenAI
from google import genai
from google.genai import types
from langchain_anthropic.chat_models import ChatAnthropic
from dotenv import load_dotenv

from src.llm_connector.interfaces import LlmConnector
from src.prompts.interfaces import Prompt
from src.triple_structure.interfaces import AbstractTriple
from src.triple_structure.triple_list import TripleList
from src.triple_structure.triple import Triple
from src.triple_structure.triple_container_generator import TripleListSetGenerator
from src.serialization.result_serialization import TokenUsage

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
        self._client_google = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    @override
    def prompt_llm(self, model: str, prompt: Prompt) -> tuple[TripleList[AbstractTriple], TokenUsage]:
        '''
        Prompt an LLM specified by 'model' using the prompt specified by 'prompt'. If the model is able to provide
        structured output this will result in TripleList.

        Args:
            model(str):     name of the LLM to use. Must be a valid model name for the openai or saia api. If the name
                            starts with 'gpt' the method will use the openai api otherwise it will try to use the saia api.
            prompt(Prompt): prompt which will be used in the request

        Returns:
            TripleList[Triple]: the response of the LLM. For this implementation it is a TripleList with Triples.
        '''

        ##### OPENAI #####
        if model.startswith('gpt'):
            # openai gpt api
            if model.startswith('gpt-5'):
                # gpt 5 uses responses api
                if model.endswith('nt'):
                    # 'nt' stands for 'no-thinking'
                    # no thinking is not possible with gpt5 but we can put it at a minimum
                    response = self._client_openai.responses.parse(
                        model=model[:-3], # need truncation of string since no-thinking is an internal name, unknown to the api
                        instructions=str(prompt.get_prompt_message()[0]["content"]), #type:ignore
                        input=str(prompt.get_prompt_message()[1]["content"]), #type:ignore
                        text_format=TripleList[Triple],
                        reasoning={"effort": "minimal"}
                    )
                else:
                    response = self._client_openai.responses.parse(
                        model=model,
                        instructions=str(prompt.get_prompt_message()[0]["content"]), #type:ignore
                        input=str(prompt.get_prompt_message()[1]["content"]), #type:ignore
                        text_format=TripleList[Triple],
                        reasoning={"effort": "low"}
                    )

                # since gpt 5 uses the responses api, we cannot fall back to the data gathering from the
                # ChatCompletions object below. We have to deal with the responses object here
                # gathering token usage for apis and models using chat completions
                token_usage = TokenUsage(input_tokens=response.usage.input_tokens, # type: ignore
                                        output_tokens=response.usage.output_tokens, # type: ignore
                                        all_tokens=response.usage.total_tokens) # type: ignore

                # printing the token usage
                print('Input Tokens: ' + str(token_usage.input_tokens))
                print('Output Tokens: ' + str(token_usage.output_tokens))
                print('Total Tokens: ' + str(token_usage.all_tokens))

                return (response.output_parsed, token_usage)

            else:
                response = self._client_openai.beta.chat.completions.parse(
                                    model=model,
                                    messages=prompt.get_prompt_message(),
                                    response_format=TripleList[Triple],
                                    temperature=0
                                )


        ##### GOOGLE #####
        elif model.startswith('gemini'):
            # google gemini api
            if model.endswith('nt'):
                # 'nt' stands for 'no-thinking'
                temp_response = self._client_google.models.generate_content(
                                model=model[:-3], # need truncation of string since no-thinking is an internal name, unknown to the api
                                contents=str(prompt.get_prompt_message()[1]["content"]),  # type: ignore
                                config=types.GenerateContentConfig(
                                    system_instruction = str(prompt.get_prompt_message()[0]["content"]),  # type: ignore
                                    response_mime_type = "application/json",
                                    response_schema = TripleList[Triple],
                                    temperature=0,
                                    thinking_config=types.ThinkingConfig(thinking_budget=0) # disabling thinking
                                )
                            )
            else:
                temp_response = self._client_google.models.generate_content(
                                model=model, # need truncation of string since no-thinking is an internal name, unknown to the api
                                contents= prompt.get_prompt_message()[1]["content"], # type: ignore
                                config=types.GenerateContentConfig(
                                    system_instruction = prompt.get_prompt_message()[0]["content"], # type: ignore
                                    response_mime_type = "application/json",
                                    response_schema = TripleList[Triple],
                                    temperature=0,
                                    thinking_config=types.ThinkingConfig(thinking_budget=1024) # 1024 corresponds to openai's 'low' setting
                                )
                            )
            # gathering token usage
            token_usage = TokenUsage(input_tokens=temp_response.usage_metadata.prompt_token_count, # type: ignore
                                     output_tokens=temp_response.usage_metadata.candidates_token_count, # type: ignore
                                     all_tokens=temp_response.usage_metadata.total_token_count) # type: ignore
            # printing the token usage
            print('Prompt (Input) Tokens: ' + str(token_usage.input_tokens))
            print('Candidate (Output) Tokens: ' + str(token_usage.output_tokens))
            print('Thinking (Reasoning) Tokens: ' + str(temp_response.usage_metadata.thoughts_token_count)) # type: ignore
            print('Total Tokens: ' + str(token_usage.all_tokens))
            # returning google results here to prevent execution of openai specific code at the end of this class
            # google's sdk supresses pydantics validation errors, therefore the return value could possibly be empty
            return (temp_response.parsed, token_usage)


        ##### ANTHROPIC #####
        elif model.startswith('claude'):
            # anthropic using langchain
            claude_llm = ChatAnthropic(model_name=model, temperature=0, api_key=os.getenv("ANTHROPIC_API_KEY"), max_tokens=40000) #type: ignore
            # use include raw to be able to track token usage.
            structured_claude = claude_llm.with_structured_output(schema=TripleList[Triple], include_raw=True)
            response = structured_claude.invoke(prompt.get_prompt_message()) #type: ignore

            # gathering token usage
            # The response will be a dict which structure is explained here:
            # https://python.langchain.com/api_reference/anthropic/chat_models/langchain_anthropic.chat_models.ChatAnthropic.html#langchain_anthropic.chat_models.ChatAnthropic.with_structured_output
            token_usage = TokenUsage(input_tokens=response['raw'].usage_metadata['input_tokens'], # type: ignore
                                     output_tokens=response['raw'].usage_metadata['output_tokens'], # type: ignore
                                     all_tokens=response['raw'].usage_metadata['total_tokens']) # type: ignore
            # printing the token usage
            print('Input Tokens: ' + str(token_usage.input_tokens)) # type: ignore
            print('Output Tokens: ' + str(token_usage.output_tokens)) # type: ignore
            print('Total Tokens: ' + str(token_usage.all_tokens)) # type: ignore
            return (response['parsed'], token_usage)


        ##### SAIA #####
        else:
            # saia api
            if model.startswith('qwen'):
                # use other temperature setting for qwen as recommended by https://docs.hpc.gwdg.de/services/chat-ai/models/index.html
                response = self._client_saia.beta.chat.completions.parse(
                            model=model,
                            messages=prompt.get_prompt_message(),
                            response_format=TripleList[Triple],
                            temperature=0.6
                        )
            else:
                response = self._client_saia.beta.chat.completions.parse(
                            model=model,
                            messages=prompt.get_prompt_message(),
                            response_format=TripleList[Triple],
                            temperature=0
                        )


        # gathering token usage for apis and models using chat completions
        token_usage = TokenUsage(input_tokens=response.usage.prompt_tokens, # type: ignore
                                output_tokens=response.usage.completion_tokens, # type: ignore
                                all_tokens=response.usage.total_tokens) # type: ignore

        # printing the token usage
        print('Prompt (Input) Tokens: ' + str(token_usage.input_tokens))
        print('Completion (Output) Tokens: ' + str(token_usage.output_tokens))
        print('Total Tokens: ' + str(token_usage.all_tokens))

        # checking if openai style responses are longer than expected
        if len(response.choices) == 1:
            return (response.choices[0].message.parsed, token_usage)
        else:
            print('Returned Chat Completions array does not contain exactly one item!')
            triple_set: set[AbstractTriple] = set()
            for i in range(len(response.choices)):
                triple_set.update(response.choices[i].message.parsed.get_model_triples()) # type: ignore
            generator = TripleListSetGenerator()
            out_triple_list: TripleList[Triple] = generator.create_triple_container(triple_set, relationships=[])
            return (out_triple_list, token_usage)

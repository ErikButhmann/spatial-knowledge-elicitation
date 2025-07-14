from typing import override
from src.prompts.base_prompt import BasePrompt
from src.prompts.prompt_templates import PROMPT_TEMPLATES

class BoolPrompt(BasePrompt):
    '''
    Implementation of the abstract BasePrompt class. Provides a prompt that asks
    the LLM to decide whether the provided triples are true.
    This class is part of a TemplateMethod pattern.
    '''

    @override
    def get_sys_content(self) -> str:
        '''
        Returns the system-part of the prompt which gives general instructions.
        In this prompt type the llm is asked to decide whether triples provided by the user are true.

        Returns:
            str: system prompt
        '''
        return PROMPT_TEMPLATES['bool']['sys']

    @override
    def get_user_content(self) -> str:
        '''
        Returns the user-part of the prompt which prompts for specific things.
        For this prompt type the user provides a list of triples which could be true or false.

        Returns:
            str: user prompt
        '''
        entities = self.ground_truth.get_model_entities()
        relationships = self.ground_truth.get_model_predicates()
        prompt_strings = set()
        for subject in entities:
            for object in entities - {subject}:
                for relationship in relationships:
                    prompt_strings.add('('+ subject + ', ' + relationship + ', ' + object + ')')
        return ', '.join(prompt_strings)

    
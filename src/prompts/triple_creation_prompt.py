from typing import override
from src.prompts.base_prompt import BasePrompt
from src.prompts.prompt_templates import PROMPT_TEMPLATES

class TripleCreationPrompt(BasePrompt):
    '''
    Implementation of the abstract BasePrompt class. Provides a prompt that tells the LLM to create triples from
    a set of predicates and a set of entitites. This class is part of a TemplateMethod pattern.
    '''

    @override
    def get_sys_content(self) -> str:
        '''
        Returns the system-part of the prompt which gives general instructions.
        In this prompt type the llm is asked to build correct triples from the
        entities and relationships provided by the user.

        Returns:
            str: system prompt
        '''
        return PROMPT_TEMPLATES['triple_creation']['sys']

    @override
    def get_user_content(self) -> str:
        '''
        Returns the user-part of the prompt which prompts for specific things.
        For this prompt type the user provides lists of entity names and relationship names.

        Returns:
            str: user prompt
        '''
        return 'Entities: ' + ', '.join(sorted(self.ground_truth.get_model_entities())) + '. Relationships: ' + ', '.join(sorted(self.ground_truth.get_model_predicates())) + '.'

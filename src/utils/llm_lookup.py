# lookup-table for llm-names
# each llm has a name which is used to identify the model for the api, a name which specifies the detailed model name
# and a name which is shorter and easier to read and can be used as a label in figures and tables
LLM_LOOKUP = {
    'claude-sonnet-4': {
        'api_name': 'claude-sonnet-4-20250514',
        'concrete_model_name': 'claude-sonnet-4-20250514',
        'label_name': 'Claude Sonnet 4'
    },
    'deepseek-r1': {
        'api_name': 'deepseek-r1',
        'concrete_model_name': 'DeepSeek-R1-0528',
        'label_name': 'DeepSeek R1'
    },
    'gemini-2.5-flash': {
        'api_name': 'gemini-2.5-flash',
        'concrete_model_name': 'gemini-2.5-flash',
        'label_name': 'Gemini 2.5-flash'
    },
    'gemini-2.5-flash-nt': {
        'api_name': 'gemini-2.5-flash-nt',
        'concrete_model_name': 'gemini-2.5-flash',
        'label_name': 'Gemini 2.5-flash NT'
    },
    'gemma-3-27b-it': {
        'api_name': 'gemma-3-27b-it',
        'concrete_model_name': 'gemma-3-27b-it',
        'label_name': 'Gemma 3 27b Instruct'
    },
    'gpt-4.1-mini': {
        'api_name': 'gpt-4.1-mini-2025-04-14',
        'concrete_model_name': 'gpt-4.1-mini-2025-04-14',
        'label_name': 'Gpt 4.1-mini'
    },
    'gpt-5-mini': {
        'api_name': 'gpt-5-mini-2025-08-07',
        'concrete_model_name': 'gpt-5-mini-2025-08-07',
        'label_name': 'Gpt 5-mini'
    },
    'gpt-5-mini-nt': {
        'api_name': 'gpt-5-mini-2025-08-07-nt',
        'concrete_model_name': 'gpt-5-mini-2025-08-07',
        'label_name': 'Gpt 5-mini NT'
    },
    'qwen3-235b-a22b': {
        'api_name': 'qwen3-235b-a22b',
        'concrete_model_name': 'Qwen3-235B-A22B-Thinking-2507',
        'label_name': 'Qwen3 235b a22b'
    }
}
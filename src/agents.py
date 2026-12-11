import json
from pathlib import Path

import matplotlib
from dotenv import load_dotenv
from smolagents import CodeAgent, InferenceClientModel

from data import load_data
from tools import describe_dataset

matplotlib.use('Agg')

# Project root = parent of the src/ folder this file lives in
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / 'data'

load_dotenv(PROJECT_ROOT / '.env.local')  # your HF_TOKEN lives here

# params
model = 'Qwen/Qwen2.5-Coder-32B-Instruct'
features_path = DATA_DIR / 'Features data set.csv'
sales_path = DATA_DIR / 'sales data-set.csv'
stores_path = DATA_DIR / 'stores data-set.csv'


# Code agent
code_agent = CodeAgent(
    model=InferenceClientModel(model, flatten_messages_as_text=True),
    tools=[describe_dataset],
    additional_authorized_imports=[
        'datetime',
        'pandas',
        'numpy',
        'matplotlib',
        'matplotlib.pyplot',
    ],
    name='code_agent',
)

data = load_data(features_path, sales_path, stores_path)

questions = [
    'Which store type has the highest average weekly sales?',
    'How much do sales increase in holiday weeks versus non-holiday weeks?',
    'Which 5 departments have the most volatile weekly sales?',
    'Do weeks with any active markdown have higher sales than weeks without?',
    f'Plot total weekly sales for one store and save the figure to {PROJECT_ROOT}/outputs',
]

LOGS_DIR = PROJECT_ROOT / 'logs'
LOGS_DIR.mkdir(exist_ok=True)


def ask(agent, question: str, index: int):
    """Run one question on a fresh memory and save its step-by-step log as JSON."""
    answer = agent.run(question, additional_args={'data': data}, reset=True)

    log = {
        'question': question,
        'final_answer': answer,
        # One dict per step: model output, code run, observations, errors, timing, token usage
        'steps': agent.memory.get_full_steps(),
    }
    log_path = LOGS_DIR / f'question_{index:02d}_{agent.name}.json'
    log_path.write_text(json.dumps(log, indent=2, default=str))
    print(f'Saved log to {log_path}')
    return answer


for i, question in enumerate(questions, start=1):
    ask(code_agent, question, i)

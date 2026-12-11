import json
from pathlib import Path

from dotenv import load_dotenv
from smolagents import InferenceClientModel, ToolCallingAgent

from data import load_data
from tools import make_tools

# Project root = parent of the src/ folder this file lives in
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / 'data'

load_dotenv(PROJECT_ROOT / '.env.local')  # your HF_TOKEN lives here

# params
model = 'meta-llama/Llama-3.3-70B-Instruct'
features_path = DATA_DIR / 'Features data set.csv'
sales_path = DATA_DIR / 'sales data-set.csv'
stores_path = DATA_DIR / 'stores data-set.csv'


data = load_data(features_path, sales_path, stores_path)

# Tool-calling agent: the tools already hold `data`, so the model only passes column names
toolcalling_agent = ToolCallingAgent(
    model=InferenceClientModel(model),
    tools=make_tools(data),
    name='toolcalling_agent',
)

questions = [
    'How much do sales increase in holiday weeks versus non-holiday weeks?',
    'Do weeks with any active markdown have higher sales than weeks without?',
]

LOGS_DIR = PROJECT_ROOT / 'logs'
LOGS_DIR.mkdir(exist_ok=True)


def ask(agent, question: str, index: int):
    """Run one question on a fresh memory and save its step-by-step log as JSON."""
    answer = agent.run(question, reset=True)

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
    ask(toolcalling_agent, question, i)

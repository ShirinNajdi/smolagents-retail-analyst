# Assignment: Retail Sales Analyst Agent (smolagents)

A small project to consolidate the smolagents unit of the Hugging Face Agents Course.
You build an agent that answers questions about retail sales and markdown (discount) data by writing and running pandas code.

**Estimated time:** 3-5 hours
**Dataset:** Kaggle, "Retail Data Analytics", historical weekly sales for 45 stores, with markdown (promotion) and macro-economic features.

---

## 1. Learning goals

After this assignment you should be able to explain, and show in code:

1. How a `CodeAgent` works (it writes Python as its action) and when to prefer a `ToolCallingAgent`.
2. How to define a custom tool with `@tool` (type hints and docstring matter, because the LLM reads them).
3. How to control what generated code may import and access (`additional_authorized_imports`).
4. How to compose agents: a manager agent that delegates to a managed agent.
5. How to pass data into an agent without pasting it into the prompt (`additional_args`).
6. How to configure a model through `InferenceClientModel` and a Hugging Face token without leaking the key.

---

## 2. Setup

1. Create a Kaggle account and download the dataset from `kaggle.com/datasets/manjeetsingh/retaildataset`.
   Expected files (verify after download): a stores file, a sales file, and a features file.
2. Put the CSVs in `data/`. **Do not commit them** until you have checked the dataset's licence on its Kaggle page. Add `data/` to `.gitignore` and describe the download in the README instead.
3. Create a Hugging Face fine-grained token with permission to call Inference Providers. Store it as `HF_TOKEN` in a local `.env` file. Add `.env` to `.gitignore` and commit a `.env.example` with a placeholder.
4. `pip install "smolagents[toolkit]" pandas matplotlib python-dotenv`
5. Run a one-line "hello" call against your model before building anything. Check your Hugging Face usage page afterwards so you know what a run costs.

---

## 3. Tasks

### Part A: Explore the data yourself (30 min, no agent)
Load and merge the three tables in pandas. Write down in the README:
- Row counts, date range, number of stores and departments.
- Which markdown columns are mostly empty, and from which date they start.
- One thing in the data that could mislead an analyst (for example negative sales, or missing markdowns being treated as zero).

You need this so you can tell later whether the agent's answers are right.

### Part B: First agent, `CodeAgent` (1 h)
- Build a `CodeAgent` with `InferenceClientModel`.
- Give it the merged DataFrame through `additional_args`, and allow only `pandas`, `numpy` and `matplotlib` as extra imports.
- Add one custom tool, `describe_dataset()`, that returns the column names, dtypes, date range and a few rows.
- Make it answer these five questions:
  1. Which store type has the highest average weekly sales?
  2. How much do sales increase in holiday weeks versus non-holiday weeks?
  3. Which 5 departments have the most volatile weekly sales?
  4. Do weeks with any active markdown have higher sales than weeks without? (Note how it handles the missing-data problem from Part A.)
  5. Plot total weekly sales for one store and save the figure to `outputs/`.
- Verify at least three answers yourself in plain pandas. Record any wrong or suspicious answers in the README.

### Part C: Inspect the agent (30 min)
- Print or save the agent's step-by-step logs for one question.
- In the README, explain in your own words: what is the "thought", what is the "action", and what is the "observation" in your run?
- Find one case where the first attempt failed and the agent corrected itself, or write why you could not find one.

### Part D: Multi-agent (1 h)
- Create a second agent with `DuckDuckGoSearchTool` and a clear `name` and `description`.
- Make your analyst the manager and give it that agent in `managed_agents`.
- Ask: "Why might sales spike in the last weeks of November and December in US retail, and does this dataset show it?" The manager should use the search agent for the *why* and pandas for the *does the data show it*.
- In the README: did the manager delegate sensibly? Show one case where it did not and what you changed in the descriptions to fix it.

### Part E: `CodeAgent` vs `ToolCallingAgent` (30 min)
Run question 2 and question 4 with a `ToolCallingAgent`. For that you need to expose the pandas operations as tools, for example `group_mean(column, by)`. Compare in a short table: number of steps, correctness, how easy it was to set up, and what the agent could not do.

---

## 4. Deliverables (in your GitHub repo)

```
smolagents-retail-analyst/
├── README.md          # overview, setup, how to run, results, reflections
├── .env.example
├── .gitignore         # .env, data/, outputs/, __pycache__/
├── requirements.txt
├── src/
│   ├── data.py        # load + merge
│   ├── tools.py       # describe_dataset and any other @tool
│   └── agents.py      # model, analyst, search agent, manager
├── run_demo.py        # runs the five questions and writes outputs/
└── outputs/           # (not committed) logs and figures
```

README must contain:
- What the project does, in 3 sentences.
- Setup steps that work on a clean machine.
- Table of the five questions, the agent's answer, and whether you verified it.
- Short answers to the reflection questions below.

---

## 5. Reflection questions (answer in the README, 2-4 sentences each)

1. What is the main risk of letting an agent execute generated code, and what did you do to limit it?
2. Why does the docstring of a `@tool` matter more than the function body for the agent?
3. When would you choose `ToolCallingAgent` over `CodeAgent`?
4. What failed most often: the model, the prompt, the tools, or the data? How could you tell?
5. Which model did you use, what did a typical run cost, and would you change it?

---

## 6. Grading checklist (self-assessment)

- [ ] Runs end to end from a fresh clone, following only the README.
- [ ] No secrets in the repo or in the git history.
- [ ] At least three agent answers checked against plain pandas.
- [ ] Custom tool has type hints and a docstring with an `Args:` section.
- [ ] Authorized imports are limited to what is needed.
- [ ] Multi-agent run shown with logs.
- [ ] `CodeAgent` vs `ToolCallingAgent` comparison table present.
- [ ] Reflection questions answered honestly, including what did not work.

## 7. Stretch goals (optional)

- Add a retrieval step: index a short markdown "data dictionary" and let the agent look up column meanings.
- Build a small Gradio or Streamlit front end.
- Add a simple evaluation: 10 questions with known answers, and report the agent's accuracy over 3 runs.
- Swap in a different model and compare accuracy and cost on the same questions.

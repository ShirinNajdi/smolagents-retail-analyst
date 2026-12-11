# Assignment: Retail Sales Analyst Agent

Build an agent with smolagents that answers questions about retail sales data by writing and running pandas code. This project consolidates the smolagents unit of the Hugging Face Agents Course.

**Dataset:** [Retail Data Analytics](https://www.kaggle.com/datasets/manjeetsingh/retaildataset) (Kaggle): weekly sales for 45 stores, with markdown (promotion) and macro-economic features.

## Learning goals

- Explain how a `CodeAgent` works, and when to prefer a `ToolCallingAgent`.
- Write custom tools with `@tool`.
- Restrict what generated code may import.
- Compose agents: a manager that delegates to a managed agent.
- Pass data to an agent without putting it in the prompt.
- Configure a model with `InferenceClientModel` without leaking the API key.

## Tasks

**A. Explore the data.** Load and merge the three tables in pandas, without an agent. Report the row counts, date range, number of stores and departments, how complete the markdown columns are, and one property of the data that could mislead an analyst.

**B. `CodeAgent`.** Give the agent the merged DataFrame through `additional_args`, allow only the imports it needs, and add a `describe_dataset` tool. Have it answer:

1. Which store type has the highest average weekly sales?
2. How much do sales increase in holiday weeks versus non-holiday weeks?
3. Which 5 departments have the most volatile weekly sales?
4. Do weeks with any active markdown have higher sales than weeks without?
5. Plot total weekly sales for one store and save the figure.

Verify at least three answers in plain pandas.

**C. Inspect the agent.** Save the step-by-step logs. For one run, identify the thought, the action and the observation, and find a step where the agent corrected itself.

**D. Multi-agent.** Add a web-search agent as a managed agent of the analyst. Ask: *"Why might sales spike in the last weeks of November and December in US retail, and does this dataset show it?"* Evaluate whether the manager delegates sensibly, and what changes that.

**E. `CodeAgent` vs `ToolCallingAgent`.** Answer questions 2 and 4 with a `ToolCallingAgent`, exposing the pandas operations as tools. Compare the two agents on steps, correctness, setup effort and limitations.

## Deliverables

A public GitHub repository containing the source code (data loading, tools, agents), a `requirements.txt`, a `.env.example`, and a README with:

- setup and run instructions that work on a clean machine;
- the answers to the five questions and how they were verified;
- the findings for Parts C–E;
- short answers to the reflection questions.

No secrets and no raw data in the repository.

## Reflection questions

1. What is the main risk of letting an agent execute generated code, and how did you limit it?
2. Why does a tool's docstring matter more than its function body?
3. When would you choose a `ToolCallingAgent` over a `CodeAgent`?
4. What failed most often: the model, the prompt, the tools or the data? How could you tell?
5. Which model did you use, and would you change it?

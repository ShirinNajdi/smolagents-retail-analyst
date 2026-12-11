# smolagents-retail-analyst

An agent that answers questions about weekly Walmart sales and markdown (promotion) data by writing and running pandas code. It is built with [smolagents](https://github.com/huggingface/smolagents) as an exercise for the Hugging Face Agents Course. The repo compares a `CodeAgent`, a `ToolCallingAgent` and a manager agent that delegates web search to a second agent.

The full task description is in [ASSIGNMENT.md](ASSIGNMENT.md). The sections below follow its Parts A–E.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env.local      # then set HF_TOKEN (fine-grained, "Make calls to Inference Providers")
```

**Data.** The CSVs are not in this repo. Download the Kaggle dataset [Retail Data Analytics](https://www.kaggle.com/datasets/manjeetsingh/retaildataset) and put its three files in `data/`, keeping their original names:

```bash
kaggle datasets download -d manjeetsingh/retaildataset -p data --unzip   # or download the zip in the browser
```

## How to run

| Script | What it does | Writes |
| --- | --- | --- |
| `python src/agents.py` | `CodeAgent` answers the five questions (Part B) | `logs/question_0N_code_agent.json`, `outputs/*.png` |
| `python src/multi_agent.py` | Manager `CodeAgent` with a managed web-search agent (Part D) | `logs/question_01_multi_agent.json` |
| `python src/tool_calling_agent.py` | `ToolCallingAgent` on questions 2 and 4 (Part E) | `logs/question_0N_toolcalling_agent.json` |

Each log holds the question, the final answer, and every step: model output, code or tool call, observation, error and token usage.

`logs/` and `outputs/` are not committed. The figure in `docs/` is a copy of the agent's plot from my run, so it can be shown in this README.

## Data overview

Three CSVs in `data/` (weekly Walmart retail data). Dates are day-first (`dd/mm/yyyy`); parse with `pd.to_datetime(..., format="%d/%m/%Y")`.

| File | Rows | Columns | Date range |
| --- | --- | --- | --- |
| `sales data-set.csv` | 421,570 | Store, Dept, Date, Weekly_Sales, IsHoliday | 2010-02-05 → 2012-10-26 (143 weeks) |
| `Features data set.csv` | 8,190 | Store, Date, Temperature, Fuel_Price, MarkDown1–5, CPI, Unemployment, IsHoliday | 2010-02-05 → 2013-07-26 (182 weeks) |
| `stores data-set.csv` | 45 | Store, Type, Size | — |

- **Stores:** 45 (Type A: 22, B: 17, C: 6)
- **Departments:** 81 distinct, forming 3,331 store–department pairs. Not every pair has sales in all 143 weeks.
- `features` extends 39 weeks past the last sales date, so those rows have no matching sales.
- 1,285 rows have negative `Weekly_Sales` (probably returns).

### Markdown columns

All five `MarkDown` columns are empty before **2011-11-11** and only start being filled from that date.

| Column | Missing overall | Missing within sales period | Missing from 2011-11-11 to 2012-10-26 |
| --- | --- | --- | --- |
| MarkDown1 | 50.8% | 64.6% | 0.7% |
| MarkDown2 | 64.3% | 74.6% | 28.7% |
| MarkDown3 | 55.9% | 68.2% | 10.8% |
| MarkDown4 | 57.7% | 69.5% | 14.4% |
| MarkDown5 | 50.5% | 64.3% | 0.0% |

For roughly the first two-thirds of the sales history, markdowns are entirely missing. Even after 2011-11-11, MarkDown2 is still missing in more than a quarter of rows.

### Watch out: missing markdowns are not zero markdowns

A blank `MarkDown` value means the value wasn't recorded. It doesn't mean there was no promotion. If you fill the gaps with `0` (for example `fillna(0)`), every week before 2011-11-11 looks like a week with no promotions. A comparison of sales with and without markdowns, or a model using markdowns as a feature, then mainly picks up the difference between 2010–2011 and 2012, not the effect of promotions. To analyse markdowns, either limit the data to weeks from 2011-11-11 onwards or keep a separate flag that marks the value as missing.

## Results: `CodeAgent` (Qwen2.5-Coder-32B-Instruct)

Each answer was checked against plain pandas. Logs: `logs/question_0N_code_agent.json`.

| # | Question | Agent's answer | Steps | Check in pandas |
| --- | --- | --- | --- | --- |
| 1 | Store type with highest average weekly sales | A | 2 | ✅ A 20,100 · B 12,237 · C 9,520 |
| 2 | Holiday vs non-holiday uplift | +1,134.38 | 2 | ✅ 17,036 vs 15,901 = **+7.1%**. The agent gave only the absolute difference. |
| 3 | 5 most volatile departments | 92, 72, 95, 90, 7 | 2 | ⚠️ Correct for standard deviation, which favours big departments. By coefficient of variation the top 5 are 59, 99, 18, 56, 78. The agent used standard deviation but didn't say so in its answer. |
| 4 | Do weeks with any markdown have higher sales? | Yes (16,177 vs 15,872) | 3 | ❌ The numbers are right, but the conclusion is misleading. See below. |
| 5 | Plot weekly sales for one store | [`docs/total_weekly_sales_store_1.png`](docs/total_weekly_sales_store_1.png) | 2 | ✅ Store 1, 2010-02 → 2012-10, with the Thanksgiving and Christmas peaks visible. |

**Question 4.** The agent marked a row as "with markdown" whenever any `MarkDown` value was present, and it never looked at the missing-data pattern. A value is present only from 2011-11-11 onwards, and from that date every row has at least one. So "with" vs "without" really compares 2011-11 → 2012-10 with 2010-02 → 2011-11, and the question can't be answered with this data. Only a human who knows the data (Part A) can see this: the code ran without any error.

**What I fixed between runs.** In the first run:
- `data.py` merged `features` → `sales`, which kept 1,755 feature rows from the 39 weeks after the last sales date. The Q5 plot dropped to 0 for those weeks, and in Q4 the agent's "with markdown" mean was too low (15,992 instead of 16,177). Merging `sales` → `features` fixed both.
- The authorized import `'matplotlib'` doesn't cover `matplotlib.pyplot`, so Q5 needed 6 steps (4 errors). After I added `'matplotlib.pyplot'` it needed 2.

## Inspecting the agent (Part C)

Example: question 5, from `logs/question_05_code_agent.json`.

- **Thought:** the text the model writes before acting: *"I will first filter the data for a specific store. Then, I'll aggregate the sales by week and plot the results. Finally, I'll save the plot…"*
- **Action:** the Python code block it writes, which smolagents runs in its local interpreter.
- **Observation:** what comes back to the model: printed output, or the error message if the code failed.

**Self-correction.**
- **Question 5:** in step 1, `plt.figure()` failed with *"Cannot create a GUI FigureManager outside the main thread"*, because the macOS backend doesn't work in the agent's worker thread. The agent read the error, added `plt.switch_backend('Agg')` in step 2, and saved the figure.
- **First run of Q5, before the import fix:** it needed 4 failed attempts. They were a blocked import, `AttributeError`, the GUI backend error and `plt.close()`.
- **Multi-agent run 3:** it recovered from 3 errors (see Part D).

## Multi-agent (Part D)

The manager (`CodeAgent` with pandas) gets `web_agent` (`CodeAgent` with `DuckDuckGoSearchTool`, max 5 steps) in `managed_agents`.

I ran it three ways:

| Run | Delegated to `web_agent`? | Result |
| --- | --- | --- |
| 1. Assignment question only | ❌ | Answered the *why* from the model's own knowledge. |
| 2. Question plus *"Use the web agent to search for … and then analyze the dataset"* | ✅ step 1 | Searched first, then used pandas. The data part was shallow: it only looked at 2010. |
| 3. Question only, with "use for any question about external context or real-world causes" added to the `web_agent` `description` | ❌ | Did the data analysis only (7 steps), and named Black Friday and Christmas without searching. Saved in `logs/question_01_multi_agent.json`. |

- **Delegation:** an explicit instruction in the task worked, but a better `description` alone did not. The manager seems to treat the *why* as general knowledge it already has, so it doesn't see a reason to search.
- **The data answer is right in run 3:** average sales per row jump in ISO week 47, Thanksgiving (22.4k in 2010), and peak in week 51, the week before Christmas (27.4k), against a baseline of ~15.5k in early November. In plain pandas, the biggest weekly totals are 80.9M (2010-12-24) and 77.0M (2011-12-23), then Thanksgiving week (~66M), with a median week of 46.2M.
- **Run 3 self-corrected 3 times:** a `groupby` on `isocalendar().week` failed, plotting failed on the macOS GUI backend, and `import io` was blocked. Then it recovered.

## `CodeAgent` vs `ToolCallingAgent` (Part E)

The `ToolCallingAgent` gets two tools from `make_tools(data)`: `describe_data()` and `group_mean_by(column, by)`.

| | `CodeAgent` (Qwen2.5-Coder-32B) | `ToolCallingAgent` (Llama-3.3-70B) |
| --- | --- | --- |
| Q2 steps / correct | 2 / ✅ | 2 / ✅ (same number) |
| Q2 input tokens | 7.9k | 2.9k |
| Q4 steps / correct | 3 / ❌ confounded by time period | 4 / ❌ answered "No" from the *holiday* means: no tool could build a markdown flag |
| Setup | One tool, with data passed via `additional_args` | Harder. The model sends only JSON, so it can't pass a DataFrame (it sent `{}`), and the tools had to hold the data themselves. It also needed a model whose provider supports tool calling: Qwen2.5-Coder-32B has none. |
| Could not do | Avoid the data pitfall on its own | Anything that needs a new column, a filter or a plot not covered by a tool |

The two agents used different models, so this isn't a clean comparison.

### Problem: a tool-calling model can't pass a DataFrame

With the `CodeAgent`, the model writes Python like `group_mean(data, "Weekly_Sales", "IsHoliday")`, and `data` is the real DataFrame in the interpreter. A `ToolCallingAgent` model can only send JSON arguments. When the tool was `group_mean(data, column, by)`, Llama had to put the whole DataFrame into JSON. It couldn't, so it sent an empty object:

```
Error executing tool 'group_mean' with arguments {'by': 'IsHoliday', 'column': 'Weekly_Sales', 'data': {}}:
AttributeError: 'dict' object has no attribute 'columns'
```

smolagents sent this error back to the model, which retried with `{}` again and again, so I stopped the run.

**Fix:** don't ask the model for the data. `make_tools(df)` in `src/tools.py` creates the tools with the DataFrame already inside them, so the model only chooses column names:

```python
def make_tools(df):
    @tool
    def group_mean_by(column: str, by: str) -> str:
        ...
        return group_mean.forward(df, column, by)   # df comes from make_tools, not from the model
    ...
```

The model now sees `group_mean_by(column, by)` with two string arguments, which JSON handles fine. (`.forward` just calls the original `group_mean` function, so the calculation isn't duplicated. It isn't what fixed the error.)

## Reflections

1. **Risk of executing generated code.** The code runs on my machine, so it could read files (including `.env.local`), delete things, or silently change `data`. The agent in Part D did overwrite `data['Date']`. smolagents' local interpreter only allows listed imports, and I limited them to `pandas`, `numpy`, `matplotlib`, `matplotlib.pyplot` and `datetime`. Data comes in through `additional_args`. This is not a real sandbox: for untrusted use, Docker or E2B would be needed.
2. **Why the docstring matters.** The model never sees the function body, only the name, the description, and the argument types and descriptions built from the docstring and type hints. For example, `group_mean(data: pd.DataFrame, ...)` appeared to the model as `"data": {"type": "object"}`, a JSON object. The `ToolCallingAgent` (Llama) therefore sent `{}` instead of the DataFrame.
3. **When to choose `ToolCallingAgent`.** When the set of actions is small and well defined, when running generated code isn't acceptable, or when every call should be predictable and auditable. For open-ended analysis like Q4, `CodeAgent` is much more flexible.
4. **What failed most often.** Mostly the data and the setup, not the model's reasoning. Examples: the markdown time confound, the zeros from my merge order, the blocked `matplotlib.pyplot` import, the macOS GUI backend, a provider without tool support, and a DataFrame passed as JSON. Reading the step logs showed the difference: setup problems show up as errors, while data problems give plausible but wrong answers with no error at all.
5. **Models** Qwen2.5-Coder-32B-Instruct for the `CodeAgent` runs and Llama-3.3-70B-Instruct for the tool-calling runs.

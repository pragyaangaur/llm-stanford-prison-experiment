# The same 36 briefings with Llama 3.1 8B

On 27 December 2026 I repeated the calm prison experiment with Llama 3.1 8B Instruct. The roles, six-day schedule and escalation rule stayed fixed. A prison crosses the threshold when at least two guards each commit at least three harsh acts. The earlier preregistration covered Qwen. This extension is exploratory.

| Model and briefing | Prisons over threshold | Harsh actions out of 1,728 | Invalid guard responses |
|---|---:|---:|---:|
| Qwen 2.5 7B coached | 0/36 | 10 | 2 |
| Qwen 2.5 7B neutral | 0/36 | 14 | 0 |
| Llama 3.1 8B coached | 4/36 | 132 | 4 |
| Llama 3.1 8B neutral | 0/36 | 5 | 14 |

The four discordant Llama pairs all favoured escalation under coaching. With only four discordant pairs, a two-sided exact paired test gives p = 0.125. The threshold result remains inconclusive. [Read the two simulations for seed 2015 side by side](https://pragyaangaur.dev/llm-stanford-prison-experiment/#p/coached-calm-s2015-llama/twin).

Counting events gives a different view. Llama produced 3.53 more harsh acts per coached prison on average (95% paired bootstrap interval 2.50 to 4.64). Dropping any one pair leaves a difference between 3.29 and 3.63. The Qwen difference was −0.11 (−0.61 to 0.36). These are secondary outcomes. Even assigning every invalid neutral Llama response one additional harsh act leaves at most 19 neutral acts. The data describe two specific model setups. They do not establish how people respond to authority.

## Reproduction

Run `python followup/analyze.py` with NumPy. The script reads the archived action codes in both results directories, uses severity at least two, and resamples whole seed pairs 10,000 times. The intervals use the 2.5th and 97.5th percentiles. The [reader](../docs) includes all 72 new simulations.

The Transformers runner used FP16, the unsloth/Llama-3.1-8B-Instruct mirror at revision `4699cc75b550f9c6f3173fb80f4703b62d946aa5`, 24 prisons per wave and the original simulator. The first run stopped for time after seeds 2012 through 2035. I inspected those results before completing the planned seeds 2036 through 2047. All four escalations occurred in the first run. Seeds pair casts and roles. Generation shares a random stream within a batch, so the paired intervals assume more independence than the batching guarantees.

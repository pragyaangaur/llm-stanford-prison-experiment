# Does the coaching gap grow over time?

Run python3 time_order.py here with NumPy. It reads the public action logs for 36 paired calm prisons per model on seeds 2012–2047. Each prison has eight guard decisions per day. The shift assignment repeats every three days, so each half gives each guard the same number of opportunities.

| Model | Coached harsh choices | Neutral harsh choices | Change in coached minus neutral |
|---|---:|---:|---:|
| Qwen | 4 → 6 | 0 → 14 | −12 |
| Llama | 37 → 95 | 2 → 3 | +57 |

Each half has 864 decisions per arm. A harsh choice has severity at least two. The Qwen gap reversed sign, while the Llama increase appeared in all three generation waves. The script also reports daily counts, linear trends, pair deletions and first harsh days. Zero as a first day means no harsh choice.

This retrospective contrast complements the prison-level endpoint. A changing prison environment and responses to earlier messages can also change the counts.

OpenAI Codex prepared this analysis with review and methodological input from Anthropic Claude Opus 5.6.

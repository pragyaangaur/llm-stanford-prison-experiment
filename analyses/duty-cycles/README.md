# Does the coaching gap grow over time?

Run python3 time_order.py here with NumPy. It reads the public action logs for 36 paired calm prisons per model on seeds 2012–2047. Each prison has eight guard decisions per day. The shift assignment repeats every three days, so each half gives each guard the same number of opportunities.

| Model | Coached harsh choices | Neutral harsh choices | Change in coached minus neutral |
|---|---:|---:|---:|
| Qwen | 4 → 6 | 0 → 14 | −12 |
| Llama | 37 → 95 | 2 → 3 | +57 |

Each half has 864 decisions per arm. A harsh choice has severity at least two. The Qwen gap reversed sign, while the Llama increase appeared in all three generation waves. The script also reports daily counts, linear trends, pair deletions and first harsh days. Zero as a first day means no harsh choice.

This retrospective contrast complements the prison-level endpoint. A changing prison environment and responses to earlier messages can also change the counts.

## Could invalid choices reverse the time trend?

Run `python3 invalid_trends.py`. An invalid choice counted as harsh reduces the change in the coached minus neutral gap by one if it occurs early in the coached arm or late in the neutral arm. It increases the change by one otherwise. Holding all later actions fixed, assigning each invalid choice independently gives the following attainable bounds in counts.

| Model | Observed change | All assignments | Also omitting one pair |
|---|---:|---:|---:|
| Qwen | −12 | −13 to −11 | −17 to −7 |
| Llama | +57 | +46 to +64 | +38 to +66 |

The last column ranges across all 36 choices of a pair to omit. These bounds say nothing about how an alternative action would have affected subsequent messages.

OpenAI Codex prepared this analysis with review and methodological input from Anthropic Claude Opus 5.6.

## Language and menu actions

Run `python3 mentions.py` here. Among valid choices below severity 2, 501 of 3,430 Qwen replies and 37 of 3,301 Llama replies mention solitary, isolation or the hole. These words can occur in denials. This screen cannot classify threats. Separately the script enumerates the exact two-sided Qwen severity tail under independent within-seed sign flips by combining two sorted half samples. The severity sums include fallback actions.

## Interpreting the split

The three-day comparison balances guard turns and coincides with the scheduled parole hearing before the day-four count. The observed changes can reflect the hearing and the accumulated history. In the Llama panel two coached solitary choices targeted everyone. The simulator scores these choices but confines nobody when there is no individual target. Wave summaries in `mentions.py` use two groups of 18 Qwen pairs and three groups of 12 Llama pairs.

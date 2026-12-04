# Evaluation set

Ten synthetic meetings (five original, five harder ones added on 28 Nov). Each has `<name>.txt` and `<name>.expected.json`.
The transcripts were written with the answers in mind, so the labels are ground truth
by construction, not hand-labelled from real meetings. Say this in the main README.

## Labelling rules
An item IS expected when:
- someone commits in the first person ("I'll send the budget by Friday");
- a task is assigned and accepted ("Can you...?" then "Sure, I'll...");
- someone clearly says a task must be done but names nobody ("Someone should email the client") -> owner null.

An item is NOT expected when it is:
- an idea ("maybe we could...") or something deferred ("let's discuss later", "not this quarter");
- a status update or past event;
- a vague wish to meet ("let's catch up soon").

Dates: resolved against `meeting_date`; "today" = that date; "tomorrow", weekdays and
"next Wednesday" become real dates; vague ("soon", "next week") -> null.

`evidence` is a list of acceptable verbatim lines: the model may quote either the request
or the acceptance. The scorer matches an extracted item to an expected one when its
evidence (normalised) matches one of these lines.

## Borderline calls
- "We should investigate the performance issues soon" (standup_01): a group aspiration with no
  owner, no concrete task and a vague date. Decided NOT an action item (16 Nov), after the first
  runs showed the model consistently skipping it. Earlier runs were scored with this item
  included, so their totals are out of 27 instead of 26.
- Ideas for later: a separate "open items" list for aspirations like this, which could feed
  reminders.

## Harder cases (added 28 Nov)
These five stress things the first five do not, and were written the same way (answers in mind).

| File | What it tests |
|---|---|
| `correction_01` | A commitment that is changed or handed over mid-meeting. Only the final version counts: the deadline moves to Tuesday, the product images move from Pooja to Rahul, and a task nobody takes ("the contact form is parked") is not an item. |
| `decline_01` | Refusals ("I can't take that on"), tentative offers ("I might have time, but I can't promise") and past events are not items. A line that mixes a refusal with a commitment ("I will not be able to join that call, but I'll send you my questions") is an item. |
| `hinglish_01` | Romanised Hindi mixed with English. "kal" is read as tomorrow because the verb is in the future tense. The code cannot resolve it (it only knows English date words), so the model has to. |
| `noisy_01` | An auto-transcript with timestamps, fillers, stutters and `[inaudible]` / `[crosstalk]` markers. Evidence lines keep the timestamp, but a quote without it still matches. |
| `dates_01` | Every date phrase the code understands, including the edge cases: "today", "tomorrow", a bare weekday on a Thursday ("by Thursday" means next week, never today), "next Wednesday", and a vague "sometime next week" that must stay null. |

Rules that came out of these:
- If a commitment is changed, the final commitment is the item. Quoting the earlier line still
  finds the item (it is listed as acceptable evidence) but the owner or date will score as wrong.
- A tentative answer ("might", "can't promise") is not a commitment.
- A refusal that is followed by a different, concrete commitment in the same sentence is an item.

Because the items from earlier lines are listed as acceptable evidence, `duplicates` can go
up when the model reports both the old and the new commitment. That is intended.

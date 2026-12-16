# How the finder uses Jev

A request can ask several questions about one image. A search can also send several requests at once. Those are separate choices. The first saves repeated input, the second reduces time spent waiting for independent views. Measure both with `metrics.requests` and `metrics.waves` in the report.

## Choose a route

| Input | Flag | First question | Escalation |
| --- | --- | --- | --- |
| One clear shape | `--mode auto` | Does either crop match? Skip this step unless the best squared descriptor distance is less than half the second best. | Screen up to 12 proposals, then use the pyramid if unresolved |
| One request or a location hint | [`--mode rank`](rank.md) | How closely does each crop match? Optional `--where` asks which quadrants fit a phrase. | No grids. Verify ink displacement and abstain on failure. |
| Touching or disconnected marks | `--screen 12` | Which individual crops match? | Judge up to four in balanced grids |
| Separated icons | Default | Where is the reference in this 2 × 2 grid, and is it present? | Verify a split with individual crops |
| Unknown segmentation | `--mode pure` | Where is the reference in each overlapping tile? | Zoom, compare visible and masked views, optionally recenter |

The target can be missing. Each result represents one prediction or an abstention. A full screen with uniformly low support can stop auto early. Pure can miss a small mark or localize a similar one. Live modes send image data to TypeSafe. Auto and pure can send portions of the original board including its surroundings.

## Pay for the reference once

In [`ranking.ask`](../../jev_finder/ranking.py), the reference belongs to shared `state`. Each Noul question has its own candidate image in `instructions`. Keep the image reference keys distinct and independent of the local ranking. The score measures the match for one crop, so all crops may score low or several may score high. A fixed threshold cannot guarantee a false-positive rate on a new domain.

An alternative is to put images directly in `Choice.criteria`. The [SDK example](python-sdk.md) demonstrates this. Choice always picks an option, so include a separate presence question. The solver uses Choice for quadrants and individual Nouls for the screen.

## Test a location twice

In grid mode, always choosing the same quadrant in both heads gives every candidate exactly two votes across the four layouts. Before using individual crop scores to resolve a split, the solver requires more than half of all votes to land on real candidates and at least one candidate to exceed that two-vote baseline. Position alone cannot trigger the rescue.

[`pyramid.search`](../../jev_finder/pyramid.py) creates overlapping views and retains a narrow beam on large boards. A Box and a companion Noul share each tile. Map fractional coordinates through the actual rounded resize and padding. Merge overlapping predictions in board coordinates before zooming.

In the verification request each close-up gets a Box, a visible Noul, and a second Noul after masking the proposed region. A candidate must score above 0.5 when visible, at most 0.5 when hidden, and overlap the original proposal by at least 0.25 IoU. Multiple spatially distinct accepted proposals lead to abstention. The mask can also erase surrounding cues. A drop in score is a diagnostic, not proof of identity.

## Change one thing and measure it

1. Start with [the image contract](images-and-box.md) and [the question schemas](primitives-and-confidence.md). Use [the multipart client](../../jev_finder/jev.py) to inspect the actual encoding and retry policy.
2. Freeze the input manifest and the expected boxes before testing. Track present misses, wrong locations, absent false alarms, payload bytes, input tokens and time separately.
3. Keep changes to thresholds separate from the first evaluation. Include close decoys, rotations, frames and a version with the target removed. Review actual disagreements before attributing a success to Jev.
4. Run `python -m unittest discover -s tests -v`. HTTP replies in these tests are simulated. Use live measurements for claims about model quality.

See TypeSafe's [image guide](https://docs.typesafe.ai/images), [Box primitive](https://docs.typesafe.ai/primitives/box) and [parallel questions cookbook](https://docs.typesafe.ai/cookbooks/parallel_questions).

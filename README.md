# YouTube Short Copilot

A swarm of AI agents watches your YouTube Short before you post it. (Built for Brawl Stars content.)

[![Watch the demo: a Short is reviewed, fixed and posted](docs/images/demo.jpg)](https://shortscopilot.me/#watch)

[Watch the demo](https://shortscopilot.me/#watch) (2:18). It shows a prepared review of one of my older Shorts, and some parts are sped up.

You give Claude a draft and it comes back with a review: when a simulated audience would swipe away and why, what specialised
critics would change, and how the opening, the middle and the ending are expected to hold viewers. Every fix has to point to its
evidence, which is a prediction, a real comment, a current trend or a moment in the video. The predictions come from statistical models trained on
real retention curves and an LLM judge, each used only where it did best in testing.

I built and use this for my own Brawl Stars channel ([@alfie369k](https://www.youtube.com/@alfie369k/shorts)).

Channel stats:
- 46.7M views
- 393.6K watch time hours
- 37.6K subscribers
- 1.7M likes

Used by creators in communities I'm active in, like the [Official Supercell Creators Discord](https://creators.supercell.com/en), the [Shorts Hub Community](https://discord.com/servers/shorts-hub--community-1049580108228337684), and [r/SmallYoutubers](https://www.reddit.com/r/SmallYoutubers/).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.png">
  <img alt="Architecture: the creator asks Claude, Claude calls the MCP server, Gemini and FFmpeg extract features, retention predictions and audience research (similar Shorts, real comments, web search) feed a swarm of viewers, critics and a referee, and the review plays inside Claude" src="docs/architecture.png">
</picture>

1. **Connect.** The project runs as an MCP server; in Claude it is added once as a custom connector.
2. **Upload.** Claude hands out a one-time upload link, because chatbots do not pass video files to tools.
3. **Extract features.** Gemini watches the draft and writes a second-by-second description plus a fixed
   checklist of structure features. Code measures cuts, first and last frame, and length.
4. **Predict retention.** The models are trained on 235 of my own Shorts and their real retention curves. Each part of the curve goes to the method that was built off of or inspired by research:
   - an LLM judge (Gemini, reading the description) for where viewers leave and the middle of the video;
   - a random forest for the opening and the ending;
   - a ridge regression over the video, moment by moment, for the shape of the curve.
5. **Audience research.** The server finds the most similar past Shorts and what people really wrote under them. At the same time it tells
   Claude which topics are in the draft, and Claude searches the web for what the Brawl Stars community talks about right now. The
   critics get all of it before they start; the simulated viewers only get the comments.
6. **Simulate the audience.** 21 viewers, three each of seven kinds, read the description and say when they would swipe,
   why, and what they would comment. They never see the video or a prediction. Their exits go back into the ridge regression.
7. **Review.** Five critics (hook, pacing, ending, sound, community) watch the video and may only cite the predictions,
   real comments under similar Shorts, a current trend, or a moment they saw. Code checks the evidence, a referee agent
   removes weak or duplicate fixes and ranks the rest, and an editor writes them up.
8. **Answer.** The audience and the critics play as an app inside the chat (MCP Apps). Claude adds a short review with what is hot
   right now, then a page with all the data. Likely comments come when you ask.

If the swarm fails or would cost too much, you still get the predictions and a publish plan from them.

### A full review

[![Simulated viewers watching a Brawl Stars Short](docs/images/room.jpg)](https://shortscopilot.me/demo)

[Go through a full review](https://shortscopilot.me/demo) of one of my Shorts, no sign-in needed.

## The models used and why

- **Gemini, for feature extraction.** It takes video and audio directly, so it can write the second-by-second
  description and fill in a fixed checklist of structure features that everything else works from.
- **LLM-as-a-judge (Gemini), for the middle and the drop-off points.** Gemini reads the text description, not
  the video, and estimates where viewers leave. This is inspired by [*Large Language Models Are Natural Video Popularity
  Predictors*](https://aclanthology.org/2025.findings-acl.597/) (Kayal et al., ACL Findings 2025), which found that a language model can predict how a video
  performs once the video has been turned into text.
- **Random forest, for the opening and the ending.** These depend on structure: how late the main payoff comes
  and how much video is left after it. The effects have thresholds (a long tail after the payoff hurts, a short
  one does not), which trees capture. With about 150 training videos the model has to stay small, so it uses
  nine features (sample-size guidance from Riley et al., [*Statistics in Medicine*, 2019](https://onlinelibrary.wiley.com/doi/10.1002/sim.7993)).
- **Ridge regression, for the shape of the curve.** It goes through the video moment by moment and predicts how
  many of the remaining viewers leave at each one. Put together, those predictions form the retention curve.
  Every moment of every past Short is a training example, so a few hundred videos become tens of thousands of
  examples. The idea comes from [*Multimodal Metric Learning for Fine-Grained Video Retention Prediction in
  Ego-Centric Networks*](https://doi.org/10.15407/jai2026.01.127) (2026), which models retention on a single creator's channel in the same way.
- **LLM agents (Gemini), for the swarm.** 14 calls per review, up to 8 at once, each with a checked output format. A failed agent is asked once more, and
  text from videos and comments is marked as untrusted. Adding the simulated exits to the ridge regression improved how well it ranks the moments of a video, from
  0.448 to 0.476 in cross-validation. Two other uses of the simulated viewers did not pass the test and were left out.
- **Sentence embeddings (`all-mpnet-base-v2`), for similar Shorts.** Descriptions are compared by cosine
  similarity to retrieve the closest past Shorts with their real retention and comments, as evidence.

## Why not just predict views?

Views depend mostly on distribution, not on the video: on this channel the median Short has about 13,000 and
the largest 10.6 million. Retention is decided by the video itself and can be checked against real curves, so
that is what the tool predicts, and only relative to the channel's own past Shorts.

This follows [*Delving Deep into Engagement Prediction of Short Videos*](https://doi.org/10.1007/978-3-031-72949-2_17) (Li et al., ECCV 2024; 90,000 Snapchat
videos), which argues against view count and raw watch time as targets and uses watch percentage adjusted for
video length. The targets here apply the same idea to the opening, middle and ending separately.

What I tried before this: asking Gemini to judge the video directly (it scored at chance), one model for overall
retention (the score mixes too many things, so nothing beat the average), gradient boosting (no better than the
forest on this little data) and TabPFN (too small a gain to be worth it, and its licence rules out
production use). More in [RESULTS.md](RESULTS.md).

## Evaluation

Every retention prediction was tested on videos the system had never seen, with the pass rule written down before the test
set was opened. Method, numbers and what failed: [RESULTS.md](RESULTS.md).

The simulated viewers and critics are not real people, and their review is a second opinion, not a forecast.

## Tools (MCP)

| Tool | Returns |
|---|---|
| `start_draft` | a draft id and a one-time upload link |
| `get_draft_status` | where the analysis is |
| `get_swarm_review` | the room with viewers and critics, and the ranked fixes |
| `add_trends` | takes what Claude found on the web and gives it to the critics |
| `show_full_data` | the page with the curve and why each viewer left |
| `get_retention` | verdicts for opening, middle and ending with reasons, drop moments, advice |
| `get_similar_shorts` | the closest past Shorts with real retention and top comments |
| `get_audience_brief` | the draft's description, real comments by theme, and research instructions |

## Running it

```
pip install -r requirements.txt
python -m src.server.auth create --label me            # prints an access token once
SO_PUBLIC_BASE_URL=https://your-address python -m src.server.app
python -m pytest tests/
```

Needs ffmpeg and a Gemini API key (`GEMINI_API_KEY_PAID`). The server needs the channel's exported data and
fitted library under `data/`, which is not in the repository. Uploads are limited to 8-60 seconds, checked
before any paid call, and deleted after analysis (small still pictures stay with the review for 7 days); access is by per-user token with daily limits and spend caps.

## Tracing

Tool calls and reviews are traced with OpenTelemetry. `bin/serve` writes the spans to `data/server/run/traces.jsonl`; `bin/serve traces`
prints the times per step and the slowest trace. Set `OTEL_EXPORTER_OTLP_ENDPOINT` to send them to a collector such as Jaeger. Spans
hold names, times, outcomes and costs only: no ids, tokens, user text or error messages.

## Layout

- `src/channel_export/`: OAuth export of the channel's own data
- `src/tools/analyze_video/`: Gemini extraction prompt, schema, code-measured features
- `src/models/`: training, cross-validation, the held-out protocol
- `src/tools/predict_retention/`, `src/tools/audience/`: the tools' logic
- `src/tools/swarm/`: the agents, their checks and the curve with simulated viewers
- `src/server/`: MCP server, upload page, auth, quotas
- `src/cloud/`: optional Cloud Run review job
- `src/evals/`: hook test, swarm tests and prompt-injection eval
- `bin/`: local, front, and cloud scripts
- `docs/architecture.html`: the interactive diagram, built from `docs/architecture.diagram.js`
- [BACKLOG.md](BACKLOG.md): parked ideas (title/thumbnail CTR, etc.)

It's trained on my channel's data, though the pipeline is set up so you can swap in your own export, re-extract features, and refit the models.

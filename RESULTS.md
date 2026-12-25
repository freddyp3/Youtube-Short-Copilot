# Results

What was tested, how, and what held up. Every number here comes from videos the system had not seen when the
prediction was made.

## Setup

- **Data:** 235 Brawl Stars Shorts from one channel, each with its real retention curve from YouTube Analytics,
  and 12,852 viewer comments.
- **Splits:** 145 videos for building, then two held-out sets (40 and 50 videos). Each held-out set was opened
  once, after the method and the pass rule had been written down. Code refused to load them before that.
- **Test design:** the held-out sets consist of the channel's strongest and weakest videos by retention, which
  gives the most statistical power from a small number of videos. A further 105 everyday videos were scored
  out-of-sample during development.
- **Metric:** rank correlation between the prediction and the real outcome, after removing the effect of video
  length (longer Shorts always retain a smaller share). 0 means no skill, 1 means a perfect ranking.
- **Checks:** permutation tests with correction for the number of things tried; every held-out score was
  recomputed by an independent script and matched to four decimals.

## Compared with published work

The design is inspired by the closest public benchmark, *Delving Deep into Engagement Prediction of Short
Videos* (Li et al., ECCV 2024, [arXiv 2410.00289](https://arxiv.org/abs/2410.00289)): 90,000 Snapchat videos,
72,000 of them for training, and a deep multimodal network over video, audio and text.

| | Li et al. (ECCV 2024) | This project |
|---|---|---|
| Training videos | 72,000 | 145 |
| Model | deep multimodal network | LLM description + random forest + ridge |
| Target | watch percentage normalised for length | retention normalised for length, in three parts |
| Rank correlation, unseen videos | 0.70 | 0.63 |
| Interpretability | black-box predictions | every prediction comes with a reason a creator can act on |
| Data requirements | massive dataset required | works with a few hundred videos from one channel |

That is half to three quarters of the benchmark's rank correlation with about 500 times less training data,
no video model trained, and every prediction comes with a reason a creator can act on. The 0.63 is the best of
the held-out scores below, measured on test sets made of the channel's strongest and weakest Shorts, which is
the design that gives the most statistical power from a small number of videos; note that Li et al.'s 0.70 is
on their general test set, so the comparison is not one-to-one. The per-prediction held-out numbers are in the
next section.

Two other results line up with the literature:

- **Asking an LLM directly does not work.** My first attempt scored 10 of 20. *Large Language Models Are Natural Video Popularity
  Predictors* (Kayal et al., ACL Findings 2025) reports the same pattern: a direct LLM judgement is only a little
  above chance, and performance comes from converting the video to text first.
- **Reference examples help less than expected here.** In that paper the largest gain came from showing the LLM
  similar known videos. On this channel, similar examples did not improve the retention predictions;
  random examples did as well. With one channel, every past Short is already a fairly close example.

## Retention predictions

| Prediction | Source | Held-out set 1 | Held-out set 2 |
|---|---|---|---|
| Where viewers leave (0.50 = chance) | Gemini reading a second-by-second description | 0.65 | 0.66 |
| How well the middle holds (25-75 %) | Gemini | 0.56 | 0.63 |
| How well the ending holds (75-95 %) | Random forest on structure features | 0.48 | 0.60 |
| How well the opening holds (0-25 %) | Random forest | not tested | 0.56 |
| Expected rewatch level | Gemini reading the description with similar examples (≥ 0.75) | 0.43 | 0.27 |

All pass their pre-registered test on set 2 (p ≤ 0.0005 after correction).

## Do simulated viewers improve the predictions?

Seven LLM prompts play 21 viewers per Short (`gemini-3.8-flash`): fans, newcomers, impatient people and so on. They read the
second-by-second description, never see the video or a prediction, and say when they would swipe away. Three ways to use
their answers were written down before the test, with one rule each and one look at the result, on 142 development Shorts
(cross-validated; the three Shorts used for writing the prompts were left out).

| Prediction | Today | With the viewers | Gain in three repeats | p, corrected for three tests | |
|---|---|---|---|---|---|
| Shape of the curve: which moments lose viewers | 0.428 | **0.456** | +0.025, +0.028, +0.029 | 0.0006 | **adopted** |
| The first drop moment (0.50 = chance) | 0.642 | 0.647 | +0.031, −0.016, +0.001 | 0.38 | not adopted |
| How well the middle holds | 0.409 | 0.458 | +0.110, −0.021, +0.056 | 0.0016 | not adopted: one repeat got worse |

- The gain on the curve needs the right crowd: with another video's viewers it is gone (−0.003 on average, at most +0.004 in
  300 shuffles). A second script with its own folds finds +0.030 (95 % interval 0.014 to 0.047); 89 of 142 Shorts got better.
- It is a modest gain, and it is cross-validated only. Both held-out sets were already used, so it is not confirmed on fresh videos.
- In use, the model learns from all 235 Shorts; the 90 without simulated viewers get the average of the new columns. On the same
  142 Shorts this scores 0.476, against 0.448 for the curve model used before (gain 0.028, 95 % interval 0.015 to 0.044). This
  version was chosen for its larger training set, after the test above.
- What improves is *when* people leave. The distance between the drawn and the real curve hardly changes (5.19 to 5.17 viewers per 100).
- Cost: about 1.4 cents per Short.

## Working with a small dataset

The whole system was built on 145 videos from one channel. That is the main constraint, and most of the design
follows from it.

- **Small models, few features.** With about 150 videos, roughly ten parameters can be estimated before
  predictions stop generalising (sample-size criteria of Riley et al., *Statistics in Medicine*, 2019). The
  forest uses nine features; the feature checklist was frozen before any model was trained.
- **More rows from the same videos.** Modelling each of the 100 points of every retention curve turns 145 videos
  into 14,500 training rows. In cross-validation this model ranks the moments within a video at 0.43, against 0.28
  for a baseline that knows only position and length.
- **Splitting the target.** One overall retention score could not be predicted at all. Splitting the curve into
  opening, middle and ending gave three targets that could, because different things drive each part.
- **No tuning on test data.** Every choice was made by nested cross-validation on the 145 videos. Significance
  was checked with permutation tests corrected for the number of models tried (19 in one round).
  The two held-out sets were locked in code until the method was frozen, and each was scored once.
- **Failed prediction models are listed below.** When a prediction model failed, the target was changed and the failure recorded,
  instead of searching for a setting that happened to pass. This page covers the predictions, not every product experiment.

The result is five predictions that pass a pre-registered test on videos the system had never seen, from a
dataset a few hundred times smaller than those used in published work on the same problem. Expected rewatch
level is the weakest of the five (0.27 on held-out set 2, still passing after Holm correction).

## What did not work

- **One overall retention score.** No model beat predicting the average (19 model variants, two rounds).
- **A full predicted retention curve.** Joining the pieces into one curve beats "length only" by 2-13 %
  depending on the set. The tool therefore reports direction per segment, not a number-for-number curve.
- **Likes, comment count, share rate.** Not predictable from the video, or too few events to measure.
- **Showing the LLM similar videos to improve retention predictions.** No gain; random examples did as well.
  Similar Shorts are kept as evidence for the audience section.
- **A stronger LLM, sending raw video instead of the description, hints from the models.** No gain.

## Limits

- Predictions are relative to one channel's audience and say "above / typical / below", not percentages.
- The feature extraction was checked for run-to-run consistency but never against hand labels.
- The audience-reaction text (expected comments, current community talk) is assembled from real past comments and
  a live web search. It is not evaluated.

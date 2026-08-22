# Preregistration

Written and committed **before any statistical test is run against the macro series**. Git
history is the evidence for that claim, and it is the point of writing this first: a
specification chosen after seeing results is not a specification.

Nothing here may be revised after the first hypothesis test is executed. Revisions before
that point are legitimate and must be made as commits to this file, so the sequence is
visible. Anything discovered afterwards is exploratory and gets reported as exploratory,
in its own section, with no claim to have been predicted.

## The hypothesis

Aggregate music consumption shifts measurably with economic conditions, and the shift is
visible in chart data before it is visible in the macro statistics.

The prior literature (Pettijohn & Sacco's Environmental Security Hypothesis) reports that US
Billboard #1 songs in worse socioeconomic years are slower, longer and more "meaningful". It
is almost entirely US time-series. The contribution here is geographic: per-country daily
charts turn a correlation into something with identification, because countries meet shocks
at different times and everyone else is a control.

**A null result is the expected outcome and is publishable as such.** The specification below
is designed so that a null is interpretable rather than merely disappointing — which is why
the placebo test is a gate rather than a footnote.

## What is measurable, and what is not

Established by measurement, not assumption. Sources: `docs/calibration.md`,
`docs/components.md`.

| # | Component | Status | Usable window |
|---|---|---|---|
| 1 | Tempo (BPM) | **usable** — 81.1% within 5% of Spotify out-of-sample, 7.4% octave errors | wherever a Deezer preview resolves |
| 2 | Energy / loudness | **weak** — r = 0.49 loudness-to-loudness | secondary only; never in the headline index |
| 3 | Minor-mode share | **dropped** — Matthews +0.06 out-of-sample, no better than a constant | not used |
| 4 | Lyric sentiment | not yet measured | excluded until calibrated the way 1-3 were |
| 5 | Catalog share | pending the release-date crawl; the chart fallback calls 96.9% of catalog rows new | 2023+ certain; earlier only if the crawl reaches it |
| 6 | Chart concentration (HHI) | **usable**, needs stream counts | all markets pre-2023; the 15 Internet Archive markets 2023+ |

**The index is therefore not the six-component mean the original plan proposed.** It is
components 1, 5 and 6, each published separately and never silently averaged. If the
release-date crawl does not reach pre-2023, component 5 enters only from 2023.

Two known defects cap components 1 and 2 and are not fixed at the time of writing: nothing
resamples (production runs at 44,100 Hz, the test suite at 22,050), and chroma's
linear-frequency grid gives pitch class A three times C#'s share of bins. Both are recorded
in `docs/calibration.md`. Their existence means the audio components are lower bounds. It
does not license re-running the analysis after fixing them and reporting whichever result is
better — if they are fixed, the preregistered specification is re-run once and **both**
results are reported.

## Primary specification

One test. Everything else in this document is secondary.

**Panel.** Country-week, 2017-01-01 to the last complete week, markets with at least 104
weeks of chart coverage. Weekly rather than daily: the macro covariates are monthly or
quarterly, and daily chart noise buys nothing.

Two boundaries the first draft left open, settled here before the run. A week enters if it
*begins* on or after 2017-01-01, not if it contains that date — 2017-01-01 is a Sunday, so
the week containing it is six-sevenths a 2016 observation. And a week enters only if it
carries at least **five chart days**: a one-day average and a seven-day average are not the
same measurement, and 12.6% of the frame was below seven days with 559 rows resting on a
single day. Mixing them is the coverage failure this project has already met four times, in
which a change in how much an archive published reads as a change in what people listened
to.

**Model.**

```
index[c,t] = α[c] + δ[t] + β · unemployment[c,t] + ε[c,t]
```

Country fixed effects `α[c]` absorb "Brazilians like happier music". Date fixed effects
`δ[t]` absorb global hits and worldwide trends, which is what makes this different from the
existing literature. Standard errors clustered by country.

**Primary outcome:** component 6, chart concentration (HHI). It is chosen as primary because
it is the best-measured of the three — it needs no audio, no identity resolution and no
external service, and its only limitation is coverage rather than accuracy.

**Primary covariate:** the national unemployment rate, OECD harmonised where available.

**Direction predicted in advance:** β > 0. Worse conditions, more concentrated listening —
fewer songs taking a larger share. Stated now so it cannot be rationalised later.

**Decision rule:** two-sided test at α = 0.05, on the **restricted wild cluster bootstrap**
(Webb weights, 9,999 replications), not on the cluster-robust t. The nominal cluster count
overstates the effective one badly here: national unemployment swings ten points in Greece
and one or two in Japan, so after fixed effects the top three countries carry 58% of the
covariate's variance and the effective count is about **7 of 37**. Measured on this panel's
own structure, cluster-t at a nominal 5% rejects 9.2% of the time, its standard error runs
12.5% small, and its interval is 17% too narrow — which is exactly the instrument that would
convert this study's expected null into a headline. The bootstrap's size on the same
structure is 3.3%. The cluster-robust standard error is still reported; the bootstrap
replaces the reference distribution, not the standard error.

## Detrending

The killer confounder on the long spine is secular drift: music got shorter, louder and
faster over 68 years for reasons unrelated to GDP. Every long-spine test therefore runs on
cyclical deviations from trend, never on levels — HP filter, λ = 129600 monthly, with a loess
trend as the robustness check. That spine is a single country's time series, so there is no
date fixed effect available to absorb the drift, and filtering is the only defence.

**Amended before any run: the country panel runs on levels, not on filtered deviations.** An
earlier version of this document applied the filter there too "for consistency". That was
wrong on the merits — the date fixed effects already absorb every trend common across
markets, which is what the filter would be removing, so filtering as well would sweep out
variation twice and leave a coefficient whose meaning is hard to state. It also would have
cost a second run under the stopping rule below, since levels and filtered are two
specifications. Recorded here, before the specification has been executed, so the change is
visible in git history rather than asserted afterwards.

## Secondary analyses

Reported as a grid, with Benjamini-Hochberg correction across the whole grid, and never
presented as the headline:

- components 1 and 5 as outcomes, on the same specification
- consumer confidence and daily log FX change as alternative covariates. In Turkey or
  Argentina the currency *is* the felt crisis, and it moves daily, which matches the chart
  data's native frequency
- the long US spine, 1958-2026, against the Misery Index and NBER recession dates, with
  Newey-West standard errors and Granger causality tested in **both** directions
- event studies: `index[c,t] = α[c] + δ[t] + Σ β[k] · D[c,t−k] + ε`, k from −8 to +12 weeks,
  with an explicit pre-trend test on k < 0. Primary event COVID, using the Oxford stringency
  index as a daily per-country treatment with genuinely staggered timing

**The grid maximum is never the headline.** If the primary test is null and something in the
grid is significant, that is reported as an exploratory finding requiring replication, in
those words.

## Gates that can invalidate a result

Each of these runs before any finding is written up. A finding that fails one is not
reported as a finding.

1. **Placebo.** Randomly permute the macro series across countries, 1,000 times, and re-run
   the primary specification. If the true estimate does not sit outside the permutation
   distribution, there is no result. If the permutation distribution is not centred near
   zero, the specification is wrong.
2. **Coverage.** Any series whose components change availability mid-window is disqualified
   over that window. This project has already produced four defects whose shape imitated a
   real trend — a matcher that dropped 24% of tracks unevenly by country, a chart fallback
   anti-correlated with what it estimated, an archive that stopped publishing stream counts,
   and a throttled API read as an empty market. A discontinuity at a source boundary is the
   default explanation for any discontinuity, until it is ruled out.
3. **Depth.** All components are computed on charts truncated to a common depth. A change in
   how many rows a market publishes must not appear as a change in what it listens to.
4. **Leakage.** No component may be computed from data postdating the chart week it
   describes. Release dates are the risk: a crawled date is a fact about the recording, not
   about the week, and is safe; a "first charted" date is derived from the panel and is not.

## What would falsify the hypothesis

Stated so that it is falsifiable: **a primary estimate whose 95% confidence interval
contains zero, with the placebo distribution correctly centred, on a panel meeting the
coverage gate.** That is a null, and it is reported as the headline result with the same
prominence a positive finding would get.

## Stopping rule

The primary specification is run **once**. Not once per component, not once per covariate,
not once per detrending choice — once, as specified above.

If it is run again for any reason (a data fix, a bug, a coverage change), every run is
reported, in order, with what changed between them.

## Trading signal

Out of scope for this preregistration. Nothing in this document constitutes a claim that any
of it predicts an asset price, and no backtest is run under this specification. If that is
pursued it gets its own preregistration, written before it is run.

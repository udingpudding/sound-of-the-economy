# Results

The preregistered primary specification, run once, on 2026-08-22. `docs/methodology.md` is
the specification; it was committed before the macro series were ever tested against and
amended twice, both times before this run. Nothing below was chosen after seeing a number.

## The headline

**Null.** The 95% interval contains zero, the placebo distribution is centred, and the panel
passes the coverage gate. Under this study's own falsification criterion, that is the result.

```
hhi[c,t] = α[c] + δ[t] + β · unemployment[c,t] + ε[c,t]
```

| | |
|---|---|
| sample | 9,200 market-weeks, 37 markets, 2017-01-02 to 2026-03-16 |
| β (HHI per percentage point of unemployment) | **+6.52 × 10⁻⁵** |
| cluster-robust SE (CR1, by market) | 1.39 × 10⁻⁴ |
| **bootstrap p (restricted wild cluster, Webb, 9,999 reps)** | **0.681** |
| **bootstrap 95% interval** | **[−1.63 × 10⁻⁴, +2.93 × 10⁻⁴]** |
| cluster-t p / interval (reported, not used for the decision) | 0.641 / [−2.16 × 10⁻⁴, +3.46 × 10⁻⁴] |

The point estimate carries the sign predicted in advance — worse conditions, more
concentrated listening — and is nowhere near distinguishable from zero. A sign that survives
at p = 0.68 is not evidence of anything, and it is recorded here only because the direction
was preregistered and would have been reported the same way had it come out negative.

The decision rests on the bootstrap, per the specification. The cluster-t p-value is smaller
and would have been smaller still had the estimate been anywhere near the boundary; it is
printed above so the gap between the two is visible rather than hidden.

## What the null rules out

A null is only worth reading if it bounds something. The within-market standard deviation of
HHI is 0.004129, and of unemployment 1.51 percentage points — those are the sizes the fixed
effects leave to identify from.

| | in HHI | as a share of a within-market HHI sd |
|---|---|---|
| point estimate, per 1pp unemployment | +6.5 × 10⁻⁵ | +1.6% |
| interval, per 1pp | [−1.6, +2.9] × 10⁻⁴ | [−3.9%, +7.1%] |
| interval, per **one within-market sd** of unemployment (1.51pp) | | [−6.0%, +10.7%] |

So: a typical national unemployment swing moves chart concentration by at most about a tenth
of that market's own week-to-week variation in concentration, and the data cannot distinguish
that from nothing. An effect large enough to matter for the original hypothesis — economic
conditions visibly reshaping what a country listens to — is not there at this resolution.

This is a bound on **weekly chart concentration against unemployment**, not on the broader
idea. Components 1 and 5 (tempo, catalog share) are secondary outcomes and are not run here.

## Gates

All four ran before this was written up. None disqualifies the result.

**1. Placebo — passes.** 1,000 permutations of the macro series across markets. Mean placebo
coefficient **−4.41 × 10⁻⁶**: 3% of one standard error, and 7% of the observed estimate. The
distribution is centred, which is the condition that would otherwise have said the
specification itself manufactures the effect. Permutation p = 0.632, consistent with the
bootstrap's 0.681.

**2. Coverage — passes, and since this was written the evidence has been strengthened from a
level test to a direct one.** `docs/market-coverage.md` finds 97 market-days across 14 markets
where two independent archives both cover the same day; chart concentration computed from each
agrees within one per cent on 100% of them. So the measurement is source-invariant and the
boundary below is a gap in coverage, not a change in instrument.

**Coverage, as originally assessed —** The sources change
availability at the end of 2021: the Kaggle archive stops on 2021-11-22 and Internet Archive
coverage resumes in 2023. The estimation sample is therefore **95.0% pre-2022** (8,735 of
9,200 rows), with 10 rows in 2022 and 455 across 2023-2026 from nine markets.

That is a hole, not a level shift, and the distinction is what the gate turns on. The nine
markets that straddle the boundary show no discontinuity in HHI across it. Measured against
each market's own pre-boundary variation — the only comparison that means anything when
Greece's HHI is three times as volatile as Japan's — the largest gap between pre- and
post-boundary means is the US at 0.33 sd (−6.1 × 10⁻⁴); every other straddling market is
under 0.3 sd, and five are under 0.15. Given this project's history of
source boundaries imitating trends, the boundary was also tested by re-estimating without the
post-2022 tail entirely:

| | n | β | bootstrap p | bootstrap interval |
|---|---|---|---|---|
| primary | 9,200 | +6.52 × 10⁻⁵ | 0.681 | [−1.63, +2.93] × 10⁻⁴ |
| pre-2022 only | 8,735 | +9.54 × 10⁻⁵ | 0.664 | [−1.37, +3.27] × 10⁻⁴ |

Same sign, same magnitude, same null. The boundary drives nothing. This robustness check was
committed to before it was run and is reported here whatever it showed.

The caveat that survives the gate: this is substantively a **2017-2021 study**. Its
unemployment variation is dominated by COVID, and it barely touches the 2022-2023 inflation
shock. Date fixed effects absorb the global component of COVID, so identification comes from
markets meeting it on different timelines — which is the intended design — but a reader
should not take "2017-2026" as an evenly covered decade.

**3. Depth — passes.** HHI is computed per market-day on charts already truncated to a common
depth of 50 (`normalize.top_n`), so a market that publishes 200 rows and one that publishes
100 contribute the same measurement.

**4. Leakage — passes.** HHI is computed entirely from the chart week it describes. No
release dates, no audio, no external service enters the primary outcome.

## Effective cluster count

Reported because it is the reason the decision rule is what it is. After market demeaning,
three markets carry **56.9%** of the covariate's variance — Costa Rica 24.3%, Greece 21.0%,
Colombia 11.5% — against a nominal 37 clusters. This is the concentration that makes
cluster-t anti-conservative here (measured size 9.2% at nominal 5%, interval 17% too narrow)
and the bootstrap necessary. Had the estimate been near the boundary, the two would have
disagreed about significance; at p = 0.68 they agree, which is luck rather than vindication.

## Run log

The stopping rule requires every execution to be reported in order.

**Run 1 — 2026-08-22.** The numbers above. A first invocation on the same date computed both
the estimate and the placebo, then raised `AttributeError` in the reporting wrapper on a
field name (`result.observations` for `result.n_observations`) before printing anything. The
estimator seeds its RNG at a fixed default (`seed=20260822`), so the corrected invocation is
bit-identical: same data, same specification, same numbers. No result was observed and then
re-run, which is the behaviour the stopping rule exists to prevent. Recorded because "it
crashed before printing" is exactly the kind of claim that has to be checkable, and the seed
makes it so.

## What this does not settle

- **Argentina and Ukraine contribute no identification *here*.** Neither has an unemployment
  series, so neither is in the sample above. Both were given a daily FX covariate after this
  result was computed, which makes them available to the secondary grid but leaves the primary
  specification untouched: its sample is still 9,200 market-weeks across the same 37 markets,
  with the same values (HHI sums to 224.902298923, unemployment to 63503.391248 — recorded so
  a later reader can confirm the sample was not quietly altered under a published number).
- **One outcome, one covariate.** The preregistered secondary grid has since been run, in
  `docs/secondary.md`: chart concentration on FX, and catalog share on both covariates. All
  three are null and none survives Benjamini-Hochberg — consistent with this result rather
  than a second look at it. Tempo as an outcome and consumer confidence as a covariate are
  still unrun, for the reasons that document gives.
- **The audio defects have since been fixed** — the pitch-class weighting and the missing
  resampling, both in `docs/calibration.md`. `docs/methodology.md` says that if they are
  fixed, the preregistered specification is re-run once and both results reported. **That
  clause is not triggered here.** It exists so that a better audio component cannot be used
  to re-roll the headline, and the headline uses no audio: the primary outcome is chart
  concentration, computed from stream counts alone. The estimation sample and the estimate
  are byte-for-byte unaffected. What the fix changes is components 1 and 3, which are
  secondary and unrun.

# Evaluation protocol for Pipeguard 0.2

Committed before any 0.2 code was written. It extends [PROTOCOL.md](PROTOCOL.md);
data, slices, splits and metrics are unchanged unless stated here.

## Labelled notebooks (Draoui et al.)

- Development uses only the 450 non-test rows. The code is written against a copy of the
  dataset with the 164 test pairs removed. Test errors are not inspected.
- The finished version is committed and then scored once on the test split.
- Primary: preprocessing leakage, pair level, predicted by PG001 to PG004.
  Baseline: main at `d440bb3`.
- Secondary: overlap leakage, predicted by PG005 or the new PG007 (a model scored
  only on its own training rows). PG005 alone is also reported.
- PG008 and PG009 have no labels here. How often they fire is reported, and every
  development report is read, up to 40 per rule.
- A result that gets worse is reported as such.

## Blind corpus (v4)

One author writes `cases_v4.json` from the rule specification alone, without seeing
the new code. The authors of the code do not see the corpus until it is scored. The
first score is reported whatever it is. Cases fixed afterwards are counted separately.
A case whose expected result contradicts the specification is corrected and listed.

The corpus was finished before any 0.2 code was merged: 90 cases (45 leaky, 45 clean), SHA-256
`f0670db3aa718bdc25845f334ab68b2340d02ef19fa85bf0ea4b937b62fa9053`.

## PG006 precision

- Sample: 40 of the 109 development notebooks where `d440bb3` reports PG006, and 16 of the
  206 where it reports nothing although the file calls `train_test_split`
  (`random.Random(20261224)`), shuffled together.
- Two raters label every notebook independently. They know neither Pipeguard's
  output nor that flagged notebooks are in the majority.
- Two questions: (A) does one held-out set evaluate several models or settings (the
  definition of Yang et al.)? (B) do the shown scores inform a choice between them?
- Reported: agreement and Cohen's kappa, then precision for A and B with Wilson 95%
  intervals after disagreements are adjudicated.
- The raters are language-model agents, not people. The labels are published so that a
  person can check them.

# Current spatial-solver accuracy evidence

Both fresh captures use clean SoRoMoX main `42bd17efa1105931185e4f383e0a67d4d15beec2`,
matching the timing sweeps. See [validation notes](../../GVS_STABILITY.md).
Each system directory contains a public-API capture (`32.npz`), source metadata
(`32.json`), exported physical inputs, the independent full reference, a
seven-column convergence check, and `comparison.json`.

`reference_provenance.json` records exact equality of every exported array to
the reference inputs, reuse of the existing independent reference, and hashes
of the inputs, reference, and scripts. The SoRoMoX outputs and Jacobians are fresh.
`primal_checks.json` records finite captures and agreement of both primal modes.
`solver-selection-tests.log` records 27 passing CPU tests on the same source.

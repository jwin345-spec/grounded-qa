# Orbit documentation (sample corpus)

Orbit is a **fictional** job scheduler. The pages in `orbit-docs/` were written for the grounded-qa
examples and tests; the product, its commands and its defaults do not exist. Because the
facts are invented, a model cannot answer questions about Orbit from prior knowledge,
which makes this corpus useful for checking that answers come from the documents.

`golden.yaml` is the matching golden set used by `gqa eval`: answerable questions with the
file(s) that contain the answer, and questions the documents deliberately do not answer
(`expect_insufficient: true`).

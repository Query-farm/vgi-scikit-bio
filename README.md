<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">vgi-scikit-bio</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-scikit-bio/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-scikit-bio/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-scikit-bio/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-scikit-bio?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/scikit-bio/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-scikit-bio</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

**[scikit-bio](https://scikit.bio) for SQL** — a [VGI](https://query.farm)
worker that exposes biological sequence analysis, pairwise alignment, community
diversity (including phylogenetic), ordination, distance-matrix statistics,
compositional transforms, and phylogenetics to **DuckDB** as ordinary scalar,
aggregate, and table functions.

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/scikit-bio/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'skbio' AS skbio (
  TYPE vgi,
  LOCATION 'uvx --from git+https://github.com/Query-farm/vgi-scikit-bio@v0.4.1 vgi-scikit-bio'
);

-- GC content of a DNA sequence.
SELECT skbio.sequence.gc_content('ATGCGGATTACAGG') AS gc;

-- Reverse complement of a DNA sequence.
SELECT skbio.sequence.reverse_complement('ATGCGGATTACAGG') AS rc;

-- 3-mer composition of two reads (long format).
SELECT *
FROM skbio.sequence.kmer_frequencies(
  (
    SELECT * FROM (
      VALUES (1, 'ATGCGGATTACAGG'),
      (2, 'TTGCACGT')
    ) AS reads(id, seq)
  ),
  id := 'id',
  k := 3
);
```

## Documentation

- **[Orchard: vgi-scikit-bio](https://query.farm/products/orchard/connectors/scikit-bio/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/scikit-bio/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```sh
make pytest      # unit tests
make test-stdio  # DuckDB sqllogictest suite, worker as a subprocess
make test-http   # same suite against a local HTTP server
make test        # all of the above
```

## License

MIT, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm

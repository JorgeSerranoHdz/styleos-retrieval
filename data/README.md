# Local data

This directory contains source data and reproducible experiment outputs. The
artifacts are intentionally excluded from Git because they contain third-party
catalog data, images, local paths and large numerical matrices.

Expected local layout:

```text
raw/hm-menswear/catalog-r1/articles.csv
raw/hm-menswear/catalog-r1/images/
derived/hm-menswear/catalog-r1/
derived/evaluation/
```

`articles.csv` and the image source must be obtained by the researcher under the
source dataset's terms. The repository does not redistribute either. Scripts write
manifests and checksums alongside derived outputs so a local run can be audited
without committing the underlying catalog.

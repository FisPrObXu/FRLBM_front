# Data notes

The synthetic [demo](examples/README.md) opens without external data. The same directory contains the 27C18R pilot exports and explains how to locate the full input RAW for the archived project manifests.

For the full **60R-1W98-101** validation, use the original project and its source data if you have access to them. Verify these source properties before running the checks:

| Field | Expected value |
| --- | --- |
| Source in the original project | `dataset/source_dragonfly.raw` |
| Size | 4,140,000,000 bytes |
| SHA-256 | `801ba4d104e1cd7790915836f3de3655b21879956a4f7e6d2c1f8edff1f2c106` |
| Shape (ZYX) | `[2300, 1800, 500]` |
| Spacing | `9.31149e-06 m` |

Keep the input data and original geometry evidence together. The [validation record](docs/validation.md) identifies the exact ROI and threshold conventions.

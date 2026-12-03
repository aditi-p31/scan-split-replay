# Where offline document splitters need corrections

December 2, 2026. We replayed five publicly available methods or model configurations on the same pages in each batch, then tested two printed-text rules and a compression recipe. The practical question was whether there is enough consistent room to train a new offline model for people who scan several documents together.

**Decision: defer training.** Several workloads have substantial errors. Which method an operator should use depends on the paperwork. An existing image model recovered every UK letter, another found all IRS notice boundaries, and printed pagination explained most boundaries in a synthetic scanner packet. The small improvement from combining text rules with an image model on the main benchmark recovered no additional complete batches. A useful next test is whether unrelated operators see the same unresolved error after trying the strongest inexpensive baseline on their own batches.

## Matched comparison

Each cell gives **extra cuts / missed cuts**. If a single document is incorrectly split in two, that is one extra cut. The mandatory first page of each stack earns no credit. All methods saw the same ordered pages, with released OCR or locally available text for methods that use it. The four columns answer different questions and are kept separate. [All counts and complete-batch scores](results/comparison.csv)

| Method | Public benchmark, 305 pages / 19 batches | Synthetic office packet, 94 / 1 | IRS sample notices, 38 / 4 | UK letters, 41 / 4 |
|---|---:|---:|---:|---:|
| Nutrient v1 image only | 6 / 21 | 1 / 27 | 23 / 0 | 0 / 0 |
| Nutrient v1 image and text | 6 / 22 | 1 / 28 | 23 / 0 | 0 / 0 |
| TurboPSS Tobacco800 image | 88 / 22 | 40 / 10 | 3 / 0 | 1 / 1 |
| Papercut text similarity | 104 / 11 | 2 / 26 | 3 / 8 | 4 / 4 |
| Papercut trained text classifier | 1 / 56 | 0 / 35 | 0 / 11 | 0 / 8 |
| Printed cues, first version | 0 / 68 | 0 / 2 | 0 / 11 | 0 / 8 |
| Printed cues, revised | 0 / 67 | 0 / 2 | 0 / 2 | 0 / 8 |
| Revised cues with Nutrient image fallback | 6 / 19 | 1 / 2 | 5 / 0 | 0 / 0 |
| Keep each batch intact | 0 / 71 | 0 / 35 | 0 / 11 | 0 / 8 |

The main benchmark contains 90 documents. Nutrient image only recovered both ends of 51 documents and every boundary in 10 of 19 batches. Adding revised cues recovered 54 documents and the same 10 complete batches. One 70-page batch contributed nine of the image model's 27 corrections. On the IRS notices, Tobacco800 recovered three of four batches exactly. On the UK letters it recovered three of four and Nutrient recovered four of four.

### What the labels establish

- The primary sample contains ten complete OpenPSS SHORT test streams with 253 pages of Dutch public records and nine complete Nutrient our200 test streams with 52 pages of synthetically concatenated documents. We deliberately included varied stack sizes and boundary densities. These are selected test streams, including one of the model publisher’s own benchmarks. They do not estimate accuracy across an industry. The OpenPSS mirror supplies 224 × 224 rasters. [OpenPSS paper](https://doi.org/10.1007/978-3-031-72437-4_24) · [OpenPSS mirror](https://huggingface.co/datasets/nutrientdocs/openpss-mirror) · [Nutrient benchmark](https://huggingface.co/datasets/nutrientdocs/doc-split-benchmark)
- The 94-page bilingual office packet is a public scanner fixture. Its publisher supplied no page-level answer key. A visual review performed before seeing predictions identified 36 documents, with three ambiguous boundary positions involving a blank page and an enclosure. Excluding those positions leaves 26 image-model errors and one printed-rule error. The first rule was written after inspecting this packet. [Paperless-gpt fixture](https://github.com/icereed/paperless-gpt/pull/1165)
- The 15 IRS sample notices and 12 UK government letters are complete public PDFs concatenated into batches. Their original file boundaries supply the labels. These clean PDFs contain native text. The first printed rule found zero of the 11 IRS boundaries. We revised it after examining the IRS pages. The revised rule was fixed before evaluating the UK holdout, where it found zero of eight on its own. [IRS notices](https://www.irs.gov/downloads/notices) · [UK decision letters](https://www.gov.uk/government/publications/local-government-reorganisation-decision-letters-to-council-leaders)
- No exact image bytes or normalized nonempty page text were shared across the four evaluation columns. Two image pairs repeat within a single original OpenPSS stream. The model publisher's pretraining overlap is unknown. No independent deployment, production review time, or operator acceptance was measured.

### Models and operating points

We ran the original Nutrient v1 ONNX checkpoint on CPU using the image encoder, sequence head and CRF. For image-only inference we disabled the text branch. The table uses a pilot cutoff of 0.50 on the beta-calibrated marginal. On the primary slice, applying the README's raw cutoff of 0.50 gave six extra and 20 missed cuts. Applying the demo's default slider of 0.80 with v1 selected gave zero extra and 47 missed cuts. Neither alternative changed the IRS or UK outcome. These comparisons reuse the same local scores. Nutrient's commercial v2 has no publicly downloadable weights and was outside this offline test. [Versioned v1 checkpoint](https://huggingface.co/nutrientdocs/doc-split-v1/tree/dccadc69dd4ae69c63f42aa6715f249c6e5e6cf8) · [Upstream cutoffs](results/upstream-operating-points.csv) · [Demo source](https://huggingface.co/spaces/nutrientdocs/doc-split-demo/blob/803671733cfa1c1f6591145528e03866242bd5fd/app.py) · [v2 availability](https://huggingface.co/nutrientdocs/doc-split-v2)

The Tobacco800 run used TurboPSS 0.1.1 and its published single-page VGG16 image checkpoint. The Papercut classifier used the upstream TF-IDF/XGBoost recipe on 5,242 pages from 53 separate OpenPSS training streams. Each text method used the available page text. The office packet required local German and English OCR. [TurboPSS release](https://pypi.org/project/turbopss/0.1.1/) · [Papercut implementation](https://github.com/tieo/papercut/tree/d17111fc1de83ecd99e0e51a1e8bda977d684b1a)

### Can a smaller download preserve the image model?

For ordinary ONNX Runtime dynamic per-tensor INT8 quantization of constant-weight matrix operations, the three-file bundle fell from **463 MB to 129 MB** (decimal). On 305 pages, boundary F1 fell from **0.787 to 0.179**, and exact batches from 10 to four. Selecting a threshold on the other batches within each source recovered F1 to 0.388. In one fresh process per format on an Apple M2, a 16-page run took 35.44 seconds with FP32 and 25.97 seconds with INT8. Peak resident memory was 2.24 GB and 1.29 GB respectively. Other CPU work and operating-system caching limit this timing comparison.

A 17-page diagnostic localized the largest change to the image encoder. Keeping that encoder at FP32 and compressing the head preserved all 15 optional decisions on those pages and saved 63 MB. Compressing the encoder while keeping the original head missed all four internal starts. The diagnostic is too small to qualify the head-only variant for release. The operators' replay uses the original FP32 weights.

## The next decision

Run the [offline replay](REPLAY.md) or the PDF runner on previously corrected batches selected before examining scores. Record extra cuts, missed cuts, complete stacks, and actual minutes spent on review. Compare against the operator's current workflow. If a costly failure recurs at independent sites and the existing alternatives still miss it, freeze a held-out source and train specifically for that failure. A quick rule, threshold change or existing model that already solves it should remain the baseline.

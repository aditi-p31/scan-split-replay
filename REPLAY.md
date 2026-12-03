# Replay confirmed PaperlessSplit batches locally

Use the read-only adapter with a deliberately copied export of already-imported batches from PaperlessSplit **0.2.0**, revision `8900c51e64882d4220df4060fcf3bc3e5c673bb9`. Run it on a trusted local machine only after obtaining permission to process the selected records. Export before the app's retention cleanup removes the batch. Choose a private directory outside any shared or synced folder.

## Start with two saved batches

Find two consecutive imported batch IDs. Copy just `state.json` for each batch into `private-export/batches/<batch ID>/state.json`. The IDs are the 12 lowercase hexadecimal characters used for the app's batch directories. From the PaperlessSplit Compose directory, use the following commands with the default `paperless-split` service and `/data` mount. Replace both example IDs before running them.

```sh
umask 077
pilot=$(mktemp -d "$HOME/split-pilot.XXXXXX")
for id in 012345abcdef fedcba543210; do
  mkdir -p "$pilot/batches/$id" || exit 1
  docker compose cp "paperless-split:/data/batches/$id/state.json" \
    "$pilot/batches/$id/state.json" || exit 1
done
```

From the replay package directory, use Python 3.9 or newer. The state-only check uses the Python standard library and reads just the selected state files. It scores the workflow's saved suggestions against the confirmed boundaries on eligible batches.

```sh
python3 replay_local.py --confirmed-local-export "$pilot" --state-only > "$pilot/counts.json"
```

Check `paired_baseline.eligible_batches`, `ineligible_counts`, and `stored_suggestion` in `counts.json`. The report marks `state_only` as true and sets `replay_image_px` and `offline_teacher` to null. If neither batch is eligible, `stored_suggestion` is also null. Use the aggregate counts when reporting results. Keep `state.json` private because it contains local review metadata.

## Add preview validation or image inference

Copy the preview files for the same batches to this layout, preserving exact names.

```text
private-export/
  batches/
    <12-hex batch ID>/
      state.json
      large/
        <original page ID padded to at least four digits>.jpg
      large_raw/
        <original page ID padded to at least four digits>.jpg
```

Include `large_raw` files where the page has nonzero `skew` and the operator switched `deskew` off. These are the pinned app's AI input previews. The app writes the edited reading order and frozen imported document groups in `state.json`. A finished document PDF alone cannot reconstruct that lineage. [Pinned state and grouping](https://github.com/Eckham/paperless-split/blob/8900c51e64882d4220df4060fcf3bc3e5c673bb9/app/models.py) · [Pinned analysis reset and rendering](https://github.com/Eckham/paperless-split/blob/8900c51e64882d4220df4060fcf3bc3e5c673bb9/app/jobs.py)

Both commands below require Python 3.9+ and Pillow. Replay also requires NumPy, ONNX Runtime, and three already downloaded files from Nutrient doc-split-v1 revision `dccadc69dd4ae69c63f42aa6715f249c6e5e6cf8` in one directory: `image_model.onnx`, `head.onnx`, and `crf.json`. Provide `--teacher-python` if that model environment uses a different executable. [Nutrient model snapshot](https://huggingface.co/nutrientdocs/doc-split-v1/tree/dccadc69dd4ae69c63f42aa6715f249c6e5e6cf8)

```bash
python replay_local.py \
  --confirmed-local-export /path/to/private-export --validate-only

python replay_local.py \
  --confirmed-local-export /path/to/private-export \
  --model-dir /path/to/local/model-snapshot
```

The adapter accepts only schema version 1 in imported state. It walks edited page order, uses original page IDs to find their previews, and cross-checks the retained document groups and edits against the imported records. It crops in preview coordinates before clockwise rotation, applies any confirmed faint-page contrast setting, and uses the active deskew preview as the live app does. Set `--image-px` to match an operator's preprocessing setting if it differed from the app default of 1,000. Replay uses the image-only teacher with its own default cutoff of `--tau 0.5` on the CRF marginal after applying the model card’s beta calibration. Nutrient’s ONNX example uses a raw CRF cutoff of 0.5. With v1 selected, the Nutrient demo’s slider defaults to 0.80 on the calibrated scale. The comparison script in the pinned app always picks `large`; live analysis and this replay pick `large_raw` when an operator switched deskew off. [Nutrient model card](https://huggingface.co/nutrientdocs/doc-split-v1/commit/dccadc69dd4ae69c63f42aa6715f249c6e5e6cf8) · [Pinned Nutrient demo](https://huggingface.co/spaces/nutrientdocs/doc-split-demo/blob/803671733cfa1c1f6591145528e03866242bd5fd/app.py) · [Pinned image transform](https://github.com/Eckham/paperless-split/blob/8900c51e64882d4220df4060fcf3bc3e5c673bb9/app/pdf_ops.py) · [Pinned cloud comparison](https://github.com/Eckham/paperless-split/blob/8900c51e64882d4220df4060fcf3bc3e5c673bb9/tools/compare_split.py)

Blank and manually deleted pages are omitted using the confirmed review marks. Separator sheets re-enter as context, as in the app's reset path. Scoring masks them because the teacher predicts boundaries only. For each imported document, its first retained page is the reference start, including when an earlier page that held the original split mark was removed. The first retained page in each batch is excluded from boundary scoring. `exact_retained_batches` measures exact boundary placement only over those retained pages and includes trivial one-page retained batches. This replay does not measure page removal, sorting, crop discovery, or the full first-pass ADF workflow. Batches with retained excluded documents, missing previews, invalid state or mismatched imported records are skipped as whole batches. Report the skip counts alongside accuracy. [Pinned import grouping](https://github.com/Eckham/paperless-split/blob/8900c51e64882d4220df4060fcf3bc3e5c673bb9/app/models.py)

`paired_baseline` compares the app’s saved suggestions and the offline teacher against the same reviewed boundaries on eligible batches. It requires a successful full analysis with a saved verdict hint for every retained page after the first retained page, no sort history, and the complete original page order as verified against the source page counts. It also requires the saved suggestion to match the reviewed order, crop, rotation, deskew preview and contrast. Both snapshots must agree on which pages were removed as preparation blanks. These blanks are omitted from both paths, and stored groups are scored at their first retained page. Changed removals, unchanged separator sheets, other removals, and document exclusions make a batch ineligible. PaperlessSplit also saves suggestions from failed analyses and partially reanalyzed ranges, and can copy those suggestions to a manually divided batch. Those snapshots may contain stale decisions or decisions made with different context. [Pinned analysis and batch division](https://github.com/Eckham/paperless-split/blob/8900c51e64882d4220df4060fcf3bc3e5c673bb9/app/jobs.py#L377) · [Pinned full-window validation](https://github.com/Eckham/paperless-split/blob/8900c51e64882d4220df4060fcf3bc3e5c673bb9/app/splitter.py#L65)

Each otherwise replayable batch that fails pairing contributes one reason to `ineligible_counts`. `--validate-only` reports stored-suggestion counts against reviewed boundaries and leaves the offline teacher comparison null. With inference enabled, both nested scores use exactly the eligible set. The export does not record the historical render size or all analysis settings. `replay_image_px` records the replay’s setting, so the comparison measures the saved workflow and local replay on matched pages without claiming identical historical pixels or windowing. [Pinned analyzer settings use](https://github.com/Eckham/paperless-split/blob/8900c51e64882d4220df4060fcf3bc3e5c673bb9/app/jobs.py#L413)

The command makes no API calls, reads the copies without editing them, and outputs aggregate JSON counts only. In preview and image inference modes, prepared images, the manifest and any page-level predictions live in a private temporary directory that normal completion and handled errors remove. A forced interruption or machine crash can leave that directory behind. Use `TMPDIR` on private local storage if required. Check the counts for disclosure risk before sharing results from a very small or identifiable sample. State, scan images and model predictions should stay with the operator.

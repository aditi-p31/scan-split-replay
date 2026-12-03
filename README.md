# Scan split replay

Maintained by Aditi Patodiya. [GitHub](https://github.com/aditi-p31) · [Hugging Face](https://huggingface.co/aditiPatodiya)

Measure how often a document splitter would disagree with the decisions you already made on your scanner batches. Replay runs on your CPU and prints aggregate counts. On four batches of IRS notices, Nutrient's open model added 23 extra cuts. On four batches of UK government letters it found every boundary exactly. [Pilot results](RESULTS.md) · [Nutrient model card](https://huggingface.co/nutrientdocs/doc-split-v1)

## Try it on two scanner batches

Choose two consecutive batches you have already reviewed. If you kept the splitter's original suggestions, you can compare them with your confirmed starts in a browser. Enter just the page numbers. The result shows which cuts were extra, which starts were missed, and how many batches matched exactly. Use original PDF positions and keep the same page order for both lists. [Compare cuts in the browser](https://aditipatodiya-scan-split-replay.static.hf.space/#check-batch)

The release also includes `check-batch.html` for offline use. For PaperlessSplit 0.2.0, the state-only check reads the two saved batch records and computes these counts locally with Python's standard library. For other PDFs, the printed-cue and image modes below can generate predictions. [PaperlessSplit instructions](REPLAY.md#start-with-two-saved-batches) · [Download v0.2.0](https://github.com/aditi-p31/scan-split-replay/releases/download/v0.2.0/scan-split-replay.zip)

What mistake kept taking time to correct? If you choose to share your results, include the splitter name, aggregate counts, and review time if measured. Tell us if you used it on a later batch. Keep scans, filenames, document text, and batch records on your machine. [Operator feedback form](https://github.com/aditi-p31/scan-split-replay/issues/new?template=operator-pilot.yml)

## Run with printed cues

Use Python 3.11 from the folder containing the replay files. Rules-only mode checks printed page numbers and reference identifiers in the PDF's text layer. Its only Python dependency for PDFs with embedded text is PDFium through `pypdfium2`. It runs offline without downloading model weights.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install 'pypdfium2==5.12.1'
```

To try the tool without supplying paperwork, assemble a six-page example from four public IRS sample notices. The first command downloads the originals and verifies their checksums. The second evaluates the known starts locally.

```sh
.venv/bin/python make_public_example.py example-notices
.venv/bin/python replay_pdf.py example-notices/jobs.json --rules-only
```

The printed-cue rule recovered all four notices. The sample was among those used to develop the revised rule.

For your own batches, keep the known start pages in a local JSON file, for example `jobs.json`. Number pages starting at one. Each PDF is one feeder batch in original reading order. The example describes a batch containing documents on pages 1–3, 4–7, and 8 through the end.

```json
[{"pdf": "batch.pdf", "starts": [1, 4, 8]}]
```

```sh
.venv/bin/python replay_pdf.py jobs.json --rules-only > replay-results.json
```

The output includes `pages_with_text`, preparation time, and the reference outcomes of splitting every page or keeping each stack intact. If the input has no text, the report omits the printed-cue comparison and includes a reason. For scanned PDFs, install Pillow and local Tesseract with the appropriate language packs, then enable OCR on textless pages.

```sh
.venv/bin/python -m pip install 'pillow>=10'
.venv/bin/python replay_pdf.py jobs.json --rules-only --ocr-languages eng+deu > replay-results.json
```

## Add image-model comparisons

Use a few gigabytes of available RAM. Install the image dependencies and download the three pinned model files once. They total 463 MB. Inference runs offline.

```sh
.venv/bin/python -m pip install 'numpy>=1.24,<2.1' 'onnxruntime==1.19.2' 'pillow>=10'
mkdir -p weights
base=https://huggingface.co/nutrientdocs/doc-split-v1/resolve/dccadc69dd4ae69c63f42aa6715f249c6e5e6cf8
for file in image_model.onnx head.onnx crf.json; do
  curl --fail --location --retry 2 "$base/$file" --output "weights/$file" || exit 1
done
.venv/bin/python replay_pdf.py jobs.json --model-dir weights > replay-results.json
```

The image run includes the printed cues plus a combined comparison that uses the image model for undecided boundaries. It accepts the same optional OCR flag. On the six-page example, the pinned image model added two extra cuts and missed none.

An optional second image baseline uses the Tobacco800 VGG16 checkpoint. Install TurboPSS 0.1.1 with its `local-multimodal` extra in a Python 3.12 environment and download the single-page image weights listed in its instructions. Add `--tobacco-weights /path/to/tobacco800_image_single-page.hdf5 --tobacco-python /path/to/that/environment/bin/python`. The runner verifies the weight checksum and executes the image branch locally. [TurboPSS installation and weight source](https://pypi.org/project/turbopss/0.1.1/)

Use batches you fully reviewed previously. Choose consecutive batches from normal use before examining any scores. Include single-document batches if they occur in practice. Documents with uncertain attachment or separator conventions need a consistent local labeling rule. For PaperlessSplit 0.2.0 exports, use the separate [PaperlessSplit adapter](REPLAY.md) to honor confirmed page edits and mask removed separators.

`fp` counts extra cuts, `fn` counts missed cuts, and `exact_batches` counts stacks in which every boundary was correct. `exact_docs` counts documents whose first and last page both matched. The first page is always a start and earns no credit in boundary metrics. An `fp` or `fn` is a correction count. Measuring time saved requires separately timing the operator's review.

Image inference and optional OCR create temporary page images locally. The runner removes temporary artifacts on normal completion. Choose private temporary storage. There is no upload step. Review the aggregate output before sharing it. For a useful pilot report, record the mode, model revision if used, type of paperwork, number of batches, manual-review time if measured, and whether you chose to use the tool a second time.

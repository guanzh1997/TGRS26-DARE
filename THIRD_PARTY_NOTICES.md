# Third-party code and resources

- `third_party/open_clip/` is the historical OpenCLIP fork used by the main
  experiment, obtained from the local main-experiment source snapshot. Upstream:
  <https://github.com/mlfoundations/open_clip>. Its MIT license is retained in
  `third_party/licenses/OpenCLIP-LICENSE`. The model/transformer fork originated
  from HarMA; its Apache-2.0 license is retained in
  `third_party/licenses/HarMA-LICENSE`.
- The CLIP tokenizer and its BPE vocabulary originate from
  <https://github.com/openai/CLIP>. The vocabulary is a tokenizer resource, not
  a neural-network weight. Its MIT license is in
  `third_party/licenses/CLIP-LICENSE`.
- `dare/randaugment.py` is retained from the historical training source, without
  changes to its augmentation operations. It inherits the source project's
  licensing terms in `third_party/licenses/HarMA-LICENSE`.

Only the ViT-B/32 architecture configuration is included. Historical third-party
backbone implementation details are retained for compatibility; they do not
include baseline, ablation, sensitivity or multiseed experiment drivers.

The only functional change to the vendored Python implementation is a relative import in
`modified_resnet.py`, so it can be imported under `third_party.open_clip` without
installing a different OpenCLIP version. Other changes are limited to whitespace
and line-ending normalization.

No new blanket license is assigned to the authors' project-specific code by
this cleanup. The third-party licenses above continue to apply to their
respective files. Dataset and pretrained-model licenses are separate; those
artifacts are not distributed here.

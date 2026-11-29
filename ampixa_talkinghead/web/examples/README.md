# Bundled example inputs

The local web app uses all four files. The installed `talkinghead --example` command uses
`face15.jpg` and `english_female_2.wav`. The copies match the repository examples byte for byte.

Photo credits and source pages are in the [example inventory](https://github.com/Ampixa/talkinghead/blob/main/examples/ATTRIBUTION.md).
The speech clips are from [Google FLEURS](https://huggingface.co/datasets/google/fleurs) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The photos are [CC0](https://creativecommons.org/publicdomain/zero/1.0/).

| file | bytes | SHA-256 | role and source | licence |
|---|---:|---|---|---|
| `face08.jpg` | 185422 | `9421132b6d4d3f50c8098aab5927af362969d9f8e6f5c4dfd5a2cabd791ee011` | Demo face copied from `examples/faces/face08.jpg`; Angelina Litvin, Wikimedia Commons | CC0 |
| `face15.jpg` | 164534 | `bcea616902cd7d1a4766247f2509935ca54fee3e1635b56711c7e7bdbd28c9a2` | Demo face copied from `examples/faces/face15.jpg`; Jeremy Bishop, Wikimedia Commons | CC0 |
| `english_female_2.wav` | 274638 | `e5a3bcfed0fc33d60499fac94c0f47a7cdda8f094b2dc1a02f5288748b1d3bb1` | Demo speech copied from `examples/audio/english_female_2.wav`; Google FLEURS | CC BY 4.0 |
| `english_male_2.wav` | 291918 | `5f138a46ad710a639c563a4085c403e2b7a6935fab4ec2ab199f8cf27c6bff73` | Demo speech copied from `examples/audio/english_male_2.wav`; Google FLEURS | CC BY 4.0 |

Created by Codex, session `/root`, on 2026-11-26 UTC in
`ampixa_talkinghead/web/examples` (this folder). Inputs are the named tracked
repository examples at revision `65aa296`. Purpose and current consumer: packaged inputs for the CLI and local web demo.
Status: `active`; owner: Ampixa; last reviewed: 2026-11-29; next review: when the examples or either consumer changes.
Delete when both consumers retire these examples. Reproduce by copying the named source files. These files are
tracked in Git; Git history is the restore mechanism. They are not on Hugging Face as a separate artifact set.

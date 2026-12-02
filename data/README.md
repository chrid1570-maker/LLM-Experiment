# Data

Generated and downloaded data goes here and is not committed (see `.gitignore`).

| Path | How to obtain |
|------|---------------|
| `toy/toy.jsonl` | `python scripts/make_toy_data.py`: a tiny offline set for smoke tests |
| `synth/*.jsonl` | `python -m upd.data.build synth ...`: length-scaled HotpotQA / MuSiQue (design §3.4) |
| `decomp/*.jsonl` | `python -m upd.data.build teacher ...`: decomposer SFT, DPO and RL data |
| `ruler/ruler_<len>.jsonl` | Generate with NVIDIA's RULER scripts (github.com/NVIDIA/RULER) at each length |
| `musique/*.jsonl` | Official MuSiQue release (github.com/StonyBrookNLP/musique) |
| `loong/loong.jsonl` | Loong release (github.com/mozerwang/loong), converted to the fields in the exp2 config |
| `loogle_v2/test.jsonl`, `longbench_pro/test.jsonl`, `strategyqa/dev.jsonl` | Each benchmark's official release, converted to JSONL |

BABILong, LongBench v2, HotpotQA and GSM8K are downloaded from the Hugging Face Hub automatically (needs `pip install -e '.[hf]'`).

"""Build a tiny, fully synthetic toy set for offline smoke tests (no downloads).

Each toy example is a two-hop question about fictional people, embedded in
distractor paragraphs at several lengths with the length-scaling code used
for the real experiments.

    python scripts/make_toy_data.py [--out data/toy/toy.jsonl]
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from upd.data.loaders import save_jsonl  # noqa: E402
from upd.data.schema import Example  # noqa: E402
from upd.data.synth import length_scaled_set  # noqa: E402
from upd.segmentation import Document  # noqa: E402

FIRST = ["Alma", "Boris", "Chen", "Dara", "Emil", "Farah", "Goran", "Hana", "Ivo", "Jun", "Kira", "Luca"]
LAST = ["Varga", "Okafor", "Lindqvist", "Moreau", "Tanaka", "Silva", "Novak", "Haddad", "Kowal", "Reyes"]
CITIES = ["Port Elm", "Wexmoor", "Caldera Bay", "Northfold", "Ostrava Vale", "Lumen City", "Saltmarsh",
          "Brightwater", "Kestrel Point", "Amberly"]
FILMS = ["Night Harbor", "Glass River", "The Quiet Orchard", "Paper Lanterns", "Iron Meadow", "Blue Signal",
         "Winter Ledger", "The Ninth Bridge"]
TOPICS = ["the history of canal building", "regional weather patterns", "a local football league",
          "trade in dried fish", "the restoration of an old library", "tram timetables", "a botanical survey",
          "municipal tax reform", "a choir competition", "the migration of starlings"]


def distractor(rng: random.Random) -> Document:
    t = rng.choice(TOPICS)
    sents = [f"This passage discusses {t}.",
             f"Records from {rng.randint(1850, 2020)} describe it in some detail.",
             f"Local writers noted that {rng.choice(FIRST)} {rng.choice(LAST)} attended a meeting about it.",
             f"The discussion continued for {rng.randint(2, 40)} weeks without a clear outcome.",
             "Several archives keep copies of the original reports."]
    return Document(" ".join(sents), title=t.capitalize())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/toy/toy.jsonl")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--lengths", type=int, nargs="+", default=[300, 2000, 8000])
    a = ap.parse_args()
    rng = random.Random(0)
    seeds = []
    for i in range(a.n):
        film = FILMS[i % len(FILMS)]
        director = f"{FIRST[i]} {LAST[i % len(LAST)]}"
        city = CITIES[i % len(CITIES)]
        e1 = f"{film} is a drama film directed by {director}."
        e2 = f"{director} was born in {city}."
        docs = [Document(e1 + " It premiered at a small festival.", film),
                Document(e2 + " They studied painting before turning to film.", director)]
        seeds.append(Example(id=f"toy{i}", dataset="toy", question=f"Where was the director of {film} born?",
                             context=docs, answers=[city], metric="contains", evidence=[e1, e2],
                             gold_decomposition=[f"Who directed {film}?", "Where was that person born?"]))
    pool = [distractor(rng) for _ in range(3000)]
    out = length_scaled_set(seeds, a.lengths, ["dispersed", "clustered"], pool, seed=0)
    save_jsonl(out, a.out)
    print(f"wrote {len(out)} toy examples to {a.out}")


if __name__ == "__main__":
    main()

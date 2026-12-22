#!/usr/bin/env python3
"""
Check how well BGE-M3 finds records by meaning, and pick the similarity limit.

Uses made-up records and questions only. Needs Python and a local Ollama with
``ollama pull bge-m3``; nothing from Home Assistant.

  python hga_rag_meaning_eval.py http://localhost:11434
"""

from __future__ import annotations

import json
import math
import sys
import urllib.request

REC = [
    "Pojačalo se nije uključilo kada je pušten strimer",
    "Klima je grejala iako je prozor bio otvoren",
    "Zvono na vratima ne zvoni",
    "Ovlaživač je ostao bez vode tokom noći",
    "Prečišćivač radio na 100 posto zbog dima iz komšiluka",
    "Ruter se restartovao i internet nije radio sat vremena",
    "Veš mašina je završila pranje posle ponoći",
    "Frižider je ostao otvoren deset minuta",
    "Lampa u hodniku treperi",
    "Televizor nije reagovao na daljinski",
    "Curenje ispod sudopere otkriveno senzorom",
    "Bojler je ostao uključen ceo dan",
    "Robot usisivač se zaglavio ispod kreveta",
    "Kamera u dvorištu izgubila vezu",
    "Roletne u spavaćoj sobi se nisu spustile",
    "Baterija senzora pokreta u kupatilu je prazna",
    "Struja nestala u kraju na pola sata",
    "Muzika se prekinula jer je nestao wifi",
    "Rerna je ostala upaljena posle ručka",
    "Grejanje je isključeno jer niko nije bio kod kuće",
]
# (question, expected record number or None) ; kind of wording
Q = {
    "iste reči": [
        ("kada se pojačalo nije uključilo", 0),
        ("sećaš li se da je klima grejala", 1),
        ("istorija problema sa zvonom", 2),
        ("kada je ovlaživač ostao bez vode", 3),
        ("šta je bilo sa ruterom ranije", 5),
        ("sećaš li se curenja ispod sudopere", 10),
        ("kada je bojler ostao uključen", 11),
        ("kada se usisivač zaglavio", 12),
        ("sećaš li se da je kamera izgubila vezu", 13),
        ("kada je rerna bila upaljena", 18),
    ],
    "drugim rečima": [
        ("sećaš li se kada pojačivač nije hteo da se upali", 0),
        ("da li se ranije desilo da poplavi kuhinja", 10),
        ("kada nismo imali struju", 16),
        ("kada je poslednji put bio problem sa mrežom", 5),
        ("sećaš li se kvara na roletni", 14),
        ("kada je vazduh bio zadimljen", 4),
        ("sećaš li se da je telefon na ulazu bio pokvaren", 2),
        ("kada je šporet ostao uključen", 18),
        ("sećaš li se da je usisivač stao", 12),
        ("kada je voda ostala da se greje ceo dan", 11),
    ],
    "ne treba ništa": [
        ("uključi klimu", None),
        ("koliko je sada vlažnost", None),
        ("zdravo, kako si", None),
        ("pusti Dire Straits", None),
        ("sećaš li se kada je pas bio kod veterinara", None),
        ("kada je bio servis automobila", None),
    ],
}


def embed(url: str, texts: list[str]) -> list[list[float]]:
    """Return unit vectors from Ollama."""
    request = urllib.request.Request(  # noqa: S310 - address given by the user
        f"{url.rstrip('/')}/api/embed",
        data=json.dumps({"model": "bge-m3", "input": texts}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as reply:  # noqa: S310
        vectors = json.load(reply)["embeddings"]
    return [[x / math.hypot(*v) for x in v] for v in vectors]


def main(url: str) -> None:
    """Print correct answers per kind of question for several limits."""
    records = embed(url, REC)
    scored = {
        name: [
            (want, [sum(map(float.__mul__, q, r)) for r in records])
            for q, (_, want) in zip(embed(url, [q for q, _ in rows]), rows, strict=True)
        ]
        for name, rows in Q.items()
    }
    for limit in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        parts = []
        for name, rows in scored.items():
            good = 0
            for want, sims in rows:
                best = sorted(range(len(sims)), key=lambda i: -sims[i])[:3]
                found = [i for i in best if sims[i] >= limit]
                good += (want in found) if want is not None else not found
            parts.append(f"{name} {good}/{len(rows)}")
        print(f"limit {limit:.2f}: " + ", ".join(parts))  # noqa: T201


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:11434")

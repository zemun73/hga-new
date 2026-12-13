"""
How this home is laid out, told to the conversation model.

Only facts and wishes the user stated. They go into the system prompt while
HGA NEW runs; they grant no permission and switch nothing by themselves.
"""

from __future__ import annotations

HOUSE_NOTES = (
    "Pravilo ove kuće (korisnikova želja): dnevna soba i kuhinja su jedan "
    "prostor. Kad praviš scenu ili atmosferu za dnevnu sobu (opuštanje, film, "
    "večera i slično), uključi u nju i sva svetla u kuhinji, i radno svetlo. "
    "Na „vrati“ vrati i kuhinjska svetla. Ovo je izuzetak od ograničenja da "
    "scena dira samo jednu prostoriju."
)

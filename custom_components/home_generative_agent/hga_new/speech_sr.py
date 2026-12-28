"""
Numbers as Serbian words, for answers that are read aloud.

A text-to-speech voice reads "154" badly and "22.5 °C" worse. These helpers turn
integers and one-decimal readings into words ("sto pedeset četiri", "dvadeset
dva zarez pet") and give the right form of "stepen" for them.
"""

from __future__ import annotations

import re

_ONES = (
    "nula",
    "jedan",
    "dva",
    "tri",
    "četiri",
    "pet",
    "šest",
    "sedam",
    "osam",
    "devet",
    "deset",
    "jedanaest",
    "dvanaest",
    "trinaest",
    "četrnaest",
    "petnaest",
    "šesnaest",
    "sedamnaest",
    "osamnaest",
    "devetnaest",
)
_TENS = (
    "",
    "",
    "dvadeset",
    "trideset",
    "četrdeset",
    "pedeset",
    "šezdeset",
    "sedamdeset",
    "osamdeset",
    "devedeset",
)
_HUNDREDS = (
    "",
    "sto",
    "dvesta",
    "trista",
    "četiristo",
    "petsto",
    "šeststo",
    "sedamsto",
    "osamsto",
    "devetsto",
)
_MAX = 9999
_TEEN_END = 20
_HUNDRED = 100
_THOUSAND = 1000


def _below_thousand(n: int) -> str:
    parts: list[str] = []
    hundreds, rest = divmod(n, _HUNDRED)
    if hundreds:
        parts.append(_HUNDREDS[hundreds])
    if rest:
        if rest < _TEEN_END:
            parts.append(_ONES[rest])
        else:
            tens, ones = divmod(rest, 10)
            parts.append(_TENS[tens])
            if ones:
                parts.append(_ONES[ones])
    return " ".join(parts)


def number_words(n: int) -> str:
    """Return a whole number 0..9999 in words; larger ones stay as digits."""
    if n < 0:
        return "minus " + number_words(-n)
    if n > _MAX:
        return str(n)
    if n == 0:
        return _ONES[0]
    thousands, rest = divmod(n, _THOUSAND)
    parts: list[str] = []
    if thousands:
        if thousands == 1:
            parts.append("hiljadu")
        elif thousands in (2, 3, 4):
            parts.append(("dve", "tri", "četiri")[thousands - 2] + " hiljade")
        else:
            parts.append(_ONES[thousands] + " hiljada")
    if rest:
        parts.append(_below_thousand(rest))
    return " ".join(parts)


def decimal_words(value: float) -> str:
    """Return a reading with at most one decimal: 22.5 -> "dvadeset dva zarez pet"."""
    rounded = round(float(value), 1)
    whole = int(abs(rounded))
    tenth = round((abs(rounded) - whole) * 10)
    sign = "minus " if rounded < 0 else ""
    text = number_words(whole)
    if tenth:
        text += " zarez " + number_words(tenth)
    return sign + text


def degrees_word(value: float) -> str:
    """Return the form of "stepen" that follows the reading."""
    rounded = round(float(value), 1)
    if rounded != int(rounded):
        return "stepeni"
    n = abs(int(rounded))
    if n % 100 in range(11, 15):
        return "stepeni"
    if n % 10 == 1:
        return "stepen"
    if n % 10 in (2, 3, 4):
        return "stepena"
    return "stepeni"


_OUTSIDE = ("napolju", "spolja", "vani", "napolje")
_ASK_TEMP = ("temperatur", "toplo", "hladno", "stepen")
_ASK_HUM = ("vlaz", "vlag")
_ASK_AIR = ("vazduh", "zrak", "pm", "zagad", "cestic", "cist")


def air_sentence(last, text: str) -> str:  # noqa: ANN001 - EnvDecision, kept loose
    """Return the spoken answer about the indoor air for what was asked."""
    from .environment.policy import air_label_sr  # noqa: PLC0415
    from .memory.semantic import fold  # noqa: PLC0415

    f = fold(text)
    outdoor = getattr(last, "outdoor_temperature", None)
    if (
        any(w in f for w in _OUTSIDE)
        and any(w in f for w in _ASK_TEMP)
        and outdoor is not None
    ):
        return f"Napolju je {decimal_words(outdoor)} {degrees_word(outdoor)}."
    wants_temp = any(w in f for w in _ASK_TEMP)
    wants_hum = any(w in f for w in _ASK_HUM)
    wants_air = any(w in f for w in _ASK_AIR) or not (wants_temp or wants_hum)
    parts: list[str] = []
    if wants_air and last.pm25 is not None:
        verdict = air_label_sr(last.air)
        pm = number_words(round(last.pm25))
        parts.append(f"Unutra je PM dva i po {pm}, vazduh je {verdict}")
        if last.outdoor_pm25 is not None:
            parts.append(f"napolju je oko {number_words(round(last.outdoor_pm25))}")
    if (wants_temp or wants_air) and last.temperature is not None:
        parts.append(
            f"temperatura je {decimal_words(last.temperature)} "
            f"{degrees_word(last.temperature)}"
        )
    if (wants_hum or wants_air) and last.humidity is not None:
        parts.append(f"vlažnost je {number_words(round(last.humidity))} odsto")
    if wants_air and last.purifier_pct is not None:
        parts.append(
            f"prečišćivač radi na {number_words(int(last.purifier_pct))} odsto"
        )
    if not parts:
        return "Još nemam očitavanje vazduha."
    first = parts[0]
    return (
        first[0].upper()
        + first[1:]
        + (", " + ", ".join(parts[1:]) if len(parts) > 1 else "")
        + "."
    )


_WHY = re.compile(
    r"\b(?:zasto|zbog cega|od cega|odakle|otkud|sta kvari|sta prlja|ko kvari)\b"
)
_DUST = re.compile(
    r"\b(?:vazduh\w*|zrak\w*|pm|zagadj\w*|prljav\w*|cestic\w*|smog\w*)\b"
)


def asks_why_air(text: str) -> bool:
    """Return whether a sentence asks why the air is bad."""
    from .memory.semantic import fold  # noqa: PLC0415

    f = fold(text)
    return bool(_WHY.search(f) and _DUST.search(f))


def why_air_sentence(last, smoke_min: int | None, spikes) -> str:  # noqa: ANN001
    """Say where the bad air comes from, from the readings and the history."""
    if last.pm25 is None:
        return "Još nemam očitavanje vazduha."
    out = [f"PM dva i po je {number_words(round(last.pm25))}"]
    if last.pm25 < 25:  # noqa: PLR2004
        return out[0] + ", vazduh je sada u redu."
    outdoor = last.outdoor_pm25
    if outdoor is not None:
        out[0] += f", a napolju {number_words(round(outdoor))}"
        out.append(
            "Izvor je u stanu"
            if outdoor <= last.pm25 / 2
            else "Deo dolazi spolja, drži prozore zatvorene"
        )
    if smoke_min is not None:
        ago = "maločas" if smoke_min <= 1 else f"pre {number_words(smoke_min)} minuta"
        out.append(f"Naglo je skočilo {ago}, liči na dim")
    elif spikes is not None and spikes.total and spikes.active >= 0.9 * spikes.total:
        out.append("Skokovi dolaze skoro samo dok je neko kod kuće, liči na dim")
    if outdoor is not None and outdoor <= last.pm25 / 2 and last.pm25 >= 100:  # noqa: PLR2004
        out.append("Otvori prozor na deset minuta")
    return ". ".join(out) + "."

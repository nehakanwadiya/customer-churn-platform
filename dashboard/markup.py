"""Parts of the pages that Streamlit has no element for, as HTML.

The look is in style.css. Does not depend on Streamlit.
"""

from base64 import b64encode
from collections.abc import Mapping, Sequence
from html import escape

STAY_ON_DARK = "#3e9e8c"
LEAVE_ON_DARK = "#ff7f45"
STEP = 20  # Distance between two people in a crowd


def crowd(leaving: int, caption: str) -> str:
    """Draw 100 people, with those who leave in orange."""
    people = [
        f"M{x} {y + 1}a4 4 0 1 0 .01 0zM{x - 7} {y + 17}v-1a7 7 0 0 1 14 0v1z"
        for y in range(1, 10 * STEP, STEP)
        for x in range(STEP // 2, 10 * STEP, STEP)
    ]
    drawing = (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {10 * STEP} {10 * STEP}">'
        f'<path fill="{LEAVE_ON_DARK}" d="{"".join(people[:leaving])}"/>'
        f'<path fill="{STAY_ON_DARK}" d="{"".join(people[leaving:])}"/></svg>'
    )
    # As an image, because Streamlit removes drawings from HTML
    source = b64encode(drawing.encode()).decode()
    return (
        f'<figure><img src="data:image/svg+xml;base64,{source}" '
        f'alt="100 people, {leaving} of them in orange">'
        f"<figcaption><strong>{leaving} of 100</strong>{escape(caption)}</figcaption>"
        "</figure>"
    )


def _facts(facts: Mapping[str, str]) -> str:
    return "".join(
        f"<div><dt>{escape(name)}</dt><dd>{escape(text)}</dd></div>"
        for name, text in facts.items()
    )


def hero(
    learned_from: int,
    tested_on: int,
    by_chance: float,
    by_model: float,
    about: Mapping[str, str],
) -> str:
    """Say what the project does, and show what it is good for.

    ``about`` names the domain and the dataset.
    """
    return (
        '<section class="hero"><div>'
        "<h1>Which customers are about to leave?</h1>"
        f"<p>This project learned from {learned_from:,} customers of a phone company "
        "who tends to quit and who stays. For any customer, it now tells you how "
        "likely they are to leave, why, and whether an offer to keep them is worth "
        "the money.</p>"
        f"<dl>{_facts(about)}</dl>"
        "</div><div>"
        "<h2>Call 100 customers. How many were really leaving?</h2>"
        '<div class="crowds">'
        f"{crowd(round(by_chance * 100), 'if you pick at random')}"
        f"{crowd(round(by_model * 100), 'if the model picks')}</div>"
        f'<p class="crowd-note">Measured on {tested_on:,} customers the model had '
        "never seen. It picks those with a risk of 50% or more.</p>"
        "</div></section>"
    )


def steps(items: Sequence[tuple[str, str]]) -> str:
    """Show numbered steps, each with a title and a sentence."""
    content = "".join(
        f"<li><h3>{escape(title)}</h3><p>{escape(text)}</p></li>"
        for title, text in items
    )
    return f'<ol class="steps">{content}</ol>'


def datasets(items: Sequence[tuple[str, Mapping[str, str], str]]) -> str:
    """Describe datasets side by side, each with a title, facts and a note."""
    content = "".join(
        f"<article><h3>{escape(title)}</h3><dl>{_facts(facts)}</dl>"
        f"<p>{escape(note)}</p></article>"
        for title, facts, note in items
    )
    return f'<div class="datasets">{content}</div>'


def shares(items: Sequence[tuple[float, str]]) -> str:
    """Show shares in plain words, each as a number and the rest of the sentence."""
    content = "".join(
        f"<p><strong>{share:.0%}</strong>{escape(text)}</p>" for share, text in items
    )
    return f'<div class="facts">{content}</div>'


def answer(
    risk: float,
    average: float | None,
    reasons: Sequence[tuple[str, float]],
    benefit: float,
) -> str:
    """Show the risk of one customer, the reasons and what to do.

    ``reasons`` has a text and an effect for each reason. A positive effect raises the
    risk.
    """
    percent = round(risk * 100)
    leaving = f"about {percent}" if percent else "almost none"
    mark = note = ""
    if average is not None:
        mark = f'<span class="average" style="left:{average * 100:.1f}%"></span>'
        note = f"The black line is the average customer: {average:.0%}."
    lines = "".join(
        f'<li class="{"up" if effect > 0 else "down"}">'
        f"<b>{'Raises' if effect > 0 else 'Lowers'}</b><span>{escape(text)}</span></li>"
        for text, effect in reasons
    )
    amount = f"${abs(benefit):,.0f}"
    advice = (
        f"<b>Make an offer.</b> On average, it brings in {amount} more than it costs."
        if benefit > 0
        else f"<b>No offer.</b> On average, it costs {amount} more than it brings in."
    )
    return (
        '<div class="answer" aria-live="polite"><p>Risk of leaving</p>'
        f'<p class="number">{percent}%</p>'
        f'<div class="scale"><span class="fill" style="width:{risk * 100:.1f}%"></span>'
        f"{mark}</div>"
        f'<p class="scale-note">{note}</p>'
        f"<p>Of 100 customers like this one, {leaving} would leave.</p>"
        f"<h3>What moves the risk most</h3><ul>{lines}</ul>"
        f'<p class="advice">{advice}</p></div>'
    )

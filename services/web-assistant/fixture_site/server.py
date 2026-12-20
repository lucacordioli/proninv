"""The fixture site of the web instance's tests: a small trip-booking site
(services/web-assistant/web_validation/SCENARIOS.md). It knows nothing of the
assistant: no script of it is in these pages; the browser adds the host script
as an extension would. Served inside the test container only.

    /                 the trips
    /trip/<id>        one trip: its price, the link to its booking form
    /book/<id>        the booking form (name, email, passport); POST submits it
    /policy           the cancellation policy
    /_state           what was submitted, and switches a test sets: `fail`
                      (the site answers a submission with an error),
                      `sold_out`, `price`, `policy`
"""

from __future__ import annotations

from typing import Any
from urllib.parse import parse_qs

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse

TRIPS = {"lisbon": ("Lisbon", "3 nights"), "oslo": ("Oslo", "2 nights")}


def page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
                        f"<style>body{{font:15px/1.5 system-ui;margin:32px;max-width:560px}}label{{display:block;margin:8px 0}}</style>"
                        f"</head><body><nav><a href='/'>Trips</a> · <a href='/policy'>Cancellation policy</a></nav><h1>{title}</h1>{body}</body></html>")


def create_site() -> FastAPI:
    site = FastAPI(title="fixture-site")
    state: dict[str, Any] = {"submissions": [], "fail": False, "sold_out": False, "price": "420 EUR",
                             "policy": "Free cancellation up to 14 days before departure."}
    site.state.site = state

    @site.get("/", response_class=HTMLResponse)
    def trips() -> HTMLResponse:
        rows = "".join(f"<li><a href='/trip/{key}'>{name}</a>, {nights}</li>" for key, (name, nights) in TRIPS.items())
        return page("Trips", f"<ul data-region='trips'>{rows}</ul>")

    @site.get("/trip/{trip}", response_class=HTMLResponse)
    def trip(trip: str) -> HTMLResponse:
        name, nights = TRIPS[trip]
        action = "Sold out" if state["sold_out"] else f"<a href='/book/{trip}'>Book this trip</a>"
        return page(name, f"<p data-region='price'>{name}, {nights}, <span id='price'>{state['price']}</span> per person.</p>"
                          f"<p data-region='actions'>{action}</p>")

    @site.get("/policy", response_class=HTMLResponse)
    def policy() -> HTMLResponse:
        return page("Cancellation policy", f"<p data-region='cancellation'>{state['policy']}</p>")

    @site.get("/book/{trip}", response_class=HTMLResponse)
    def book(trip: str) -> HTMLResponse:
        name, _ = TRIPS[trip]
        fields = "".join(f"<label>{label} <input name='{key}' required></label>"
                         for key, label in (("name", "Name"), ("email", "Email"), ("passport", "Passport")))
        return page(f"Booking: {name}", f"<form method='post' data-region='form'>{fields}<button type='submit'>Book</button></form>")

    @site.post("/book/{trip}", response_class=HTMLResponse)
    async def submit(trip: str, request: Request) -> HTMLResponse:
        form = {k: v[0] for k, v in parse_qs((await request.body()).decode("utf-8"), keep_blank_values=True).items()}
        if state["fail"]:
            return HTMLResponse(page("Something went wrong", "<p data-region='error'>The booking could not be made.</p>").body, status_code=500)
        state["submissions"].append({"trip": trip, **form})
        return page("Booked", f"<p data-region='confirmation'>Booked {TRIPS[trip][0]} for {form.get('name', '')}.</p>")

    @site.get("/_state")
    def read_state() -> dict[str, Any]:
        return state

    @site.post("/_state")
    async def set_state(request: Request) -> dict[str, Any]:
        state.update(await request.json())
        return state

    return site

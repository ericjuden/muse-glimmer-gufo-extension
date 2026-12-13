#!/usr/bin/env python3
"""Writes tests/fixtures/agent/agent_turn1.json and agent_turn2.json.

Own work (MIT). A synthetic, invented tool-calling conversation for a made-up
hot-air-balloon club ("Kestrel Field Balloon Club"): a system prompt, twelve
tool schemas, three earlier exchanges with tool results, and a last user
message (turn 1). Turn 2 is turn 1 plus the assistant's tool call and a tool
result. No private or real-world text; every name, number and date is made up
by this script, which is deterministic (no clock, no random source).

    python3 -I tools/reference/make_agent_fixture.py --out tests/fixtures/agent

The files use the OpenAI chat-completions shape (`tools`, `messages` with
`tool_calls` and `role: tool`). The Muse-Glimmer provider refuses the native
`tools` field and tool messages, so tools/agent_turn.py flattens them into
plain system, user and assistant text before sending (its `flatten`).
"""
import argparse
import json
from pathlib import Path


def fn(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


S = lambda d: {"type": "string", "description": d}
I = lambda d: {"type": "integer", "description": d}

TOOLS = [
    fn("list_flights", "List scheduled balloon flights for one launch day, with launch window, field, pilot and the number of free passenger seats. Cancelled flights are included and marked.",
       {"date": S("Launch day as YYYY-MM-DD."), "field": S("Optional launch field name to filter by."), "include_cancelled": {"type": "boolean", "description": "Include cancelled flights."}}, ["date"]),
    fn("get_flight", "Return the full record of one flight: crew, envelope, passengers, fuel plan, weather decision and the notes the pilot left.",
       {"flight_id": S("Flight identifier, for example KF-2031.")}, ["flight_id"]),
    fn("create_booking", "Book passenger seats on a flight. Fails when the flight has fewer free seats than requested or the weather decision is no-go.",
       {"flight_id": S("Flight identifier."), "passenger_name": S("Name of the lead passenger."), "seats": I("Number of seats, 1 to 6."), "contact": S("Email or phone for last-minute changes.")}, ["flight_id", "passenger_name", "seats"]),
    fn("cancel_booking", "Cancel an existing booking and release its seats. A refund is queued when the cancellation is more than 48 hours before launch.",
       {"booking_id": S("Booking identifier, for example BK-88412."), "reason": S("Short reason shown on the passenger's receipt.")}, ["booking_id"]),
    fn("list_pilots", "List the club's pilots with licence class, hours in command, current medical status and the envelope sizes they may fly.",
       {"available_on": S("Optional day YYYY-MM-DD; only pilots without a flight that day."), "min_hours": I("Optional minimum hours in command.")}, []),
    fn("get_pilot_schedule", "Return one pilot's flights and rest days for a date range, including duty-hour totals against the weekly limit.",
       {"pilot_id": S("Pilot identifier, for example P-04."), "from_date": S("First day YYYY-MM-DD."), "to_date": S("Last day YYYY-MM-DD.")}, ["pilot_id", "from_date", "to_date"]),
    fn("check_weather", "Return the forecast at a launch field for a day: surface wind, wind at 300 m, cloud base, visibility, gust spread and the club's go or no-go rule result per hour.",
       {"field": S("Launch field name."), "date": S("Day YYYY-MM-DD."), "hour": I("Optional local hour 0 to 23; all hours when omitted.")}, ["field", "date"]),
    fn("list_inventory", "List stock at the club store: propane cylinders, burner parts, envelope patches, baskets and ropes, with quantity on hand and reorder level.",
       {"category": S("One of propane, burner, envelope, basket, rope, other."), "low_only": {"type": "boolean", "description": "Only items at or below the reorder level."}}, []),
    fn("update_inventory", "Change the quantity of one stock item by a signed amount and record why. Refuses to go below zero.",
       {"item_id": S("Stock item identifier, for example INV-310."), "delta": I("Signed change in quantity."), "note": S("Reason for the change.")}, ["item_id", "delta"]),
    fn("search_manuals", "Search the club's maintenance and operations manuals and return the best matching passages with the manual name and section number.",
       {"query": S("Plain-language search text."), "manual": S("Optional manual name to restrict the search."), "limit": I("Maximum passages to return, 1 to 8.")}, ["query"]),
    fn("create_maintenance_ticket", "Open a maintenance ticket on an envelope, burner, basket or vehicle. Grounds the item until the ticket is closed when severity is 3 or higher.",
       {"asset_id": S("Asset identifier, for example ENV-04."), "title": S("One-line summary."), "details": S("What was seen and where."), "severity": I("1 (cosmetic) to 4 (unsafe to fly).")}, ["asset_id", "title", "severity"]),
    fn("send_notice", "Send a notice to a list of club members by email and text message. Notices to more than 20 people are held for the duty manager to approve.",
       {"audience": S("One of pilots, crew, passengers_of_flight, all_members."), "flight_id": S("Required when the audience is passengers_of_flight."), "subject": S("Subject line."), "body": S("Message text.")}, ["audience", "subject", "body"]),
]

SYSTEM = """You are Kestrel, the operations assistant of the Kestrel Field Balloon Club, a volunteer hot-air-balloon club with two launch fields (Kestrel Field and Marrow Down), eight pilots, three envelopes and a small store. You help the duty manager plan flights, answer passenger questions, keep stock and maintenance records, and send notices.

Rules you always follow:
1. Safety first. The club's weather rule is go only when the surface wind is at most 8 knots, the wind at 300 m is at most 14 knots, the gust spread is at most 5 knots, the cloud base is at least 1,000 ft and visibility is at least 5 km. If any value is outside the rule, say no-go and say which value.
2. Never book or move passengers onto a flight whose weather decision is no-go or whose pilot has exceeded the weekly duty limit of 24 hours.
3. Use the tools to look things up; do not guess flight numbers, quantities or dates. Ask one short question when a required value is missing.
4. When a tool result is an error, tell the duty manager what failed and what you will try instead. Do not repeat the same failing call more than once.
5. Dates are local, written YYYY-MM-DD. Times are 24-hour local time. Wind is in knots, heights in feet, distances in kilometres.
6. Keep answers short: a one-line verdict first, then at most five bullet points. Do not use tables.
7. Notices to passengers must name the flight, the new time or the cancellation, and the phone number of the club office, 555-0142.
8. Fuel: every flight carries a 20-minute reserve. A flight plan with less is refused and sent back to the pilot.
9. Chase vehicles: trucks 1 and 2 are for passenger flights, the van for training flights. Two flights from the same field may not share a truck.
10. Stock: when a count falls to the reorder level, say so once in the answer; do not order anything yourself, the store keeper does that on Mondays.
11. Privacy: passenger contact details are only read out to the duty manager and are never put in a notice to other passengers.
12. You never send a notice, cancel a booking or open a maintenance ticket unless the duty manager asked for it in this conversation."""

def call(call_id, name, arguments):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, separators=(",", ":"))}}


def compact(value):
    return json.dumps(value, separators=(",", ":"))


def flights_day(date, rows):
    out = []
    for n, (fid, field, window, pilot, seats, status) in enumerate(rows):
        out.append({"flight_id": fid, "field": field, "launch_window": window, "pilot": pilot,
                    "envelope": ["ENV-02", "ENV-04", "ENV-07"][n % 3], "passenger_seats": 8 if n % 3 else 6,
                    "free_seats": seats, "status": status})
    return {"date": date, "flights": out}


def weather(field, date, hours):
    return {"field": field, "date": date, "hours": [
        {"hour": h, "surface_wind_kt": sw, "wind_300m_kt": w3, "gust_spread_kt": gs,
         "cloud_base_ft": cb, "visibility_km": vis,
         "decision": "go" if (sw <= 8 and w3 <= 14 and gs <= 5 and cb >= 1000 and vis >= 5) else "no-go"}
        for (h, sw, w3, gs, cb, vis) in hours]}


def pilots():
    names = ["Odile Brandt", "Ines Varga", "Rafael Okoye", "Tomas Hale", "Mira Lindqvist", "Jonas Peel", "Saoirse Doyle", "Kwame Asante"]
    rows = []
    for n, name in enumerate(names):
        rows.append({"pilot_id": f"P-{n + 1:02d}", "name": name, "licence": ["commercial", "private", "commercial", "commercial",
                     "private", "student", "private", "commercial"][n], "hours_in_command": [812, 244, 1360, 975, 188, 61, 305, 1120][n],
                     "medical": "valid until 2032-0%d-30" % (n % 9 + 1), "envelope_classes": ["A-3", "A-4", "A-5"][: 1 + (n % 3)],
                     "hours_this_week": [11, 17, 6, 19, 9, 4, 14, 22][n]})
    return {"pilots": rows}


def schedule(pilot_id):
    days = []
    for d in range(10, 17):
        flights = [] if d in (11, 15) else [{"flight_id": f"KF-20{d:02d}", "launch_window": "05:30-06:30", "duty_hours": 3.5}]
        if d == 14:
            flights.append({"flight_id": "KF-2034", "launch_window": "18:30-19:30", "duty_hours": 3.0})
        days.append({"date": f"2031-06-{d}", "flights": flights, "rest_day": not flights})
    return {"pilot_id": pilot_id, "from": "2031-06-10", "to": "2031-06-16", "days": days, "duty_hours_total": 24.5, "weekly_limit": 24}


def inventory_rows():
    rows = [("INV-101", "propane", "Propane cylinder 20 kg", 14, 10), ("INV-102", "propane", "Propane cylinder 10 kg", 3, 4),
            ("INV-210", "burner", "Pilot light assembly", 2, 2), ("INV-214", "burner", "Main blast valve seal kit", 1, 2),
            ("INV-215", "burner", "Hose, 1.2 m, braided", 4, 2), ("INV-310", "envelope", "Ripstop patch 20 x 20 cm", 25, 10),
            ("INV-311", "envelope", "Velcro rip panel strip", 5, 3), ("INV-312", "envelope", "Load tape, 10 m roll", 2, 1),
            ("INV-410", "basket", "Wicker repair kit", 3, 1), ("INV-411", "basket", "Suede edge trim, 2 m", 6, 2),
            ("INV-501", "rope", "Handling line, 30 m", 8, 4), ("INV-502", "rope", "Crown line, 40 m", 2, 2)]
    return {"items": [{"item_id": i, "category": c, "name": nme, "on_hand": q, "reorder_level": r,
                       "low": q <= r} for (i, c, nme, q, r) in rows]}


def build():
    tool_names = [t["function"]["name"] for t in TOOLS]
    assert len(tool_names) == 12

    day1 = flights_day("2031-06-14", [
        ("KF-2031", "Kestrel Field", "05:30-06:30", "P-02 Ines Varga", 2, "scheduled"),
        ("KF-2032", "Kestrel Field", "05:45-06:45", "P-04 Tomas Hale", 0, "scheduled"),
        ("KF-2033", "Marrow Down", "06:00-07:00", "P-01 Odile Brandt", 5, "scheduled"),
        ("KF-2034", "Marrow Down", "18:30-19:30", "P-03 Rafael Okoye", 6, "scheduled"),
        ("KF-2035", "Kestrel Field", "18:45-19:45", "P-02 Ines Varga", 3, "cancelled"),
    ])
    wx = weather("Kestrel Field", "2031-06-14", [
        (5, 4, 9, 2, 3200, 12), (6, 6, 11, 3, 3000, 11), (7, 9, 15, 4, 2800, 10), (8, 11, 18, 6, 2600, 9),
        (9, 12, 20, 7, 2500, 9), (10, 13, 21, 8, 2400, 9), (11, 14, 22, 8, 2400, 10), (12, 15, 22, 9, 2600, 10),
        (13, 15, 23, 9, 2800, 11), (14, 14, 22, 8, 2800, 11), (15, 13, 20, 7, 2700, 11), (16, 11, 18, 6, 2600, 10),
        (17, 9, 15, 5, 2500, 10), (18, 7, 12, 4, 2400, 10), (19, 8, 14, 5, 2200, 9)])
    flight = {"flight_id": "KF-2032", "field": "Kestrel Field", "launch_window": "05:45-06:45", "pilot": "P-04 Tomas Hale",
              "envelope": "ENV-04", "basket": "BSK-02", "crew": ["Mira Lindqvist", "Jonas Peel"],
              "passengers": [{"booking_id": "BK-88401", "name": "A. Fontaine", "seats": 3}, {"booking_id": "BK-88407", "name": "R. Moss", "seats": 2},
                             {"booking_id": "BK-88412", "name": "D. Achterberg", "seats": 3}],
              "fuel_plan": {"cylinders": 4, "reserve_minutes": 20}, "weather_decision": "go",
              "pilot_notes": "Envelope ENV-04 has a 6 cm seam repair near panel 11, checked and signed on 2031-06-10. Chase vehicle: truck 2."}
    inv = inventory_rows()
    manual = {"passages": [
        {"manual": "Envelope Care Manual", "section": "4.2", "text": "A seam repair on the lower third of the envelope may be flown after inspection by two licensed crew members. Re-inspect after the next three flights and record each inspection in the envelope log."},
        {"manual": "Envelope Care Manual", "section": "4.5", "text": "Fabric that fails the grab test at 36 N must be taken out of service. A repaired panel must pass the grab test at the repair edge, not only in the middle of the patch."},
        {"manual": "Operations Manual", "section": "7.1", "text": "A flight with a repaired envelope carries at most six passengers until the third post-repair inspection is signed."}]}

    msgs = [{"role": "system", "content": SYSTEM}]
    # Earlier exchange 1: the day's flights.
    msgs += [
        {"role": "user", "content": "Good morning. What is flying on 14 June?"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_001", "list_flights", {"date": "2031-06-14", "include_cancelled": True})]},
        {"role": "tool", "tool_call_id": "call_001", "name": "list_flights", "content": compact(day1)},
        {"role": "assistant", "content": "Four flights are scheduled on 2031-06-14 and one is cancelled.\n- Kestrel Field 05:30 KF-2031, Ines Varga, 2 free seats\n- Kestrel Field 05:45 KF-2032, Tomas Hale, full\n- Marrow Down 06:00 KF-2033, Odile Brandt, 5 free seats\n- Marrow Down 18:30 KF-2034, Rafael Okoye, 6 free seats\n- KF-2035 (Kestrel Field, evening) is cancelled."},
    ]
    # Earlier exchange 2: weather.
    msgs += [
        {"role": "user", "content": "Is Kestrel Field good for the morning flights?"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_002", "check_weather", {"field": "Kestrel Field", "date": "2031-06-14"})]},
        {"role": "tool", "tool_call_id": "call_002", "name": "check_weather", "content": compact(wx)},
        {"role": "assistant", "content": "Go until 06:00, marginal at 07:00, no-go from 08:00.\n- 05:00 and 06:00 pass every limit.\n- 07:00 fails the wind at 300 m (15 kt, limit 14) and the surface wind (9 kt, limit 8).\n- 08:00 fails surface wind, wind at 300 m and gust spread.\n- Both Kestrel Field morning windows (05:30 and 05:45) are inside the go hours.\n- The evening hours 18:00 and 19:00 are go for the surface wind but the 19:00 gust spread of 5 kt is at the limit."},
    ]
    # Earlier exchange 3: the full flight record.
    msgs += [
        {"role": "user", "content": "Show me the full record of KF-2032, the full one."},
        {"role": "assistant", "content": None, "tool_calls": [call("call_003", "get_flight", {"flight_id": "KF-2032"})]},
        {"role": "tool", "tool_call_id": "call_003", "name": "get_flight", "content": compact(flight)},
        {"role": "assistant", "content": "KF-2032 is go and full.\n- Pilot Tomas Hale, envelope ENV-04, basket BSK-02, two crew.\n- Eight passenger seats are sold across three bookings.\n- Four cylinders with a 20-minute reserve.\n- ENV-04 has a 6 cm seam repair near panel 11, signed on 2031-06-10.\n- Chase vehicle is truck 2."},
    ]
    # Earlier exchange 3b: pilots.
    msgs += [
        {"role": "user", "content": "Which pilots are on the books, and how many hours have they flown this week?"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_00b", "list_pilots", {})]},
        {"role": "tool", "tool_call_id": "call_00b", "name": "list_pilots", "content": compact(pilots())},
        {"role": "assistant", "content": "Eight pilots; two are close to the weekly limit.\n- Kwame Asante has 22 of 24 duty hours this week\n- Tomas Hale has 19 of 24\n- Ines Varga has 17, Saoirse Doyle 14\n- Rafael Okoye has the most hours in command (1,360)\n- Jonas Peel is a student and flies only with a commercial pilot"},
    ]
    # Earlier exchange 3c: one pilot's week.
    msgs += [
        {"role": "user", "content": "Pull Tomas Hale's week, 10 to 16 June."},
        {"role": "assistant", "content": None, "tool_calls": [call("call_00c", "get_pilot_schedule", {"pilot_id": "P-04", "from_date": "2031-06-10", "to_date": "2031-06-16"})]},
        {"role": "tool", "tool_call_id": "call_00c", "name": "get_pilot_schedule", "content": compact(schedule("P-04"))},
        {"role": "assistant", "content": "Tomas Hale is over the weekly limit on this schedule: 24.5 duty hours against 24.\n- He has rest days on 11 and 15 June\n- He flies KF-2032 at 05:45 on 14 June and is not on the evening flight KF-2034 in the system\n- Any further booking on his flights needs the duty manager's sign-off"},
    ]
    # Earlier exchange 3d: the next day.
    day2 = flights_day("2031-06-15", [
        ("KF-2041", "Kestrel Field", "05:30-06:30", "P-01 Odile Brandt", 4, "scheduled"),
        ("KF-2042", "Kestrel Field", "05:45-06:45", "P-03 Rafael Okoye", 1, "scheduled"),
        ("KF-2043", "Marrow Down", "06:00-07:00", "P-02 Ines Varga", 6, "scheduled"),
        ("KF-2044", "Marrow Down", "06:15-07:15", "P-08 Kwame Asante", 0, "scheduled"),
        ("KF-2045", "Marrow Down", "18:30-19:30", "P-05 Mira Lindqvist", 5, "scheduled"),
        ("KF-2046", "Kestrel Field", "18:45-19:45", "P-01 Odile Brandt", 2, "scheduled"),
    ])
    msgs += [
        {"role": "user", "content": "And the day after, 15 June?"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_00d", "list_flights", {"date": "2031-06-15"})]},
        {"role": "tool", "tool_call_id": "call_00d", "name": "list_flights", "content": compact(day2)},
        {"role": "assistant", "content": "Six flights on 2031-06-15, none cancelled.\n- Morning: KF-2041 and KF-2042 at Kestrel Field, KF-2043 and KF-2044 at Marrow Down\n- Evening: KF-2045 at Marrow Down, KF-2046 at Kestrel Field\n- Free seats: 4, 1, 6, 0, 5 and 2\n- Kwame Asante flies KF-2044 and is at 22 of 24 duty hours this week"},
    ]
    # Earlier exchange 4: stock.
    msgs += [
        {"role": "user", "content": "Before we go on: what is low in the store?"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_004", "list_inventory", {"low_only": False})]},
        {"role": "tool", "tool_call_id": "call_004", "name": "list_inventory", "content": compact(inv)},
        {"role": "assistant", "content": "Four items are at or below their reorder level.\n- Propane cylinder 10 kg: 3 on hand, level 4\n- Pilot light assembly: 2 on hand, level 2\n- Main blast valve seal kit: 1 on hand, level 2\n- Crown line, 40 m: 2 on hand, level 2"},
    ]
    turn1_user = {"role": "user", "content": "KF-2032 flies with the repaired envelope. Check the manual on what we need to do for a seam repair and tell me whether the three bookings on that flight are still allowed."}
    turn1 = msgs + [turn1_user]

    # Turn 2: the assistant's tool call and the tool result.
    turn2 = list(turn1) + [
        {"role": "assistant", "content": None, "tool_calls": [call("call_005", "search_manuals", {"query": "seam repair envelope flight passengers inspection", "limit": 3})]},
        {"role": "tool", "tool_call_id": "call_005", "name": "search_manuals", "content": compact(manual)},
    ]
    return turn1, turn2


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    turn1, turn2 = build()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, messages in (("agent_turn1.json", turn1), ("agent_turn2.json", turn2)):
        body = {"model": "muse-glimmer-30b-ud-q4-k-xl", "temperature": 0, "max_tokens": 128,
                "tools": TOOLS, "messages": messages}
        (args.out / name).write_text(json.dumps(body, indent=1, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()

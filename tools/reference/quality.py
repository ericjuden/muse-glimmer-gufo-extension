#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fixed Muse Glimmer 1.5 choice and short-answer probes. See docs/QUALITY15.md."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
from transformers import AutoTokenizer

LETTERS = "ABCD"
TEMPLATE = dict(current_date="2026-12-19", reasoning_effort="low",
                tokenize=True, return_dict=False)
FREE_LENGTH = 192

# Prompt, four candidate outputs, correct letter. No generated code is run.
PYTHON = [
    ("a = [[0]] * 3\nb = a[:]\nb[0] += [2]\nprint(sum(map(len, a)))",
     ("4", "5", "6", "9"), "C"),
    ("def f(x, a=[]):\n    a.append(x)\n    return len(a)\nprint(f(2), f(3, []), f(5))",
     ("1 1 2", "1 2 3", "1 1 1", "1 2 2"), "A"),
    ("def f():\n    x = [1]\n    try:\n        return x\n    finally:\n        x += [2]\n        x = [3]\nprint(f())",
     ("[1]", "[1, 2]", "[3]", "None"), "B"),
    ("fs = [lambda: 2 * i for i in range(4)]\nprint(sum(f() for f in fs))",
     ("6", "12", "16", "24"), "D"),
    ("d = {True: 't', 1: 'i', 1.0: 'f', False: 'z'}\nprint(len(d), d[True])",
     ("4 t", "2 t", "3 i", "2 f"), "D"),
    ("it = iter('ABCDE')\npairs = list(zip(it, it))\nprint(len(pairs), next(it, '-'))",
     ("2 E", "2 -", "3 -", "5 -"), "B"),
    ("s = 'abcdefghi'\nprint(s[-2:1:-2])",
     ("hfd", "hfdb", "igec", "gec"), "A"),
    ("pairs = [(0,'n'), (1,'b'), (0,'a'), (1,'d')]\n"
     "pairs.sort(key=lambda t: t[0], reverse=True)\nprint(''.join(v for k, v in pairs))",
     ("bdan", "dban", "bdna", "dbna"), "C"),
    ("x = []\nprint((x.append(3) or len(x)) and x.pop(), x)",
     ("None [3]", "1 [3]", "3 []", "3 [3]"), "C"),
    ("def f(n):\n    return 1 if n <= 1 else n + f(n // 2)\nprint(f(13))",
     ("21", "22", "24", "23"), "D"),
    ("rows = ((1, 2, 3), (4, 5), (6, 7, 8, 9))\nprint([x + y for x, *_, y in rows])",
     ("[4, 9, 15]", "[3, 9, 13]", "[5, 9, 17]", "[6, 9, 30]"), "A"),
    ("print(divmod(-17, 5))",
     ("(-3, -2)", "(-4, 3)", "(-3, 2)", "(-4, -3)"), "B"),
]

REASONING = [
    ("Ada, Bo, Cy and Di line up. Ada is immediately before Cy. Bo is after Cy. "
     "Di is before Ada. Who is second?", ("Bo", "Ada", "Di", "Cy"), "B"),
    ("A price is raised by 25% and then cut by 20%. It ends at 84 euros. "
     "What was its original price?", ("80", "88.20", "87.50", "84"), "D"),
    ("A box contains 3 green and 2 red balls. Two are drawn uniformly without replacement. "
     "What is the probability of one of each color?", ("3/5", "6/25", "2/5", "1/2"), "A"),
    ("What is the smallest positive integer with remainder 2 when divided by 5 "
     "and remainder 1 when divided by 3?", ("2", "17", "7", "12"), "C"),
    ("Each glip is a dax. No dax is blue. Some nims are glips. What must be true?",
     ("Some nims are not blue.", "All nims are daxes.", "No nims are blue.", "Some glips are blue."), "A"),
    ("A clock gains 3 minutes per real hour. Set correctly at 08:00, "
     "what does it show when the real time is 13:20?", ("13:35", "13:23", "13:36", "13:37"), "C"),
    ("A team has 7 engineers and 5 writers. Exactly 3 people are both. "
     "Everyone has at least one of these roles. How many have exactly one role?",
     ("9", "6", "3", "12"), "B"),
    ("There are 6 rows of 4 seats. Four different rows have one empty seat each. "
     "The other rows have two empty seats each. How many seats are occupied?",
     ("14", "18", "20", "16"), "D"),
    ("A train travels the first half of a route at 30 km/h and the second half at 60 km/h, "
     "without stopping. What is its average speed in km/h?", ("45", "50", "42", "40"), "D"),
    ("From the origin to (3, 2), moving only one unit east or north at a time, "
     "how many paths avoid (1, 1)?", ("4", "6", "8", "10"), "A"),
    ("Exactly one of three switches is on. The statements 'A is on', 'B is off', and "
     "'C is off' have exactly one true statement. Which switches could be on?",
     ("Only A", "Only B", "Either B or C", "Only C"), "C"),
    ("A machine doubles the number of beads in a jar and then removes three beads. "
     "After two applications there are 19 beads. How many were there initially?",
     ("6", "7", "8", "10"), "B"),
]

FREE = {
    "python": (
        "What does this Python 3.13 code print? Reply with the printed line only, "
        "without quotes or a code fence.\n\n"
        "words = ['ink', 'sky', 'owl', 'ice', 'ink', 'owl', 'egg']\n"
        "print(','.join(dict.fromkeys(s[0].upper() for s in words)))",
        "I,S,O,E"),
    "reasoning": (
        "A museum charges 11 euros per adult ticket and 6 per child ticket. "
        "Seven tickets cost 57 euros total. How many tickets were for adults? "
        "Reply with a single digit only.", "3"),
}


# Keep these separate so the original two short-answer inputs remain reproducible.
EXTRA = {
    "python_rotate": (
        "What does this Python 3.13 code print? Reply with only the printed line, "
        "without quotes or a code fence.\n\n"
        "def step(a):\n"
        "    for i in range(len(a) - 1):\n"
        "        a[i], a[i + 1] = a[i + 1], a[i]\n"
        "s = list('CARGO')\nstep(s)\nstep(s)\nprint(''.join(s))", "RGOCA"),
    "python_recur": (
        "What integer does this Python 3.13 code print? Reply with only that integer.\n\n"
        "def f(n):\n"
        "    return 1 if n < 2 else f(n - 1) + 2 * f(n - 2)\n"
        "print(f(6))", "43"),
    "python_filter": (
        "What integer does this Python 3.13 code print? Reply with only that integer.\n\n"
        "s = 'babbab'\n"
        "print(sum(i for i, c in enumerate(s, 1) if c == 'b'))", "14"),
    "reasoning_ratio": (
        "Exactly 3/7 of the marbles in a bag are green. Eight green marbles are added, "
        "and now 5/9 are green. How many marbles were in the bag initially? "
        "Reply with a single integer.", "28"),
    "reasoning_order": (
        "Four parcels K, L, M and N have distinct weights. K is heavier than N but "
        "lighter than M. L is heavier than N but lighter than K. Order them from "
        "lightest to heaviest. Reply with the four uppercase letters only, "
        "without spaces or punctuation.", "NLKM"),
    "reasoning_draw": (
        "A bag contains 8 red socks, 4 blue socks and 1 white sock. Without looking "
        "or replacing any socks, what is the minimum number you must take to be sure "
        "you have at least three of the same color? Reply with a single integer.", "6"),
}


def fixtures(tok):
    ids, key = {}, {}
    candidates = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    if any(len(x) != 1 for x in candidates) or len({x[0] for x in candidates}) != 4:
        raise ValueError("expected four distinct single-token labels")
    labels = [x[0] for x in candidates]
    eot = tok.convert_tokens_to_ids("<|eot|>")
    for topic, items in (("python", PYTHON), ("reasoning", REASONING)):
        for n, (question, choices, answer) in enumerate(items, start=1):
            if topic == "python":
                question = f"What does this Python 3.13 code print?\n\n{question}"
            for shift in (0, 2):
                name = f"{topic}{n:02d}_{shift}"
                options = choices[shift:] + choices[:shift]
                menu = "\n".join(f"{letter}. {text}" for letter, text in zip(LETTERS, options))
                prompt = (f"{question}\n\n{menu}\n\n"
                          "Respond with only the letter of the correct answer (A, B, C or D).")
                user = dict(role="user", content=prompt)

                def render(body):
                    return tok.apply_chat_template(
                        [user, dict(role="assistant", content=body)], **TEMPLATE)

                prefix = render("")[:-1]  # remove the empty assistant turn's EOT
                for c, token in zip(LETTERS, labels):
                    if render(c) != prefix + [token, eot]:
                        raise ValueError(f"{name}: answer boundary mismatch")
                ids["ids." + name] = np.asarray(prefix, dtype="<i4")
                key[name] = (LETTERS.index(answer) - shift) % 4
    return ids, key, labels


def free_inputs(tok, questions):
    free = {}
    for name, (question, _) in questions.items():
        prompt = tok.apply_chat_template([dict(role="user", content=question)],
                                         add_generation_prompt=True, **TEMPLATE)
        free["ids." + name] = np.asarray(prompt, dtype="<i4")
    return free


def read_run(path, inputs, vocab, length):
    """Match echoes and greedy IDs against fresh prompts and captured logits."""
    with safe_open(path, framework="numpy") as data:
        if {k for k in data.keys() if k.startswith("ids.")} != set(inputs):
            raise ValueError(f"{path}: unexpected case set")
        print(path.name, data.metadata())
        for row, expected in inputs.items():
            name = row[4:]
            if not np.array_equal(expected, data.get_tensor(row)):
                raise ValueError(f"{path}: wrong prompt for {name}")
            logits = data.get_tensor("logits_last." + name)
            greedy = data.get_tensor("greedy." + name)
            if logits.shape != (vocab,) or not np.isfinite(logits).all():
                raise ValueError(f"{path}: invalid logits for {name}")
            if greedy.shape != (length,) or greedy[0] != logits.argmax():
                raise ValueError(f"{path}: invalid greedy sequence for {name}")
            yield name, logits, greedy


def score_choices(rows, key, labels):
    picks = {}
    ties = direct = 0
    for name, logits, greedy in rows:
        scores = logits[labels]
        picks[name] = int(scores.argmax())
        ties += int((scores == scores.max()).sum() > 1)
        direct += int(greedy[0] in labels)
    print(f"  unconstrained A-D: {direct}/{len(key)}, tied choice maxima: {ties}")
    print("  picks A/B/C/D:", [sum(v == i for v in picks.values()) for i in range(4)])
    for topic in ("python", "reasoning", ""):
        pairs = [(k, k[:-1] + "2") for k in key if k.startswith(topic) and k.endswith("_0")]
        base = sum(picks[a] == key[a] for a, _ in pairs)
        rotated = sum(picks[b] == key[b] for _, b in pairs)
        both = sum(picks[a] == key[a] and picks[b] == key[b] for a, b in pairs)
        stable = sum(picks[a] == (picks[b] + 2) % 4 for a, b in pairs)
        print(f"  {topic or 'all'} n={len(pairs)} original={base} rotated={rotated} "
              f"both_correct={both} same_answer={stable}")
    return picks


def score_free(tok, rows, questions):
    # The probes generate past EOT. Examine only a complete user-facing
    # message in the first turn and never print or execute generated text.
    correct = complete = 0
    turns = {}
    for name, _, greedy in rows:
        sequence = "<|start|>assistant" + tok.decode(greedy.tolist(), skip_special_tokens=False)
        turn, end, _ = sequence.partition(tok.eos_token)[0].partition("<|eot|>")
        final = turn.split("<|eom|>")[-1]
        prefix = "<|start|>assistant to=user<|message|>"
        if not end or not final.startswith(prefix):
            status = "no complete final"
        else:
            complete += 1
            hit = final[len(prefix):].strip() == questions[name][1]
            correct += hit
            status = "correct" if hit else "mismatch"
        hits = np.flatnonzero(greedy == tok.convert_tokens_to_ids("<|eot|>"))
        length = int(hits[0]) + 1 if hits.size else None
        turns[name] = greedy[:length].tobytes()  # through EOT or the full budget
        print(f"  free {name}: {status}, tokens through EOT: {length}")
    print(f"  exact={correct}/{len(questions)}, wrong={complete - correct}, "
          f"incomplete={len(questions) - complete}")
    return turns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    parser.add_argument("--model", type=Path, required=True, help="local 1.5 tokenizer directory")
    parser.add_argument("--dir", type=Path, required=True, help="directory for inputs and probe dumps")
    parser.add_argument("--runs", nargs="+", help="probe dump stems, e.g. q4 w4a8 w4a8kv")
    generation = parser.add_mutually_exclusive_group()
    generation.add_argument("--free", action="store_true", help="score the first two short answers")
    generation.add_argument("--extra", action="store_true", help="score the six additional short answers")
    args = parser.parse_args()
    if args.action == "score" and not args.runs:
        parser.error("score requires --runs")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids, key, labels = fixtures(tok)
    free, extra = free_inputs(tok, FREE), free_inputs(tok, EXTRA)
    if args.action == "prepare":
        args.dir.mkdir(exist_ok=True, parents=True)
        for stem, inputs in (("ids", ids), ("free", free), ("extra", extra)):
            path = args.dir / f"{stem}.safetensors"
            save_file(inputs, path)
            lengths = [x.size for x in inputs.values()]
            print(path.name, len(lengths), "rows", sum(lengths), "tokens",
                  (min(lengths), max(lengths)), hashlib.sha256(path.read_bytes()).hexdigest())
        return

    first = None
    for stem in args.runs:
        path = args.dir / f"{stem}.safetensors"
        if args.free or args.extra:
            inputs, questions = (free, FREE) if args.free else (extra, EXTRA)
            picks = score_free(tok, read_run(path, inputs, len(tok), FREE_LENGTH), questions)
            compared = "first-turn token sequences"
        else:
            picks = score_choices(read_run(path, ids, len(tok), 1), key, labels)
            compared = "letter choices"
        if first is None:
            first = picks
        else:
            same = sum(first[name] == pick for name, pick in picks.items())
            print(f"  matching {compared} with {args.runs[0]}: {same}/{len(picks)}")


if __name__ == "__main__":
    main()

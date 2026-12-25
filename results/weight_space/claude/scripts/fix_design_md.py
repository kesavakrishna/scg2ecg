"""Record: corrects four statements in design.md after checking them against the printed results."""
s = open("design.md", encoding="utf-8").read()
for old, new in (
    ("Drawing the ECG 8 ms off costs 0.1 to 0.25 of r, 16 ms costs about half", "Drawing the ECG 8 ms off costs 0.05 to 0.2 of r, 16 ms off roughly halves it"),
    ("with a match of 0.7 to 0.75 and a timing error of 0 to 8 ms", "with a match of 0.72 to 0.77 (1 = same shape) and a timing error of 0 to 8 ms"),
    ("There they work, except for E's shape at speed 1.45, where most beats are missed or very faint.", "There they work, except for E's shape at speed 1.45, where beats are faint and some are missed."),
    ("but it compares vibration with vibration: no ECG, no\n   network, no score.", "but it compares vibration with vibration (lined up at the\n   R-peaks): no ECG shape, no network, no score."),
    ("I did not open or use them.\n", "I did not open or use them.\nThe only file I read outside this folder was the captured screen output of my own first scoring command.\n"),
):
    assert s.count(old) == 1, old
    s = s.replace(old, new)
open("design.md", "w", encoding="utf-8").write(s)

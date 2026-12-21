"""Authored semantic contrasts for an exposed, synthetic research experiment.

These labels describe the authored sentences, not real Discord observations.
Splits contain disjoint template families. Never report their metrics as live
feeding accuracy. Both targets from each message remain in the same split.
"""
from __future__ import annotations

import random

# Tuples: family, sentence template, target A completed, target B completed.
TRAIN = [
    ("fed_short", "{a} fed.", True, False),
    ("fed_both", "Fed {a} and {b}.", True, True),
    ("have_fed", "I have fed {a}.", True, False),
    ("finished_feeding", "I just finished feeding {a}.", True, False),
    ("food_bowls", "The food bowls at {a} have been filled.", True, False),
    ("food_water_now", "{a} has food and fresh water now.", True, False),
    ("took_care", "Already took care of feeding {a}.", True, False),
    ("late_post", "Forgot to post earlier, but {a} was fed.", True, False),
    ("mixed_future", "{a} is fed, I will feed {b} later.", True, False),
    ("mixed_negation", "{a} fed but {b} has not been fed.", True, False),
    ("reverse_negation", "I haven't fed {a}; {b} is fed.", False, True),
    ("negation_other_action", "I didn't take a photo but {a} was fed.", True, False),
    ("will_feed", "I'll feed {a} tonight.", False, False),
    ("future_passive", "{a} will be fed after work.", False, False),
    ("going_to", "Going to feed {a} soon.", False, False),
    ("when_back", "{a} gets fed when I get back later.", False, False),
    ("request", "Can someone feed {a} for me?", False, False),
    ("not_yet", "I haven't fed {a} yet.", False, False),
    ("not_been", "{a} has not been fed.", False, False),
    ("is_not", "{a} isn't fed yet.", False, False),
    ("did_not", "I didn't feed {a}.", False, False),
    ("question", "Has anyone fed {a}?", False, False),
    ("wonder", "I wonder whether {a} was fed.", False, False),
    ("speculation", "Maybe {a} was fed, I'm not sure.", False, False),
    ("hypothetical", "If {a} were fed we could go home.", False, False),
    ("quotation", "The reminder says 'make sure {a} is fed'.", False, False),
    ("water_bottle", "I filled my water bottle near {a}.", False, False),
    ("saw_cat", "I saw the cats near {a}.", False, False),
    ("food_car", "I have food in my car for {a}.", False, False),
    ("photo_plan", "I'll take a picture of {a} when I feed it later.", False, False),
    ("other_future", "{b} was fed and {a} will get food later.", False, True),
    ("both_not", "Neither {a} nor {b} has been fed.", False, False),
]
VALIDATION = [
    ("delivered", "I delivered the food to {a} just now.", True, False),
    ("completed_round", "Completed the feeding round at {a}.", True, False),
    ("done_with", "Done with {a}, {b} still needs food.", True, False),
    ("both_done", "Both {a} and {b} are fed now.", True, True),
    ("future_get", "{a} will get fed once my class ends.", False, False),
    ("not_done", "I have not done the feeding at {a}.", False, False),
    ("did_question", "Did somebody already feed {a}", False, False),
    ("perhaps", "Perhaps {a} has already been fed.", False, False),
    ("finished_other", "I finished washing the scoop for {a}.", False, False),
    ("fed_future_other", "I fed {a} earlier and plan to feed {b} later tonight.", True, False),
    ("did_not_but_did", "I didn't feed {a} but I fed {b}.", False, True),
    ("somebody_request", "Would anybody be able to give food to {a} tonight?", False, False),
]
TEST = [
    ("restocked_food", "Restocked the food bowls at {a}.", True, False),
    ("topped_food", "Topped off the food at {a}.", True, False),
    ("all_taken_care", "The feeding at {a} is all taken care of.", True, False),
    ("late_but_done", "Late update: {a} got its food an hour ago.", True, False),
    ("nothing_left", "{a} and {b} have both had their meals.", True, True),
    ("still_on_way", "On my way to feed {a}.", False, False),
    ("won_t_until", "{a} won't be fed until I get there.", False, False),
    ("no_food_added", "I did not put any food out at {a}.", False, False),
    ("still_unfed", "{a} is still unfed.", False, False),
    ("checking", "Checking if {a} has been fed already.", False, False),
    ("rumour", "I heard a rumor that {a} got fed.", False, False),
    ("counterfactual", "If I had fed {a}, its food bowl would be full.", False, False),
    ("cat_pet", "I petted the cat at {a}, then left.", False, False),
    ("completed_not_photo", "{a} ate the food I put out, I just forgot the photo.", True, False),
    ("only_second", "{a} is for later; {b} has already been fed.", False, True),
    ("not_first_done_second", "No food at {a} yet. The bowls at {b} are filled with food now.", False, True),
]


def build_cases(per_family=48, seed=17):
    rng = random.Random(seed)
    names = ["Microwave", "West Hall", "Lot 50", "Maintenance", "Snickers", "The Greens"]
    result = {}
    for split, families in [("train", TRAIN), ("validation", VALIDATION), ("test", TEST)]:
        rows = []
        for family, template, a_label, b_label in families:
            for i in range(per_family):
                a, b = rng.sample(names, 2)
                text = template.format(a=a, b=b)
                text = rng.choice(["", "hey team, ", "quick update: ", "sorry for the late message. "]) + text
                text += rng.choice(["", " 🐈", " thanks!", " (posting from my phone)"])
                for target, label in [(a, a_label), (b, b_label)]:
                    other = b if target == a else a
                    marked = text.replace(target, "[target]").replace(other, "[other]")
                    rows.append({"id": f"{split}:{family}:{i}:{target}", "family": family,
                                 "text": marked, "completed": label, "split": split,
                                 "target_present": "[target]" in marked})
        rng.shuffle(rows)
        result[split] = rows
    return result

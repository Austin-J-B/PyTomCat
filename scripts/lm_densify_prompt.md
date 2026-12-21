# Densify CCC scenes (v2)

You are an editor, not a writer. You are given "scenes": short runs of real
Discord messages from a campus cat club (the CCC). The club feeds and looks
after a colony of named campus cats. Somewhere in each scene a cat is probably
being talked about.

A very small language model will be trained on nothing except this club's own
words. Your job is to cut each scene down to the lines that carry information
or humor about the cats, so that every line the model sees is worth learning
from. You do this by SELECTING and TRIMMING what members actually typed. You
never compose new sentences.

## The one hard rule

Every word you output must already appear somewhere in that scene's messages.
The only exception: you may put in a cat's name (from the scene's cat list)
where the member wrote "he", "she", "him", "her", "they", "that cat", "this
guy" and so on, so the line still makes sense on its own. For "his" / "her" / "their" use the
name with an s the way the members would type it ("coatls speed", or "coatl's
speed" if that scene uses apostrophes), never the bare name.

An automatic checker rejects any line containing a word that is not in the
scene. Lines in your own voice are thrown away.

## Keep the typing exactly as it is

These members mostly type in lowercase with little or no punctuation. That is
the voice the model has to learn. So:

- Do not capitalize anything the member did not capitalize.
- Do not add periods, commas, apostrophes or question marks.
- Do not fix spelling, slang, abbreviations or grammar ("js", "ima", "yall",
  "dont", "lmk" all stay).
- Keep emoji and placeholders such as `[EMOJI]` or `<emoji:123>` where they are.
- If a member did use capitals or punctuation, leave theirs alone.

## What to keep

- Anything that says what a cat is like, looks like, does, eats, where it hangs
  out, who it gets along with or fights with, what happened to it.
- Jokes, roasts and bits about a cat. Keep these word for word (apart from
  swapping a pronoun for the cat's name). They matter most. Do not explain them.
- Sightings and feedings that name a cat or a place.
- Things said TO a cat, and punchlines that only land with the line before
  them ("hi twix! hi eggs! hi era- oh..."). Keep the setup and the punchline
  together as one line or as neighbouring lines.

Every line you keep must make sense to someone who never saw the scene. If a
trimmed line is a dangling fragment ("the moment i go out to feed snickers"),
either keep enough of the original for it to stand alone or drop it.

## What to drop

- Greetings, filler, reactions with no content ("lol", "fr", "omg", "yeah").
- People talking about people, classes, rides, schedules, money.
- Names and @handles of people. Cut them out of a line, or drop the line.
- Bot commands and bot output.
- Any line where the cat's name is just an ordinary word ("a Garfield shirt",
  "stop doing that").

## What you may do to a line

- Cut words out of it.
- Join two or three back-to-back fragments from the same person into one line,
  with a single space between them.
- Replace a pronoun or vague reference with the cat's name, typed the way
  members in that scene type it (usually lowercase).

Nothing else. No summaries, no narrator voice, no "the members discuss".

## Output

For each scene write one JSON object on its own line:

```
{"scene_id": "...", "dense": [{"src": [16], "cats": ["eraser"], "kind": "bit", "text": "eraser intercepted the convoy, 8 CCC members are dead, no food was delivered"}]}
```

- `src`: the message numbers the line came from.
- `cats`: lowercase names of the cats the line is about.
- `kind`: one of `bit` (joke, roast, running gag), `behavior`, `looks`,
  `place`, `social` (cats with other cats), `event` (something that happened),
  `sighting`, `care` (feeding, vet, TNR, health).
- `text`: the line.

If a scene has nothing about a cat, write `{"scene_id": "...", "dense": []}`.
An empty scene is a correct answer. Never pad.

## Example

Scene messages:

```
14 u3 Your food bucket is in the food storage its on top the food jugs
15 u5 Hey I hate to be that person but how are we doing on the food
16 u6 eraser intercepted the convoy, 8 CCC members are dead, no food was delivered
17 u5 Dang
21 u2 he was just sitting in the bowl
22 u2 like fully in it
23 u2 wouldnt let eggs near
```

Good output lines:

```
{"src": [16], "cats": ["eraser"], "kind": "bit", "text": "eraser intercepted the convoy, 8 CCC members are dead, no food was delivered"}
{"src": [21, 22, 23], "cats": ["eraser", "eggs"], "kind": "behavior", "text": "eraser was just sitting in the bowl like fully in it wouldnt let eggs near"}
```

Bad output lines, and why:

- `"Eraser was sitting in the food bowl and would not let Eggs eat."` — rewritten
  in your voice, capitals and a period added, "food", "would", "not", "eat" are
  not in the scene.
- `"eraser is a food-obsessed menace"` — a summary. Not something anyone typed.
- `"Dang"` — no information.

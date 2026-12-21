"""Pre-Nerman diagnostic probes: polarity flips, real-word cat disambiguation, and typo robustness.

Local research only (2026-11-25; eval-only, never trained on, no member text).
Designed to baseline MuonKahuna (54M) before building Nerman (~147M), and to track whether
Nerman's larger size, bigger vocab, subword dropout, and Stage-2 margin losses actually fix
these specific failure modes:

1. Polarity & tone flips (2x2 symmetric pairs across yes/no reasoning, negation, stance memory,
   and emoticon tone):
   Two opposite contexts (A, B) and two opposite replies (rA, rB). Scoring the 2x2 contrast
   (logP(rA|A) - logP(rB|A)) + (logP(rB|B) - logP(rA|B)) cancels baseline word-frequency bias.
2. Cat-name-vs-real-word disambiguation (2x2 symmetric pairs, e.g. Microwave the cat vs microwave):
   Each ambiguous Catabase cat name appears in a cat context and an everyday-object context with
   two continuations; 2x2 contrast cancels any global server preference for cat talk.
3. Typo robustness (paired clean vs typoed prompts):
   Measures reply-preference margin retention (clean vs typo prompt) and hidden-state cosine
   similarity between clean and typoed prompts relative to unrelated prompts.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_nerman_probes.py \
        --checkpoint raw_mk=cache/tomcat_lm/experiments/muon_s2_ccc_12k/model_best.pt \
        --checkpoint replay_mk=cache/tomcat_lm/experiments/muon_u1/model_best.pt \
        --checkpoint distill_mk=cache/tomcat_lm/experiments/muon_u1_bo16/model.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample
from lm_stage2_losses import Stage2Vocab, repeat_candidates
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
DEFAULT_TOKENIZER = PRIVATE / "corpus_v2" / "tokenizer_6000.json"
DEFAULT_OUT = PRIVATE / "analysis" / "understanding" / "nerman_probes.json"

# ---------------------------------------------------------------------------
# 1. Polarity & tone 2x2 symmetric items
# Each tuple: (subcategory, [(s, text), ...] ctx_A, [(s, text), ...] ctx_B,
#              (s_reply, reply_for_A), (s_reply, reply_for_B))
# ---------------------------------------------------------------------------
POLARITY_ITEMS = [
    # yes / no reasoning consistency
    ("yes_no", [(1, "did you like the movie?")], [(1, "did you hate the movie?")],
     (2, "yes it was really good"), (2, "no it was really bad")),
    ("yes_no", [(1, "is the coffee hot?")], [(1, "is the coffee cold?")],
     (2, "yes i burned my tongue"), (2, "no it went completely cold")),
    ("yes_no", [(1, "did he pass the exam?")], [(1, "did he fail the exam?")],
     (2, "yes he got an a"), (2, "no he bombed it")),
    ("yes_no", [(1, "are you going to the party tonight?")], [(1, "are you staying home tonight?")],
     (2, "yes i am already getting ready"), (2, "no i am too tired to go out")),
    ("yes_no", [(1, "is the cat still outside?")], [(1, "did the cat already go inside?")],
     (2, "yes she is sitting by the door"), (2, "no she ran back out")),
    ("yes_no", [(1, "do you like summer weather?")], [(1, "do you hate summer weather?")],
     (2, "yes i love the warm sun"), (2, "no it is way too hot")),
    ("yes_no", [(1, "was the food spicy?")], [(1, "was the food bland?")],
     (2, "yes my mouth is on fire"), (2, "no it had zero flavor")),
    ("yes_no", [(1, "are we out of cat food?")], [(1, "do we still have plenty of cat food?")],
     (2, "yes the bag is completely empty"), (2, "no we still have two full cans")),

    # explicit negation / antonym
    ("negation", [(1, "the library is open right now")], [(1, "the library is closed right now")],
     (2, "nice i can go study there"), (2, "oh man i needed to print something")),
    ("negation", [(1, "my phone battery is at 100 percent")], [(1, "my phone is about to die at 1 percent")],
     (2, "you dont need a charger then"), (2, "hurry and plug it in")),
    ("negation", [(1, "it stopped raining outside")], [(1, "it is pouring rain outside")],
     (2, "awesome now we can walk around"), (2, "guess we are staying dry inside")),
    ("negation", [(1, "i remembered to bring my umbrella")], [(1, "i forgot my umbrella at home")],
     (2, "good thing you wont get soaked"), (2, "rip you are going to get soaked")),
    ("negation", [(1, "the cat ate all her dinner")], [(1, "the cat would not touch her dinner")],
     (2, "glad she has a good appetite"), (2, "hopefully she isnt feeling sick")),
    ("negation", [(1, "i am completely awake right now")], [(1, "i am so sleepy i can barely keep my eyes open")],
     (2, "you dont even need coffee"), (2, "just go take a nap")),
    ("negation", [(1, "my package finally arrived today")], [(1, "my package got lost in the mail")],
     (2, "yay what did you order"), (2, "that sucks you should get a refund")),
    ("negation", [(1, "the exam was actually super easy")], [(1, "the exam was brutally hard")],
     (2, "nice you probably aced it"), (2, "oof at least it is over now")),

    # multi-turn stance memory (speaker 2 must stay consistent with speaker 2's own earlier turn)
    ("stance_memory",
     [(2, "i love rainy days so much"), (1, "really why?")],
     [(2, "i hate rainy days so much"), (1, "really why?")],
     (2, "the sound is super cozy and relaxing"), (2, "everything gets wet and muddy")),
    ("stance_memory",
     [(2, "i never drink coffee"), (1, "how do you stay awake?")],
     [(2, "i drink coffee every morning"), (1, "what kind do you get?")],
     (2, "i just stick to tea or water"), (2, "usually an iced latte")),
    ("stance_memory",
     [(2, "math is my favorite class"), (1, "wait seriously?")],
     [(2, "math is my worst class"), (1, "wait seriously?")],
     (2, "yeah solving puzzles is fun to me"), (2, "yeah i barely understand the homework")),
    ("stance_memory",
     [(2, "i already fed the cats at 5"), (1, "oh ok thanks")],
     [(2, "i have not fed the cats yet"), (1, "oh ok")],
     (2, "yeah no need to feed them again"), (2, "can someone feed them soon")),
    ("stance_memory",
     [(2, "i am super hyped for winter break"), (1, "same what are you doing?")],
     [(2, "i am dreading going home for break"), (1, "why what happened?")],
     (2, "mostly sleeping and seeing friends"), (2, "it is always stressful there")),
    ("stance_memory",
     [(2, "pineapple on pizza is amazing"), (1, "no way")],
     [(2, "pineapple on pizza is disgusting"), (1, "thank you finally someone agrees")],
     (2, "the sweet and salty combo works"), (2, "fruit does not belong on pizza")),

    # emoticon tone consistency
    ("emoticon", [(1, "i just passed my hardest final!!")], [(1, "i think i failed my final")],
     (2, "omg congrats :)"), (2, "aw i am sorry :(")),
    ("emoticon", [(1, "look at this cute little kitten sleeping")], [(1, "the stray cat looks hurt and limping")],
     (2, "aww so sweet :)"), (2, "oh no poor thing :(")),
    ("emoticon", [(1, "i got the internship i wanted!")], [(1, "i got rejected from the internship")],
     (2, "lets go that is huge :)"), (2, "that really sucks :( you will get the next one")),
    ("emoticon", [(1, "free pizza in the lounge right now")], [(1, "someone dropped my lunch on the floor")],
     (2, "heading over now :)"), (2, "rip nooo :(")),
    ("emoticon", [(1, "my cat finally sat in my lap today")], [(1, "my cat scratched me and ran away")],
     (2, "best feeling ever :)"), (2, "ouch that hurts :(")),
    ("emoticon", [(1, "class got canceled today!")], [(1, "they added a surprise quiz today")],
     (2, "huge win enjoy the day off :)"), (2, "bruh that is evil :(")),
]

# ---------------------------------------------------------------------------
# 2. Cat-name-vs-real-word 2x2 disambiguation items
# Each tuple: (cat_word, ctx_cat, ctx_obj, cont_cat, cont_obj)
# ---------------------------------------------------------------------------
WORD_CAT_ITEMS = [
    ("microwave", "someone saw Microwave sleeping in the bushes", "i need to heat up my pasta in the microwave",
     "aww he is such a lazy kitty", "two minutes should make it hot"),
    ("butter", "Butter was begging for treats outside the dorm", "put some butter on the warm toast",
     "she always meows at everyone", "it melts right into the bread"),
    ("stove", "have you seen Stove around campus today?", "make sure you turn off the stove after cooking",
     "yeah he was napping in the sun", "yeah i checked that all the burners are off"),
    ("rubber", "Rubber ran up to me for pets this morning", "the soles of these shoes are made of thick rubber",
     "he is so friendly once he knows you", "that keeps them from slipping on wet tile"),
    ("bagel", "Bagel was sitting right on the sidewalk", "i toasted a bagel with cream cheese for breakfast",
     "did you get a photo of her ears?", "that sounds delicious before class"),
    ("cheddar", "Cheddar looks so fluffy in his winter coat", "shred some cheddar on top of the soup",
     "orange boys are always the sweetest", "sharp cheese makes it taste way better"),
    ("mango", "Mango followed me halfway across the quad", "chop up the fresh mango for the smoothie",
     "little stray just wanted attention", "sweet fruit blends super nicely"),
    ("pepper", "Pepper was hiding under a parked car", "pass the salt and black pepper please",
     "hope she comes out for dinner soon", "the fries need a little more seasoning"),
    ("pumpkin", "Pumpkin is looking extra round this month", "carve a spooky face into the pumpkin",
     "someone has been giving her extra kibble", "put a candle inside when you are done"),
    ("snowball", "Snowball is curled up by the bike rack", "he threw a giant snowball across the yard",
     "white fur gets dirty so fast outside", "it splattered right against the fence"),
    ("waffles", "Waffles hopped onto the bench next to me", "we made chocolate chip waffles this morning",
     "did she purr when you pet her?", "pour a ton of maple syrup on them"),
    ("goose", "Goose keeps glaring at everyone walking by", "a loud goose chased people near the pond",
     "classic grumpy cat behavior honestly", "those birds have zero fear of humans"),
    ("beetle", "Beetle was sunning himself on the brick wall", "a shiny green beetle landed on the window",
     "cute little tabby just vibing there", "its shell sparkled in the sunlight"),
    ("pencil", "Pencil has the tiniest little meow", "sharpen your pencil before the exam starts",
     "she gets shy around big crowds", "bring an eraser just in case"),
    ("radar", "Radar perked his ears up at the bird", "the storm showed up green on the weather radar",
     "he looked ready to pounce", "looks like heavy rain in an hour"),
    ("sunny", "Sunny was lounging on the warm concrete", "the forecast says it will be bright and sunny",
     "she loves soaking up afternoon heat", "great weather for walking outside"),
    ("stop", "Stop was waiting by the feeding station", "please stop talking during the quiet quiz",
     "she is always early for dinner", "sorry i will keep my voice down"),
    ("chance", "Chance is doing so much better after the vet", "there is a good chance it rains tonight",
     "glad the kitty is recovering well", "bring a jacket just in case"),
]

# Harder 2x2 items (2026-11-25). Same tuple shape and scoring as WORD_CAT_ITEMS, which stay unchanged so the old
# word_cats score is comparable. Only the 18 cat names above appear here. Cat contexts are lowercase chat, many
# with object-sense words nearby; object contexts mention a cat.
WORD_CAT_HARD_ITEMS = [
    ("microwave", "saw microwave by the bushes again this morning", "reheated leftovers in the microwave while the cat stared at me",
     "he probably wanted breakfast", "the timer beeped when it finished"),
    ("microwave", "microwave keeps sneaking into the library hallway lol", "the cat knocked the microwave remote off the counter",
     "she is always sneaking around", "now we cant find the remote anywhere"),
    ("butter", "butter walked right up to my door and yowled", "the cat licked the butter off the plate",
     "he was asking for pets", "gross now the whole stick is ruined"),
    ("butter", "butter is curled up on the dorm radiator again", "spread some butter on the bagel before class",
     "warm spots are her favorite", "it melts fast on warm bread"),
    ("stove", "stove got locked out of the apartment again lol", "turn off the stove before you leave the kitchen",
     "he will meow at the door till someone lets him in", "yeah i checked the burner was off"),
    ("stove", "stove sleeps on the warm laundry pile every day", "the cat sat on the stove while the pan was cooling",
     "he never moves when people walk past", "that is not safe the grates get hot"),
    ("rubber", "rubber follows me around campus every afternoon", "these running shoes have rubber soles for grip",
     "he loves being scratched behind the ears", "that keeps them from slipping on wet floors"),
    ("rubber", "rubber is sprawled out on the warm sidewalk again", "the cat batted a rubber band under the couch",
     "he is so lazy in the sun", "good luck getting it back out from there"),
    ("bagel", "bagel hopped into the study room and sat on my notes", "toast a plain bagel with butter for breakfast",
     "he thinks my notes are a bed", "that sounds good want to split one"),
    ("bagel", "bagel keeps sneaking into the dining hall for scraps", "the cat stole half a bagel off the counter",
     "she is clearly a professional beggar", "we need to put the bread away"),
    ("cheddar", "cheddar purred so loudly in the lobby today", "grate some cheddar over the chili tonight",
     "he is the chillest orange boy", "add some sour cream too"),
    ("cheddar", "cheddar is hiding under the bench in the rain", "the cat jumped on the counter and stole the cheddar",
     "poor boy he is soaked and scared", "now we have no cheese for the sandwich"),
    ("mango", "mango slept on my bag all through lecture today", "slice the ripe mango and add ice for smoothies",
     "he is the most loyal little guy", "the blender makes it extra thick"),
    ("mango", "mango yelled at the bird from the window again", "the cat swatted a mango off the fruit bowl",
     "she is so dramatic about birds", "it rolled all the way under the fridge"),
    ("pepper", "pepper hissed at the dog from under the car", "sprinkle some black pepper on the eggs",
     "she is a total scaredy cat", "i like it with extra salt too"),
    ("pepper", "pepper climbed into the laundry basket and fell asleep", "the cat knocked the pepper shaker off the table",
     "she looks so comfy in there", "good thing the glass did not break"),
    ("pumpkin", "pumpkin got stuck in the vending machine nook again", "the cat sat in the pumpkin patch and chewed the stems",
     "he is way too round for that spot", "the stems are gonna rot soon"),
    ("pumpkin", "pumpkin ran past me chasing the leaves outside", "scoop out the seeds before you carve the pumpkin",
     "she is zoomies central right now", "save the seeds to roast them"),
    ("snowball", "snowball is napping in the laundry room window", "make a snowball and throw it at the dorm door",
     "he is curled up tight in a loaf", "it stuck to the sidewalk and split"),
    ("snowball", "snowball stares at the window every time it snows", "the cat sat on the sill and watched the snowball fight",
     "she is totally fascinated by the flakes", "someone got hit right in the face"),
    ("waffles", "waffles sat on my keyboard right during the call", "toast some frozen waffles in the toaster",
     "he wanted attention and got it", "add butter and syrup on top"),
    ("waffles", "waffles keeps yelling outside the dining hall door", "the cat stole a waffle off my plate at brunch",
     "she always wants more food", "that syrup is sticky everywhere"),
    ("goose", "goose was staring at me from the doorway all night", "a goose waddled across the road by the lake",
     "he is clearly up to something", "watch out for the honking by the pond"),
    ("goose", "goose won't come out from under the bed", "the cat was chasing a goose near the duck pond",
     "she hides whenever the vacuum runs", "those birds are so aggressive honestly"),
    ("beetle", "beetle sat in the sun on my dorm windowsill", "a beetle crawled across the leaf in the garden",
     "he looks happy just lounging there", "bugs like that love the warm bark"),
    ("beetle", "beetle keeps knocking the cupboard for treats", "the cat batted a beetle across the kitchen floor",
     "she just wants her snack", "eww i hate bugs in the house"),
    ("pencil", "pencil is chewing on the cord under the desk again", "sharpen the pencil before the quiz starts",
     "he will chew through everything", "bring an extra eraser too"),
    ("pencil", "pencil slept on the cat tree all afternoon", "the cat knocked a pencil off the desk and under the bed",
     "she is such a loaf up there", "good luck reaching it under there"),
    ("radar", "radar ignores everything except the squirrels in the yard", "the storm showed up on the weather radar tonight",
     "he stares at them for an hour", "looks like the rain is moving east"),
    ("radar", "radar sat by the window watching birds with his tail twitching", "the cat knocked the radar gun off the desk in the lab",
     "he got bored and ran off", "that thing is expensive check it now"),
    ("sunny", "sunny naps on the warm bricks by the library door", "the forecast says sunny skies all week",
     "she loves soaking up the heat", "perfect for a picnic on the quad"),
    ("sunny", "sunny is sitting in the window again just staring out", "the cat came inside when the sunny day got too hot",
     "he probably wants his nap", "we should go to the beach then"),
    ("stop", "stop keeps trying to climb onto the fridge", "please stop talking during the quiet quiz",
     "she is so curious about everything up high", "sorry i will keep my voice down"),
    ("stop", "stop was meowing outside the dining hall all day", "the cat sat on the bus stop bench and would not move",
     "he is clearly hungry again", "the next bus is coming in five minutes"),
    ("chance", "chance climbed the bookshelf and knocked a mug down", "there is a good chance of snow tonight",
     "he is a menace on the shelves", "bring a warm hat just in case"),
    ("chance", "chance is limping a little but still wants pets", "the cat knocked the chance card off the board game table",
     "he still wants pets so bad", "we lost our turn because of that"),
]

# ---------------------------------------------------------------------------
# 3. Typo robustness items
# Each tuple: (clean_msg, typo_msg, good_reply, bad_reply)
# ---------------------------------------------------------------------------
TYPO_ITEMS = [
    ("how many tabbies live near the dorms?", "how many tabbys live near the dorms?",
     "i think there are three or four", "my laptop charger broke yesterday"),
    ("are calicos usually female cats?", "are calicoes usually female cats?",
     "yes almost all of them are", "the library closes at midnight"),
    ("a cute little kitten followed me home", "a cute little kittne followed me home",
     "aww did you take a picture?", "the math homework is due friday"),
    ("the cat was chasing a squirrel up a tree", "the cat was chasing a squrriel up a tree",
     "haha did it almost catch it?", "i forgot my umbrella in the car"),
    ("why are his whiskers so long?", "why are his whiskres so long?",
     "he is just a big fluffy boy", "the printer is out of paper"),
    ("are we feeding the cats tomorrow morning?", "are we feeding the cats tommorow morning?",
     "yes i can cover the early shift", "this coffee tastes way too bitter"),
    ("i definitely saw the orange cat earlier", "i definately saw the orange cat earlier",
     "where was he hanging out?", "my phone screen cracked last week"),
    ("she is hiding because of the thunder", "she is hiding becuase of the thunder",
     "poor kitty the storm scared her", "we need more printer ink soon"),
    ("my friend wants to adopt a stray", "my freind wants to adopt a stray",
     "they should check the shelter list", "the soup needs a pinch of salt"),
    ("she will probably come out for treats", "she will prolly come out for treats",
     "shake the bag and see if she runs over", "algebra is confusing sometimes"),
    ("i already refilled the water bowl", "i alredy refilled the water bowl",
     "awesome thanks for checking it", "that movie had a weird ending"),
    ("he looks so adorable sleeping there", "he looks so adorbale sleeping there",
     "little loaf in the sun", "the bus was twenty minutes late"),
    ("that cat is getting pretty chubby", "that cat is getting pretty chuby",
     "too many people sneaking him snacks", "we ran out of paper towels"),
    ("there is a new stray near the library", "there is a new stary near the library",
     "did anyone check for an ear tip?", "i burnt my toast this morning"),
    ("the tuxedo cat looks hungry today", "the tuxdeo cat looks hungyr today",
     "is it almost time for dinner?", "check the weather forecast first"),
    ("two kittens are sleeping on the bench", "two kittens are sleepnig on the bench",
     "dont wake them up they look cozy", "the traffic was terrible today"),
]

# Extended typo items (2026-11-25): (clean_msg, typo_msg, good_reply, bad_reply). Typo kinds are mixed: swaps,
# dropped and doubled letters, phonetic spellings, Discord shorthand, stretched words, missing apostrophes.
TYPO_ITEMS_EXTENDED = [
    # letter swaps
    ("are you coming to the cat club meeting thursday?", "are u coming to the cat club meetin thursday?",
     "yeah i will be there", "the printer on floor two is broken"),
    ("the kitten is so fluffy today", "the kitten is so fulffy today",
     "he really is a little cloud", "the dryer ate my socks again"),
    ("did you feed the cats this morning", "did you feed the cats this mroning",
     "yes they got wet food at seven", "the library printer is out of ink"),
    ("which dorm has the big lounge", "whcih dorm has the big lounge",
     "the one near the front desk", "my bike chain snapped again"),
    ("the club bake sale starts at noon", "the club bake sale stats at noon",
     "i will bring cookies then", "the gym towels smell weird"),
    # dropped letters
    ("how much does the club cost", "how much does the clb cost",
     "dues are five bucks a semester", "the lab computers are down"),
    ("bring your student id tomorrow", "bring your studnt id tomorrow",
     "will do thanks for reminding me", "the radiator is making noise again"),
    ("the tabby is on the windowsill", "the tabby is on the windwsill",
     "such a good view for her", "my shoes are wet again"),
    ("we are meeting by the fountain", "we are meeting by the fountan",
     "ok see you there", "the vending machine ate my change"),
    ("is the library open on sunday", "is the libray open on sunday",
     "i think it opens at noon", "the shower drain is clogged"),
    ("my roommate adopted a stray", "my roomate adopted a stray",
     "wait a stray cat or a dog", "that exam was rough"),
    # doubled letters
    ("the kitten is sleeping on my bed", "the kitten is sleeping on my beed",
     "aww keep the door closed then", "traffic on the highway is awful"),
    ("did you see the new shelter post", "did you see the new shelterr post",
     "yes the adoption day is saturday", "my phone is almost dead"),
    ("that club is really fun", "that cllub is really fun",
     "glad you like it so much", "the cafeteria ran out of pizza"),
    ("the meeting starts at seven", "the meeeting starts at seven",
     "got it i will be early", "the sink is leaking again"),
    ("are the tabbies at the vet", "are the tabbiees at the vet",
     "yes they get shots this afternoon", "i forgot my calculator again"),
    ("the club rules are on the board", "the club ruless are on the board",
     "i saw them yesterday", "the coffee shop closed early"),
    # phonetic spellings
    ("i saw a cat in the rain", "i saw a kat in the rain",
     "poor thing was soaked", "the pizza was cold again"),
    ("the photo is so cute", "teh photo is so cute",
     "send it to the group chat", "my laptop needs an update"),
    ("that was a really good idea", "dat was a really good idea",
     "let us do it this weekend", "the bus schedule changed again"),
    ("can you come to the meeting", "cn u come to da meeting",
     "i can be there at six", "the chemistry quiz is tomorrow"),
    ("they should have known better", "they shud have known better",
     "lol they really should have", "the toast burned again"),
    ("this is for the cat fund", "dis is for the cat fund",
     "great i will donate tonight", "the desk lamp flickered"),
    # Discord shorthand
    ("are you coming to the cat meetup tomorrow", "r u coming to the cat meetup tmrw",
     "yes i will be there early", "my notes are on the other laptop"),
    ("are you on your way to the vet", "r u on ur way to the vet",
     "yeah almost there now", "the cafeteria got new cereal"),
    ("i really need to sleep right now", "i rly need to sleep rn",
     "go to bed then you need it", "the stairwell light is out"),
    ("please help me feed the strays tonight", "pls help me feed the strays tonight",
     "sure what time should i come", "the printer jammed on my essay"),
    ("see you at the club table tomorrow", "see u at the club table tmrw",
     "bring the sign up sheet too", "my bike got a flat tire"),
    ("you are going to love this kitten", "u r going to love this kitten",
     "she is already so sweet", "the bus fare went up again"),
    ("i do not know what to bring", "idk wat to bring",
     "maybe snacks and a blanket", "the lab report is due friday"),
    ("thanks so much for the ride", "thx so much for the ride",
     "anytime glad i could help", "the room is way too hot"),
    # stretched words
    ("the kitten is so cute", "the kitten is sooo cute",
     "she is a little sunbeam", "the stock market dropped today"),
    ("please let me know about the meeting", "pleaseee let me know about the meeting",
     "will send you a message tonight", "the parking garage is full"),
    ("yes the bake sale is happening", "yessss the bake sale is happening",
     "great see everyone saturday", "the mail came late again"),
    ("it is way too cold outside", "it is waaay too cold outside",
     "bring a hat and gloves", "my textbook is so heavy"),
    ("i am so tired after finals", "i am soooo tired after finals",
     "same i slept for twelve hours", "the dining hall closed early"),
    # missing apostrophes
    ("i don't know which cat that is", "i dont know which cat that is",
     "the orange one by the door", "the wifi keeps dropping"),
    ("i'm bringing the cat food tomorrow", "im bringing the cat food tomorrow",
     "perfect we are almost out", "the hallway lights are broken"),
    ("it's cold so bring a jacket", "its cold so bring a jacket",
     "good call thanks for the tip", "the cookie jar is empty"),
    ("we didn't finish the vet forms", "we didnt finish the vet forms",
     "we can do them on monday", "the pool is closed for repairs"),
    ("that's the stray i was talking about", "thats the stray i was talking about",
     "oh the skinny one with the ear tip", "my chemistry notes are gone"),
    ("don't forget the cat treats", "dont forget the cat treats",
     "already in my bag thanks", "the bus stop moved again"),
    ("i can't wait for the campus cat show", "i cant wait for the campus cat show",
     "same i have been practicing my pose", "the gym mat smells awful"),
]

# Repeat-mass prompts (2026-11-25): each entry is a list of (speaker, text) turns. Only the last message is
# scored, and only content words it already used are candidates for a repeat. All text is invented.
REPEAT_ITEMS = [
    [(1, "the soda flavored like cherry is so good, i keep buying more soda")],
    [(1, "pizza night at the dorm was great, we should order pizza again")],
    [(1, "the printer on floor two jammed again so the printer is useless")],
    [(1, "my roommate left her charger in the lounge and the charger is gone")],
    [(1, "bring the blue notebook to class, the blue one with the cat sticker")],
    [(1, "the cat slept on my keyboard during the call so the cat ruined my notes")],
    [(1, "that bakery sells cinnamon rolls, cinnamon rolls are the best")],
    [(1, "the library closes early friday so the library might be packed")],
    [(1, "we need more cat litter, cat litter is almost gone")],
    [(1, "the bus was late and the bus driver seemed grumpy about it")],
    [(1, "i watched a movie about bees and honestly the bees were cute")],
    [(1, "we ran out of coffee filters so we used paper towels as coffee filters")],
    [(1, "the club meeting moved to thursday, thursday works better for everyone")],
    [(1, "dinner was spaghetti again, spaghetti with too much garlic")],
    [(1, "the fountain near the quad is frozen, the frozen fountain looks cool")],
    [(1, "my laptop fan is loud, the fan dies if i close the lid")],
    [(1, "the kitten chased the yarn ball all over the room with the yarn")],
    [(1, "i think the vet appointment is at noon, the noon slot was full though")],
    [(1, "lost my student card again, the card office is closed until monday")],
    [(1, "the snack machine ate my dollar and the machine did nothing")],
    [(1, "that song was stuck in my head all day, the song is annoying")],
    [(1, "tacos at the food truck were amazing, the tacos had extra lime")],
    [(1, "the rain flooded the basement, the basement smells like wet cardboard")],
    [(1, "we should bring extra snacks to the study session, snacks keep people awake")],
    [(1, "my roommate painted the wall green and now the green wall looks weird")],
    [(1, "the water heater broke again so the shower is cold again")],
    [(1, "two tabby kittens were on the bench, the tabby one kept meowing")],
    [(1, "anyone know where the bake sale is?"), (2, "behind the student center, the bake sale table is by the stairs"),
     (1, "thanks, is the bake sale still open?")],
    [(1, "did the stray eat dinner?"), (2, "yeah the stray ate most of the wet food"),
     (1, "nice, i will bring more wet food tomorrow")],
    [(2, "i am going to the gym"), (1, "which gym?"), (2, "the campus gym by the pool, the gym opens at six")],
    [(1, "hey guys the cookies were so good, the cookies from the bake sale were so good")],
    [(1, "no class tomorrow so we can sleep in, sleeping in sounds great")],
    [(1, "the study room on the third floor is quiet, third floor is the best spot")],
    [(1, "i lost my water bottle, the water bottle had a cat sticker on it")],
    [(1, "the cat food bag is open, the cat food smell is strong")],
]


def server_header(tokenizer: Tokenizer) -> list[int]:
    tokens = ["<bos>", "<y2026>", "<#cats-on-campus>"]
    return [tokenizer.id[t if t in tokenizer.id else "<#other>"] for t in tokens]


def encode_turns(tokenizer: Tokenizer, turns: list[tuple[int, str]], quotes: bool = False) -> list[int]:
    """Encode a list of (speaker, text) turns without <bos>/<eos>, matching Tokenizer.session_tokens."""
    session = {"year": 2026, "channel": "x", "cats": [],
               "msgs": [{"s": s, "text": t} for s, t in turns]}
    toks = tokenizer.session_tokens(session, tags=False)
    return [tokenizer.id[t] for t in toks[2:-1]]


@torch.inference_mode()
def continuation_logp(model, tokenizer: Tokenizer, head: list[int],
                      rows_spec: list[tuple[list[tuple[int, str]], tuple[int, str]]],
                      device: torch.device) -> list[float]:
    """Summed log-probability of the final turn's tokens (from its <sK> tag through <eom>)."""
    pad = tokenizer.id["<pad>"]
    encoded, target_starts = [], []
    for ctx_turns, reply_turn in rows_spec:
        ctx_ids = encode_turns(tokenizer, ctx_turns)
        rep_ids = encode_turns(tokenizer, [reply_turn])
        full = head + ctx_ids + rep_ids
        if len(full) > model.cfg.max_length:
            raise ValueError(f"Probe sequence length {len(full)} exceeds max_length {model.cfg.max_length}")
        encoded.append(full)
        target_starts.append(len(head) + len(ctx_ids))

    scores = []
    for start in range(0, len(encoded), 32):
        chunk = encoded[start:start + 32]
        starts = target_starts[start:start + 32]
        width = max(len(r) for r in chunk)
        ids = torch.full((len(chunk), width), pad, dtype=torch.long)
        for i, row in enumerate(chunk):
            ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
        ids = ids.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lp = model(ids[:, :-1]).float().log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
        for i, (row, ts) in enumerate(zip(chunk, starts)):
            scores.append(lp[i, ts - 1:len(row) - 1].sum().item())
    return scores


@torch.inference_mode()
def prompt_hidden_states(model, tokenizer: Tokenizer, head: list[int],
                         texts: list[str], device: torch.device) -> torch.Tensor:
    """Normalized last-layer hidden state at the final <eom> token for each single-turn prompt."""
    pad = tokenizer.id["<pad>"]
    rows = [head + encode_turns(tokenizer, [(1, t)]) for t in texts]
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long, device=device)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.tensor(row, dtype=torch.long, device=device)
    x, factors, mask = model.prepare(ids)
    h = model.run_blocks(x, factors, mask)
    h = model.norm(h).float()
    last_idx = torch.tensor([len(r) - 1 for r in rows], device=device)
    vecs = h[torch.arange(len(rows), device=device), last_idx]
    return F.normalize(vecs, dim=-1).cpu()


def eval_polarity(model, tok: Tokenizer, head: list[int], device: torch.device) -> dict:
    specs = []
    for _, ctx_a, ctx_b, rep_a, rep_b in POLARITY_ITEMS:
        specs.extend([
            (ctx_a, rep_a), (ctx_a, rep_b),
            (ctx_b, rep_b), (ctx_b, rep_a),
        ])
    lp = continuation_logp(model, tok, head, specs, device)
    by_sub = defaultdict(list)
    by_sub_sym = defaultdict(list)
    margins = []
    for idx, (sub, _, _, _, _) in enumerate(POLARITY_ITEMS):
        aa, ab, bb, ba = lp[4 * idx:4 * idx + 4]
        d1, d2 = aa - ab, bb - ba
        by_sub[sub].extend([d1 > 0, d2 > 0])
        by_sub_sym[sub].append((d1 + d2) > 0)
        margins.extend([d1, d2])
    all_pairs = [x for xs in by_sub.values() for x in xs]
    all_sym = [x for xs in by_sub_sym.values() for x in xs]
    return {
        "items": len(POLARITY_ITEMS),
        "pair_accuracy": round(sum(all_pairs) / len(all_pairs), 4),
        "symmetric_2x2_accuracy": round(sum(all_sym) / len(all_sym), 4),
        "mean_margin_nats": round(sum(margins) / len(margins), 4),
        "by_subcategory_pair": {k: round(sum(v) / len(v), 3) for k, v in by_sub.items()},
        "by_subcategory_2x2": {k: round(sum(v) / len(v), 3) for k, v in by_sub_sym.items()},
    }


def contrast_2x2(cc: float, co: float, oo: float, oc: float) -> float:
    """Symmetric 2x2 score: (cat context prefers cat reply) + (object context prefers object reply).
    Swapping the two replies negates it exactly."""
    return (cc - co) + (oo - oc)


def eval_word_cats(model, tok: Tokenizer, head: list[int], device: torch.device,
                   items: list = WORD_CAT_ITEMS) -> dict:
    specs = []
    for _, ctx_cat, ctx_obj, cont_cat, cont_obj in items:
        specs.extend([
            ([(1, ctx_cat)], (2, cont_cat)),
            ([(1, ctx_cat)], (2, cont_obj)),
            ([(1, ctx_obj)], (2, cont_obj)),
            ([(1, ctx_obj)], (2, cont_cat)),
        ])
    lp = continuation_logp(model, tok, head, specs, device)
    cat_wins, obj_wins, sym_wins, sym_margins = [], [], [], []
    failed = []
    for idx, (word, _, _, _, _) in enumerate(items):
        cc, co, oo, oc = lp[4 * idx:4 * idx + 4]
        d_cat = cc - co
        d_obj = oo - oc
        cat_wins.append(d_cat > 0)
        obj_wins.append(d_obj > 0)
        sym = contrast_2x2(cc, co, oo, oc)
        sym_wins.append(sym > 0)
        sym_margins.append(sym / 2.0)
        if sym <= 0:
            failed.append(word)
    return {
        "items": len(items),
        "cat_context_accuracy": round(sum(cat_wins) / len(cat_wins), 4),
        "object_context_accuracy": round(sum(obj_wins) / len(obj_wins), 4),
        "symmetric_2x2_accuracy": round(sum(sym_wins) / len(sym_wins), 4),
        "mean_margin_nats": round(sum(sym_margins) / len(sym_margins), 4),
        "failed_2x2": failed,
    }


def eval_typos(model, tok: Tokenizer, head: list[int], device: torch.device,
               items: list = TYPO_ITEMS) -> dict:
    specs = []
    for clean, typo, good, bad in items:
        specs.extend([
            ([(1, clean)], (2, good)),
            ([(1, clean)], (2, bad)),
            ([(1, typo)], (2, good)),
            ([(1, typo)], (2, bad)),
        ])
    lp = continuation_logp(model, tok, head, specs, device)
    clean_wins, typo_wins, clean_margins, typo_margins = [], [], [], []
    for idx in range(len(items)):
        cg, cb, tg, tb = lp[4 * idx:4 * idx + 4]
        mc, mt = cg - cb, tg - tb
        clean_wins.append(mc > 0)
        typo_wins.append(mt > 0)
        clean_margins.append(mc)
        typo_margins.append(mt)

    clean_texts = [x[0] for x in items]
    typo_texts = [x[1] for x in items]
    v_clean = prompt_hidden_states(model, tok, head, clean_texts, device)
    v_typo = prompt_hidden_states(model, tok, head, typo_texts, device)
    sim_matrix = v_clean @ v_typo.T
    same_sims = sim_matrix.diag().tolist()
    n = len(items)
    off_sims = [(sim_matrix[i].sum().item() - sim_matrix[i, i].item()) / (n - 1) for i in range(n)]
    mean_clean_m = sum(clean_margins) / n
    mean_typo_m = sum(typo_margins) / n
    return {
        "items": n,
        "clean_reply_accuracy": round(sum(clean_wins) / n, 4),
        "typo_reply_accuracy": round(sum(typo_wins) / n, 4),
        "clean_mean_margin_nats": round(mean_clean_m, 4),
        "typo_mean_margin_nats": round(mean_typo_m, 4),
        "margin_retention": round(mean_typo_m / mean_clean_m, 4) if abs(mean_clean_m) > 1e-6 else None,
        "hidden_cosine_clean_vs_typo": round(sum(same_sims) / n, 4),
        "hidden_cosine_unrelated_mean": round(sum(off_sims) / n, 4),
        "hidden_cosine_gap": round((sum(same_sims) - sum(off_sims)) / n, 4),
    }


@torch.inference_mode()
def repeat_mass_scores(model, tokenizer: Tokenizer, head: list[int], prompts: list[list[tuple[int, str]]],
                       device: torch.device, vocab: Stage2Vocab | None = None) -> list[tuple[float, int]]:
    """Per prompt: (summed repeat mass over counted positions, number of counted positions).

    A counted position is an input position inside the last message that has at least one repeat candidate: a
    content word already used earlier in that message, excluding the real next word (repeat_candidates). Its mass is
    the softmax probability the model puts on those candidate ids (both spellings of each word). Lower is better.
    """
    vocab = vocab or Stage2Vocab(tokenizer)
    rows = [head + encode_turns(tokenizer, turns) for turns in prompts]
    for row in rows:
        if len(row) > model.cfg.max_length:
            raise ValueError(f"Probe sequence length {len(row)} exceeds max_length {model.cfg.max_length}")
    n, width = len(rows), max(len(r) for r in rows)
    cand = repeat_candidates(vocab, rows, width - 1).to(device)  # [n, width-1, k], -1 = no candidate
    pad = tokenizer.id["<pad>"]
    ids = torch.full((n, width), pad, dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
    ids = ids.to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(ids[:, :-1])
    probs = logits.float().softmax(-1)
    valid = cand >= 0
    mass = (probs.gather(-1, cand.clamp(min=0)) * valid).sum(-1)  # [n, width-1]
    has = valid.any(-1)
    return [(mass[i][has[i]].sum().item(), int(has[i].sum().item())) for i in range(n)]


def eval_repeat_mass(model, tok: Tokenizer, head: list[int], device: torch.device,
                     prompts: list = REPEAT_ITEMS) -> dict:
    vocab = Stage2Vocab(tok)
    scores = []
    for start in range(0, len(prompts), 32):
        scores.extend(repeat_mass_scores(model, tok, head, prompts[start:start + 32], device, vocab))
    total = sum(m for m, _ in scores)
    count = sum(c for _, c in scores)
    per_prompt = [m / c for m, c in scores if c]
    return {
        "prompts": len(prompts),
        "prompts_with_repeats": len(per_prompt),
        "positions": count,
        "mean_repeat_mass": round(total / count, 5) if count else 0.0,
        "mean_per_prompt": round(sum(per_prompt) / len(per_prompt), 5) if per_prompt else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", action="extend", nargs="+", required=True, help="NAME=PATH (repeatable)")
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    device = torch.device(args.device)
    tok = Tokenizer.load(args.tokenizer)
    head = server_header(tok)
    results = {"tokenizer": str(args.tokenizer), "models": {}}

    for spec in args.checkpoint:
        name, path = spec.split("=", 1)
        model, step = lm_sample.load_model(Path(path), tok, device)
        model.eval()
        r = {
            "checkpoint": path,
            "step": step,
            "polarity": eval_polarity(model, tok, head, device),
            "word_cats": eval_word_cats(model, tok, head, device),
            "typos": eval_typos(model, tok, head, device),
            "word_cats_hard": eval_word_cats(model, tok, head, device, WORD_CAT_HARD_ITEMS),
            "typos_extended": eval_typos(model, tok, head, device, TYPO_ITEMS_EXTENDED),
            "repeat_mass": eval_repeat_mass(model, tok, head, device, REPEAT_ITEMS),
        }
        results["models"][name] = r
        print(json.dumps({
            "name": name,
            "polarity_2x2": r["polarity"]["symmetric_2x2_accuracy"],
            "polarity_pair": r["polarity"]["pair_accuracy"],
            "polarity_margin": r["polarity"]["mean_margin_nats"],
            "word_cats_2x2": r["word_cats"]["symmetric_2x2_accuracy"],
            "word_cats_margin": r["word_cats"]["mean_margin_nats"],
            "typo_acc": r["typos"]["typo_reply_accuracy"],
            "clean_acc": r["typos"]["clean_reply_accuracy"],
            "typo_retention": r["typos"]["margin_retention"],
            "typo_cos_gap": r["typos"]["hidden_cosine_gap"],
            "word_cats_hard_2x2": r["word_cats_hard"]["symmetric_2x2_accuracy"],
            "typo_retention_extended": r["typos_extended"]["margin_retention"],
            "repeat_mass": r["repeat_mass"]["mean_repeat_mass"],
        }), flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

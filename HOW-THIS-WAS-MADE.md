# How this was made

This page belongs to paper 1 alone.

Shikukumwa Likuta Mukonda developed this theory in long conversations with an AI, Claude (Anthropic). He set the aims and the rules, brought the idea behind the first claim and made the choices. Claude did the derivations, the programs, most of the reading and the writing. No physicist has checked the paper yet. The author answers for all of it.

## Who he is

He studies for a BSc in Quantitative Finance at the University of Namibia (2025 to 2027). He is not a physicist and has had no course in quantum theory or relativity. Questions go to the issues page of this repository.

## Who did what in this paper

| Part | Where the idea came from | Worked out by |
| --- | --- | --- |
| A place with an imaginary half that is the spin (section 2) | The author. Known before: Newman and Janis, Newman and Winicour | Claude |
| The three centres (2.3) | Known: Pryce; Newton and Wigner | Claude |
| The frame-independent centre is spread by more than ħ/2mc in every state (2.3, appendix B) | Found while refereeing: the earlier argument did not hold for moving particles | Claude, in the conversation that refereed the paper |
| The smearing length of the collapse model is set by the lightest particle (3) | The author, 22 November 2026, on the base of Diósi and Penrose | Claude |
| Known equations recovered from the model; new ones listed; measured data beside the curves (2, 4, 5, 9) | The author, 30 December 2026. The equations themselves are known; Diósi for the idea of a border between quantum and classical motion | Claude, in the conversation that refereed the paper, checked in `checks/known_equations.py` and `checks/means.py` |
| Exact condition for entanglement (6) | The review asked for every arrangement. A limiting distance was known: Trillo and Navascués | Claude (29 December 2026) |
| Arrangements: two positions, sheets, discs (7) | Claude | Claude |
| Endless lines, search over two positions (7) | Open points of the main conversation | Claude, in the conversation that wrote the paper; confirmed with other programs by a further conversation and by the referee |
| Wide plates (7.4) | Layton and Panella, December 2026 | Claude, referee: the same number from our condition |
| The largest useful smearing length belongs to a rate 8π times ours (5) | Found while opening the source | Claude, same conversation |

Four Claude conversations took part: the main one, which built the theory with the author; a second one, which reviewed every step; a third one, which wrote this paper; and a fourth one, which refereed the draft, corrected it and wrote the programs in `checks/`. No physicist refereed it. The author worked with Claude Opus 5.5 at its highest effort setting until Opus 5.6 was released to the public, and with Opus 5.6 from then on. The first draft of section 2 was also written by Opus 5.5. `LOG.md` notes the version for each step where it was recorded.

While the theory was being developed, the author at times also brainstormed with the free version of ChatGPT (OpenAI) and with Gemini 4 Carbon (Google) at its high thinking level. The text, the programs and the numbers of this paper were made with Claude.

## What went wrong on the way

Up to draft 12 the paper used words of its own, blur for the smearing length and pull for the interaction. The entries below keep them where they speak of old drafts.

- An earlier version said that gravity entangles two masses only within 1.27 blurs, for every arrangement. The review found that this holds in line only. That led to the theorem.
- The review's own numbers for the best arrangement (1.33 blurs) and for the proposal of Bose and others (195 µm) were wrong and were withdrawn.
- The numbers for many places in line (1.5 and 1.16 blurs) came from short, coarse rows. Longer and denser ones reach 1.85 and 1.82.
- The limit of 10⁻⁴ m on the blur was first used without noticing that its authors use a faster rate.
- Up to draft 09 the bound ħ/2mc was argued from the commutator of N/(mc). That is the place only for a particle at rest, and a particle that sharp cannot be at rest. For the centre that all observers share, the bound printed then (√2 times larger) is false for fast particles. The proved bound is ħ/2mc itself, so the length of the paper did not change.
- Draft 09 gave 421 µm (0.23 meV) for the crystals side by side, with their centres 450 µm apart. With the nearest places 200 µm apart, as in the proposal, it is 195 µm (0.51 meV), and side by side is the better arrangement.
- Draft 09 missed four papers of 2025 and 2026 on the same question, one of them six days old.
- A first version of section 4.4 in draft 13 said that a heavy body cannot build up a superposition wider than σ*. That is false: a packet that starts very narrow spreads fast and gets wider for a short time. The text now says what is true of a body left to itself.
- For the figure of interference experiments an often quoted distance of 54 cm was dropped, because a published comment disputes that a superposition was shown there.
- Draft 09 put the version with the blurred pull in trouble below 3.8 meV. That is only where the pull begins to differ from Newton's. The estimate is now 1.4 meV.

## How the numbers were made

Python 3 with NumPy, SciPy, mpmath and Matplotlib. `code/paper_numbers.py` prints every number and writes it into the text. It contains checks that stop it when they fail. `code/theorem_check.py` tests the theorem against full density matrices without using the proof.

## What we cannot vouch for

- The author ran the programs on his own computer on 1 January 2027, and the numbers agree. He cannot check the derivations himself yet.
- The main conversation, the review, the writer and the referee are all Claude and can share blind spots. A physicist has to read the paper.
- "New" means that we did not find it elsewhere. We may have missed it.
- The sources were read on 29 and 30 December 2026 through a tool that answers questions about a page. `SOURCES.md` says what was read, what only as an abstract, and what not at all. Nine older papers came from the author on 1 January 2027 and were read as files.

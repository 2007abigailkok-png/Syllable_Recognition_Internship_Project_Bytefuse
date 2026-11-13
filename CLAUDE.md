**Internship Project Overview**

Investigate potential models, that are open source and already trained, to detect syllable mistakes in spoken speech. Draft a test set for this, can be a known dataset or one you create on your own through a recording system you design. Once we have found a model that works ok (we have low expectations that models will work well), we can create a game that can be shared that uses that model to teach you to pronounce the parts of a word correctly.

Outputs of project, ranked by importance:

* A report detailing your findings on the models
* A understanding of using coding agents to help you speed up work
* A game that can be played

What I have done this far:
Day 1:
* Learned to use Claude Code, to some extent
* I need to investigate some potential models to investigate syllable mistakes in spoken speech.
* I am planning to test the following models:
    - wav2vec2


What you're building, in plain terms

  You're answering one question: can a free, pre-trained AI model tell when a child says part of a word wrong?


  To find out you will:
  To find out you will:
  1. Collect audio clips where you already know the right answer, e.g. "banana" said correctly and "ba-ma-na" said wrong on purpose.
  2. Run several models on those clips and count how often each one catches the mistake.
  3. Write up what you found. That's the report.
  4. Put the best model into a small game. That's the fun part at the end.

  The company already expects the models to struggle. A clear report saying "model X catches 60% of mistakes but raises false alarms on 1 in 5 correct
  words, and here's why" counts as a success, so you don't need a perfect result.

  How to use me

  Talk to me the way you'd talk to a more experienced colleague sitting next to you.

  - Describe the goal, not the code. For example: "I need a page where I can record myself saying a word and save it with a label." I'll work out the
    code.
  - Ask me to explain anything, including my own code. Try: "Explain wav2vec2_phoneme.py line by line" or "What's a phoneme and why are we using
    them?" You'll need to understand the work to write the report, so don't let me be a black box.
  - Ask for a plan before a big task. Press Shift+Tab to switch to plan mode. I'll propose an approach before touching any files, and you can change
    it first.
  - Read what I change before you accept it. You don't need to understand every line, but you should know roughly what each file does.
  - Tell me when I'm wrong or when something doesn't work. Paste the error message and I'll fix it.
  - Run commands yourself by typing ! first, e.g. ! uv run python -m src.transcribe data/samples/banana.wav. Running things yourself is how you learn
    the project.
  - Start fresh with /clear when you switch to a very different task. Type /init once and I'll write a CLAUDE.md file describing the project, so I
    pick up the context quickly in each new session.

  One habit to build: after each session, write two lines in agent_log.md about what you asked, what worked and what didn't. That log becomes output
  #2.

  The three weeks

  Week 1: build the test set

  ┌───────────┬────────────────────┬─────────────────────────────────────────────────────────┬────────────────────────────────────────────────────┐
  │    Day    │        Goal        │                       What you do                       │                     What I do                      │
  ├───────────┼────────────────────┼─────────────────────────────────────────────────────────┼────────────────────────────────────────────────────┤
  │ 1 (today) │ Setup              │ See the model run                                       │ Folders, environment, first script                 │
  │  ✅       │                    │                                                         │                                                    │
  ├───────────┼────────────────────┼─────────────────────────────────────────────────────────┼────────────────────────────────────────────────────┤
  │ 2         │ Word list +        │ Pick 20–30 child-level words (1–4 syllables)            │ Code that turns a word into phonemes and splits    │
  │           │ expected syllables │                                                         │ them into syllables                                │
  ├───────────┼────────────────────┼─────────────────────────────────────────────────────────┼────────────────────────────────────────────────────┤
  │ 3         │ Recorder           │ Test it and suggest changes                             │ A simple web page: shows a word and which mistake  │
  │           │                    │                                                         │ to make, records you, saves a labelled file        │
  ├───────────┼────────────────────┼─────────────────────────────────────────────────────────┼────────────────────────────────────────────────────┤
  │           │                    │ Record yourself and willing colleagues saying each word │                                                    │
  │ 4         │ Record             │  correctly and with 2–3 deliberate mistakes (~200       │ Help download the public dataset (speechocean762)  │
  │           │                    │ clips)                                                  │                                                    │
  ├───────────┼────────────────────┼─────────────────────────────────────────────────────────┼────────────────────────────────────────────────────┤
  │ 5         │ Mistake detector   │ Check the output on a few clips by ear                  │ Code that compares expected vs heard phonemes and  │
  │           │                    │                                                         │ flags syllables                                    │
  └───────────┴────────────────────┴─────────────────────────────────────────────────────────┴────────────────────────────────────────────────────┘

  Week 2: test the models

  - Add 3–4 more models (I write the wrappers; you run and compare them).
  - Build evaluate.py to run every model on every clip and produce a results table.
  - Learn the two key measures:
    - Catch rate: of the real mistakes, how many did the model flag?
    - False alarm rate: of the correct pronunciations, how many did it wrongly flag?
  - Make charts and look at where models fail. For example, do they confuse similar sounds like b/p?
  - Mid-week: show your supervisor early results. This is the most valuable 15 minutes of the project.
  - End of week: draft the method and results sections of the report.

  Week 3: game and report

  - Days 1–3, game: show a word with a picture, split it into syllable boxes, and let the child press record. Each syllable lights up green or red,
    and the child can try again, with encouragement. This will be a simple web app. Ask your supervisor how it needs to be shared.
  - Days 4–5, report: cover limitations (adult voices instead of children's, staged mistakes), recommendations, and a section on working with coding
    agents built from your log. Finish with a demo.

  Things to raise with your supervisor this week

  1. Where should the code live: the company's GitHub or yours?
  2. Are there rules about recording colleagues? Children should not be recorded without formal consent.
  3. How should the game be shared: a link, a laptop demo, or something else?s
